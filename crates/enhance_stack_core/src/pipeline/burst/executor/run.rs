//! GPU/CPU-resident burst pipeline orchestration.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/executor/run.py`.
//! Implements frame-by-frame streaming Average fusion with `No Alignment` or
//! `Lucas Kanade`, per-frame cancellation checks, and monotonic progress bands.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use crate::pipeline::align::AlignConfig;
use crate::pipeline::burst::aligners::{create_resident_aligner, normalize_alignment_plan};
use crate::pipeline::burst::contracts::ResidentGeometry;
use crate::pipeline::burst::frames::{load_frame_to_gpu, save_buffer_to_path};
use crate::pipeline::burst::progress::{
    align_percent, emit_progress, merge_percent, PROGRESS_ALIGN_MIN, PROGRESS_DONE,
    PROGRESS_FINALIZE_MAX, PROGRESS_LOAD_IMAGES_MIN, PROGRESS_MERGE_MIN, PROGRESS_PIPELINE_START,
    PROGRESS_SAVE,
};
use crate::pipeline::burst::telemetry::{get_memory_telemetry_str, PipelineTelemetry};
use crate::pipeline::burst::weightmap::UniformWeightProvider;
use crate::pipeline::burst::workspace::PipelineBufferSession;
use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Configuration for [`run_gpu_resident_pipeline`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidentPipelineConfig {
    pub alignment_plan: String,
    pub alignment_mode: String,
    pub weight_engine: String,
    pub work_scale: f32,
    pub max_work_dimension: Option<usize>,
    pub smooth: Option<bool>,
    pub output_path: Option<PathBuf>,
    pub telemetry: bool,
}

impl Default for ResidentPipelineConfig {
    fn default() -> Self {
        Self {
            alignment_plan: "none".to_string(),
            alignment_mode: "balance".to_string(),
            weight_engine: "average".to_string(),
            work_scale: 0.50,
            max_work_dimension: Some(2048),
            smooth: None,
            output_path: None,
            telemetry: false,
        }
    }
}

/// Output produced by [`run_gpu_resident_pipeline`].
#[derive(Debug, Clone)]
pub struct ResidentPipelineOutput {
    pub buffer: ComputeBuffer,
    pub mean_alpha: f32,
    pub frame_count: usize,
    pub aligned_frames: usize,
    pub alignment_plan: String,
    pub weight_engine: String,
    pub output_path: Option<PathBuf>,
    pub telemetry_report: BTreeMap<String, serde_json::Value>,
}

fn check_cancelled(stop_flag: &AtomicBool) -> Result<(), String> {
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline execution cancelled.".to_string());
    }
    Ok(())
}

/// Execute the streaming resident burst pipeline over `paths`.
///
/// Supports:
/// - Alignment: `"none"` (`No Alignment`) or `"lucas_kanade"` (`Lucas Kanade`)
/// - Fusion: `"average"` (uniform-weight streaming average)
/// - Cancellation: checked before and after every frame stage via `stop_flag`
/// - Progress: monotonic `[0, 100]` band updates via `on_progress`
pub fn run_gpu_resident_pipeline(
    paths: &[PathBuf],
    config: &ResidentPipelineConfig,
    stop_flag: &AtomicBool,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<ResidentPipelineOutput, String> {
    check_cancelled(stop_flag)?;
    if paths.is_empty() {
        return Err("Pipeline requires at least one input image path.".to_string());
    }

    let mut telemetry = PipelineTelemetry::new(Some(config.telemetry));
    let mut session = PipelineBufferSession::new();
    let engine = TaichiEngine::global();
    let total_frames = paths.len();
    let total_support = total_frames.saturating_sub(1);
    let canonical_plan = normalize_alignment_plan(&config.alignment_plan).to_string();

    emit_progress(on_progress, PROGRESS_PIPELINE_START, "Starting pipeline...");
    emit_progress(
        on_progress,
        PROGRESS_LOAD_IMAGES_MIN,
        &format!("Loading reference frame (1/{total_frames})..."),
    );

    // Phase 1: Load reference frame
    let ref_buf = load_frame_to_gpu(&paths[0])?;
    check_cancelled(stop_flag)?;

    let height = ref_buf.height();
    let width = ref_buf.width();
    let channels = ref_buf.channels();
    if height == 0 || width == 0 || channels == 0 {
        return Err("Reference frame has invalid empty dimensions.".to_string());
    }
    let frame_elems = ref_buf.len();

    let geometry = ResidentGeometry::resolve(
        (height, width),
        config.work_scale,
        config.work_scale,
        config.max_work_dimension,
    );
    telemetry.emit("reference_loaded", (frame_elems * std::mem::size_of::<f32>()) as u64);

    // Phase 2: Build aligner
    emit_progress(
        on_progress,
        PROGRESS_ALIGN_MIN,
        &format!("Initializing aligner ({canonical_plan})..."),
    );
    let mut align_cfg = AlignConfig::default()
        .with_work_scale(geometry.effective_align_scale)
        .with_full_shape(height, width)
        .with_param("mode", serde_json::Value::String(config.alignment_mode.clone()));
    if let Some(smooth) = config.smooth {
        align_cfg = align_cfg.with_param("smooth", serde_json::Value::Bool(smooth));
    }
    let mut aligner = create_resident_aligner(&canonical_plan, align_cfg, &ref_buf);

    // Phase 3: Initialize streaming accumulator + uniform weight provider
    let mut weight_provider = UniformWeightProvider::new(height, width)?;
    weight_provider.begin_burst()?;
    let _uniform_w = weight_provider.weight_frame()?;

    let sum_buf = session.acquire_tagged("accumulator_sum", &ref_buf.shape, false, 1);
    sum_buf.write(ref_buf.as_slice());
    let mut weight_sum: f32 = 1.0;
    let mut aligned_frames: usize = 0;

    let acc_live_bytes = (sum_buf.len() * std::mem::size_of::<f32>()) as u64;

    // Release reference buffer clone if no longer needed directly
    drop(ref_buf);

    emit_progress(
        on_progress,
        PROGRESS_MERGE_MIN,
        &format!(
            "Streaming burst fusion ({total_frames} frames, {})...",
            get_memory_telemetry_str()
        ),
    );

    // Phase 4: Stream each support frame: load -> align -> accumulate
    for (offset, frame_path) in paths.iter().enumerate().skip(1) {
        check_cancelled(stop_flag)?;

        let sup_idx = offset - 1;
        let align_pct = align_percent(sup_idx, total_support);
        // Keep callback strictly non-decreasing once we enter the merge band by
        // clamping per-frame align status smoothly when streaming sequentially.
        let stage_pct = if total_support > 0 {
            merge_percent(sup_idx, total_support)
        } else {
            align_pct
        };
        emit_progress(
            on_progress,
            stage_pct,
            &format!("Aligning frame {}/{total_frames}...", offset + 1),
        );

        let cur_buf = load_frame_to_gpu(frame_path)?;
        check_cancelled(stop_flag)?;

        if cur_buf.height() != height || cur_buf.width() != width || cur_buf.channels() != channels {
            return Err(format!(
                "Frame '{}' dimensions ({}x{}x{}) do not match reference ({width}x{height}x{channels})",
                frame_path.display(),
                cur_buf.width(),
                cur_buf.height(),
                cur_buf.channels(),
            ));
        }

        let aligned_buf = aligner.align_frame(&cur_buf, stop_flag)?;
        check_cancelled(stop_flag)?;
        aligned_frames += 1;

        let merge_pct = merge_percent(sup_idx + 1, total_support);
        emit_progress(
            on_progress,
            merge_pct,
            &format!("Merging frame {}/{total_frames}...", offset + 1),
        );

        let acc = sum_buf.as_mut_slice();
        let src = aligned_buf.as_slice();
        for (dst_val, &src_val) in acc.iter_mut().zip(src.iter()) {
            *dst_val += src_val;
        }
        weight_sum += 1.0;

        telemetry.emit(format!("frame_{offset}_merged"), acc_live_bytes);
    }

    aligner.close();
    weight_provider.close();

    // Phase 5: Finalize average
    check_cancelled(stop_flag)?;
    emit_progress(on_progress, PROGRESS_FINALIZE_MAX, "Finalizing merged image...");

    let inv_weight = if weight_sum > 0.0 {
        1.0 / weight_sum
    } else {
        1.0
    };
    let mut final_data = Vec::with_capacity(frame_elems);
    for &v in sum_buf.as_slice() {
        final_data.push((v * inv_weight).clamp(0.0, 1.0));
    }
    let result_buf = engine.upload(&[height, width, channels], &final_data, false, 1);

    session.clear();

    // Phase 6: Optional save
    let saved_path = if let Some(ref out_path) = config.output_path {
        check_cancelled(stop_flag)?;
        emit_progress(on_progress, PROGRESS_SAVE, "Saving output image...");
        save_buffer_to_path(&result_buf, out_path)?;
        Some(out_path.clone())
    } else {
        None
    };

    telemetry.emit("done", (result_buf.len() * std::mem::size_of::<f32>()) as u64);
    emit_progress(on_progress, PROGRESS_DONE, "Complete");

    Ok(ResidentPipelineOutput {
        buffer: result_buf,
        mean_alpha: 1.0,
        frame_count: total_frames,
        aligned_frames,
        alignment_plan: canonical_plan,
        weight_engine: config.weight_engine.clone(),
        output_path: saved_path,
        telemetry_report: telemetry.report(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "enhance_stack_pipeline_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn save_solid_png(path: &PathBuf, w: u32, h: u32, rgb: [u8; 3]) {
        let img = RgbImage::from_pixel(w, h, Rgb(rgb));
        img.save(path).unwrap();
    }

    fn save_textured_png(path: &PathBuf, w: u32, h: u32, shift_x: i32, shift_y: i32) {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let sx = (x as i32 - shift_x).clamp(0, w as i32 - 1) as f32;
                let sy = (y as i32 - shift_y).clamp(0, h as i32 - 1) as f32;
                let r = (127.0 + 90.0 * (sx * 0.23).sin() * (sy * 0.19).cos()).clamp(0.0, 255.0);
                let g = (127.0 + 80.0 * (sx * 0.17 + sy * 0.13).cos()).clamp(0.0, 255.0);
                let b = (127.0 + 85.0 * (sy * 0.29).sin()).clamp(0.0, 255.0);
                img.put_pixel(x, y, Rgb([r as u8, g as u8, b as u8]));
            }
        }
        img.save(path).unwrap();
    }

    #[test]
    fn pipeline_streaming_average_no_alignment_and_save() {
        let dir = make_temp_dir("avg_none");
        let p0 = dir.join("f0.png");
        let p1 = dir.join("f1.png");
        let p2 = dir.join("f2.png");
        let out_path = dir.join("merged.png");

        save_solid_png(&p0, 16, 12, [30, 60, 90]);
        save_solid_png(&p1, 16, 12, [60, 120, 180]);
        save_solid_png(&p2, 16, 12, [90, 180, 240]);

        let cfg = ResidentPipelineConfig {
            alignment_plan: "No Alignment".to_string(),
            output_path: Some(out_path.clone()),
            telemetry: true,
            ..Default::default()
        };
        let stop = AtomicBool::new(false);
        let mut updates = Vec::new();
        let result = run_gpu_resident_pipeline(
            &[p0, p1, p2],
            &cfg,
            &stop,
            &mut |pct, msg| updates.push((pct, msg.to_string())),
        )
        .expect("pipeline should succeed");

        assert_eq!(result.frame_count, 3);
        assert_eq!(result.aligned_frames, 2);
        assert_eq!(result.alignment_plan, "none");
        assert!(out_path.exists());

        // Check expected mean pixel values: (60, 120, 170) / 255
        let s = result.buffer.as_slice();
        assert!((s[0] - 60.0 / 255.0).abs() < 0.01, "R={}", s[0]);
        assert!((s[1] - 120.0 / 255.0).abs() < 0.01, "G={}", s[1]);
        assert!((s[2] - 170.0 / 255.0).abs() < 0.01, "B={}", s[2]);

        // Progress must be monotonic from 0 to 100
        assert!(!updates.is_empty());
        assert_eq!(updates.first().unwrap().0, PROGRESS_PIPELINE_START);
        assert_eq!(updates.last().unwrap().0, PROGRESS_DONE);
        for w in updates.windows(2) {
            assert!(w[1].0 >= w[0].0, "progress regressed: {} < {}", w[1].0, w[0].0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_lucas_kanade_alignment_runs_end_to_end() {
        let dir = make_temp_dir("avg_lk");
        let p0 = dir.join("ref.png");
        let p1 = dir.join("cur.png");
        let out_path = dir.join("aligned_merged.png");

        save_textured_png(&p0, 48, 48, 0, 0);
        save_textured_png(&p1, 48, 48, 1, 0);

        let cfg = ResidentPipelineConfig {
            alignment_plan: "Lucas Kanade".to_string(),
            alignment_mode: "fast".to_string(),
            output_path: Some(out_path.clone()),
            ..Default::default()
        };
        let stop = AtomicBool::new(false);
        let mut last_pct = -1.0_f32;
        let result = run_gpu_resident_pipeline(
            &[p0, p1],
            &cfg,
            &stop,
            &mut |pct, _| {
                assert!(pct >= last_pct);
                last_pct = pct;
            },
        )
        .expect("LK pipeline should succeed");

        assert_eq!(result.alignment_plan, "lucas_kanade");
        assert_eq!(result.aligned_frames, 1);
        assert_eq!(result.buffer.height(), 48);
        assert_eq!(result.buffer.width(), 48);
        assert_eq!(last_pct, PROGRESS_DONE);
        assert!(out_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_cancels_immediately_when_stop_flag_set() {
        let dir = make_temp_dir("cancel");
        let p0 = dir.join("f0.png");
        let out_path = dir.join("should_not_exist.png");
        save_solid_png(&p0, 8, 8, [100, 100, 100]);

        let cfg = ResidentPipelineConfig {
            output_path: Some(out_path.clone()),
            ..Default::default()
        };
        let stop = AtomicBool::new(true);
        let err = run_gpu_resident_pipeline(&[p0], &cfg, &stop, &mut |_, _| {})
            .expect_err("cancelled pipeline must return Err");

        assert!(err.to_ascii_lowercase().contains("cancel"), "err={err}");
        assert!(!out_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
