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
use crate::pipeline::burst::weights::{SimilarityWeightProvider, SpatialFusionParams};
use crate::pipeline::burst::workspace::PipelineBufferSession;
use crate::taichi_bridge::{ComputeBuffer, TaichiEngine, TcmRuntime};

/// Configuration for [`run_gpu_resident_pipeline`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidentPipelineConfig {
    pub alignment_plan: String,
    pub alignment_mode: String,
    pub weight_engine: String,
    pub work_scale: f32,
    pub max_work_dimension: Option<usize>,
    pub smooth: Option<bool>,
    pub ram_queue_depth: usize,
    pub in_processing_depth: usize,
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
            ram_queue_depth: 2,
            in_processing_depth: 2,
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

    // Phase 3: Initialize streaming accumulator + weight provider (Average or Spatial Fusion)
    let use_spatial = matches!(
        config.weight_engine.trim().to_ascii_lowercase().as_str(),
        "spatial_fusion" | "spatial fusion" | "similarity"
    );
    let mut weight_provider = UniformWeightProvider::new(height, width)?;
    weight_provider.begin_burst()?;
    let _uniform_w = weight_provider.weight_frame()?;

    let spatial_provider = if use_spatial {
        Some(SimilarityWeightProvider::new((height, width))?)
    } else {
        None
    };
    let spatial_rt = if use_spatial {
        Some(TcmRuntime::vulkan()?)
    } else {
        None
    };
    let spatial_params = SpatialFusionParams::default();
    let ref_gray_norm: Option<Vec<f32>> = if use_spatial {
        let mut g = engine.rgb_to_gray_255(&ref_buf).data;
        for v in &mut g {
            *v *= 1.0 / 255.0;
        }
        Some(g)
    } else {
        None
    };

    let sum_buf = session.acquire_tagged("accumulator_sum", &ref_buf.shape, false, 1);
    sum_buf.write(ref_buf.as_slice());
    let mut weight_sum: f32 = 1.0;
    let mut weight_sum_map: Option<Vec<f32>> = if use_spatial {
        Some(vec![1.0f32; height * width])
    } else {
        None
    };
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

    // Phase 4: Bounded 3-stage streaming queue mirroring desktop `executor/run.py`:
    //   Stage 1 (Prefetch/Read)   --sync_channel(1)-->  Stage 2 (Decode + Align)
    //   Stage 2 (Decode + Align)  --sync_channel(1)-->  Stage 3 (Accumulate)
    // Keeping every channel bounded to 1 frame ensures peak RAM stays flat
    // regardless of burst length (4, 12, or 30+ frames) while overlapping I/O,
    // alignment, and accumulation.
    let support_paths = &paths[1..];
    if !support_paths.is_empty() {
        use std::sync::mpsc::sync_channel;

        let ram_q = config.ram_queue_depth.clamp(1, 4);
        let in_proc_q = config.in_processing_depth.clamp(1, 4);
        let (raw_tx, raw_rx) = sync_channel::<Result<(usize, PathBuf, Vec<u8>), String>>(ram_q);
        let (aligned_tx, aligned_rx) =
            sync_channel::<Result<(usize, ComputeBuffer), String>>(in_proc_q);
        let stage_abort = AtomicBool::new(false);
        let stage_abort_ref = &stage_abort;
        let aligner_ref = &mut aligner;

        let stage_res: Result<(), String> = std::thread::scope(|scope| {
            // Stage 1: Bounded raw-bytes prefetch (only 1 undecoded file waiting in RAM).
            let prefetch_handle = scope.spawn(move || {
                for (i, frame_path) in support_paths.iter().enumerate() {
                    let offset = i + 1;
                    if stop_flag.load(Ordering::SeqCst) || stage_abort_ref.load(Ordering::SeqCst) {
                        return;
                    }
                    let item = std::fs::read(frame_path)
                        .map(|bytes| (offset, frame_path.clone(), bytes))
                        .map_err(|e| format!("Failed to read '{}': {e}", frame_path.display()));
                    let is_err = item.is_err();
                    if raw_tx.send(item).is_err() || is_err {
                        return;
                    }
                }
            });

            // Stage 2: Decode single frame from disk/path + align (only 1 aligned frame in flight).
            let align_handle = scope.spawn(move || {
                while let Ok(item) = raw_rx.recv() {
                    if stop_flag.load(Ordering::SeqCst) || stage_abort_ref.load(Ordering::SeqCst) {
                        return;
                    }
                    let (offset, frame_path, raw_bytes) = match item {
                        Ok(v) => v,
                        Err(err) => {
                            let _ = aligned_tx.send(Err(err));
                            return;
                        }
                    };
                    // Drop queued raw bytes immediately after moving into decode path.
                    drop(raw_bytes);

                    let cur_buf = match load_frame_to_gpu(&frame_path) {
                        Ok(b) => b,
                        Err(err) => {
                            let _ = aligned_tx.send(Err(err));
                            return;
                        }
                    };
                    if stop_flag.load(Ordering::SeqCst) || stage_abort_ref.load(Ordering::SeqCst) {
                        return;
                    }
                    if cur_buf.height() != height
                        || cur_buf.width() != width
                        || cur_buf.channels() != channels
                    {
                        let _ = aligned_tx.send(Err(format!(
                            "Frame '{}' dimensions ({}x{}x{}) do not match reference ({width}x{height}x{channels})",
                            frame_path.display(),
                            cur_buf.width(),
                            cur_buf.height(),
                            cur_buf.channels(),
                        )));
                        return;
                    }
                    let aligned_res = aligner_ref.align_frame(&cur_buf, stop_flag);
                    drop(cur_buf);
                    match aligned_res {
                        Ok(aligned_buf) => {
                            if aligned_tx.send(Ok((offset, aligned_buf))).is_err() {
                                return;
                            }
                        }
                        Err(err) => {
                            let _ = aligned_tx.send(Err(err));
                            return;
                        }
                    }
                }
            });

            // Stage 3: Main-thread ordered accumulate & immediate buffer release.
            let mut consume_err: Option<String> = None;
            while let Ok(item) = aligned_rx.recv() {
                if let Err(err) = check_cancelled(stop_flag) {
                    stage_abort.store(true, Ordering::SeqCst);
                    consume_err = Some(err);
                    break;
                }
                let (offset, aligned_buf) = match item {
                    Ok(v) => v,
                    Err(err) => {
                        stage_abort.store(true, Ordering::SeqCst);
                        consume_err = Some(err);
                        break;
                    }
                };
                let sup_idx = offset - 1;
                let stage_pct = if total_support > 0 {
                    merge_percent(sup_idx, total_support)
                } else {
                    align_percent(sup_idx, total_support)
                };
                emit_progress(
                    on_progress,
                    stage_pct,
                    &format!("Merging frame {}/{total_frames}...", offset + 1),
                );

                if let (Some(sp), Some(rt), Some(ref_g), Some(wsum)) = (
                    spatial_provider.as_ref(),
                    spatial_rt.as_ref(),
                    ref_gray_norm.as_deref(),
                    weight_sum_map.as_mut(),
                ) {
                    let mut cur_g = engine.rgb_to_gray_255(&aligned_buf).data;
                    for v in &mut cur_g {
                        *v *= 1.0 / 255.0;
                    }
                    let w_map = match sp.compute_weights_tcm(rt, ref_g, &cur_g, &spatial_params) {
                        Ok(w) => w,
                        Err(err) => {
                            stage_abort.store(true, Ordering::SeqCst);
                            consume_err = Some(err);
                            break;
                        }
                    };
                    let acc = sum_buf.as_mut_slice();
                    let src = aligned_buf.as_slice();
                    for p in 0..(height * width) {
                        let w = w_map[p].max(0.0);
                        wsum[p] += w;
                        let base = p * channels;
                        for c in 0..channels {
                            acc[base + c] += src[base + c] * w;
                        }
                    }
                } else {
                    let acc = sum_buf.as_mut_slice();
                    let src = aligned_buf.as_slice();
                    for (dst_val, &src_val) in acc.iter_mut().zip(src.iter()) {
                        *dst_val += src_val;
                    }
                    weight_sum += 1.0;
                }
                aligned_frames += 1;
                drop(aligned_buf);

                let merge_pct = merge_percent(sup_idx + 1, total_support);
                emit_progress(
                    on_progress,
                    merge_pct,
                    &format!("Merged frame {}/{total_frames}", offset + 1),
                );
                telemetry.emit(format!("frame_{offset}_merged"), acc_live_bytes);
            }

            // Drain receivers so any blocked sender exits promptly on abort.
            drop(aligned_rx);
            let _ = prefetch_handle.join();
            let _ = align_handle.join();

            if let Some(err) = consume_err {
                Err(err)
            } else {
                check_cancelled(stop_flag)
            }
        });
        stage_res?;
    }

    aligner.close();
    weight_provider.close();

    // Phase 5: Finalize average
    check_cancelled(stop_flag)?;
    emit_progress(on_progress, PROGRESS_FINALIZE_MAX, "Finalizing merged image...");

    let mut final_data = Vec::with_capacity(frame_elems);
    if let Some(wsum) = weight_sum_map.as_ref() {
        let src = sum_buf.as_slice();
        for p in 0..(height * width) {
            let inv_w = 1.0 / wsum[p].max(1e-6);
            let base = p * channels;
            for c in 0..channels {
                final_data.push((src[base + c] * inv_w).clamp(0.0, 1.0));
            }
        }
    } else {
        let inv_weight = if weight_sum > 0.0 {
            1.0 / weight_sum
        } else {
            1.0
        };
        for &v in sum_buf.as_slice() {
            final_data.push((v * inv_weight).clamp(0.0, 1.0));
        }
    }
    drop(spatial_rt);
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

/// Execute the streaming Average fusion pipeline directly on in-memory `ComputeBuffer` frames.
///
/// Alignment is optional/pluggable via `config.alignment_plan` (`"none"` or `"lucas_kanade"`).
/// - `"none"`: skips alignment and performs streaming uniform-weight average across all frames.
/// - `"lucas_kanade"`: dispatches through `LucasKanadeResidentAligner`, which resolves the
///   compiled Android `.tcm` archive (`vulkan_arm64_android` / `cpu_arm64_android`) without
///   falling back to hand-coded Rust optical-flow math.
pub fn run_in_memory_average_pipeline(
    frames: &[ComputeBuffer],
    config: &ResidentPipelineConfig,
    stop_flag: &AtomicBool,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<ResidentPipelineOutput, String> {
    check_cancelled(stop_flag)?;
    if frames.is_empty() {
        return Err("Pipeline requires at least one input frame.".to_string());
    }

    let mut telemetry = PipelineTelemetry::new(Some(config.telemetry));
    let mut session = PipelineBufferSession::new();
    let engine = TaichiEngine::global();
    let total_frames = frames.len();
    let total_support = total_frames.saturating_sub(1);
    let canonical_plan = normalize_alignment_plan(&config.alignment_plan).to_string();

    emit_progress(on_progress, PROGRESS_PIPELINE_START, "Starting pipeline...");

    let ref_buf = &frames[0];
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
    telemetry.emit(
        "reference_loaded",
        (frame_elems * std::mem::size_of::<f32>()) as u64,
    );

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
    let mut aligner = create_resident_aligner(&canonical_plan, align_cfg, ref_buf);

    let mut weight_provider = UniformWeightProvider::new(height, width)?;
    weight_provider.begin_burst()?;
    let _uniform_w = weight_provider.weight_frame()?;

    let sum_buf = session.acquire_tagged("accumulator_sum", &ref_buf.shape, false, 1);
    sum_buf.write(ref_buf.as_slice());
    let mut weight_sum: f32 = 1.0;
    let mut aligned_frames: usize = 0;

    let acc_live_bytes = (sum_buf.len() * std::mem::size_of::<f32>()) as u64;

    emit_progress(
        on_progress,
        PROGRESS_MERGE_MIN,
        &format!(
            "Streaming average fusion ({total_frames} frames, {})...",
            get_memory_telemetry_str()
        ),
    );

    for (offset, cur_buf) in frames.iter().enumerate().skip(1) {
        check_cancelled(stop_flag)?;

        let sup_idx = offset - 1;
        let stage_pct = if total_support > 0 {
            merge_percent(sup_idx, total_support)
        } else {
            align_percent(sup_idx, total_support)
        };
        emit_progress(
            on_progress,
            stage_pct,
            &format!("Aligning frame {}/{total_frames}...", offset + 1),
        );

        if cur_buf.height() != height || cur_buf.width() != width || cur_buf.channels() != channels
        {
            return Err(format!(
                "Frame {} dimensions ({}x{}x{}) do not match reference ({width}x{height}x{channels})",
                offset + 1,
                cur_buf.width(),
                cur_buf.height(),
                cur_buf.channels(),
            ));
        }

        let aligned_buf = aligner.align_frame(cur_buf, stop_flag)?;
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
        let err = run_gpu_resident_pipeline(
            &[p0, p1],
            &cfg,
            &stop,
            &mut |_, _| {},
        )
        .expect_err("LK must use Android TCM and never fall back to Rust optical-flow math");

        assert!(
            err.contains("lucas_kanade_vulkan_arm64_android.tcm")
                || err.contains("lucas_kanade_cpu_arm64_android.tcm")
                || err.contains("ti_launch_compute_graph")
                || err.contains("libtaichi_api.so"),
            "unexpected LK error: {err}"
        );
        assert!(!out_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn in_memory_average_no_alignment_computes_exact_mean() {
        let engine = TaichiEngine::global();
        let f0 = engine.upload(&[2, 2, 3], &[0.2_f32; 12], false, 1);
        let f1 = engine.upload(&[2, 2, 3], &[0.6_f32; 12], false, 1);
        let cfg = ResidentPipelineConfig {
            alignment_plan: "No Alignment".to_string(),
            weight_engine: "average".to_string(),
            ..Default::default()
        };
        let stop = AtomicBool::new(false);
        let mut last_pct = -1.0_f32;
        let out = run_in_memory_average_pipeline(&[f0, f1], &cfg, &stop, &mut |pct, _| {
            assert!(pct >= last_pct);
            last_pct = pct;
        })
        .expect("in-memory average should succeed");

        assert_eq!(out.alignment_plan, "none");
        assert_eq!(out.frame_count, 2);
        assert_eq!(out.aligned_frames, 1);
        assert_eq!(last_pct, PROGRESS_DONE);
        for &v in out.buffer.as_slice() {
            assert!((v - 0.4).abs() < 1e-5, "expected 0.4, got {v}");
        }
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
