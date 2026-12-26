//! Thin adapter delegating directly to `enhance_stack_core` (zero duplicated
//! algorithm logic). Supports both `"No Alignment"` and `"Lucas Kanade"` with
//! `"Average"` denoising, `AtomicBool` cancellation, and progress callbacks.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use enhance_stack_core::algorithm::alignment::optical_flow::lucas_kanade::{
    align_frame_rgb, preset_by_name,
};
use enhance_stack_core::algorithm::denoising::average::AverageDenoisingAlgorithm;
use enhance_stack_core::pipeline::burst::aligners::normalize_alignment_plan;
use enhance_stack_core::pipeline::burst::resident_pipeline::{
    run_resident_pipeline, ResidentPipelineConfig,
};
use enhance_stack_core::taichi_bridge::{ComputeBuffer, TaichiEngine};
use image::{Rgba, RgbaImage};
use slint_framework_domain::CancelToken;

#[derive(Debug, Clone)]
pub struct AveragePipelineResult {
    pub image: RgbaImage,
    pub frame_count: usize,
    pub alignment_plan: String,
    pub output_path: Option<PathBuf>,
}

/// Converts an `RgbaImage` (`[H, W, 4]` u8) to a normalized `[H, W, 3]` f32 `ComputeBuffer`.
pub fn rgba_to_compute_buffer(img: &RgbaImage) -> ComputeBuffer {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.as_raw();
    const INV_255: f32 = 1.0 / 255.0;
    let mut rgb = Vec::with_capacity(h * w * 3);
    for px in raw.chunks_exact(4) {
        rgb.push(px[0] as f32 * INV_255);
        rgb.push(px[1] as f32 * INV_255);
        rgb.push(px[2] as f32 * INV_255);
    }
    TaichiEngine::global().upload(&[h, w, 3], &rgb, false, 1)
}

/// Converts a normalized `[H, W, 3]` or `[H, W]` f32 `ComputeBuffer` to an opaque `RgbaImage`.
pub fn compute_buffer_to_rgba(buf: &ComputeBuffer) -> Result<RgbaImage, String> {
    let h = buf.height();
    let w = buf.width();
    let ch = buf.channels();
    if h == 0 || w == 0 {
        return Err("Cannot convert empty ComputeBuffer to RgbaImage".to_string());
    }
    let slice = buf.as_slice();
    let expected = h
        .checked_mul(w)
        .and_then(|n| n.checked_mul(ch.max(1)))
        .ok_or_else(|| "ComputeBuffer dimensions overflow".to_string())?;
    if slice.len() < expected {
        return Err(format!(
            "ComputeBuffer data too short: expected {expected}, got {}",
            slice.len()
        ));
    }

    let mut out = RgbaImage::new(w as u32, h as u32);
    let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = if ch == 1 {
                let v = slice[y * w + x];
                (v, v, v)
            } else {
                let idx = (y * w + x) * ch;
                let r = slice[idx];
                let g = if ch >= 2 { slice[idx + 1] } else { r };
                let b = if ch >= 3 { slice[idx + 2] } else { r };
                (r, g, b)
            };
            out.put_pixel(x as u32, y as u32, Rgba([to_u8(r), to_u8(g), to_u8(b), 255]));
        }
    }
    Ok(out)
}

/// Generates synthetic textured RGBA frames with small shifts `(dx, dy)` and subtle
/// deterministic noise so demo/placeholder batches exercise real Lucas Kanade + Average.
pub fn generate_synthetic_textured_frames(
    width: u32,
    height: u32,
    frame_count: usize,
) -> Vec<RgbaImage> {
    let count = frame_count.max(2);
    let mut frames = Vec::with_capacity(count);
    for f in 0..count {
        let (dx, dy) = match f % 4 {
            0 => (0.0_f32, 0.0_f32),
            1 => (1.5, 0.5),
            2 => (-1.0, 1.25),
            _ => (0.75, -1.0),
        };
        let mut img = RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let sx = x as f32 - dx;
                let sy = y as f32 - dy;
                let base = 0.50
                    + 0.22 * (sx * 0.19).sin() * (sy * 0.17).cos()
                    + 0.16 * (sx * 0.11 + sy * 0.13).cos();
                // Deterministic lightweight grain per frame
                let hash = ((x.wrapping_mul(374761393))
                    ^ (y.wrapping_mul(668265263))
                    ^ ((f as u32).wrapping_mul(2147483647)))
                    .wrapping_mul(1274126177);
                let noise = ((hash & 0xFF) as f32 / 255.0 - 0.5) * 0.06;
                let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
                let r = to_u8(base + 0.06 * (sx * 0.07).sin() + noise);
                let g = to_u8(base + 0.04 * (sy * 0.09).cos() + noise * 0.8);
                let b = to_u8(base - 0.05 * (sy * 0.07).sin() + noise * 1.1);
                img.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
        frames.push(img);
    }
    frames
}

/// Stacks in-memory RGBA frames using `enhance_stack_core` (`Lucas Kanade` or `No Alignment`
/// plus `AverageDenoisingAlgorithm::run_in_memory`) with `AtomicBool` cancellation.
pub fn run_average_frames_with_cancel<F>(
    frames: &[RgbaImage],
    alignment_plan: &str,
    stop_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<AveragePipelineResult, String>
where
    F: FnMut(f32, &str),
{
    if frames.is_empty() {
        return Err("No frames provided".to_string());
    }
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }

    let canonical_plan = normalize_alignment_plan(alignment_plan).to_string();
    let total = frames.len();
    on_progress(5.0, "Preparing frames...");

    let ref_buf = rgba_to_compute_buffer(&frames[0]);
    let preset = preset_by_name("fast");
    let mut aligned_bufs = Vec::with_capacity(total);
    aligned_bufs.push(ref_buf.clone());

    for (idx, frame) in frames.iter().enumerate().skip(1) {
        if stop_flag.load(Ordering::SeqCst) {
            return Err("Pipeline cancelled".to_string());
        }
        if frame.width() != frames[0].width() || frame.height() != frames[0].height() {
            return Err(format!(
                "Frame {} dimensions ({}x{}) do not match reference ({}x{})",
                idx + 1,
                frame.width(),
                frame.height(),
                frames[0].width(),
                frames[0].height()
            ));
        }

        let cur_buf = rgba_to_compute_buffer(frame);
        let pct_start = 10.0 + ((idx - 1) as f32 / (total - 1).max(1) as f32) * 70.0;
        let msg = if canonical_plan == "lucas_kanade" {
            format!("Aligning (Lucas Kanade) {}/{}...", idx + 1, total)
        } else {
            format!("Queueing frame {}/{}...", idx + 1, total)
        };
        on_progress(pct_start, &msg);

        let aligned = if canonical_plan == "lucas_kanade" {
            align_frame_rgb(&ref_buf, &cur_buf, &preset)
        } else {
            cur_buf
        };

        if stop_flag.load(Ordering::SeqCst) {
            return Err("Pipeline cancelled".to_string());
        }
        aligned_bufs.push(aligned);
    }

    on_progress(85.0, "Averaging frames...");
    let averaged = AverageDenoisingAlgorithm::run_in_memory(&aligned_bufs)
        .ok_or_else(|| "Average denoising failed on input frames".to_string())?;
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }

    let image = compute_buffer_to_rgba(&averaged)?;
    on_progress(100.0, "Average Done");

    Ok(AveragePipelineResult {
        image,
        frame_count: total,
        alignment_plan: canonical_plan,
        output_path: None,
    })
}

/// Runs the streaming `enhance_stack_core` resident pipeline on disk image paths
/// with `AtomicBool` cancellation and optional output PNG save.
pub fn run_average_paths_with_cancel<P, F>(
    paths: &[P],
    alignment_plan: &str,
    output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<AveragePipelineResult, String>
where
    P: AsRef<Path>,
    F: FnMut(f32, &str),
{
    if paths.is_empty() {
        return Err("No image paths in batch".to_string());
    }
    let path_bufs: Vec<PathBuf> = paths.iter().map(|p| p.as_ref().to_path_buf()).collect();
    let cfg = ResidentPipelineConfig {
        alignment_plan: alignment_plan.to_string(),
        alignment_mode: "balance".to_string(),
        weight_engine: "average".to_string(),
        output_path,
        ..Default::default()
    };

    let out = run_resident_pipeline(&path_bufs, &cfg, stop_flag, &mut on_progress)?;
    let image = compute_buffer_to_rgba(&out.buffer)?;

    Ok(AveragePipelineResult {
        image,
        frame_count: out.frame_count,
        alignment_plan: out.alignment_plan,
        output_path: out.output_path,
    })
}

/// Stacks in-memory RGBA frames using a `CancelToken` (compatibility wrapper).
pub fn run_average_frames<F>(
    frames: &[RgbaImage],
    alignment_plan: &str,
    cancel: &CancelToken,
    on_progress: F,
) -> Result<AveragePipelineResult, String>
where
    F: FnMut(f32, &str),
{
    let stop_flag = AtomicBool::new(cancel.is_cancelled());
    run_average_frames_with_cancel(frames, alignment_plan, &stop_flag, on_progress)
}

/// Loads images from disk and delegates to [`run_average_paths_with_cancel`] (compatibility wrapper).
pub fn run_average_paths<P, F>(
    paths: &[P],
    alignment_plan: &str,
    cancel: &CancelToken,
    on_progress: F,
) -> Result<AveragePipelineResult, String>
where
    P: AsRef<Path>,
    F: FnMut(f32, &str),
{
    let stop_flag = AtomicBool::new(cancel.is_cancelled());
    run_average_paths_with_cancel(paths, alignment_plan, None, &stop_flag, on_progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_delegates_to_enhance_stack_core_average() {
        let f1 = RgbaImage::from_pixel(4, 4, Rgba([100, 150, 200, 255]));
        let f2 = RgbaImage::from_pixel(4, 4, Rgba([200, 50, 100, 255]));
        let token = CancelToken::new();
        let res = run_average_frames(&[f1, f2], "No Alignment", &token, |_, _| {}).unwrap();
        assert_eq!(res.frame_count, 2);
        assert_eq!(res.alignment_plan, "none");
        assert_eq!(*res.image.get_pixel(0, 0), Rgba([150, 100, 150, 255]));
    }

    #[test]
    fn adapter_runs_lucas_kanade_on_synthetic_frames() {
        let frames = generate_synthetic_textured_frames(64, 48, 3);
        let stop = AtomicBool::new(false);
        let mut updates = Vec::new();
        let res = run_average_frames_with_cancel(&frames, "Lucas Kanade", &stop, |pct, msg| {
            updates.push((pct, msg.to_string()));
        })
        .unwrap();
        assert_eq!(res.frame_count, 3);
        assert_eq!(res.alignment_plan, "lucas_kanade");
        assert_eq!(res.image.dimensions(), (64, 48));
        assert!(!updates.is_empty());
        assert_eq!(updates.last().unwrap().0, 100.0);
    }

    #[test]
    fn adapter_cancels_cleanly_when_atomic_flag_set() {
        let frames = generate_synthetic_textured_frames(32, 32, 2);
        let stop = AtomicBool::new(true);
        let err = run_average_frames_with_cancel(&frames, "Lucas Kanade", &stop, |_, _| {})
            .expect_err("expected cancellation error");
        assert!(err.to_lowercase().contains("cancel"), "err={err}");
    }

    #[test]
    fn adapter_runs_resident_pipeline_on_real_png_paths() {
        let dir = std::env::temp_dir().join(format!("prm_pipeline_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p1 = dir.join("f1.png");
        let p2 = dir.join("f2.png");
        let out_path = dir.join("out_average.png");

        let frames = generate_synthetic_textured_frames(48, 36, 2);
        frames[0].save(&p1).unwrap();
        frames[1].save(&p2).unwrap();

        let stop = AtomicBool::new(false);
        let res = run_average_paths_with_cancel(
            &[p1.clone(), p2.clone()],
            "Lucas Kanade",
            Some(out_path.clone()),
            &stop,
            |_, _| {},
        )
        .unwrap();
        assert_eq!(res.frame_count, 2);
        assert_eq!(res.alignment_plan, "lucas_kanade");
        assert!(out_path.exists());
        assert_eq!(res.output_path.as_deref(), Some(out_path.as_path()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
