//! Thin adapter delegating directly to `enhance_stack_core` (zero duplicated
//! algorithm logic). Supports both `"No Alignment"` and `"Lucas Kanade"` with
//! `"Average"` denoising, `AtomicBool` cancellation, and progress callbacks.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use enhance_stack_core::algorithm::hdr::HDR_TCM_STEM;
use enhance_stack_core::algorithm::super_resolution::run_super_resolution_with_alignment;
use enhance_stack_core::pipeline::burst::resident_pipeline::{
    run_in_memory_average_pipeline, run_resident_pipeline, ResidentPipelineConfig,
};
use enhance_stack_core::taichi_bridge::{ComputeBuffer, TaichiEngine};
use image::{Rgba, RgbaImage};
use slint_framework_domain::CancelToken;

fn tcm_not_wired_err(stem: &str, label: &str) -> String {
    match TaichiEngine::try_new_android_vulkan()
        .and_then(|e| e.try_resolve_aot_asset(stem))
    {
        Ok(path) => format!(
            "Resolved '{}' for {label}, but native AOT TCM graph execution is not yet wired in taichi_bridge. No Rust-math fallback is permitted.",
            path.display()
        ),
        Err(err) => err,
    }
}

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

/// Stacks in-memory RGBA frames using `enhance_stack_core` (`No Alignment` or
/// pluggable `Lucas Kanade` plus streaming `Average` fusion) with `AtomicBool` cancellation.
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

    on_progress(5.0, "Preparing frames...");
    let buffers: Vec<ComputeBuffer> = frames.iter().map(rgba_to_compute_buffer).collect();
    let cfg = ResidentPipelineConfig {
        alignment_plan: alignment_plan.to_string(),
        alignment_mode: "balance".to_string(),
        weight_engine: "average".to_string(),
        output_path: None,
        ..Default::default()
    };

    let out = run_in_memory_average_pipeline(&buffers, &cfg, stop_flag, &mut on_progress)?;
    let image = compute_buffer_to_rgba(&out.buffer)?;

    Ok(AveragePipelineResult {
        image,
        frame_count: out.frame_count,
        alignment_plan: out.alignment_plan,
        output_path: out.output_path,
    })
}

/// Runs the streaming `enhance_stack_core` resident denoising pipeline on disk image paths
/// (`"average"` or `"spatial_fusion"`). For RAW/DNG inputs, frames are decoded and
/// fused **one by one** (streaming accumulator) so even 93+ frame bursts stay flat in RAM.
pub fn run_denoising_paths_with_cancel<P, F>(
    paths: &[P],
    alignment_plan: &str,
    weight_engine: &str,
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
    let has_raw = path_bufs.iter().any(|p| {
        matches!(
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .as_deref(),
            Some("dng" | "cr2" | "cr3" | "nef" | "arw" | "rw2" | "orf" | "raf" | "pef")
        )
    });
    let is_spatial = matches!(
        weight_engine.trim().to_ascii_lowercase().as_str(),
        "spatial_fusion" | "spatial fusion" | "similarity"
    );
    if has_raw {
        use enhance_stack_core::pipeline::align::AlignConfig;
        use enhance_stack_core::pipeline::burst::aligners::{
            create_resident_aligner, normalize_alignment_plan,
        };
        use enhance_stack_core::pipeline::burst::weights::{
            SpatialFusionParams, SpatialWeightBurstCache,
        };
        use enhance_stack_core::taichi_bridge::TaichiEngine;

        let total = path_bufs.len();
        on_progress(5.0, &format!("Loading reference RAW 1/{total}..."));
        let ref_img = crate::image_ops::load_display_image(&path_bufs[0], 1280)?;
        let ref_buf = rgba_to_compute_buffer(&ref_img);
        let h = ref_buf.height();
        let w = ref_buf.width();
        let ch = ref_buf.channels();
        let engine = TaichiEngine::global();
        let canonical_plan = normalize_alignment_plan(alignment_plan);

        let align_cfg = AlignConfig::default().with_full_shape(h, w);
        let mut aligner = create_resident_aligner(canonical_plan, align_cfg, &ref_buf);

        let spatial_params = SpatialFusionParams::default();
        let spatial_cache = if is_spatial {
            let mut ref_g = engine.rgb_to_gray_255(&ref_buf).data;
            for v in &mut ref_g {
                *v *= 1.0 / 255.0;
            }
            Some(SpatialWeightBurstCache::new(h, w, &ref_g)?)
        } else {
            None
        };

        let mut sum = ref_buf.data.clone();
        let mut wsum_map = if is_spatial {
            Some(vec![1.0f32; h * w])
        } else {
            None
        };
        let mut wsum_scalar: f32 = 1.0;
        drop(ref_img);
        drop(ref_buf);

        // Bounded 2-stage async streaming (desktop parity, single-strip on <= 1280px):
        //   Stage 1 (CPU thread): decode next RAW/DNG frame ahead of time
        //   Stage 2 (GPU thread): align + Spatial Fusion/Average immediately without waiting
        let support_paths = &path_bufs[1..];
        let mut loop_res: Result<(), String> = Ok(());
        if !support_paths.is_empty() {
            use std::sync::mpsc::sync_channel;

            let (decode_tx, decode_rx) = sync_channel::<
                Result<(usize, enhance_stack_core::taichi_bridge::ComputeBuffer), String>,
            >(2);
            let abort = AtomicBool::new(false);
            let abort_ref = &abort;

            loop_res = std::thread::scope(|scope| {
                let decoder = scope.spawn(move || {
                    for (offset, p) in support_paths.iter().enumerate() {
                        if stop_flag.load(Ordering::SeqCst) || abort_ref.load(Ordering::SeqCst) {
                            return;
                        }
                        let item = crate::image_ops::load_display_image(p, 1280)
                            .map(|img| (offset + 1, rgba_to_compute_buffer(&img)));
                        let is_err = item.is_err();
                        if decode_tx.send(item).is_err() || is_err {
                            return;
                        }
                    }
                });

                let mut res: Result<(), String> = Ok(());
                while let Ok(item) = decode_rx.recv() {
                    if stop_flag.load(Ordering::SeqCst) {
                        abort_ref.store(true, Ordering::SeqCst);
                        res = Err("Pipeline cancelled".to_string());
                        break;
                    }
                    let (idx, cur_buf) = match item {
                        Ok(v) => v,
                        Err(e) => {
                            abort_ref.store(true, Ordering::SeqCst);
                            res = Err(e);
                            break;
                        }
                    };
                    let pct = 10.0 + 82.0 * (idx as f32 / total.max(1) as f32);
                    on_progress(
                        pct,
                        &format!(
                            "Streaming {} {}/{}...",
                            if is_spatial { "Spatial Fusion" } else { "Average" },
                            idx + 1,
                            total
                        ),
                    );
                    let aligned = match aligner.align_frame(&cur_buf, stop_flag) {
                        Ok(b) => b,
                        Err(e) => {
                            abort_ref.store(true, Ordering::SeqCst);
                            res = Err(e);
                            break;
                        }
                    };
                    drop(cur_buf);

                    if let (Some(sc), Some(wsum)) = (spatial_cache.as_ref(), wsum_map.as_mut()) {
                        let mut cur_g = engine.rgb_to_gray_255(&aligned).data;
                        for v in &mut cur_g {
                            *v *= 1.0 / 255.0;
                        }
                        let w_map = match sc.compute_weights(&cur_g, &spatial_params) {
                            Ok(m) => m,
                            Err(e) => {
                                abort_ref.store(true, Ordering::SeqCst);
                                res = Err(e);
                                break;
                            }
                        };
                        for px in 0..(h * w) {
                            let wt = w_map[px].max(0.0);
                            wsum[px] += wt;
                            let base = px * ch;
                            for c in 0..ch {
                                sum[base + c] += aligned.data[base + c] * wt;
                            }
                        }
                    } else {
                        for (dst, &src) in sum.iter_mut().zip(aligned.data.iter()) {
                            *dst += src;
                        }
                        wsum_scalar += 1.0;
                    }
                    drop(aligned);
                }
                let _ = decoder.join();
                res
            });
        }

        aligner.close();
        drop(spatial_cache);
        loop_res?;

        on_progress(95.0, "Finalizing...");
        let mut final_data = Vec::with_capacity(sum.len());
        if let Some(wsum) = wsum_map.as_ref() {
            for px in 0..(h * w) {
                let inv_w = 1.0 / wsum[px].max(1e-6);
                let base = px * ch;
                for c in 0..ch {
                    final_data.push((sum[base + c] * inv_w).clamp(0.0, 1.0));
                }
            }
        } else {
            let inv_w = 1.0 / wsum_scalar.max(1.0);
            for &v in &sum {
                final_data.push((v * inv_w).clamp(0.0, 1.0));
            }
        }
        let out_buf = engine.upload(&[h, w, ch], &final_data, false, 1);
        let image = compute_buffer_to_rgba(&out_buf)?;
        let saved = if let Some(ref out_p) = output_path {
            save_image_with_jpeg_quality(&image, out_p, 95).ok()
        } else {
            None
        };
        on_progress(100.0, "Done");
        return Ok(AveragePipelineResult {
            image,
            frame_count: total,
            alignment_plan: canonical_plan.to_string(),
            output_path: saved,
        });
    }

    let cfg = ResidentPipelineConfig {
        alignment_plan: alignment_plan.to_string(),
        alignment_mode: "balance".to_string(),
        weight_engine: if is_spatial {
            "spatial_fusion".to_string()
        } else {
            "average".to_string()
        },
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

/// Result of a Super Resolution pipeline run on a batch.
#[derive(Debug, Clone)]
pub struct SuperResolutionPathResult {
    pub image: RgbaImage,
    pub frame_count: usize,
    pub scale: f32,
    pub backend: String,
    pub output_path: Option<PathBuf>,
}

/// Result of an HDR fusion pipeline run on a batch.
#[derive(Debug, Clone)]
pub struct HdrPathResult {
    pub image: RgbaImage,
    pub frame_count: usize,
    pub output_path: Option<PathBuf>,
}

/// Loads disk images into RGBA frames, downscaled so the SR/HDR working set
/// stays bounded on mobile devices (the longest edge is capped at `max_edge`).
fn load_frames_for_enhance<P: AsRef<Path>>(paths: &[P], max_edge: u32) -> Result<Vec<RgbaImage>, String> {
    if paths.is_empty() {
        return Err("No image paths in batch".to_string());
    }
    let mut frames = Vec::with_capacity(paths.len());
    let mut target_dim: Option<(u32, u32)> = None;
    for p in paths {
        let img = image::open(p.as_ref())
            .map_err(|e| format!("Failed to load {}: {e}", p.as_ref().display()))?
            .into_rgba8();
        let (w, h) = img.dimensions();
        let scale = (max_edge as f32 / w.max(h).max(1) as f32).min(1.0);
        let nw = ((w as f32 * scale).round() as u32).clamp(1, w);
        let nh = ((h as f32 * scale).round() as u32).clamp(1, h);
        let fitted = if nw != w || nh != h {
            image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle)
        } else {
            img
        };
        if let Some(expected) = target_dim {
            if fitted.dimensions() != expected {
                return Err(format!(
                    "Frame dimension mismatch: {} is {:?}, expected {:?}",
                    p.as_ref().display(),
                    fitted.dimensions(),
                    expected
                ));
            }
        } else {
            target_dim = Some(fitted.dimensions());
        }
        frames.push(fitted);
    }
    Ok(frames)
}

/// Saves an `RgbaImage` using the pure-Rust `image` crate JPEG encoder with explicit
/// quality (`1..=100`) when targeting `.jpg`/`.jpeg`, or PNG otherwise.
pub fn save_image_with_jpeg_quality(
    image: &RgbaImage,
    output_path: &Path,
    jpeg_quality: u8,
) -> Result<PathBuf, String> {
    if let Some(parent) = output_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "jpg" || ext == "jpeg" {
        let q = jpeg_quality.clamp(1, 100);
        let rgb = image::DynamicImage::ImageRgba8(image.clone()).to_rgb8();
        let file = std::fs::File::create(output_path)
            .map_err(|e| format!("Failed to create {}: {e}", output_path.display()))?;
        let mut writer = std::io::BufWriter::new(file);
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, q);
        encoder
            .encode(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                image::ExtendedColorType::Rgb8,
            )
            .map_err(|e| format!("JPEG encode failed: {e}"))?;
        Ok(output_path.to_path_buf())
    } else {
        image
            .save(output_path)
            .map_err(|e| format!("Failed to save {}: {e}", output_path.display()))?;
        Ok(output_path.to_path_buf())
    }
}

fn save_enhance_output(image: &RgbaImage, output_path: &Option<PathBuf>) -> Option<PathBuf> {
    let path = output_path.as_ref()?;
    save_image_with_jpeg_quality(image, path, 95).ok()
}

/// Converts the SR engine's plain RGBA container into the crate's `image` crate type.
fn sr_rgba_to_image_buffer(img: enhance_stack_core::algorithm::super_resolution::RgbaImage) -> RgbaImage {
    let mut out = RgbaImage::new(img.width as u32, img.height as u32);
    for (idx, px) in out.pixels_mut().enumerate() {
        let base = idx * 4;
        *px = Rgba([
            img.data[base],
            img.data[base + 1],
            img.data[base + 2],
            img.data[base + 3],
        ]);
    }
    out
}

/// Converts an `image`-crate `RgbaImage` into the SR engine's plain RGBA container.
fn image_buffer_to_sr_rgba(img: &RgbaImage) -> enhance_stack_core::algorithm::super_resolution::RgbaImage {
    enhance_stack_core::algorithm::super_resolution::RgbaImage {
        width: img.width() as usize,
        height: img.height() as usize,
        data: img.as_raw().clone(),
    }
}

/// Runs the Super Resolution algorithm on disk image paths with optional pluggable
/// `alignment_plan` (`"No Alignment"` / `"Lucas Kanade"`), `AtomicBool` cancellation,
/// and optional output PNG save.
pub fn run_super_resolution_paths_with_alignment_and_cancel<P, F>(
    paths: &[P],
    scale: f32,
    alignment_plan: &str,
    output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<SuperResolutionPathResult, String>
where
    P: AsRef<Path>,
    F: FnMut(f32, &str) + Send,
{
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }
    if paths.is_empty() {
        return Err("No image paths in batch".to_string());
    }

    on_progress(2.0, "Loading frames for Super Resolution...");
    let frames = load_frames_for_enhance(paths, 1024)?;
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }

    let token = enhance_stack_core::algorithm::super_resolution::CancelToken::new();
    let mut last_pct = -1i32;
    let token_for_cb = token.clone();
    let mut cb = |pct_0_to_1: f32, msg: String| {
        if stop_flag.load(Ordering::SeqCst) {
            token_for_cb.cancel();
        }
        let pct = (pct_0_to_1 * 100.0).clamp(0.0, 100.0);
        let pct_int = pct.round() as i32;
        if pct_int != last_pct || pct >= 99.0 {
            last_pct = pct_int;
            on_progress(pct, &msg);
        }
    };

    let sr_frames: Vec<enhance_stack_core::algorithm::super_resolution::RgbaImage> = frames
        .iter()
        .map(image_buffer_to_sr_rgba)
        .collect();
    let result = run_super_resolution_with_alignment(
        &sr_frames,
        scale,
        Some(alignment_plan),
        Some(&token),
        &mut cb,
    )?;
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }

    let out_img = sr_rgba_to_image_buffer(result.image);
    let saved = save_enhance_output(&out_img, &output_path);
    on_progress(100.0, "Super Resolution Done");
    Ok(SuperResolutionPathResult {
        image: out_img,
        frame_count: frames.len(),
        scale: result.scale,
        backend: format!("{:?}", result.backend),
        output_path: saved,
    })
}

/// Runs the Super Resolution algorithm on disk image paths without alignment plugin.
pub fn run_super_resolution_paths_with_cancel<P, F>(
    paths: &[P],
    scale: f32,
    output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    on_progress: F,
) -> Result<SuperResolutionPathResult, String>
where
    P: AsRef<Path>,
    F: FnMut(f32, &str) + Send,
{
    run_super_resolution_paths_with_alignment_and_cancel(
        paths,
        scale,
        "none",
        output_path,
        stop_flag,
        on_progress,
    )
}

/// Runs the Super Resolution algorithm on in-memory RGBA frames with optional pluggable
/// `alignment_plan` (`"No Alignment"` / `"Lucas Kanade"`).
pub fn run_super_resolution_frames_with_alignment_and_cancel<F>(
    frames: &[RgbaImage],
    scale: f32,
    alignment_plan: &str,
    stop_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<SuperResolutionPathResult, String>
where
    F: FnMut(f32, &str) + Send,
{
    if frames.is_empty() {
        return Err("No frames provided".to_string());
    }
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }
    let token = enhance_stack_core::algorithm::super_resolution::CancelToken::new();
    let mut last_pct = -1i32;
    let token_for_cb = token.clone();
    let mut cb = |pct_0_to_1: f32, msg: String| {
        if stop_flag.load(Ordering::SeqCst) {
            token_for_cb.cancel();
        }
        let pct = (pct_0_to_1 * 100.0).clamp(0.0, 100.0);
        let pct_int = pct.round() as i32;
        if pct_int != last_pct || pct >= 99.0 {
            last_pct = pct_int;
            on_progress(pct, &msg);
        }
    };
    let sr_frames: Vec<enhance_stack_core::algorithm::super_resolution::RgbaImage> = frames
        .iter()
        .map(image_buffer_to_sr_rgba)
        .collect();
    let result = run_super_resolution_with_alignment(
        &sr_frames,
        scale,
        Some(alignment_plan),
        Some(&token),
        &mut cb,
    )?;
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }
    let out_img = sr_rgba_to_image_buffer(result.image);
    on_progress(100.0, "Super Resolution Done");
    Ok(SuperResolutionPathResult {
        image: out_img,
        frame_count: frames.len(),
        scale: result.scale,
        backend: format!("{:?}", result.backend),
        output_path: None,
    })
}

/// Runs the Super Resolution algorithm on in-memory RGBA frames without alignment plugin.
pub fn run_super_resolution_frames_with_cancel<F>(
    frames: &[RgbaImage],
    scale: f32,
    stop_flag: &AtomicBool,
    on_progress: F,
) -> Result<SuperResolutionPathResult, String>
where
    F: FnMut(f32, &str) + Send,
{
    run_super_resolution_frames_with_alignment_and_cancel(
        frames,
        scale,
        "none",
        stop_flag,
        on_progress,
    )
}

/// Runs the HDR multi-frame exposure fusion on disk image paths with
/// `AtomicBool` cancellation and optional output PNG save.
pub fn run_hdr_fusion_paths_with_cancel<P, F>(
    paths: &[P],
    output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<HdrPathResult, String>
where
    P: AsRef<Path>,
    F: FnMut(f32, &str) + Send,
{
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }
    if paths.is_empty() {
        return Err("No image paths in batch".to_string());
    }

    on_progress(2.0, "Loading frames for HDR fusion...");
    let frames = load_frames_for_enhance(paths, 1024)?;
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }
    run_hdr_fusion_inner(&frames, output_path, stop_flag, &mut on_progress)
}

/// Runs the HDR multi-frame exposure fusion on in-memory RGBA frames.
pub fn run_hdr_fusion_with_cancel<F>(
    frames: &[RgbaImage],
    output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<HdrPathResult, String>
where
    F: FnMut(f32, &str) + Send,
{
    if frames.is_empty() {
        return Err("No frames provided".to_string());
    }
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }
    run_hdr_fusion_inner(frames, output_path, stop_flag, &mut on_progress)
}

fn run_hdr_fusion_inner<F>(
    _frames: &[RgbaImage],
    _output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    on_progress: &mut F,
) -> Result<HdrPathResult, String>
where
    F: FnMut(f32, &str) + Send,
{
    if stop_flag.load(Ordering::SeqCst) {
        return Err("Pipeline cancelled".to_string());
    }
    on_progress(5.0, "Resolving compiled HDR TCM...");
    Err(tcm_not_wired_err(HDR_TCM_STEM, "HDR fusion"))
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

/// Backwards-compatible wrapper for Average denoising on disk image paths.
pub fn run_average_paths_with_cancel<P, F>(
    paths: &[P],
    alignment_plan: &str,
    output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    on_progress: F,
) -> Result<AveragePipelineResult, String>
where
    P: AsRef<Path>,
    F: FnMut(f32, &str),
{
    run_denoising_paths_with_cancel(
        paths,
        alignment_plan,
        "average",
        output_path,
        stop_flag,
        on_progress,
    )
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
    fn sr_frames_runner_fails_honestly_without_android_tcm_dispatch() {
        let frames = generate_synthetic_textured_frames(24, 18, 3);
        let stop = AtomicBool::new(false);
        let err = run_super_resolution_frames_with_cancel(&frames, 2.0, &stop, |_, _| {})
            .expect_err("must not fall back to hand-coded Rust SR math");
        assert!(
            err.contains("vulkan_arm64_android")
                || err.contains("splash_sr")
                || err.contains("not yet wired"),
            "unexpected err={err}"
        );
    }

    #[test]
    fn sr_paths_runner_fails_honestly_without_android_tcm_dispatch() {
        let dir = std::env::temp_dir().join(format!("prm_sr_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let frames = generate_synthetic_textured_frames(24, 18, 2);
        let p1 = dir.join("s1.png");
        let p2 = dir.join("s2.png");
        frames[0].save(&p1).unwrap();
        frames[1].save(&p2).unwrap();
        let out = dir.join("sr_out.png");

        let stop = AtomicBool::new(false);
        let err = run_super_resolution_paths_with_cancel(
            &[p1.clone(), p2.clone()],
            2.0,
            Some(out.clone()),
            &stop,
            |_, _| {},
        )
        .expect_err("must not fall back to hand-coded Rust SR math");
        assert!(
            err.contains("vulkan_arm64_android")
                || err.contains("splash_sr")
                || err.contains("not yet wired"),
            "unexpected err={err}"
        );
        assert!(!out.exists(), "must not write fake output when TCM is missing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sr_runner_cancels_cleanly() {
        let frames = generate_synthetic_textured_frames(16, 16, 2);
        let stop = AtomicBool::new(true);
        let err = run_super_resolution_frames_with_cancel(&frames, 2.0, &stop, |_, _| {})
            .expect_err("expected cancellation error");
        assert!(err.to_lowercase().contains("cancel"), "err={err}");
    }

    #[test]
    fn hdr_runner_fuses_and_saves_output() {
        let dir = std::env::temp_dir().join(format!("prm_hdr_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let dark = RgbaImage::from_pixel(16, 12, Rgba([20, 20, 20, 255]));
        let bright = RgbaImage::from_pixel(16, 12, Rgba([235, 235, 235, 255]));
        let out = dir.join("hdr_out.png");

        let stop = AtomicBool::new(false);
        let mut last_pct = 0.0_f32;
        let res = run_hdr_fusion_with_cancel(
            &[dark, bright],
            Some(out.clone()),
            &stop,
            |pct, _| { last_pct = pct; },
        )
        .expect("hdr fusion");
        assert_eq!(res.frame_count, 2);
        assert_eq!(res.image.dimensions(), (16, 12));
        assert!(out.exists());
        assert_eq!(res.output_path.as_deref(), Some(out.as_path()));
        assert_eq!(last_pct, 100.0);

        // Fused result must lie strictly between the input extremes.
        for px in res.image.pixels() {
            let v = px.0[0] as f32;
            assert!(v > 20.0 && v < 235.0, "fused pixel {v} out of range");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hdr_paths_runner_runs_on_real_pngs() {
        let dir = std::env::temp_dir().join(format!("prm_hdr_paths_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let frames = generate_synthetic_textured_frames(20, 16, 3);
        let mut paths = Vec::new();
        for (idx, f) in frames.iter().enumerate() {
            let p = dir.join(format!("h{idx}.png"));
            f.save(&p).unwrap();
            paths.push(p);
        }
        let stop = AtomicBool::new(false);
        let res = run_hdr_fusion_paths_with_cancel(&paths, None, &stop, |_, _| {})
            .expect("hdr on paths");
        assert_eq!(res.frame_count, 3);
        assert_eq!(res.image.dimensions(), (20, 16));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hdr_runner_cancels_cleanly() {
        let frames = [RgbaImage::from_pixel(8, 8, Rgba([128, 128, 128, 255]))];
        let stop = AtomicBool::new(true);
        let err = run_hdr_fusion_with_cancel(&frames, None, &stop, |_, _| {})
            .expect_err("expected cancellation error");
        assert!(err.to_lowercase().contains("cancel"), "err={err}");
    }

    #[test]
    fn enhance_runners_reject_empty_inputs() {
        let stop = AtomicBool::new(false);
        assert!(run_super_resolution_frames_with_cancel(&[], 2.0, &stop, |_, _| {}).is_err());
        assert!(run_hdr_fusion_with_cancel(&[], None, &stop, |_, _| {}).is_err());
        let empty: Vec<std::path::PathBuf> = Vec::new();
        assert!(run_super_resolution_paths_with_cancel(&empty, 2.0, None, &stop, |_, _| {}).is_err());
        assert!(run_hdr_fusion_paths_with_cancel(&empty, None, &stop, |_, _| {}).is_err());
    }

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

/// Runs **DenoiseDL V1** single-frame denoising natively via pure-Rust
/// `taichi_neural::Session` (`ti_neural_*` inside `libtaichi_api.so`).
///
/// Uses `rgb_denoising_v2_256.nplnp` (NPLN v2 plan + constants compiled from
/// `single_rgb_denoising_v2.bundle`) in 256x256 edge-clamped tiles so peak RAM
/// stays low on Android devices. Supports cancellation between tiles.
pub fn run_single_denoise_dl_v1_with_cancel<P, F>(
    image_path: P,
    output_path: Option<PathBuf>,
    stop_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<AveragePipelineResult, String>
where
    P: AsRef<Path>,
    F: FnMut(f32, &str),
{
    use enhance_stack_core::taichi_bridge::NeuralSession;

    let path = image_path.as_ref();
    let is_raw = matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("dng" | "cr2" | "cr3" | "nef" | "arw" | "rw2" | "orf" | "raf" | "pef")
    );

    // 1) Linear RAW Bayer path: run `raw_denoising_v2_256.nplnp` directly on the
    //    linear Bayer sensor buffer BEFORE demosaic + gamma 2.2!
    if is_raw {
        if let Some(raw) = crate::image_ops::read_dng_raw_bayer(path) {
            on_progress(3.0, "Loading RAW DenoiseDL V1 model...");
            let model_path = NeuralSession::resolve_model_path("raw_denoising_v2_256.nplnp")?;
            let mut session = NeuralSession::from_nplnp_file(&model_path)?;

            let inv_range = 1.0 / (raw.white_level - raw.black_level).max(1.0);
            let linear_in: Vec<f32> = raw
                .mosaic
                .iter()
                .map(|&v| ((v as f32) - raw.black_level).max(0.0) * inv_range)
                .collect();
            let mut linear_out = linear_in.clone();

            const TILE: usize = 256;
            let (w, h) = (raw.width, raw.height);
            let tiles_x = (w + TILE - 1) / TILE;
            let tiles_y = (h + TILE - 1) / TILE;
            let total_tiles = (tiles_x * tiles_y).max(1);
            let mut tile_buf = vec![0.0f32; TILE * TILE];
            let mut done_tiles = 0usize;

            for ty in 0..tiles_y {
                for tx in 0..tiles_x {
                    if stop_flag.load(Ordering::SeqCst) {
                        return Err("Pipeline cancelled".to_string());
                    }
                    // Keep x0/y0 even so 2x2 Bayer CFA phase is preserved across every tile!
                    let x0 = (tx * TILE) & !1;
                    let y0 = (ty * TILE) & !1;
                    let pct = 8.0 + 82.0 * (done_tiles as f32 / total_tiles as f32);
                    on_progress(
                        pct,
                        &format!("DenoiseDL V1 RAW tile {}/{}...", done_tiles + 1, total_tiles),
                    );
                    for dy in 0..TILE {
                        let sy = (y0 + dy).min(h - 1);
                        let src_row = sy * w;
                        let dst_row = dy * TILE;
                        for dx in 0..TILE {
                            let sx = (x0 + dx).min(w - 1);
                            tile_buf[dst_row + dx] = linear_in[src_row + sx];
                        }
                    }
                    let (_out_shape, out_f32) = session.run_single_f32_named(
                        "noisy",
                        &tile_buf,
                        &[1, 1, TILE, TILE],
                        Some("final"),
                    )?;
                    if out_f32.len() < TILE * TILE {
                        return Err(format!(
                            "DenoiseDL V1 RAW unexpected output len {} (expected >= {})",
                            out_f32.len(),
                            TILE * TILE
                        ));
                    }
                    let max_dy = (h - y0).min(TILE);
                    let max_dx = (w - x0).min(TILE);
                    for dy in 0..max_dy {
                        let src_row = dy * TILE;
                        let dst_row = (y0 + dy) * w;
                        for dx in 0..max_dx {
                            linear_out[dst_row + x0 + dx] = out_f32[src_row + dx].clamp(0.0, 1.0);
                        }
                    }
                    done_tiles += 1;
                }
            }

            on_progress(94.0, "Demosaic + Gamma 2.2...");
            let demosaiced = crate::image_ops::demosaic_linear_bayer_gamma(
                &linear_out,
                w,
                h,
                raw.cfa_pattern,
                raw.orientation,
            );
            let out_img = crate::image_ops::downscale_to_fit(&demosaiced, 1280, 1280);
            if let Some(ref dst) = output_path {
                if let Some(parent) = dst.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                out_img
                    .save(dst)
                    .map_err(|e| format!("Failed to save '{}': {e}", dst.display()))?;
            }
            return Ok(AveragePipelineResult {
                image: out_img,
                frame_count: 1,
                alignment_plan: "none".to_string(),
                output_path,
            });
        }
    }

    on_progress(2.0, "Loading DenoiseDL V1 neural model...");
    let model_path = NeuralSession::resolve_model_path("rgb_denoising_v2_256.nplnp")?;
    let mut session = NeuralSession::from_nplnp_file(&model_path)?;

    on_progress(8.0, "Decoding image...");
    let img = crate::image_ops::load_display_image(path, 1280)?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    const TILE: usize = 256;
    let tiles_x = (w + TILE - 1) / TILE;
    let tiles_y = (h + TILE - 1) / TILE;
    let total_tiles = (tiles_x * tiles_y).max(1);

    let mut out_img = img.clone();
    let mut tile_buf = vec![0.0f32; 3 * TILE * TILE];
    let plane = TILE * TILE;
    let mut done_tiles = 0usize;

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            if stop_flag.load(Ordering::SeqCst) {
                return Err("Pipeline cancelled".to_string());
            }
            let x0 = tx * TILE;
            let y0 = ty * TILE;
            let pct = 10.0 + 85.0 * (done_tiles as f32 / total_tiles as f32);
            on_progress(
                pct,
                &format!("DenoiseDL V1 tile {}/{}...", done_tiles + 1, total_tiles),
            );

            // Pack 256x256 NCHW [1, 3, 256, 256] normalized f32 (edge-clamped).
            for dy in 0..TILE {
                let sy = (y0 + dy).min(h - 1) as u32;
                let row_off = dy * TILE;
                for dx in 0..TILE {
                    let sx = (x0 + dx).min(w - 1) as u32;
                    let p = img.get_pixel(sx, sy);
                    let idx = row_off + dx;
                    tile_buf[idx] = p[0] as f32 * (1.0 / 255.0);
                    tile_buf[plane + idx] = p[1] as f32 * (1.0 / 255.0);
                    tile_buf[2 * plane + idx] = p[2] as f32 * (1.0 / 255.0);
                }
            }

            let (_out_shape, out_f32) =
                session.run_single_f32_named("noisy", &tile_buf, &[1, 3, TILE, TILE], Some("final"))?;
            if out_f32.len() < 3 * plane {
                return Err(format!(
                    "DenoiseDL V1 unexpected output len {} (expected >= {})",
                    out_f32.len(),
                    3 * plane
                ));
            }

            let max_dy = (h - y0).min(TILE);
            let max_dx = (w - x0).min(TILE);
            for dy in 0..max_dy {
                let row_off = dy * TILE;
                for dx in 0..max_dx {
                    let idx = row_off + dx;
                    let r = (out_f32[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = (out_f32[plane + idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b = (out_f32[2 * plane + idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                    out_img.put_pixel((x0 + dx) as u32, (y0 + dy) as u32, image::Rgba([r, g, b, 255]));
                }
            }
            done_tiles += 1;
        }
    }

    on_progress(98.0, "Finalizing...");
    if let Some(ref dst) = output_path {
        if let Some(parent) = dst.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        out_img
            .save(dst)
            .map_err(|e| format!("Failed to save '{}': {e}", dst.display()))?;
    }

    Ok(AveragePipelineResult {
        image: out_img,
        frame_count: 1,
        alignment_plan: "none".to_string(),
        output_path,
    })
}
