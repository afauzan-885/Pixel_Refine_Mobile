//! Host frame decoding, normalization, GPU upload, and image saving.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/frames.py`.

use std::path::Path;

use image::{Rgb, RgbImage};

use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// RAW extensions recognized by the pipeline (for diagnostics / routing).
pub const RAW_EXTENSIONS: &[&str] = &[
    "dng", "raw", "arw", "cr2", "cr3", "nef", "nrw", "orf", "raf", "rw2", "pef", "srw",
];

/// Returns true if `path` has a RAW camera extension.
pub fn is_raw_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| RAW_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Normalize an 8-bit RGB image slice into contiguous `f32` in `[0.0, 1.0]`.
pub fn normalize_rgb_u8(pixels: &[u8]) -> Vec<f32> {
    const INV_255: f32 = 1.0 / 255.0;
    pixels
        .iter()
        .map(|&v| (v as f32 * INV_255).clamp(0.0, 1.0))
        .collect()
}

/// Load a PNG/JPEG image into a `ComputeBuffer` as normalized `f32` `[0, 1]` RGB (`[H, W, 3]`).
pub fn load_frame_to_gpu(path: &Path) -> Result<ComputeBuffer, String> {
    if is_raw_path(path) {
        return Err(format!(
            "RAW decoding is not yet supported in Phase 1 Rust pipeline: {}",
            path.display()
        ));
    }

    let img = image::open(path)
        .map_err(|e| format!("Failed to read image '{}': {e}", path.display()))?;
    let rgb = img.to_rgb8();
    let (width, height) = rgb.dimensions();
    if width == 0 || height == 0 {
        return Err(format!("Image '{}' has zero dimension", path.display()));
    }

    let data = normalize_rgb_u8(rgb.as_raw());
    let shape = [height as usize, width as usize, 3usize];
    Ok(TaichiEngine::global().upload(&shape, &data, false, 1))
}

/// Save a normalized `f32` RGB (`[H, W, 3]`) or grayscale (`[H, W]`) `ComputeBuffer` to PNG/JPEG.
pub fn save_buffer_to_path(buf: &ComputeBuffer, path: &Path) -> Result<(), String> {
    let height = buf.height();
    let width = buf.width();
    let channels = buf.channels();
    if height == 0 || width == 0 {
        return Err("Cannot save empty ComputeBuffer".to_string());
    }
    let slice = buf.as_slice();
    let expected = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(channels.max(1)))
        .ok_or_else(|| "Buffer shape overflow".to_string())?;
    if slice.len() < expected {
        return Err(format!(
            "ComputeBuffer data too short: expected {expected} floats, got {}",
            slice.len()
        ));
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create parent directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    let mut out = RgbImage::new(width as u32, height as u32);
    for y in 0..height {
        for x in 0..width {
            let (r, g, b) = if channels == 1 {
                let v = slice[y * width + x];
                (v, v, v)
            } else {
                let idx = (y * width + x) * channels;
                let r = slice[idx];
                let g = if channels >= 2 { slice[idx + 1] } else { r };
                let b = if channels >= 3 { slice[idx + 2] } else { r };
                (r, g, b)
            };
            let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
            out.put_pixel(x as u32, y as u32, Rgb([to_u8(r), to_u8(g), to_u8(b)]));
        }
    }

    out.save(path)
        .map_err(|e| format!("Failed to save image '{}': {e}", path.display()))
}
