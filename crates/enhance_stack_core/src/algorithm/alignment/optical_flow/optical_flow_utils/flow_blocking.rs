//! Grayscale conversion, bilinear sampling, Hanning weight mask, and flow warping.
//!
//! Ported 1:1 from Python
//! `enhance_stack/core/algorithm/alignment/optical_flow/optical_flow_utils/flow_blocking.py`.

use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Convert an RGB/RGBA/gray `ComputeBuffer` to 8-bit grayscale (`0..=255`).
///
/// Mirrors Python `to_flow_gray_u8`: uses BT.709 coefficients
/// `(0.2126 * R + 0.7152 * G + 0.0722 * B)`. If input values are normalized
/// (`max <= 1.5`), scales by `255.0` before clamping to `u8`.
pub fn to_flow_gray_u8(src: &ComputeBuffer) -> Vec<u8> {
    let h = src.height();
    let w = src.width();
    let ch = src.channels();
    let n = h * w;
    if n == 0 || src.is_empty() {
        return Vec::new();
    }

    let data = src.as_slice();
    let max_val = data
        .iter()
        .copied()
        .fold(0.0_f32, |acc, v| if v.is_finite() && v > acc { v } else { acc });
    let scale = if max_val <= 1.5 { 255.0_f32 } else { 1.0_f32 };

    let mut out = Vec::with_capacity(n);
    if ch >= 3 {
        for i in 0..n {
            let base = i * ch;
            let r = data[base] * scale;
            let g = data[base + 1] * scale;
            let b = data[base + 2] * scale;
            let gray = 0.2126_f32 * r + 0.7152_f32 * g + 0.0722_f32 * b;
            out.push(gray.round().clamp(0.0, 255.0) as u8);
        }
    } else {
        for i in 0..n {
            let gray = data[i * ch] * scale;
            out.push(gray.round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// Bilinearly sample a single-plane `f32` grayscale image `(height, width)` with clamp-to-edge.
#[inline]
pub fn sample_bilinear_gray(plane: &[f32], width: usize, height: usize, x: f32, y: f32) -> f32 {
    if width == 0 || height == 0 || plane.is_empty() {
        return 0.0;
    }
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);

    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;

    let v00 = plane[y0 * width + x0];
    let v10 = plane[y0 * width + x1];
    let v01 = plane[y1 * width + x0];
    let v11 = plane[y1 * width + x1];

    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

/// Bilinearly sample one channel from an interleaved `(H, W, C)` buffer with clamp-to-edge.
#[inline]
pub fn sample_bilinear_channel(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    channel: usize,
    x: f32,
    y: f32,
) -> f32 {
    if width == 0 || height == 0 || channels == 0 || data.is_empty() {
        return 0.0;
    }
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);

    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;

    let v00 = data[(y0 * width + x0) * channels + channel];
    let v10 = data[(y0 * width + x1) * channels + channel];
    let v01 = data[(y1 * width + x0) * channels + channel];
    let v11 = data[(y1 * width + x1) * channels + channel];

    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

/// Warp a `ComputeBuffer` (gray, RGB, or RGBA) using dense optical flow `(flow_x, flow_y)`.
///
/// Sign convention: output pixel `(x, y)` samples `src` at `(x + flow_x[i], y + flow_y[i])`,
/// matching backward-warping alignment where `cur(x + u, y + v) ≈ ref(x, y)`.
pub fn warp_rgb_with_flow(
    src: &ComputeBuffer,
    flow_x: &[f32],
    flow_y: &[f32],
) -> ComputeBuffer {
    let h = src.height();
    let w = src.width();
    let ch = src.channels();
    let n = h * w;

    let mut dst = TaichiEngine::global().allocate(&src.shape, src.is_vector, src.vector_dim);
    if n == 0 || flow_x.len() < n || flow_y.len() < n || src.is_empty() {
        dst.write(src.as_slice());
        return dst;
    }

    let src_data = src.as_slice();
    let dst_data = dst.as_mut_slice();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let dx = flow_x[idx];
            let dy = flow_y[idx];
            let sx = if dx.is_finite() { x as f32 + dx } else { x as f32 };
            let sy = if dy.is_finite() { y as f32 + dy } else { y as f32 };
            let out_base = idx * ch;
            for c in 0..ch {
                dst_data[out_base + c] =
                    sample_bilinear_channel(src_data, w, h, ch, c, sx, sy);
            }
        }
    }
    dst
}

/// Build a 2D separable Hanning blend mask matching Python `make_weight_mask`.
///
/// Values are normalized to peak `1.0` and clamped to at least `1e-3`.
pub fn make_weight_mask(height: usize, width: usize) -> Vec<f32> {
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let hy: Vec<f32> = if height > 1 {
        let denom = (height - 1) as f32;
        (0..height)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / denom).cos())
            .collect()
    } else {
        vec![1.0]
    };
    let hx: Vec<f32> = if width > 1 {
        let denom = (width - 1) as f32;
        (0..width)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / denom).cos())
            .collect()
    } else {
        vec![1.0]
    };

    let mut mask = vec![0.0_f32; height * width];
    let mut peak = 0.0_f32;
    for y in 0..height {
        for x in 0..width {
            let v = hy[y] * hx[x];
            mask[y * width + x] = v;
            if v > peak {
                peak = v;
            }
        }
    }

    if peak <= 0.0 {
        mask.fill(1.0);
    } else {
        for v in &mut mask {
            *v = (*v / peak).max(1e-3);
        }
    }
    mask
}
