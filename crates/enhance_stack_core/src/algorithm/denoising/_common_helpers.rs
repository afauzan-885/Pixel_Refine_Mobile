//! Shared helpers for denoising adapters.
//!
//! Ported 1:1 from Python `enhance_stack/core/algorithm/denoising/_common_helpers.py`.

use crate::taichi_bridge::{ComputeBackend, ComputeBuffer, TaichiEngine};

/// Return a compact `shape=..., channels=...` description for a frame buffer.
pub fn frame_info(frame: Option<&ComputeBuffer>) -> String {
    match frame {
        None => "None".to_string(),
        Some(buf) => format!(
            "shape={:?}, channels={}, len={}",
            buf.shape,
            buf.channels(),
            buf.len()
        ),
    }
}

/// Resolve the active compute backend at call time.
pub fn active_backend() -> ComputeBackend {
    TaichiEngine::global().backend()
}

/// Return the lowercase string name for the active compute backend.
pub fn active_backend_name() -> &'static str {
    match active_backend() {
        ComputeBackend::Vulkan => "vulkan",
        ComputeBackend::CpuArm => "cpu_arm",
        ComputeBackend::Cpu => "cpu",
        ComputeBackend::OpenGl => "opengl",
        ComputeBackend::Gles => "gles",
        ComputeBackend::Cuda => "cuda",
    }
}

/// Convert a float32 accumulator buffer to clamped `u8` pixels.
///
/// Mirrors Python `restore_output_dtype`: if max <= 1.5, scales from `[0, 1]`
/// to `[0, 255]` before rounding and clamping.
pub fn restore_output_dtype(src: &ComputeBuffer) -> Vec<u8> {
    let data = src.as_slice();
    if data.is_empty() {
        return Vec::new();
    }
    let max_val = data
        .iter()
        .copied()
        .fold(0.0_f32, |acc, v| if v.is_finite() && v > acc { v } else { acc });
    let scale = if max_val <= 1.5 { 255.0_f32 } else { 1.0_f32 };
    data.iter()
        .map(|&v| {
            let scaled = if v.is_finite() { v * scale } else { 0.0 };
            (scaled + 0.5).clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// Convert a float32 accumulator buffer to clamped `u16` pixels.
pub fn restore_output_dtype_u16(src: &ComputeBuffer) -> Vec<u16> {
    let data = src.as_slice();
    if data.is_empty() {
        return Vec::new();
    }
    let max_val = data
        .iter()
        .copied()
        .fold(0.0_f32, |acc, v| if v.is_finite() && v > acc { v } else { acc });
    let scale = if max_val <= 1.5 { 65535.0_f32 } else { 1.0_f32 };
    data.iter()
        .map(|&v| {
            let scaled = if v.is_finite() { v * scale } else { 0.0 };
            (scaled + 0.5).clamp(0.0, 65535.0) as u16
        })
        .collect()
}
