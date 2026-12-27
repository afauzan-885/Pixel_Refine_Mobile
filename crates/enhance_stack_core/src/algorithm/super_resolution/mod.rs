//! Super-resolution **process pipeline** (orchestration only).
//!
//! Core algorithm kernels (structure tensor, density, anisotropic splash gather,
//! finalization, bicubic/Lanczos4 interpolation) live inside the compiled Taichi
//! AOT `.tcm` archives (`splash_sr_*.tcm`) and are **never** re-implemented in Rust.
//!
//! This module only owns:
//! - Input validation (empty burst, mismatched dimensions, scale factor)
//! - Cancellation & progress reporting
//! - Strict `.tcm` asset resolution via [`crate::taichi_bridge::TaichiEngine`]
//! - Exact graph manifest contract matching `compile_splash_sr_tcm.py`

pub mod engine;

pub use engine::{
    detect_available_backend, resolve_splash_sr_tcm, run_super_resolution,
    run_super_resolution_with_alignment, CancelToken, RgbaImage, SuperResolutionBackend,
    SuperResolutionPipelineResult, DEFAULT_EDGE_SHARPNESS, DEFAULT_MOTION_SENSITIVITY,
    DEFAULT_NOISE_SIGMA, DEFAULT_SCALE, DEFAULT_SPLASH_STRENGTH, SPLASH_SR_GRAPHS,
    SPLASH_SR_TCM_STEM,
};
