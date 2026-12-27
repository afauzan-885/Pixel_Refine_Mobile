//! Denoising pipeline helpers (core denoising kernels live in compiled `.tcm` archives).

pub mod _common_helpers;

pub use _common_helpers::{active_backend, frame_info, restore_output_dtype};
