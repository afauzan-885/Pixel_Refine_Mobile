//! Resident Median Threshold Bitmap (MTB) translation aligner pipeline shell.
//!
//! Mirror of Python `enhance_stack/core/pipeline/align/mtb.py`.
//! Core MTB translation & affine warp kernels live in compiled `.tcm` archives.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::pipeline::align::Transform;
use crate::pipeline::burst::aligners::base::ResidentAligner;
use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Canonical stem name for the compiled MTB `.tcm` archive.
pub const MTB_TCM_STEM: &str = "mtb";

/// Pipeline shell holding reference dimensions for MTB HDR translation alignment.
pub struct MTBResidentAligner {
    reference_shape: (usize, usize),
}

impl MTBResidentAligner {
    pub fn new(reference_rgb: &ComputeBuffer) -> Result<Self, String> {
        let h = reference_rgb.height();
        let w = reference_rgb.width();
        if h == 0 || w == 0 {
            return Err(format!("MTB reference must be non-empty, got ({h}, {w})"));
        }
        Ok(Self {
            reference_shape: (h, w),
        })
    }

    pub fn reference_shape(&self) -> (usize, usize) {
        self.reference_shape
    }
}

impl ResidentAligner for MTBResidentAligner {
    fn name(&self) -> &'static str {
        "mtb"
    }

    fn align_frame(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
    ) -> Result<ComputeBuffer, String> {
        if stop_flag.load(Ordering::SeqCst) {
            return Err("MTB alignment cancelled.".to_string());
        }
        if (support_buf.height(), support_buf.width()) != self.reference_shape {
            return Err(format!(
                "MTB frame shape mismatch: expected {:?}, got ({}, {})",
                self.reference_shape,
                support_buf.height(),
                support_buf.width()
            ));
        }
        match TaichiEngine::try_new_android_vulkan()
            .and_then(|e| e.try_resolve_aot_asset(MTB_TCM_STEM))
        {
            Ok(path) => Err(format!(
                "Resolved '{}' for MTB alignment, but native AOT TCM graph execution is not yet wired in taichi_bridge. No Rust-math fallback is permitted.",
                path.display()
            )),
            Err(err) => Err(err),
        }
    }

    fn align_frame_with_transform(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
        _return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<Transform>), String> {
        let aligned = self.align_frame(support_buf, stop_flag)?;
        Ok((aligned, None))
    }

    fn close(&mut self) {}
}
