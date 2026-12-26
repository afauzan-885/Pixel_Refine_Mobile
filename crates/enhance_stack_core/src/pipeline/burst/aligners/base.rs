//! Resident aligner trait and passthrough implementation.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/aligners/base.py`.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::pipeline::align::{AlignatorBackend, Transform};
use crate::taichi_bridge::ComputeBuffer;

/// Trait implemented by all GPU/CPU resident frame aligners in the burst lane.
pub trait ResidentAligner: Send {
    /// Short canonical aligner route name (e.g. `"none"`, `"lucas_kanade"`).
    fn name(&self) -> &'static str;

    /// Align `support_buf` onto the stored reference frame.
    fn align_frame(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
    ) -> Result<ComputeBuffer, String>;

    /// Align `support_buf` and optionally return the computed [`Transform`].
    fn align_frame_with_transform(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<Transform>), String> {
        let aligned = self.align_frame(support_buf, stop_flag)?;
        let transform = if return_transform {
            Some(Transform::identity(None))
        } else {
            None
        };
        Ok((aligned, transform))
    }

    /// Release any resident reference buffers held by the aligner.
    fn close(&mut self) {}
}

/// Pass-through aligner when no alignment is requested (`"none"`).
pub struct NoAlignmentGPUAligner {
    _ref_shape: Vec<usize>,
}

impl NoAlignmentGPUAligner {
    pub fn new(ref_frame: &ComputeBuffer) -> Self {
        Self {
            _ref_shape: ref_frame.shape.clone(),
        }
    }
}

impl ResidentAligner for NoAlignmentGPUAligner {
    fn name(&self) -> &'static str {
        "none"
    }

    fn align_frame(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
    ) -> Result<ComputeBuffer, String> {
        if stop_flag.load(Ordering::SeqCst) {
            return Err("Alignment cancelled.".to_string());
        }
        Ok(support_buf.clone())
    }

    fn align_frame_with_transform(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<Transform>), String> {
        if stop_flag.load(Ordering::SeqCst) {
            return Err("Alignment cancelled.".to_string());
        }
        let transform = if return_transform {
            Some(Transform::identity(None))
        } else {
            None
        };
        Ok((support_buf.clone(), transform))
    }
}

impl AlignatorBackend for NoAlignmentGPUAligner {
    fn align_frame_buffer(
        &mut self,
        frame: &ComputeBuffer,
        _analysis: Option<&ComputeBuffer>,
        secondary: Option<&ComputeBuffer>,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<ComputeBuffer>, Option<Transform>), String> {
        let transform = if return_transform {
            Some(Transform::identity(None))
        } else {
            None
        };
        Ok((frame.clone(), secondary.cloned(), transform))
    }
}
