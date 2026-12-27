//! Taichi Vision OFB/AKAZE feature aligner pipeline shell.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/aligners/feature.py`.
//! Core descriptor extraction, matching, RANSAC/VSAC, and warp kernels live in
//! compiled `.tcm` archives (`akaze_*.tcm`, `ofb_*.tcm`, `ransac_*.tcm`).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::pipeline::align::{AlignConfig, AlignatorBackend, Transform};
use crate::pipeline::burst::aligners::base::ResidentAligner;
use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Canonical `.tcm` stems for supported feature-matching alignment engines.
pub const AKAZE_TCM_STEM: &str = "akaze";
pub const OFB_TCM_STEM: &str = "ofb";
pub const RANSAC_TCM_STEM: &str = "ransac";

/// Validates a 3x3 homography matrix for finiteness and non-degeneracy.
pub fn validate_homography_matrix(h: &[f32; 9]) -> bool {
    if h.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let det = h[0] * (h[4] * h[8] - h[5] * h[7])
        - h[1] * (h[3] * h[8] - h[5] * h[6])
        + h[2] * (h[3] * h[7] - h[4] * h[6]);
    det.is_finite() && det.abs() > 1e-6
}

/// Pipeline shell for OFB/AKAZE feature-matching alignment.
pub struct FeatureMatchingGPUAligner {
    ref_shape: (usize, usize),
    pub detector: &'static str,
    pub config: AlignConfig,
}

impl FeatureMatchingGPUAligner {
    pub fn new(ref_buf: &ComputeBuffer, config: AlignConfig) -> Self {
        let detector = match config
            .param_str("detector")
            .or_else(|| config.param_str("method"))
            .unwrap_or("akaze")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "ofb" | "orb" => "ofb",
            _ => "akaze",
        };
        Self {
            ref_shape: (ref_buf.height(), ref_buf.width()),
            detector,
            config,
        }
    }

    pub fn tcm_stem(&self) -> &'static str {
        if self.detector == "ofb" {
            OFB_TCM_STEM
        } else {
            AKAZE_TCM_STEM
        }
    }

    pub fn full_shape(&self) -> (usize, usize) {
        self.config.full_shape.unwrap_or(self.ref_shape)
    }

    fn tcm_unavailable_err(&self) -> String {
        let stem = self.tcm_stem();
        match TaichiEngine::try_new_android_vulkan().and_then(|e| e.try_resolve_aot_asset(stem)) {
            Ok(path) => format!(
                "Resolved '{}' for {} feature alignment, but native AOT TCM graph execution is not yet wired in taichi_bridge. No Rust-math fallback is permitted.",
                path.display(),
                self.detector
            ),
            Err(err) => err,
        }
    }
}

impl ResidentAligner for FeatureMatchingGPUAligner {
    fn name(&self) -> &'static str {
        self.detector
    }

    fn align_frame(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
    ) -> Result<ComputeBuffer, String> {
        if stop_flag.load(Ordering::SeqCst) {
            return Err("Feature alignment cancelled.".to_string());
        }
        if (support_buf.height(), support_buf.width()) != self.ref_shape {
            return Err(format!(
                "Frame shape mismatch: expected {:?}, got ({}, {})",
                self.ref_shape,
                support_buf.height(),
                support_buf.width()
            ));
        }
        Err(self.tcm_unavailable_err())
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

impl AlignatorBackend for FeatureMatchingGPUAligner {
    fn align_frame_buffer(
        &mut self,
        frame: &ComputeBuffer,
        _analysis: Option<&ComputeBuffer>,
        _secondary: Option<&ComputeBuffer>,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<ComputeBuffer>, Option<Transform>), String> {
        let stop_flag = self
            .config
            .stop_flag
            .clone()
            .unwrap_or_else(|| std::sync::Arc::new(AtomicBool::new(false)));
        let (warped, transform) =
            self.align_frame_with_transform(frame, &stop_flag, return_transform)?;
        Ok((warped, None, transform))
    }

    fn close(&mut self) {
        ResidentAligner::close(self);
    }
}
