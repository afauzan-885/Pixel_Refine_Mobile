//! WeightNet (FusionNet) weight backend shell.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/weights/weightnet.py`.
//! Staging contract only; inference kernels live in compiled `.tcm` / neural pool.

use std::path::PathBuf;

use crate::taichi_bridge::TaichiEngine;

/// Canonical `.tcm` stem for the compiled WeightNet archive.
pub const WEIGHTNET_TCM_STEM: &str = "neural_vulkan";

/// Staging & metadata handle for WeightNet weight maps and mean `alpha` confidence.
#[derive(Debug, Clone)]
pub struct WeightNetProvider {
    pub work_shape: (usize, usize),
    pub input_channels: usize,
    pub last_alpha: Option<f32>,
}

impl WeightNetProvider {
    pub fn new(work_shape: (usize, usize), input_channels: usize) -> Result<Self, String> {
        if work_shape.0 == 0 || work_shape.1 == 0 {
            return Err(format!("work_shape must be positive, got {work_shape:?}"));
        }
        Ok(Self {
            work_shape,
            input_channels,
            last_alpha: None,
        })
    }

    pub fn name(&self) -> &'static str {
        "fusionet"
    }

    /// Strictly checks for the Android Vulkan neural pool `.tcm` archive.
    pub fn resolve_tcm(&self) -> Result<PathBuf, String> {
        TaichiEngine::try_new_android_vulkan()
            .and_then(|e| e.try_resolve_aot_asset(WEIGHTNET_TCM_STEM))
    }
}
