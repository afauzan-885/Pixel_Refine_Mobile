//! RAW Bayer-CFA carrier provider shell for the shared resident burst loop.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/raw_pipeline/provider.py`.
//! Core demosaic / warp / CFA accumulation kernels live in compiled `.tcm` archives.

use std::path::PathBuf;

use crate::pipeline::burst::contracts::ResidentGeometry;
use crate::pipeline::burst::raw_pipeline::metadata::DngSourceMetadata;
use crate::taichi_bridge::TaichiEngine;

/// Canonical `.tcm` stem for the compiled RAW pipeline kernel archive.
pub const RAW_PIPELINE_TCM_STEM: &str = "raw_pipeline";

/// Pipeline carrier metadata & strict `.tcm` resolver for RAW Native bursts.
#[derive(Debug, Clone)]
pub struct RawCarrierProvider {
    pub geometry: ResidentGeometry,
    pub metadata: DngSourceMetadata,
    pub source_paths: Vec<PathBuf>,
}

impl RawCarrierProvider {
    pub fn new(
        geometry: ResidentGeometry,
        metadata: DngSourceMetadata,
        source_paths: Vec<PathBuf>,
    ) -> Self {
        Self {
            geometry,
            metadata,
            source_paths,
        }
    }

    /// Strictly checks for the Android Vulkan `raw_pipeline` `.tcm` archive.
    pub fn resolve_tcm(&self) -> Result<PathBuf, String> {
        TaichiEngine::try_new_android_vulkan()
            .and_then(|e| e.try_resolve_aot_asset(RAW_PIPELINE_TCM_STEM))
    }
}
