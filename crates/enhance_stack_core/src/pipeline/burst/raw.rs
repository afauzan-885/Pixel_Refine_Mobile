//! RAW CFA burst orchestration pipeline through the shared resident frame loop.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/raw.py`.
//! Pure orchestration, queue depth checks, cancellation, and strict `.tcm` gating.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pipeline::burst::raw_pipeline::{RawCarrierProvider, RawPipelineResult};
use crate::pipeline::burst::telemetry::PipelineTelemetry;

/// Configuration for running the shared RAW burst provider pipeline.
#[derive(Debug, Clone)]
pub struct RawBurstConfig {
    pub alignment_plan: String,
    pub denoising_plan: String,
    pub prefetch_depth: usize,
    pub in_processing_depth: usize,
    pub output_path: Option<PathBuf>,
}

impl Default for RawBurstConfig {
    fn default() -> Self {
        Self {
            alignment_plan: "no_alignment".to_string(),
            denoising_plan: "average".to_string(),
            prefetch_depth: 2,
            in_processing_depth: 1,
            output_path: None,
        }
    }
}

/// Orchestrates the shared RAW provider pipeline (no hand-coded algorithm math).
pub fn run_shared_raw_provider_pipeline(
    provider: &RawCarrierProvider,
    config: &RawBurstConfig,
    stop_flag: &AtomicBool,
    telemetry: &mut PipelineTelemetry,
) -> Result<RawPipelineResult, String> {
    if stop_flag.load(Ordering::SeqCst) {
        return Err("RAW pipeline cancelled.".to_string());
    }
    if provider.source_paths.is_empty() {
        return Err("RAW pipeline requires at least 1 input path.".to_string());
    }
    telemetry.snapshot("raw_resolve_tcm", 0);
    let tcm_path = provider.resolve_tcm()?;
    Err(format!(
        "Resolved '{}' for RAW pipeline ({} -> {}, {} frames), but native AOT TCM graph execution is not yet wired in taichi_bridge. No Rust-math fallback is permitted.",
        tcm_path.display(),
        config.alignment_plan,
        config.denoising_plan,
        provider.source_paths.len()
    ))
}
