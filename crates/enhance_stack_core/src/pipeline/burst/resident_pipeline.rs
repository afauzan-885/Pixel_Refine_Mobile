//! Compatibility facade for the resident denoising pipeline.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/resident_pipeline.py`.
//! Re-exports the canonical symbols from their single-purpose submodules.

pub use crate::pipeline::align::AlignConfig;
pub use crate::pipeline::burst::aligners::{
    create_alignator, create_resident_aligner, LucasKanadeResidentAligner, NoAlignmentGPUAligner,
    ResidentAligner,
};
pub use crate::pipeline::burst::executor::{
    run_gpu_resident_pipeline, run_in_memory_average_pipeline, ResidentPipelineConfig,
    ResidentPipelineOutput,
};
pub use crate::pipeline::burst::frames::{load_frame_to_gpu, save_buffer_to_path};
pub use crate::pipeline::burst::telemetry::{get_memory_telemetry_str, PipelineTelemetry};
pub use crate::pipeline::burst::weightmap::{make_uniform_weight_map, UniformWeightProvider};
pub use crate::pipeline::burst::workspace::PipelineBufferSession;

/// Canonical alias kept for callers mirroring Python `run_resident_pipeline`.
pub use crate::pipeline::burst::executor::run_gpu_resident_pipeline as run_resident_pipeline;
