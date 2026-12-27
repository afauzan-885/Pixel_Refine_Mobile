//! Resident pipeline executor.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/executor/`.

pub mod run;

pub use run::{
    run_gpu_resident_pipeline, run_in_memory_average_pipeline, ResidentPipelineConfig,
    ResidentPipelineOutput,
};
