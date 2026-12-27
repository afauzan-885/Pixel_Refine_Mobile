//! Resident burst pipeline modules.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/`.

pub mod aligners;
pub mod analysis;
pub mod contracts;
pub mod executor;
pub mod facade;
pub mod frames;
pub mod patch_process;
pub mod progress;
pub mod raw;
pub mod raw_blend;
pub mod raw_pipeline;
pub mod resident_pipeline;
pub mod rgb_pipeline;
pub mod telemetry;
pub mod weightmap;
pub mod weights;
pub mod workspace;

pub use contracts::{
    scale_homography, CarrierKind, FrameMetadata, ProviderFrame, ResidentAnalysisContext,
    ResidentGeometry, ResidentResult, SourceMode,
};
pub use executor::{run_gpu_resident_pipeline, ResidentPipelineConfig, ResidentPipelineOutput};
pub use frames::{load_frame_to_gpu, save_buffer_to_path};
pub use progress::{
    align_percent, emit_progress, merge_percent, PROGRESS_ALIGN_MAX, PROGRESS_ALIGN_MIN,
    PROGRESS_DONE, PROGRESS_FINALIZE_MAX, PROGRESS_FINALIZE_MIN, PROGRESS_LOAD_IMAGES_MAX,
    PROGRESS_LOAD_IMAGES_MIN, PROGRESS_MERGE_MAX, PROGRESS_MERGE_MIN, PROGRESS_PIPELINE_START,
    PROGRESS_SAVE,
};
pub use resident_pipeline::run_resident_pipeline;
pub use telemetry::{get_memory_telemetry_str, MemorySnapshot, PipelineTelemetry};
