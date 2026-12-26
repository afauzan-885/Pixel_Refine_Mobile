//! Shared per-frame execution runtime for image algorithms.
//!
//! Mirror of Python `enhance_stack/core/pipeline/runtime/`.

pub mod contracts;
pub mod runtime;

pub use contracts::{
    PipelineCancelledError, PipelineExecutionContext, PipelineOptions, PipelineRecipe,
    PipelineSource, PipelineSourceDescriptor, PipelineSupportCompletion,
};
pub use runtime::{
    normalize_in_processing_depth, normalize_prefetch_depth, resolve_in_processing_depth,
    resolve_prefetch_depth, InProcessingLease, PipelineRuntime, PipelineSupportLease,
    IN_PROCESSING_MAX, IN_PROCESSING_MIN, IN_PROCESSING_SETTING_KEY, PREFETCH_MAX, PREFETCH_MIN,
    PREFETCH_SETTING_KEY,
};
