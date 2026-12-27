//! RAW Bayer-CFA carrier mechanics for the shared resident burst pipeline.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/raw_pipeline/`.

pub mod metadata;
pub mod provider;
pub mod result;

pub use metadata::{normalize_cfa_rgb_codes, DngSourceMetadata};
pub use provider::{RawCarrierProvider, RAW_PIPELINE_TCM_STEM};
pub use result::RawPipelineResult;
