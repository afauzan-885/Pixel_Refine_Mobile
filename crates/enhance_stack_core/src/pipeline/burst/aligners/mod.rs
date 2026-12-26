//! Resident aligners for the burst pipeline.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/aligners/`.

pub mod base;
pub mod factory;
pub mod flow;

pub use base::{NoAlignmentGPUAligner, ResidentAligner};
pub use factory::{create_alignator, create_resident_aligner, normalize_alignment_plan};
pub use flow::LucasKanadeResidentAligner;
