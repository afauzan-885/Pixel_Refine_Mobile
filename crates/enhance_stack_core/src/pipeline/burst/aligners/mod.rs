//! Resident aligners for the burst pipeline.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/aligners/`.

pub mod base;
pub mod factory;
pub mod feature;
pub mod flow;

pub use base::{NoAlignmentGPUAligner, ResidentAligner};
pub use factory::{create_alignator, create_resident_aligner, normalize_alignment_plan};
pub use feature::{
    validate_homography_matrix, FeatureMatchingGPUAligner, AKAZE_TCM_STEM, OFB_TCM_STEM,
    RANSAC_TCM_STEM,
};
pub use flow::{LucasKanadeResidentAligner, LUCAS_KANADE_TCM_STEM};
