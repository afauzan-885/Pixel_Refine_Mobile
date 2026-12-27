//! Alignment trunk.
//!
//! Mirror of Python `enhance_stack/core/pipeline/align/`.

pub mod alignator;
pub mod config;
pub mod mtb;
pub mod transform;

pub use alignator::{Alignator, AlignatorBackend};
pub use config::AlignConfig;
pub use mtb::{MTBResidentAligner, MTB_TCM_STEM};
pub use transform::{Transform, TransformKind, FLOW, HOMOGRAPHY, TRANSLATION};
