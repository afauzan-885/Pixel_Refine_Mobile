//! Algorithm foundation, catalog, parameters, alignment, and denoising.
//!
//! Ported 1:1 from Python `enhance_stack/core/algorithm/` (focused on the
//! active mobile pipeline: No Alignment, Lucas Kanade optical flow, and Average
//! multi-frame denoising).

pub mod alignment;
pub mod base_worker;
pub mod catalog;
pub mod contracts;
pub mod denoising;
pub mod neon_kernels;
pub mod parameters;
pub mod shared_utils;

pub use catalog::{
    get_names, get_options, get_spec, get_specs, has_panel, normalize_name, plan_stages,
    result_suffix, AlgorithmSpec, ParameterBinding, CATEGORIES,
};
pub use contracts::{AlgorithmContract, Consumes, Panel, Reducer, WeightSource, AVERAGE_CONTRACT, NO_ALIGNMENT_CONTRACT};
