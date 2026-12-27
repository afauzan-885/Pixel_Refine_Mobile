//! Algorithm foundation, catalog, contracts, and parameter schemas.
//!
//! Core algorithm math kernels live inside compiled Taichi AOT `.tcm` archives
//! (no hand-coded denoising, optical flow, HDR, or super-resolution kernels here).

pub mod alignment;
pub mod base_worker;
pub mod catalog;
pub mod contracts;
pub mod denoising;
pub mod hdr;
pub mod parameters;
pub mod shared_utils;
pub mod super_resolution;

pub use catalog::{
    get_names, get_options, get_spec, get_specs, has_panel, normalize_name, plan_stages,
    result_suffix, AlgorithmSpec, ParameterBinding, CATEGORIES,
};
pub use contracts::{AlgorithmContract, Consumes, Panel, Reducer, WeightSource, AVERAGE_CONTRACT, NO_ALIGNMENT_CONTRACT};
