//! Weight backend adapters and factory for the burst pipeline.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/weights/`.
//! Routing and ring-buffer lifecycle only (core weight kernels live in `.tcm`).

pub mod factory;
pub mod similarity;
pub mod uniform;
pub mod weightnet;

pub use factory::create_weight_provider;
pub use similarity::{
    SimilarityWeightProvider, SpatialFusionParams, SpatialWeightBurstCache,
    SPATIAL_WEIGHT_TCM_STEM,
};
pub use uniform::UniformWeightProvider;
pub use weightnet::{WeightNetProvider, WEIGHTNET_TCM_STEM};
