//! Factory building the single weight door for a denoising plan.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/weights/factory.py`.

use crate::pipeline::burst::weights::similarity::SimilarityWeightProvider;
use crate::pipeline::burst::weights::uniform::UniformWeightProvider;
use crate::pipeline::burst::weights::weightnet::WeightNetProvider;

/// Selected weight backend route for the burst pipeline.
#[derive(Debug, Clone)]
pub enum WeightBackend {
    Uniform(UniformWeightProvider),
    Similarity(SimilarityWeightProvider),
    WeightNet(WeightNetProvider),
}

impl WeightBackend {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Uniform(p) => p.name(),
            Self::Similarity(p) => p.name(),
            Self::WeightNet(p) => p.name(),
        }
    }
}

/// Builds the weight provider route matching `weight_plan`.
pub fn create_weight_provider(
    weight_plan: &str,
    work_shape: (usize, usize),
) -> Result<WeightBackend, String> {
    match weight_plan.trim().to_ascii_lowercase().as_str() {
        "" | "uniform" | "average" | "niskala" => {
            Ok(WeightBackend::Uniform(UniformWeightProvider::new(work_shape)?))
        }
        "spatial_fusion" | "similarity" => Ok(WeightBackend::Similarity(
            SimilarityWeightProvider::new(work_shape)?,
        )),
        "fusionet" | "weightnet" => Ok(WeightBackend::WeightNet(WeightNetProvider::new(
            work_shape, 6,
        )?)),
        other => Err(format!("Unsupported weight plan: {other}")),
    }
}
