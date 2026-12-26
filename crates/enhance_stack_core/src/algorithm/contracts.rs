//! Declarative adapter contract shared by every algorithm category.
//!
//! Ported 1:1 from Python `enhance_stack/core/algorithm/contracts.py`.
//! Dependency-free boundary vocabulary describing what an algorithm needs
//! from the pipeline.

/// What the pipeline hands the adapter after alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Consumes {
    WarpedRgb,
    WarpedCfa,
    RawUnwarped,
    Bracket,
}

/// Where per-pixel weights come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightSource {
    Uniform,
    Similarity,
    WeightNet,
    Internal,
    Exposure,
}

/// How contributions are combined into the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reducer {
    Linear,
    Weighted,
    Model,
}

/// The UI surface an algorithm exposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    None,
    Parameter,
}

/// How an algorithm plugs into the shared pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlgorithmContract {
    pub consumes: Consumes,
    pub weight_source: WeightSource,
    pub reducer: Reducer,
    pub uses_alignment: bool,
    pub panel: Panel,
    pub suffix: &'static [&'static str],
}

impl AlgorithmContract {
    /// Validate invariants matching Python `__post_init__`.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.panel == Panel::Parameter && self.suffix.is_empty() {
            return Err("a parameter panel produces a named result; declare its suffix");
        }
        Ok(())
    }

    pub const fn skips_alignment(&self) -> bool {
        !self.uses_alignment
    }

    /// True for equal weights + plain linear sum (reference: Average).
    pub const fn is_uniform_linear(&self) -> bool {
        matches!(self.weight_source, WeightSource::Uniform)
            && matches!(self.reducer, Reducer::Linear)
    }
}

/// Reference contract for Average denoising.
pub const AVERAGE_CONTRACT: AlgorithmContract = AlgorithmContract {
    consumes: Consumes::WarpedRgb,
    weight_source: WeightSource::Uniform,
    reducer: Reducer::Linear,
    uses_alignment: true,
    panel: Panel::None,
    suffix: &["average"],
};

/// Reference contract for No Alignment.
pub const NO_ALIGNMENT_CONTRACT: AlgorithmContract = AlgorithmContract {
    consumes: Consumes::RawUnwarped,
    weight_source: WeightSource::Uniform,
    reducer: Reducer::Linear,
    uses_alignment: false,
    panel: Panel::None,
    suffix: &[],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_contracts_match_python() {
        assert!(AVERAGE_CONTRACT.validate().is_ok());
        assert!(AVERAGE_CONTRACT.uses_alignment);
        assert!(!AVERAGE_CONTRACT.skips_alignment());
        assert!(AVERAGE_CONTRACT.is_uniform_linear());
        assert_eq!(AVERAGE_CONTRACT.suffix, &["average"]);

        assert!(NO_ALIGNMENT_CONTRACT.validate().is_ok());
        assert!(NO_ALIGNMENT_CONTRACT.skips_alignment());
        assert!(NO_ALIGNMENT_CONTRACT.is_uniform_linear());
        assert!(NO_ALIGNMENT_CONTRACT.suffix.is_empty());

        let invalid = AlgorithmContract {
            consumes: Consumes::WarpedRgb,
            weight_source: WeightSource::Uniform,
            reducer: Reducer::Linear,
            uses_alignment: true,
            panel: Panel::Parameter,
            suffix: &[],
        };
        assert!(invalid.validate().is_err());
    }
}
