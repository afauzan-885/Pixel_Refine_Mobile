//! Analysis, AutoEnhance, and WeightNet input-preparation pipeline configuration.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/analysis.py`.
//! Pure configuration & metadata routing (core GPU kernels live in `.tcm`).

pub const ANALYSIS_AUTO_ENHANCE_MODE: &str = "natural";
pub const DEFAULT_APAP_GRID_SIZE: (usize, usize) = (8, 8);
pub const DEFAULT_WEIGHTNET_INPUT_CHANNELS: usize = 6;

/// Resolved spatial-analysis parameters passed down the resident burst pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialAnalysisConfig {
    pub auto_enhance_mode: String,
    pub apap_fit_grid: (usize, usize),
    pub weightnet_input_channels: usize,
    pub noise_adaptive_penalty: f32,
}

impl Default for SpatialAnalysisConfig {
    fn default() -> Self {
        Self {
            auto_enhance_mode: ANALYSIS_AUTO_ENHANCE_MODE.to_string(),
            apap_fit_grid: DEFAULT_APAP_GRID_SIZE,
            weightnet_input_channels: DEFAULT_WEIGHTNET_INPUT_CHANNELS,
            noise_adaptive_penalty: 1.0,
        }
    }
}

/// Resolves the APAP fit grid size from frame dimensions while keeping tile counts bounded.
pub fn resolve_apap_fit_grid_size(height: usize, width: usize) -> (usize, usize) {
    let max_dim = height.max(width);
    if max_dim >= 3000 {
        (12, 12)
    } else if max_dim >= 1500 {
        (8, 8)
    } else {
        (6, 6)
    }
}

/// Resolves WeightNet input channel count (`3` reference + `3` support = `6`).
pub fn resolve_weightnet_input_channels(include_noise_map: bool) -> usize {
    if include_noise_map {
        7
    } else {
        DEFAULT_WEIGHTNET_INPUT_CHANNELS
    }
}

/// Maps estimated noise sigma into a clamped penalty multiplier for spatial analysis.
pub fn resolve_noise_adaptive_penalty(noise_sigma: f32) -> f32 {
    if !noise_sigma.is_finite() || noise_sigma <= 0.0 {
        return 1.0;
    }
    (1.0 + noise_sigma * 10.0).clamp(1.0, 4.0)
}
