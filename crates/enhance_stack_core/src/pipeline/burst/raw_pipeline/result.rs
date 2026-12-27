//! RAW-native result container matching Python `raw_pipeline/result.py`.

use std::path::PathBuf;

/// Holds the fused Bayer mosaic in normalized sensor space plus its preview metadata.
#[derive(Debug, Clone)]
pub struct RawPipelineResult {
    pub width: usize,
    pub height: usize,
    pub normalized_mosaic: Vec<f32>,
    pub preview_rgb: Vec<f32>,
    pub source_paths: Vec<PathBuf>,
    pub report: Option<String>,
}

impl RawPipelineResult {
    /// Quantizes normalized `[0, 1]` sensor values into `u16` up to `bits_per_sample` (max 16).
    pub fn quantized_mosaic(&self, bits_per_sample: u16) -> Vec<u16> {
        let bits = bits_per_sample.clamp(8, 16);
        let max_val = ((1u32 << bits) - 1) as f32;
        self.normalized_mosaic
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * max_val).round() as u16)
            .collect()
    }
}
