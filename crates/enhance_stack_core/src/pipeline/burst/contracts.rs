//! Dependency-light contracts shared by resident frame providers.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/contracts.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::taichi_bridge::ComputeBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceMode {
    Rgb,
    Raw,
    VideoRgb,
}

impl Default for SourceMode {
    fn default() -> Self {
        Self::Rgb
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CarrierKind {
    Rgb,
    Cfa,
}

impl Default for CarrierKind {
    fn default() -> Self {
        Self::Rgb
    }
}

/// Canonical full/work geometry shared by RGB and RAW analysis paths.
///
/// `full_shape` is always `(height, width)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidentGeometry {
    pub full_shape: (usize, usize),
    pub align_shape: (usize, usize),
    pub weight_shape: (usize, usize),
    pub requested_align_scale: f32,
    pub requested_weight_scale: f32,
    pub effective_align_scale: f32,
    pub effective_weight_scale: f32,
    pub max_work_dimension: Option<usize>,
}

impl ResidentGeometry {
    pub fn resolve(
        full_shape: (usize, usize),
        align_scale: f32,
        weight_scale: f32,
        max_work_dimension: Option<usize>,
    ) -> Self {
        let height = full_shape.0.max(1);
        let width = full_shape.1.max(1);
        let max_dim = height.max(width);
        let max_dimension_limit = max_work_dimension.map(|v| v.max(1));

        let (align_effective, weight_effective) = match max_dimension_limit {
            Some(limit) if max_dim > limit => {
                let cap = limit as f32 / max_dim as f32;
                (align_scale.min(cap), weight_scale.min(cap))
            }
            _ => (align_scale, weight_scale),
        };

        let work_shape = |scale: f32| -> (usize, usize) {
            (
                ((height as f32 * scale) as usize).max(32),
                ((width as f32 * scale) as usize).max(32),
            )
        };

        Self {
            full_shape: (height, width),
            align_shape: work_shape(align_effective),
            weight_shape: work_shape(weight_effective),
            requested_align_scale: align_scale,
            requested_weight_scale: weight_scale,
            effective_align_scale: align_effective,
            effective_weight_scale: weight_effective,
            max_work_dimension: max_dimension_limit,
        }
    }

    pub fn full_to_align_scale(&self) -> (f32, f32) {
        (
            self.align_shape.1 as f32 / self.full_shape.1 as f32,
            self.align_shape.0 as f32 / self.full_shape.0 as f32,
        )
    }

    pub fn full_to_weight_scale(&self) -> (f32, f32) {
        (
            self.weight_shape.1 as f32 / self.full_shape.1 as f32,
            self.weight_shape.0 as f32 / self.full_shape.0 as f32,
        )
    }
}

/// Shared analysis state owned by the resident lifecycle.
#[derive(Debug, Clone)]
pub struct ResidentAnalysisContext {
    pub geometry: ResidentGeometry,
    pub analysis_params: BTreeMap<String, serde_json::Value>,
    pub noise_score: Option<f32>,
    pub reference_proxy: Option<ComputeBuffer>,
    pub alignment_reference: Option<ComputeBuffer>,
    pub weight_reference: Option<ComputeBuffer>,
}

impl ResidentAnalysisContext {
    pub fn new(geometry: ResidentGeometry) -> Self {
        Self {
            geometry,
            analysis_params: BTreeMap::new(),
            noise_score: None,
            reference_proxy: None,
            alignment_reference: None,
            weight_reference: None,
        }
    }
}

/// Convert a full-resolution support->reference 3x3 homography to another grid.
pub fn scale_homography(
    homography: &[f32; 9],
    source_shape: (usize, usize),
    destination_shape: (usize, usize),
) -> Result<[f32; 9], String> {
    let (src_h, src_w) = (source_shape.0 as f32, source_shape.1 as f32);
    let (dst_h, dst_w) = (destination_shape.0 as f32, destination_shape.1 as f32);
    if src_h <= 0.0 || src_w <= 0.0 || dst_h <= 0.0 || dst_w <= 0.0 {
        return Err("homography coordinate shapes must be positive".to_string());
    }
    let sx = dst_w / src_w;
    let sy = dst_h / src_h;
    let scale = [sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0];
    let inv_scale = [1.0 / sx, 0.0, 0.0, 0.0, 1.0 / sy, 0.0, 0.0, 0.0, 1.0];

    let mat_mul = |a: &[f32; 9], b: &[f32; 9]| -> [f32; 9] {
        let mut out = [0.0_f32; 9];
        for r in 0..3 {
            for c in 0..3 {
                out[r * 3 + c] =
                    a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
            }
        }
        out
    };

    let tmp = mat_mul(&scale, homography);
    let mut result = mat_mul(&tmp, &inv_scale);
    if result[8].abs() > 1.0e-12 {
        let inv = 1.0 / result[8];
        for v in &mut result {
            *v *= inv;
        }
    }
    Ok(result)
}

#[derive(Debug, Clone)]
pub struct FrameMetadata {
    pub source_id: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub color_model: String,
    pub carrier_kind: CarrierKind,
    pub orientation: u32,
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl FrameMetadata {
    pub fn rgb(source_id: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            source_id: source_id.into(),
            shape,
            dtype: "float32".to_string(),
            color_model: "normalized_rgb".to_string(),
            carrier_kind: CarrierKind::Rgb,
            orientation: 1,
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProviderFrame {
    pub carrier: ComputeBuffer,
    pub metadata: FrameMetadata,
    pub analysis_proxy: Option<ComputeBuffer>,
}

#[derive(Debug, Clone)]
pub struct ResidentResult {
    pub value: ComputeBuffer,
    pub mean_alpha: f32,
    pub source_mode: SourceMode,
    pub report: BTreeMap<String, serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_geometry_caps_large_dimensions() {
        let g = ResidentGeometry::resolve((4096, 2048), 0.5, 0.5, Some(2048));
        assert_eq!(g.effective_align_scale, 0.5);
        assert_eq!(g.align_shape, (2048, 1024));

        let g2 = ResidentGeometry::resolve((8000, 4000), 0.75, 0.5, Some(2000));
        assert!((g2.effective_align_scale - 0.25).abs() < 1e-6);
        assert!((g2.effective_weight_scale - 0.25).abs() < 1e-6);
    }

    #[test]
    fn scale_homography_scales_translation() {
        let h = [1.0, 0.0, 10.0, 0.0, 1.0, 20.0, 0.0, 0.0, 1.0];
        let s = scale_homography(&h, (100, 200), (50, 100)).unwrap();
        assert!((s[2] - 5.0).abs() < 1e-5);
        assert!((s[5] - 10.0).abs() < 1e-5);
    }
}
