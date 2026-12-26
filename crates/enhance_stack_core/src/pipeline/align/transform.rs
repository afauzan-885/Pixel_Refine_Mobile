//! Normalized alignment transform value object.
//!
//! Mirror of Python `enhance_stack/core/pipeline/align/transform.py`.

use serde::{Deserialize, Serialize};

pub const FLOW: &str = "flow";
pub const HOMOGRAPHY: &str = "homography";
pub const TRANSLATION: &str = "translation";

/// Authoritative transform kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransformKind {
    Flow,
    Homography,
    Translation,
}

impl TransformKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Flow => FLOW,
            Self::Homography => HOMOGRAPHY,
            Self::Translation => TRANSLATION,
        }
    }
}

/// A normalized alignment transform shared across algorithm families.
///
/// - `Flow`: `flow` is row-major `(H, W, 2)` float32 displacement in pixels.
/// - `Homography`: `matrix` is row-major 3x3 float32 matrix.
/// - `Translation`: `translation` is `(dx, dy)` in pixels.
#[derive(Debug, Clone)]
pub struct Transform {
    pub kind: TransformKind,
    pub flow: Option<Vec<f32>>,
    pub flow_shape: Option<(usize, usize)>,
    pub matrix: Option<[f32; 9]>,
    pub translation: Option<(f32, f32)>,
    pub valid: Option<Vec<u8>>,
    pub valid_shape: Option<(usize, usize)>,
    pub confidence: Option<Vec<f32>>,
}

impl Transform {
    /// No-op transform used by the `none` alignment route.
    pub fn identity(shape: Option<(usize, usize)>) -> Self {
        match shape {
            None => Self {
                kind: TransformKind::Translation,
                flow: None,
                flow_shape: None,
                matrix: None,
                translation: Some((0.0, 0.0)),
                valid: None,
                valid_shape: None,
                confidence: None,
            },
            Some((height, width)) => Self {
                kind: TransformKind::Flow,
                flow: Some(vec![0.0_f32; height * width * 2]),
                flow_shape: Some((height, width)),
                matrix: None,
                translation: None,
                valid: None,
                valid_shape: None,
                confidence: None,
            },
        }
    }

    pub fn from_flow(
        flow: Vec<f32>,
        height: usize,
        width: usize,
        valid: Option<Vec<u8>>,
        confidence: Option<Vec<f32>>,
    ) -> Result<Self, String> {
        let expected = height
            .checked_mul(width)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "flow shape overflow".to_string())?;
        if flow.len() != expected {
            return Err(format!(
                "flow must have length {expected} for ({height}, {width}, 2), got {}",
                flow.len()
            ));
        }
        Ok(Self {
            kind: TransformKind::Flow,
            flow: Some(flow),
            flow_shape: Some((height, width)),
            matrix: None,
            translation: None,
            valid_shape: valid.as_ref().map(|_| (height, width)),
            valid,
            confidence,
        })
    }

    pub fn from_homography(matrix: [f32; 9], valid: Option<(Vec<u8>, usize, usize)>) -> Self {
        let (valid_buf, valid_shape) = match valid {
            Some((v, h, w)) => (Some(v), Some((h, w))),
            None => (None, None),
        };
        Self {
            kind: TransformKind::Homography,
            flow: None,
            flow_shape: None,
            matrix: Some(matrix),
            translation: None,
            valid: valid_buf,
            valid_shape,
            confidence: None,
        }
    }

    pub fn from_translation(
        dx: f32,
        dy: f32,
        valid: Option<(Vec<u8>, usize, usize)>,
    ) -> Self {
        let (valid_buf, valid_shape) = match valid {
            Some((v, h, w)) => (Some(v), Some((h, w))),
            None => (None, None),
        };
        Self {
            kind: TransformKind::Translation,
            flow: None,
            flow_shape: None,
            matrix: None,
            translation: Some((dx, dy)),
            valid: valid_buf,
            valid_shape,
            confidence: None,
        }
    }

    pub fn require_flow(&self) -> Result<(&[f32], (usize, usize)), String> {
        match (self.flow.as_deref(), self.flow_shape) {
            (Some(flow), Some(shape)) => Ok((flow, shape)),
            _ => Err(format!(
                "transform kind '{}' carries no flow field",
                self.kind.as_str()
            )),
        }
    }

    pub fn require_matrix(&self) -> Result<&[f32; 9], String> {
        self.matrix.as_ref().ok_or_else(|| {
            format!(
                "transform kind '{}' carries no homography",
                self.kind.as_str()
            )
        })
    }

    pub fn require_translation(&self) -> Result<(f32, f32), String> {
        self.translation.ok_or_else(|| {
            format!(
                "transform kind '{}' carries no translation",
                self.kind.as_str()
            )
        })
    }

    /// True when applying this transform cannot move any pixel by >= 0.5 px.
    pub fn is_identity(&self) -> bool {
        match self.kind {
            TransformKind::Translation => self
                .translation
                .map(|(dx, dy)| dx.abs() < 0.5 && dy.abs() < 0.5)
                .unwrap_or(false),
            TransformKind::Homography => {
                const EYE: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                self.matrix
                    .map(|m| m.iter().zip(EYE.iter()).all(|(a, b)| (a - b).abs() <= 1e-6))
                    .unwrap_or(false)
            }
            TransformKind::Flow => self
                .flow
                .as_ref()
                .map(|f| f.iter().all(|v| v.abs() < 0.5))
                .unwrap_or(false),
        }
    }

    /// Spatial extent this transform describes, as `(height, width)`.
    pub fn resolution(&self) -> Result<(usize, usize), String> {
        if self.kind == TransformKind::Flow {
            if let Some(shape) = self.flow_shape {
                return Ok(shape);
            }
        }
        if let Some(shape) = self.valid_shape {
            return Ok(shape);
        }
        Err("transform has no flow and no validity mask, so its resolution is unknown".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_checks() {
        let t = Transform::identity(None);
        assert!(t.is_identity());
        assert_eq!(t.require_translation().unwrap(), (0.0, 0.0));

        let f = Transform::identity(Some((4, 6)));
        assert!(f.is_identity());
        assert_eq!(f.resolution().unwrap(), (4, 6));
    }

    #[test]
    fn homography_and_translation_checks() {
        let h = Transform::from_homography([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], None);
        assert!(h.is_identity());
        assert!(h.require_flow().is_err());

        let tr = Transform::from_translation(1.5, -0.2, None);
        assert!(!tr.is_identity());
        assert_eq!(tr.require_translation().unwrap(), (1.5, -0.2));
    }
}
