//! Average multi-frame denoising adapter.
//!
//! Ported 1:1 from Python `enhance_stack/core/algorithm/denoising/Average.py`.

use crate::algorithm::catalog::{self, AlgorithmSpec};
use crate::algorithm::neon_kernels;
use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Simple uniform-average multi-frame denoising adapter.
#[derive(Debug, Default, Clone)]
pub struct AverageDenoisingAlgorithm;

impl AverageDenoisingAlgorithm {
    pub const NAME: &'static str = "Average";
    pub const KIND: &'static str = "denoising";
    pub const DESCRIPTION: &'static str = "Average all aligned frames.";

    /// Return the static catalog specification for Average denoising.
    pub fn spec() -> &'static AlgorithmSpec {
        catalog::get_spec("denoising", "average").expect("average spec must exist in catalog")
    }

    /// Compute the exact arithmetic mean across aligned `ComputeBuffer` frames.
    ///
    /// Returns `None` if `frames` is empty or contains mismatched dimensions.
    pub fn run_in_memory(frames: &[ComputeBuffer]) -> Option<ComputeBuffer> {
        let first = frames.first()?;
        let len = first.len();
        if len == 0 {
            return Some(TaichiEngine::global().allocate(
                &first.shape,
                first.is_vector,
                first.vector_dim,
            ));
        }

        let mut acc = vec![0.0_f64; len];
        let mut count = 0usize;
        for frame in frames {
            if frame.len() != len {
                return None;
            }
            let src = frame.as_slice();
            neon_kernels::accumulate_f32_to_f64(&mut acc, src);
            count += 1;
        }

        if count == 0 {
            return None;
        }
        let inv = 1.0_f64 / count as f64;
        let mut out_data = vec![0.0_f32; len];
        neon_kernels::scale_f64_to_f32(&mut out_data, &acc, inv);
        Some(TaichiEngine::global().upload(
            &first.shape,
            &out_data,
            first.is_vector,
            first.vector_dim,
        ))
    }

    /// Compute a weighted mean across aligned frames using per-frame scalar weights.
    pub fn run_average_weighted(
        frames: &[ComputeBuffer],
        weights: &[f32],
    ) -> Option<ComputeBuffer> {
        run_average_weighted(frames, weights)
    }
}

/// Compute a weighted mean across aligned frames using per-frame scalar weights.
///
/// Falls back to uniform weighting if `weights` length does not match `frames`
/// or if total weight is non-positive.
pub fn run_average_weighted(
    frames: &[ComputeBuffer],
    weights: &[f32],
) -> Option<ComputeBuffer> {
    let first = frames.first()?;
    if weights.len() != frames.len() {
        return AverageDenoisingAlgorithm::run_in_memory(frames);
    }

    let len = first.len();
    let mut acc = vec![0.0_f64; len];
    let mut weight_sum = 0.0_f64;

    for (frame, &w) in frames.iter().zip(weights.iter()) {
        if frame.len() != len {
            return None;
        }
        let wf = if w.is_finite() && w > 0.0 {
            w as f64
        } else {
            0.0
        };
        if wf == 0.0 {
            continue;
        }
        let src = frame.as_slice();
        neon_kernels::accumulate_weighted_f32_to_f64(&mut acc, src, wf);
        weight_sum += wf;
    }

    if weight_sum <= 0.0 {
        return AverageDenoisingAlgorithm::run_in_memory(frames);
    }

    let inv = 1.0_f64 / weight_sum;
    let mut out_data = vec![0.0_f32; len];
    neon_kernels::scale_f64_to_f32(&mut out_data, &acc, inv);
    Some(TaichiEngine::global().upload(
        &first.shape,
        &out_data,
        first.is_vector,
        first.vector_dim,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_matches_catalog() {
        let s = AverageDenoisingAlgorithm::spec();
        assert_eq!(s.key, "average");
        assert_eq!(s.name, AverageDenoisingAlgorithm::NAME);
        assert_eq!(s.category, AverageDenoisingAlgorithm::KIND);
        assert_eq!(s.description, AverageDenoisingAlgorithm::DESCRIPTION);
    }

    #[test]
    fn run_in_memory_computes_exact_mean() {
        let engine = TaichiEngine::global();
        let f1 = engine.upload(&[2, 2, 3], &[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.2], true, 3);
        let f2 = engine.upload(&[2, 2, 3], &[0.4, 0.6, 0.8, 0.2, 0.4, 0.6, 0.3, 0.5, 0.7, 0.1, 0.3, 0.8], true, 3);
        let f3 = engine.upload(&[2, 2, 3], &[0.8, 0.4, 0.0, 0.4, 0.0, 0.2, 0.5, 0.7, 0.9, 0.4, 0.6, 0.5], true, 3);

        let avg = AverageDenoisingAlgorithm::run_in_memory(&[f1.clone(), f2.clone(), f3.clone()])
            .expect("expected averaged buffer");
        assert_eq!(avg.shape, vec![2, 2, 3]);
        for i in 0..avg.len() {
            let expected = (f1.data[i] + f2.data[i] + f3.data[i]) / 3.0;
            assert!(
                (avg.data[i] - expected).abs() < 1e-6,
                "pixel {i}: expected {expected}, got {}",
                avg.data[i]
            );
        }
    }

    #[test]
    fn run_average_weighted_computes_weighted_mean() {
        let engine = TaichiEngine::global();
        let f1 = engine.upload(&[1, 2, 1], &[0.0, 1.0], false, 1);
        let f2 = engine.upload(&[1, 2, 1], &[1.0, 0.0], false, 1);
        let out = run_average_weighted(&[f1, f2], &[3.0, 1.0]).expect("expected weighted output");
        assert!((out.data[0] - 0.25).abs() < 1e-6);
        assert!((out.data[1] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn empty_and_mismatched_frames_return_none() {
        assert!(AverageDenoisingAlgorithm::run_in_memory(&[]).is_none());
        let engine = TaichiEngine::global();
        let a = engine.allocate(&[2, 2, 3], true, 3);
        let b = engine.allocate(&[3, 2, 3], true, 3);
        assert!(AverageDenoisingAlgorithm::run_in_memory(&[a, b]).is_none());
    }
}
