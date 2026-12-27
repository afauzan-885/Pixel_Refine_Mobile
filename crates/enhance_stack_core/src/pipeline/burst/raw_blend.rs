//! RAW warp resolution and blend-stage orchestration helpers.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/raw_blend.py`.
//! Decides whether an aligner preview can be reused on the canonical analysis
//! grid or must be discarded so the proxy is warped exactly once.

/// Outcome of resolving support->reference warp reuse for RAW weight analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawWarpDecision {
    /// Aligner preview matches `align_shape` and can be reused without re-warping.
    ReusePreview,
    /// Preview was expanded to a different grid; discard it and warp proxy once.
    DiscardAndWarpProxy,
}

/// Resolves whether `preview_shape` can be reused on the canonical `align_shape`.
pub fn resolve_raw_aligned_analysis(
    preview_shape: Option<(usize, usize)>,
    align_shape: (usize, usize),
) -> RawWarpDecision {
    match preview_shape {
        Some(shape) if shape == align_shape => RawWarpDecision::ReusePreview,
        _ => RawWarpDecision::DiscardAndWarpProxy,
    }
}
