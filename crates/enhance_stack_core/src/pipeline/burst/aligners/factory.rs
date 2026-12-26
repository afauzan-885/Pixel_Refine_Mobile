//! Resident aligner factory mirroring Python `enhance_stack/core/pipeline/burst/aligners/factory.py`.

use crate::pipeline::align::{AlignConfig, Alignator, AlignatorBackend};
use crate::taichi_bridge::ComputeBuffer;

use super::base::{NoAlignmentGPUAligner, ResidentAligner};
use super::flow::LucasKanadeResidentAligner;

/// Normalize UI / catalog alignment plan strings to canonical route identifiers.
pub fn normalize_alignment_plan(plan: &str) -> &'static str {
    let key = plan.trim().to_ascii_lowercase();
    match key.as_str() {
        "" | "none" | "no_alignment" | "no alignment" | "bypass" => "none",
        "lucas_kanade" | "lucas kanade" | "lk" | "optical_flow" | "optical flow" => "lucas_kanade",
        _ => "none",
    }
}

/// Create the appropriate resident aligner instance for `plan`.
pub fn create_resident_aligner(
    plan: &str,
    config: AlignConfig,
    ref_buf: &ComputeBuffer,
) -> Box<dyn ResidentAligner> {
    match normalize_alignment_plan(plan) {
        "lucas_kanade" => Box::new(LucasKanadeResidentAligner::new(ref_buf, config)),
        _ => Box::new(NoAlignmentGPUAligner::new(ref_buf)),
    }
}

/// Build the single [`Alignator`] door for a catalog alignment plan.
pub fn create_alignator(
    plan: &str,
    ref_buf: &ComputeBuffer,
    config: AlignConfig,
) -> Alignator {
    let route = normalize_alignment_plan(plan);
    let backend: Box<dyn AlignatorBackend> = match route {
        "lucas_kanade" => Box::new(LucasKanadeResidentAligner::new(ref_buf, config.clone())),
        _ => Box::new(NoAlignmentGPUAligner::new(ref_buf)),
    };
    Alignator::new(plan, route, backend, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::taichi_bridge::TaichiEngine;

    #[test]
    fn factory_selects_expected_aligner() {
        let ref_data = vec![0.25_f32; 8 * 8 * 3];
        let ref_buf = TaichiEngine::global().upload(&[8, 8, 3], &ref_data, false, 1);

        let none_aligner = create_resident_aligner("No Alignment", AlignConfig::default(), &ref_buf);
        assert_eq!(none_aligner.name(), "none");

        let lk_aligner = create_resident_aligner("Lucas Kanade", AlignConfig::default(), &ref_buf);
        assert_eq!(lk_aligner.name(), "lucas_kanade");

        let fallback_aligner = create_resident_aligner("", AlignConfig::default(), &ref_buf);
        assert_eq!(fallback_aligner.name(), "none");
    }
}
