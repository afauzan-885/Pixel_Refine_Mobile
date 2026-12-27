//! Thin pipeline orchestrator for the compiled `splash_sr_*.tcm` AOT archive.
//!
//! **Rule:** Only the burst orchestration pipeline lives here (validation,
//! cancellation, progress, strict `.tcm` resolution, graph dispatch contract).
//! All core math kernels live in the compiled `.tcm` generated from
//! `taichi_vision/taichi_algorithm/splash_sr/compile_splash_sr_tcm.py`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::taichi_bridge::TaichiEngine;

/// Canonical stem name for the compiled Splash SR `.tcm` archive.
pub const SPLASH_SR_TCM_STEM: &str = "splash_sr";

/// Exact graph names compiled into `splash_sr_*.tcm`
/// (mirrors `taichi_algorithm/splash_sr/compile_splash_sr_tcm.py`).
pub const SPLASH_SR_GRAPHS: [&str; 6] = [
    "splash_sr_structure_tensor",
    "splash_sr_density",
    "splash_sr_bayer_accum",
    "splash_sr_bayer_finalize",
    "splash_sr_rgb_accum",
    "splash_sr_rgb_finalize",
];

/// Upstream default parameters (`run_splash_sr_pipeline` / `load_splash_sr_config`).
pub const DEFAULT_SCALE: f32 = 2.0;
pub const DEFAULT_SPLASH_STRENGTH: f32 = 1.0;
pub const DEFAULT_EDGE_SHARPNESS: f32 = 1.0;
pub const DEFAULT_MOTION_SENSITIVITY: f32 = 1.0;
pub const DEFAULT_NOISE_SIGMA: f32 = 0.01;

/// Execution backend reported honestly for Super Resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuperResolutionBackend {
    /// Compiled Taichi AOT `.tcm` archive (`splash_sr_vulkan_arm64_android.tcm`).
    SplashSRTcm,
    /// Required `.tcm` archive or Android Vulkan dispatch runtime is unavailable.
    Unavailable,
}

impl SuperResolutionBackend {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::SplashSRTcm => "splash_sr_tcm",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Strictly resolves the Android Vulkan `splash_sr` `.tcm` archive via [`TaichiEngine`].
/// Never falls back to CPU, CUDA, desktop `.tcm`, or hand-coded Rust math.
pub fn resolve_splash_sr_tcm() -> Result<PathBuf, String> {
    let engine = TaichiEngine::try_new_android_vulkan()?;
    engine.try_resolve_aot_asset(SPLASH_SR_TCM_STEM)
}

/// Reports the currently available Super Resolution backend honestly.
pub fn detect_available_backend() -> SuperResolutionBackend {
    if resolve_splash_sr_tcm().is_ok() {
        SuperResolutionBackend::SplashSRTcm
    } else {
        SuperResolutionBackend::Unavailable
    }
}

/// Cancellation flag shared across pipeline orchestration steps.
#[derive(Debug, Default, Clone)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Result returned by [`run_super_resolution`].
#[derive(Debug, Clone)]
pub struct SuperResolutionPipelineResult {
    pub image: RgbaImage,
    pub scale: f32,
    pub backend: SuperResolutionBackend,
    pub tcm_path: PathBuf,
}

/// Plain RGBA image container passed into / out of the pipeline orchestrator.
#[derive(Debug, Clone)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0; width * height * 4],
        }
    }
}

/// Validates burst inputs, runs optional/pluggable alignment (e.g. `lucas_kanade`),
/// and dispatches the compiled `splash_sr_*.tcm` pipeline.
///
/// Never re-implements the core Splash SR or Lucas-Kanade kernels in Rust: if a
/// selected alignment plugin or the target `.tcm` archive / graph dispatcher is
/// unavailable, this returns an explicit error describing exactly what is missing.
pub fn run_super_resolution_with_alignment<F>(
    frames: &[RgbaImage],
    scale: f32,
    alignment_plan: Option<&str>,
    cancel: Option<&CancelToken>,
    mut progress: F,
) -> Result<SuperResolutionPipelineResult, String>
where
    F: FnMut(f32, String) + Send,
{
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err("Super Resolution cancelled".to_string());
    }
    if frames.is_empty() {
        return Err("Super Resolution requires at least 1 frame".to_string());
    }
    if !scale.is_finite() || scale < 1.0 {
        return Err(format!("Invalid Super Resolution scale: {scale} (expected >= 1.0)"));
    }

    let ref_w = frames[0].width;
    let ref_h = frames[0].height;
    if ref_w == 0 || ref_h == 0 {
        return Err("Super Resolution frame dimensions must be non-zero".to_string());
    }
    for (idx, frame) in frames.iter().enumerate() {
        if frame.width != ref_w || frame.height != ref_h {
            return Err(format!(
                "Frame {idx} size ({}x{}) does not match reference ({ref_w}x{ref_h})",
                frame.width, frame.height
            ));
        }
        let expected_bytes = ref_w * ref_h * 4;
        if frame.data.len() != expected_bytes {
            return Err(format!(
                "Frame {idx} byte length ({}) does not match RGBA {ref_w}x{ref_h} ({expected_bytes})",
                frame.data.len()
            ));
        }
    }

    // Optional pluggable alignment stage (shared with MF-Denoising & other pipelines).
    let plan = alignment_plan.unwrap_or("none");
    let canonical_align = crate::pipeline::burst::aligners::normalize_alignment_plan(plan);
    if canonical_align != "none" && frames.len() > 1 {
        progress(
            0.03,
            format!("Running optional alignment plugin ({canonical_align})..."),
        );
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return Err("Super Resolution cancelled".to_string());
        }
        let engine = TaichiEngine::global();
        let to_buf = |img: &RgbaImage| {
            let mut rgb = Vec::with_capacity(img.width * img.height * 3);
            for px in img.data.chunks_exact(4) {
                rgb.push(px[0] as f32 / 255.0);
                rgb.push(px[1] as f32 / 255.0);
                rgb.push(px[2] as f32 / 255.0);
            }
            engine.upload(&[img.height, img.width, 3], &rgb, false, 1)
        };
        let ref_buf = to_buf(&frames[0]);
        let mut aligner = crate::pipeline::burst::aligners::create_resident_aligner(
            canonical_align,
            crate::pipeline::align::AlignConfig::default(),
            &ref_buf,
        );
        let stop = cancel.map(|c| c.0.clone()).unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        for frame in frames.iter().skip(1) {
            let support = to_buf(frame);
            let _aligned = aligner.align_frame(&support, &stop)?;
        }
        aligner.close();
    }

    progress(0.05, "Resolving compiled splash_sr TCM...".to_string());
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err("Super Resolution cancelled".to_string());
    }

    let tcm_path = resolve_splash_sr_tcm()?;

    // Graph dispatch contract:
    //   1. splash_sr_structure_tensor
    //   2. splash_sr_density
    //   3. splash_sr_rgb_accum (per frame)
    //   4. splash_sr_rgb_finalize
    // Note: No Rust-side reimplementation of these kernels is permitted.
    Err(format!(
        "Resolved '{}' ({} graphs: {:?}), but native AOT TCM graph execution is not yet wired in taichi_bridge. No Rust-math fallback is permitted.",
        tcm_path.display(),
        SPLASH_SR_GRAPHS.len(),
        SPLASH_SR_GRAPHS
    ))
}

/// Convenience wrapper without alignment plugin.
pub fn run_super_resolution<F>(
    frames: &[RgbaImage],
    scale: f32,
    cancel: Option<&CancelToken>,
    progress: F,
) -> Result<SuperResolutionPipelineResult, String>
where
    F: FnMut(f32, String) + Send,
{
    run_super_resolution_with_alignment(frames, scale, None, cancel, progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frame(w: usize, h: usize) -> RgbaImage {
        RgbaImage {
            width: w,
            height: h,
            data: vec![128; w * h * 4],
        }
    }

    #[test]
    fn validates_empty_cancelled_and_mismatched_frames() {
        let err = run_super_resolution(&[], 2.0, None, |_, _| {}).unwrap_err();
        assert!(err.contains("at least 1 frame"), "err={err}");

        let token = CancelToken::new();
        token.cancel();
        let err = run_super_resolution(&[sample_frame(8, 8)], 2.0, Some(&token), |_, _| {})
            .unwrap_err();
        assert!(err.to_lowercase().contains("cancel"), "err={err}");

        let err = run_super_resolution(
            &[sample_frame(8, 8), sample_frame(16, 8)],
            2.0,
            None,
            |_, _| {},
        )
        .unwrap_err();
        assert!(err.contains("does not match reference"), "err={err}");
    }

    #[test]
    fn fails_honestly_without_android_tcm_fallback() {
        let err = run_super_resolution(&[sample_frame(16, 16)], 2.0, None, |_, _| {})
            .unwrap_err();
        assert!(
            err.contains("vulkan_arm64_android")
                || err.contains("splash_sr")
                || err.contains("not yet wired"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn graph_manifest_matches_compile_splash_sr_tcm() {
        assert_eq!(SPLASH_SR_GRAPHS.len(), 6);
        assert_eq!(SPLASH_SR_GRAPHS[0], "splash_sr_structure_tensor");
        assert_eq!(SPLASH_SR_GRAPHS[1], "splash_sr_density");
        assert_eq!(SPLASH_SR_GRAPHS[4], "splash_sr_rgb_accum");
        assert_eq!(SPLASH_SR_GRAPHS[5], "splash_sr_rgb_finalize");
    }

    #[test]
    fn backend_report_matches_tcm_presence() {
        let backend = detect_available_backend();
        if resolve_splash_sr_tcm().is_ok() {
            assert_eq!(backend, SuperResolutionBackend::SplashSRTcm);
        } else {
            assert_eq!(backend, SuperResolutionBackend::Unavailable);
        }
    }
}
