//! Resident dense optical-flow aligner (Lucas-Kanade).
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/aligners/flow.py`.
//! Delegates flow estimation and warping to
//! `crate::algorithm::alignment::optical_flow::lucas_kanade`.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::algorithm::alignment::optical_flow::lucas_kanade::{
    align_frame_rgb, compute_flow, preset_by_name, LucasKanadePreset,
};
use crate::pipeline::align::{AlignConfig, AlignatorBackend, Transform};
use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

use super::base::ResidentAligner;

/// Normalize user/UI mode aliases matching Python `LucasKanadeResidentAligner`.
pub fn normalize_lk_mode(mode: &str) -> &'static str {
    match mode.trim().to_ascii_lowercase().as_str() {
        "fast" | "low" => "fast",
        "high" | "auto" | "ultra" => "high",
        _ => "balance",
    }
}

/// Persistent Lucas-Kanade aligner holding the reference RGB and grayscale `[0, 255]` buffers.
pub struct LucasKanadeResidentAligner {
    ref_rgb: ComputeBuffer,
    ref_gray_255: ComputeBuffer,
    pub preset: LucasKanadePreset,
    pub config: AlignConfig,
}

impl LucasKanadeResidentAligner {
    pub fn new(ref_buf: &ComputeBuffer, config: AlignConfig) -> Self {
        let mode_raw = config.param_str("mode").unwrap_or("balance");
        let mode = normalize_lk_mode(mode_raw);
        let mut preset = preset_by_name(mode);

        if let Some(smooth) = config.param_bool("smooth") {
            preset.smooth = smooth;
            preset.dense_mode = if smooth { "smooth" } else { "blocky_clamped" };
            preset.overlap = if smooth { 0.50 } else { 0.0 };
            preset.tile_overlap = preset.overlap;
        }
        if let Some(max_flow) = config.param_f32("max_flow_px") {
            if max_flow.is_finite() && max_flow > 0.0 {
                preset.max_flow_px = max_flow;
            }
        }

        let engine = TaichiEngine::global();
        let ref_gray_255 = engine.rgb_to_gray_255(ref_buf);

        Self {
            ref_rgb: ref_buf.clone(),
            ref_gray_255,
            preset,
            config,
        }
    }

    pub fn preset(&self) -> &LucasKanadePreset {
        &self.preset
    }

    pub fn full_shape(&self) -> (usize, usize) {
        self.config
            .full_shape
            .unwrap_or_else(|| (self.ref_rgb.height(), self.ref_rgb.width()))
    }
}

impl ResidentAligner for LucasKanadeResidentAligner {
    fn name(&self) -> &'static str {
        "lucas_kanade"
    }

    fn align_frame(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
    ) -> Result<ComputeBuffer, String> {
        if stop_flag.load(Ordering::SeqCst) {
            return Err("Lucas Kanade alignment cancelled.".to_string());
        }
        if support_buf.height() != self.ref_rgb.height()
            || support_buf.width() != self.ref_rgb.width()
        {
            return Err(format!(
                "Frame shape mismatch: expected ({}, {}), got ({}, {})",
                self.ref_rgb.height(),
                self.ref_rgb.width(),
                support_buf.height(),
                support_buf.width()
            ));
        }
        let aligned = align_frame_rgb(&self.ref_rgb, support_buf, &self.preset);
        if stop_flag.load(Ordering::SeqCst) {
            return Err("Lucas Kanade alignment cancelled.".to_string());
        }
        Ok(aligned)
    }

    fn align_frame_with_transform(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<Transform>), String> {
        if stop_flag.load(Ordering::SeqCst) {
            return Err("Lucas Kanade alignment cancelled.".to_string());
        }
        let aligned = self.align_frame(support_buf, stop_flag)?;
        if !return_transform {
            return Ok((aligned, None));
        }
        let cur_gray_255 = TaichiEngine::global().rgb_to_gray_255(support_buf);
        let (fx, fy) = compute_flow(&self.ref_gray_255, &cur_gray_255, &self.preset);
        let h = self.ref_gray_255.height();
        let w = self.ref_gray_255.width();
        let mut interleaved = Vec::with_capacity(fx.len() + fy.len());
        for (&dx, &dy) in fx.iter().zip(fy.iter()) {
            interleaved.push(dx);
            interleaved.push(dy);
        }
        let transform = Transform::from_flow(interleaved, h, w, None, None)?;
        Ok((aligned, Some(transform)))
    }

    fn close(&mut self) {
        self.ref_rgb.destroy();
        self.ref_gray_255.destroy();
    }
}

impl AlignatorBackend for LucasKanadeResidentAligner {
    fn align_frame_buffer(
        &mut self,
        frame: &ComputeBuffer,
        _analysis: Option<&ComputeBuffer>,
        secondary: Option<&ComputeBuffer>,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<ComputeBuffer>, Option<Transform>), String> {
        let stop_flag = self
            .config
            .stop_flag
            .clone()
            .unwrap_or_else(|| std::sync::Arc::new(AtomicBool::new(false)));
        let (warped, transform) =
            self.align_frame_with_transform(frame, &stop_flag, return_transform)?;
        let warped_secondary = match secondary {
            Some(sec) => Some(align_frame_rgb(&self.ref_rgb, sec, &self.preset)),
            None => None,
        };
        Ok((warped, warped_secondary, transform))
    }

    fn close(&mut self) {
        ResidentAligner::close(self);
    }
}
