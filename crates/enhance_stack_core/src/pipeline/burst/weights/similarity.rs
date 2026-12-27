//! Spatial-similarity weight backend shell (SpatialFusion strategy).
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/weights/similarity.py`.
//! Manages the 2-slot weight ring lifecycle; core kernels live in `.tcm`.

use std::path::PathBuf;

use crate::taichi_bridge::{TaichiEngine, TcmBuffer, TcmModule, TcmNamedArg, TcmRuntime};

/// Canonical `.tcm` stem for the compiled spatial-weight kernel archive.
pub const SPATIAL_WEIGHT_TCM_STEM: &str = "spatial_weight";

/// Parameters matching desktop `SpatialFusionDenoisingAlgorithm` (`SpatialFusion.py`).
#[derive(Debug, Clone, Copy)]
pub struct SpatialFusionParams {
    pub patch_radius: i32,
    pub noise_sigma: f32,
    pub noise_deadzone: f32,
    pub motion_scale: f32,
    pub ghost_cutoff: f32,
    pub refine_strength: f32,
}

impl Default for SpatialFusionParams {
    fn default() -> Self {
        Self {
            patch_radius: 2,
            noise_sigma: 0.02,
            noise_deadzone: 0.20,
            motion_scale: 1.0,
            ghost_cutoff: 0.05,
            refine_strength: 0.50,
        }
    }
}

/// 2-slot ring-buffer lease coordinator for spatial-similarity weight maps.
#[derive(Debug, Clone)]
pub struct SimilarityWeightProvider {
    pub work_shape: (usize, usize),
    slot_in_use: [bool; 2],
}

impl SimilarityWeightProvider {
    pub fn new(work_shape: (usize, usize)) -> Result<Self, String> {
        if work_shape.0 == 0 || work_shape.1 == 0 {
            return Err(format!("work_shape must be positive, got {work_shape:?}"));
        }
        Ok(Self {
            work_shape,
            slot_in_use: [false, false],
        })
    }

    pub fn name(&self) -> &'static str {
        "spatial_fusion"
    }

    /// Acquire one free slot from the 2-slot weight ring.
    pub fn acquire_slot(&mut self) -> Option<usize> {
        for (idx, used) in self.slot_in_use.iter_mut().enumerate() {
            if !*used {
                *used = true;
                return Some(idx);
            }
        }
        None
    }

    /// Release a previously leased slot back into the ring.
    pub fn release_slot(&mut self, slot: usize) {
        if let Some(used) = self.slot_in_use.get_mut(slot) {
            *used = false;
        }
    }

    /// Strictly checks for the Android Vulkan `spatial_weight` `.tcm` archive.
    pub fn resolve_tcm(&self) -> Result<PathBuf, String> {
        TaichiEngine::try_resolve_android_tcm_for_target(
            SPATIAL_WEIGHT_TCM_STEM,
            "vulkan_arm64_android",
        )
    }

    /// Compute per-pixel Spatial Fusion similarity weights `[h * w]` natively via
    /// `spatial_weight_vulkan_arm64_android.tcm` (`deno_spatial_weight_raw` ->
    /// `deno_spatial_weight_refine`). Early-frees intermediate buffers.
    pub fn compute_weights_tcm(
        &self,
        runtime: &TcmRuntime,
        ref_gray: &[f32],
        curr_gray: &[f32],
        params: &SpatialFusionParams,
    ) -> Result<Vec<f32>, String> {
        let (h, w) = self.work_shape;
        let tcm_path = self.resolve_tcm()?;
        let module = runtime.load_module(&tcm_path)?;

        let hu = h as u32;
        let wu = w as u32;
        let ref_buf = runtime.alloc_f32_ndarray(&[hu, wu], Some(ref_gray))?;
        let curr_buf = runtime.alloc_f32_ndarray(&[hu, wu], Some(curr_gray))?;
        let w_raw_buf = runtime.alloc_f32_ndarray(&[hu, wu], None)?;

        let raw_res = runtime.launch_graph(
            &module,
            "deno_spatial_weight_raw",
            &[
                TcmNamedArg::ndarray("ref_img", &ref_buf),
                TcmNamedArg::ndarray("curr_img", &curr_buf),
                TcmNamedArg::ndarray("weight_raw", &w_raw_buf),
                TcmNamedArg::i32("h", h as i32),
                TcmNamedArg::i32("w", w as i32),
                TcmNamedArg::i32("patch_radius", params.patch_radius),
                TcmNamedArg::f32("noise_sigma", params.noise_sigma),
                TcmNamedArg::f32("noise_deadzone", params.noise_deadzone),
                TcmNamedArg::f32("motion_scale", params.motion_scale),
                TcmNamedArg::f32("ghost_cutoff", params.ghost_cutoff),
            ],
        );

        // Early-free input frames before refine stage.
        runtime.free_buffer(ref_buf);
        runtime.free_buffer(curr_buf);

        if let Err(err) = raw_res {
            runtime.free_buffer(w_raw_buf);
            runtime.destroy_module(module);
            return Err(err);
        }

        let w_out_buf = runtime.alloc_f32_ndarray(&[hu, wu], None)?;
        let out = runtime
            .launch_graph(
                &module,
                "deno_spatial_weight_refine",
                &[
                    TcmNamedArg::ndarray("weight_raw", &w_raw_buf),
                    TcmNamedArg::ndarray("weight_out", &w_out_buf),
                    TcmNamedArg::i32("h", h as i32),
                    TcmNamedArg::i32("w", w as i32),
                    TcmNamedArg::f32("ghost_cutoff", params.ghost_cutoff),
                    TcmNamedArg::f32("refine_strength", params.refine_strength),
                ],
            )
            .and_then(|_| runtime.read_f32_ndarray(&w_out_buf));

        runtime.free_buffer(w_raw_buf);
        runtime.free_buffer(w_out_buf);
        runtime.destroy_module(module);
        out
    }
}

/// Reusable per-burst GPU cache for `spatial_weight` `.tcm` execution.
/// Loads the module and uploads `ref_gray` + working buffers **once per burst**
/// instead of reloading/allocating on every single frame (major speedup & lower spike overhead).
pub struct SpatialWeightBurstCache {
    runtime: TcmRuntime,
    module: Option<TcmModule>,
    ref_buf: Option<TcmBuffer>,
    w_raw_buf: Option<TcmBuffer>,
    w_out_buf: Option<TcmBuffer>,
    height: usize,
    width: usize,
}

impl SpatialWeightBurstCache {
    pub fn new(
        height: usize,
        width: usize,
        ref_gray_norm: &[f32],
    ) -> Result<Self, String> {
        let runtime = TcmRuntime::vulkan()?;
        let tcm_path = TaichiEngine::try_resolve_android_tcm_for_target(
            SPATIAL_WEIGHT_TCM_STEM,
            "vulkan_arm64_android",
        )?;
        let module = runtime.load_module(&tcm_path)?;
        let hu = height as u32;
        let wu = width as u32;
        let ref_buf = runtime.alloc_f32_ndarray(&[hu, wu], Some(ref_gray_norm))?;
        let w_raw_buf = runtime.alloc_f32_ndarray(&[hu, wu], None)?;
        let w_out_buf = runtime.alloc_f32_ndarray(&[hu, wu], None)?;
        Ok(Self {
            runtime,
            module: Some(module),
            ref_buf: Some(ref_buf),
            w_raw_buf: Some(w_raw_buf),
            w_out_buf: Some(w_out_buf),
            height,
            width,
        })
    }

    pub fn compute_weights(
        &self,
        curr_gray_norm: &[f32],
        params: &SpatialFusionParams,
    ) -> Result<Vec<f32>, String> {
        let module = self.module.as_ref().ok_or("SpatialWeightBurstCache closed")?;
        let ref_buf = self.ref_buf.as_ref().ok_or("SpatialWeightBurstCache closed")?;
        let w_raw_buf = self.w_raw_buf.as_ref().ok_or("SpatialWeightBurstCache closed")?;
        let w_out_buf = self.w_out_buf.as_ref().ok_or("SpatialWeightBurstCache closed")?;
        let hu = self.height as u32;
        let wu = self.width as u32;
        let curr_buf = self.runtime.alloc_f32_ndarray(&[hu, wu], Some(curr_gray_norm))?;
        let raw_res = self.runtime.launch_graph(
            module,
            "deno_spatial_weight_raw",
            &[
                TcmNamedArg::ndarray("ref_img", ref_buf),
                TcmNamedArg::ndarray("curr_img", &curr_buf),
                TcmNamedArg::ndarray("weight_raw", w_raw_buf),
                TcmNamedArg::i32("h", self.height as i32),
                TcmNamedArg::i32("w", self.width as i32),
                TcmNamedArg::i32("patch_radius", params.patch_radius),
                TcmNamedArg::f32("noise_sigma", params.noise_sigma),
                TcmNamedArg::f32("noise_deadzone", params.noise_deadzone),
                TcmNamedArg::f32("motion_scale", params.motion_scale),
                TcmNamedArg::f32("ghost_cutoff", params.ghost_cutoff),
            ],
        );
        self.runtime.free_buffer(curr_buf);
        raw_res?;

        self.runtime.launch_graph(
            module,
            "deno_spatial_weight_refine",
            &[
                TcmNamedArg::ndarray("weight_raw", w_raw_buf),
                TcmNamedArg::ndarray("weight_out", w_out_buf),
                TcmNamedArg::i32("h", self.height as i32),
                TcmNamedArg::i32("w", self.width as i32),
                TcmNamedArg::f32("ghost_cutoff", params.ghost_cutoff),
                TcmNamedArg::f32("refine_strength", params.refine_strength),
            ],
        )?;
        self.runtime.read_f32_ndarray(w_out_buf)
    }
}

impl Drop for SpatialWeightBurstCache {
    fn drop(&mut self) {
        if let Some(b) = self.ref_buf.take() {
            self.runtime.free_buffer(b);
        }
        if let Some(b) = self.w_raw_buf.take() {
            self.runtime.free_buffer(b);
        }
        if let Some(b) = self.w_out_buf.take() {
            self.runtime.free_buffer(b);
        }
        if let Some(m) = self.module.take() {
            self.runtime.destroy_module(m);
        }
    }
}
