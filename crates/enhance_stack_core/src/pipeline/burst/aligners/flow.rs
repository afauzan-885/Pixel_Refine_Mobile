//! Resident dense optical-flow aligner (Lucas-Kanade) pipeline shell.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/aligners/flow.py`.
//! Core Lucas-Kanade math kernels live inside the compiled Taichi AOT `.tcm`
//! archives (`lucas_kanade_*.tcm`), never re-implemented in Rust.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::memory_pool::compute_tile_plan;
use crate::pipeline::align::{AlignConfig, AlignatorBackend, Transform};
use crate::taichi_bridge::{
    ComputeBackend, ComputeBuffer, TaichiEngine, TcmModule, TcmNamedArg, TcmRuntime,
};

use super::base::ResidentAligner;

/// Canonical stem name for the compiled Lucas-Kanade `.tcm` archive.
pub const LUCAS_KANADE_TCM_STEM: &str = "lucas_kanade";
/// Canonical stem name for the compiled remap/warp `.tcm` archive.
pub const REMAP_TCM_STEM: &str = "remap";

/// Exact graph names compiled into `lucas_kanade_*.tcm`
/// (mirrors `taichi_vision/taichi_algorithm/optical_flow/compile_lucas_kanade_tcm.py`).
pub const LUCAS_KANADE_GRAPHS: [&str; 9] = [
    "flow_lk_zero",
    "flow_lk_zero_stats",
    "flow_lk_grad",
    "flow_lk_grid_track",
    "flow_lk_motion_stats",
    "flow_lk_adaptive_refine",
    "flow_lk_dense_interpolate",
    "flow_lk_dense_blocky",
    "flow_lk_dense_blocky_clamped",
];

/// Resolve available Android Lucas-Kanade `.tcm` archives (`vulkan_arm64_android` and/or `cpu_arm64_android`).
pub fn resolve_lucas_kanade_tcm() -> Result<Vec<(crate::taichi_bridge::ComputeBackend, std::path::PathBuf)>, String> {
    let variants = TaichiEngine::resolve_android_tcm_variants(LUCAS_KANADE_TCM_STEM);
    if variants.is_empty() {
        Err(format!(
            "No Android Lucas-Kanade TCM archive found (expected '{LUCAS_KANADE_TCM_STEM}_vulkan_arm64_android.tcm' or '{LUCAS_KANADE_TCM_STEM}_cpu_arm64_android.tcm')."
        ))
    } else {
        Ok(variants)
    }
}

/// Normalize user/UI mode aliases matching Python `LucasKanadeResidentAligner`.
pub fn normalize_lk_mode(mode: &str) -> &'static str {
    match mode.trim().to_ascii_lowercase().as_str() {
        "fast" | "low" => "fast",
        "high" | "auto" | "ultra" => "high",
        _ => "balance",
    }
}

/// Cached TCM runtime + loaded modules reused across every frame in one burst.
struct LkBurstCache {
    runtime: TcmRuntime,
    lk_mod: TcmModule,
    remap_mod: TcmModule,
}

impl LkBurstCache {
    fn open() -> Result<Self, String> {
        let variants = resolve_lucas_kanade_tcm()?;
        let lk_path = variants
            .iter()
            .find(|(b, _)| *b == ComputeBackend::Vulkan)
            .map(|(_, p)| p.clone())
            .ok_or_else(|| {
                let labels: Vec<String> = variants
                    .iter()
                    .map(|(b, p)| format!("{}={}", b.target_dir_name(), p.display()))
                    .collect();
                format!(
                    "Lucas-Kanade Vulkan TCM not found (available: {}).",
                    labels.join(", ")
                )
            })?;
        let remap_path =
            TaichiEngine::try_resolve_android_tcm_for_target(REMAP_TCM_STEM, "vulkan_arm64_android")?;

        let runtime = TcmRuntime::vulkan()?;
        let lk_mod = runtime.load_module(&lk_path)?;
        let remap_mod = match runtime.load_module(&remap_path) {
            Ok(m) => m,
            Err(e) => {
                runtime.destroy_module(lk_mod);
                return Err(e);
            }
        };
        Ok(Self {
            runtime,
            lk_mod,
            remap_mod,
        })
    }

    fn close(self) {
        self.runtime.destroy_module(self.remap_mod);
        self.runtime.destroy_module(self.lk_mod);
        drop(self.runtime);
    }
}

/// Persistent Lucas-Kanade aligner holding reference metadata and burst-cached
/// Vulkan TCM handles. Processes large frames in contiguous horizontal strips
/// (`compute_tile_plan`) with early-free of intermediate flow buffers.
pub struct LucasKanadeResidentAligner {
    ref_shape: (usize, usize),
    ref_gray: Vec<f32>,
    cache: Option<LkBurstCache>,
    pub mode: &'static str,
    pub config: AlignConfig,
}

impl LucasKanadeResidentAligner {
    pub fn new(ref_buf: &ComputeBuffer, config: AlignConfig) -> Self {
        let mode_raw = config.param_str("mode").unwrap_or("balance");
        let mode = normalize_lk_mode(mode_raw);
        let ref_gray = TaichiEngine::global().rgb_to_gray_255(ref_buf).data;
        Self {
            ref_shape: (ref_buf.height(), ref_buf.width()),
            ref_gray,
            cache: None,
            mode,
            config,
        }
    }

    pub fn full_shape(&self) -> (usize, usize) {
        self.config.full_shape.unwrap_or(self.ref_shape)
    }

    fn lk_params(&self) -> (i32, i32, i32, i32, f32, f32) {
        match self.mode {
            "fast" => (12, 8, 5, 3, 0.02f32, 0.5f32),
            "high" => (6, 8, 7, 7, 0.005f32, 0.5f32),
            _ => (8, 8, 6, 5, 0.01f32, 0.5f32),
        }
    }

    /// Run one contiguous horizontal strip through LK + zero-copy `remap_with_flow`,
    /// freeing LK working buffers before allocating warp buffers.
    #[allow(clippy::too_many_arguments)]
    fn process_strip(
        cache: &LkBurstCache,
        ref_strip: &[f32],
        next_strip: &[f32],
        src_strip: &[f32],
        sh: usize,
        w: usize,
        ch: usize,
        params: (i32, i32, i32, i32, f32, f32),
    ) -> Result<Vec<f32>, String> {
        let rt = &cache.runtime;
        let (grid_step, border_margin, win_radius, iterations, epsilon, overlap) = params;
        let gh = ((sh as i32 - 2 * border_margin) / grid_step).max(1) as u32;
        let gw = ((w as i32 - 2 * border_margin) / grid_step).max(1) as u32;
        let shu = sh as u32;
        let wu = w as u32;

        // Stage A: LK optical-flow solve on strip
        let prev_buf = rt.alloc_f32_ndarray(&[shu, wu], Some(ref_strip))?;
        let next_buf = rt.alloc_f32_ndarray(&[shu, wu], Some(next_strip))?;
        let grad_ix_buf = rt.alloc_f32_ndarray(&[shu, wu], None)?;
        let grad_iy_buf = rt.alloc_f32_ndarray(&[shu, wu], None)?;
        let init_flow_buf = rt.alloc_f32_ndarray(&[shu, wu, 2], None)?;
        let grid_flow_buf = rt.alloc_f32_ndarray(&[gh, gw, 2], None)?;
        let grid_meta_buf = rt.alloc_f32_ndarray(&[gh, gw, 2], None)?;
        let flow_out_buf = rt.alloc_f32_ndarray(&[shu, wu, 2], None)?;

        let lk_res = (|| -> Result<(), String> {
            rt.launch_graph(
                &cache.lk_mod,
                "flow_lk_zero",
                &[TcmNamedArg::ndarray("init_flow", &init_flow_buf)],
            )?;
            rt.launch_graph(
                &cache.lk_mod,
                "flow_lk_grad",
                &[
                    TcmNamedArg::ndarray("prev", &prev_buf),
                    TcmNamedArg::ndarray("grad_ix", &grad_ix_buf),
                    TcmNamedArg::ndarray("grad_iy", &grad_iy_buf),
                ],
            )?;
            rt.launch_graph(
                &cache.lk_mod,
                "flow_lk_grid_track",
                &[
                    TcmNamedArg::ndarray("prev", &prev_buf),
                    TcmNamedArg::ndarray("next", &next_buf),
                    TcmNamedArg::ndarray("init_flow", &init_flow_buf),
                    TcmNamedArg::ndarray("grid_flow", &grid_flow_buf),
                    TcmNamedArg::ndarray("grid_meta", &grid_meta_buf),
                    TcmNamedArg::i32("grid_step", grid_step),
                    TcmNamedArg::i32("border_margin", border_margin),
                    TcmNamedArg::i32("win_radius", win_radius),
                    TcmNamedArg::i32("iterations", iterations),
                    TcmNamedArg::f32("epsilon", epsilon),
                    TcmNamedArg::ndarray("grad_ix", &grad_ix_buf),
                    TcmNamedArg::ndarray("grad_iy", &grad_iy_buf),
                ],
            )?;
            rt.launch_graph(
                &cache.lk_mod,
                "flow_lk_dense_interpolate",
                &[
                    TcmNamedArg::ndarray("grid_flow", &grid_flow_buf),
                    TcmNamedArg::ndarray("flow_out", &flow_out_buf),
                    TcmNamedArg::i32("grid_step", grid_step),
                    TcmNamedArg::i32("border_margin", border_margin),
                    TcmNamedArg::f32("overlap", overlap),
                ],
            )?;
            Ok(())
        })();

        // Early-free all LK working buffers BEFORE allocating warp buffers!
        rt.free_buffer(prev_buf);
        rt.free_buffer(next_buf);
        rt.free_buffer(grad_ix_buf);
        rt.free_buffer(grad_iy_buf);
        rt.free_buffer(init_flow_buf);
        rt.free_buffer(grid_flow_buf);
        rt.free_buffer(grid_meta_buf);

        if let Err(err) = lk_res {
            rt.free_buffer(flow_out_buf);
            return Err(err);
        }

        // Stage B: Warp directly on GPU using resident `flow_out_buf`.
        let mut out_strip = vec![0.0f32; sh * w * ch];
        let warp_res = if ch == 3 {
            let src_buf = rt.alloc_f32_ndarray(&[shu, wu, 3], Some(src_strip))?;
            let dst_buf = rt.alloc_f32_ndarray(&[shu, wu, 3], None)?;
            let r = rt
                .launch_graph(
                    &cache.remap_mod,
                    "remap_with_flow_f32_3d",
                    &[
                        TcmNamedArg::ndarray("src", &src_buf),
                        TcmNamedArg::ndarray("flow", &flow_out_buf),
                        TcmNamedArg::ndarray("dst", &dst_buf),
                        TcmNamedArg::i32("h_src", sh as i32),
                        TcmNamedArg::i32("w_src", w as i32),
                        TcmNamedArg::i32("h_dst", sh as i32),
                        TcmNamedArg::i32("w_dst", w as i32),
                        TcmNamedArg::i32("h_flow", sh as i32),
                        TcmNamedArg::i32("w_flow", w as i32),
                        TcmNamedArg::f32("scale_x", 1.0),
                        TcmNamedArg::f32("scale_y", 1.0),
                    ],
                )
                .and_then(|_| rt.read_f32_ndarray(&dst_buf));
            rt.free_buffer(src_buf);
            rt.free_buffer(dst_buf);
            match r {
                Ok(out) => {
                    let n = out.len().min(out_strip.len());
                    out_strip[..n].copy_from_slice(&out[..n]);
                    Ok(())
                }
                Err(e) => Err(e),
            }
        } else {
            let src_ch_buf = rt.alloc_f32_ndarray(&[shu, wu], None)?;
            let dst_ch_buf = rt.alloc_f32_ndarray(&[shu, wu], None)?;
            let mut plane = vec![0.0f32; sh * w];
            let r = (|| -> Result<(), String> {
                for c in 0..ch {
                    for p in 0..(sh * w) {
                        plane[p] = src_strip[p * ch + c];
                    }
                    rt.write_f32_ndarray(&src_ch_buf, &plane)?;
                    rt.launch_graph(
                        &cache.remap_mod,
                        "remap_with_flow_f32_2d",
                        &[
                            TcmNamedArg::ndarray("src", &src_ch_buf),
                            TcmNamedArg::ndarray("flow", &flow_out_buf),
                            TcmNamedArg::ndarray("dst", &dst_ch_buf),
                            TcmNamedArg::i32("h_src", sh as i32),
                            TcmNamedArg::i32("w_src", w as i32),
                            TcmNamedArg::i32("h_dst", sh as i32),
                            TcmNamedArg::i32("w_dst", w as i32),
                            TcmNamedArg::i32("h_flow", sh as i32),
                            TcmNamedArg::i32("w_flow", w as i32),
                            TcmNamedArg::f32("scale_x", 1.0),
                            TcmNamedArg::f32("scale_y", 1.0),
                        ],
                    )?;
                    let out_plane = rt.read_f32_ndarray(&dst_ch_buf)?;
                    for p in 0..(sh * w) {
                        out_strip[p * ch + c] = out_plane[p];
                    }
                }
                Ok(())
            })();
            rt.free_buffer(src_ch_buf);
            rt.free_buffer(dst_ch_buf);
            r
        };

        rt.free_buffer(flow_out_buf);
        warp_res?;
        Ok(out_strip)
    }

    fn run_tcm_alignment(&mut self, support_buf: &ComputeBuffer) -> Result<ComputeBuffer, String> {
        if self.cache.is_none() {
            self.cache = Some(LkBurstCache::open()?);
        }
        let cache = self.cache.as_ref().expect("cache initialized");

        let (h, w) = self.ref_shape;
        let ch = support_buf.channels();
        let params = self.lk_params();
        let (_grid_step, border_margin, win_radius, _iterations, _epsilon, _overlap) = params;
        let halo_rows = (border_margin + win_radius + 4).max(16) as usize;

        // Horizontal strip budget (~40 MB per strip scratch -> ~85–170 MB total peak VRAM on 12 MP).
        // Small frames automatically stay in a single strip (zero tiling overhead).
        const MAX_STRIP_BYTES: usize = 40 * 1024 * 1024;
        let bytes_per_pixel = (ch.max(3) + 2) * std::mem::size_of::<f32>();
        let strips = compute_tile_plan(w, h, bytes_per_pixel, halo_rows, MAX_STRIP_BYTES);

        let next_gray = TaichiEngine::global().rgb_to_gray_255(support_buf).data;
        let mut warped = ComputeBuffer::new(
            support_buf.shape.clone(),
            support_buf.is_vector,
            support_buf.vector_dim,
        );

        for strip in strips {
            let sh = strip.read_end - strip.read_start;
            let gray_start = strip.read_start * w;
            let gray_end = strip.read_end * w;
            let src_start = strip.read_start * w * ch;
            let src_end = strip.read_end * w * ch;

            let out_strip = Self::process_strip(
                cache,
                &self.ref_gray[gray_start..gray_end],
                &next_gray[gray_start..gray_end],
                &support_buf.data[src_start..src_end],
                sh,
                w,
                ch,
                params,
            )?;

            // Copy only the non-overlapping core output rows.
            let local_start = strip.write_start - strip.read_start;
            let local_end = strip.write_end - strip.read_start;
            let row_elems = w * ch;
            let dst_start = strip.write_start * row_elems;
            let dst_end = strip.write_end * row_elems;
            warped.data[dst_start..dst_end]
                .copy_from_slice(&out_strip[local_start * row_elems..local_end * row_elems]);
        }

        Ok(warped)
    }
}

impl Drop for LucasKanadeResidentAligner {
    fn drop(&mut self) {
        if let Some(cache) = self.cache.take() {
            cache.close();
        }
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
        if (support_buf.height(), support_buf.width()) != self.ref_shape {
            return Err(format!(
                "Frame shape mismatch: expected {:?}, got ({}, {})",
                self.ref_shape,
                support_buf.height(),
                support_buf.width()
            ));
        }
        self.run_tcm_alignment(support_buf)
    }

    fn align_frame_with_transform(
        &mut self,
        support_buf: &ComputeBuffer,
        stop_flag: &AtomicBool,
        _return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<Transform>), String> {
        let aligned = self.align_frame(support_buf, stop_flag)?;
        Ok((aligned, None))
    }

    fn close(&mut self) {
        if let Some(cache) = self.cache.take() {
            cache.close();
        }
    }
}

impl AlignatorBackend for LucasKanadeResidentAligner {
    fn align_frame_buffer(
        &mut self,
        frame: &ComputeBuffer,
        _analysis: Option<&ComputeBuffer>,
        _secondary: Option<&ComputeBuffer>,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<ComputeBuffer>, Option<Transform>), String> {
        let stop_flag = self
            .config
            .stop_flag
            .clone()
            .unwrap_or_else(|| std::sync::Arc::new(AtomicBool::new(false)));
        let (warped, transform) =
            self.align_frame_with_transform(frame, &stop_flag, return_transform)?;
        Ok((warped, None, transform))
    }

    fn close(&mut self) {
        ResidentAligner::close(self);
    }
}
