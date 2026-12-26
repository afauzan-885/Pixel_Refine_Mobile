//! Native Pyramidal Lucas-Kanade dense optical flow alignment.
//!
//! Ported 1:1 from Python
//! `enhance_stack/core/algorithm/alignment/optical_flow/lucas_kanade.py`.
//!
//! Preset constants match Python `LUCAS_KANADE_PRESETS` exactly.

use crate::algorithm::alignment::optical_flow::optical_flow_utils::flow_blocking::{
    sample_bilinear_gray, warp_rgb_with_flow,
};
use crate::algorithm::catalog::{self, AlgorithmSpec};
use crate::algorithm::neon_kernels;
use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Preset configuration matching Python `LUCAS_KANADE_PRESETS` entries 1:1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LucasKanadePreset {
    pub name: &'static str,
    pub grid_step: usize,
    pub border_margin: usize,
    pub point_workers: usize,
    pub win_size: usize,
    pub max_level: usize,
    pub iterations: usize,
    pub epsilon: f32,
    pub overlap: f32,
    pub motion_mode: &'static str,
    pub adaptive: bool,
    pub adaptive_threshold: usize,
    pub use_multi_core: bool,
    pub tile_overlap: f32,
    pub max_flow_px: f32,
    pub dense_mode: &'static str,
    pub smooth: bool,
}

/// Exact presets ported from Python `LUCAS_KANADE_PRESETS` (`fast`, `balance`, `high`).
pub const LUCAS_KANADE_PRESETS: &[LucasKanadePreset] = &[
    LucasKanadePreset {
        name: "fast",
        grid_step: 32,
        border_margin: 8,
        point_workers: 2,
        win_size: 13,
        max_level: 1,
        iterations: 8,
        epsilon: 0.05,
        overlap: 0.50,
        motion_mode: "fast",
        adaptive: false,
        adaptive_threshold: 1,
        use_multi_core: false,
        tile_overlap: 0.50,
        max_flow_px: 48.0,
        dense_mode: "smooth",
        smooth: true,
    },
    LucasKanadePreset {
        name: "balance",
        grid_step: 16,
        border_margin: 8,
        point_workers: 2,
        win_size: 17,
        max_level: 2,
        iterations: 16,
        epsilon: 0.015,
        overlap: 0.50,
        motion_mode: "fast",
        adaptive: false,
        adaptive_threshold: 1,
        use_multi_core: false,
        tile_overlap: 0.50,
        max_flow_px: 64.0,
        dense_mode: "smooth",
        smooth: true,
    },
    LucasKanadePreset {
        name: "high",
        grid_step: 2,
        border_margin: 8,
        point_workers: 4,
        win_size: 25,
        max_level: 3,
        iterations: 32,
        epsilon: 0.005,
        overlap: 0.50,
        motion_mode: "auto",
        adaptive: true,
        adaptive_threshold: 1,
        use_multi_core: false,
        tile_overlap: 0.50,
        max_flow_px: 96.0,
        dense_mode: "smooth",
        smooth: true,
    },
];

/// Look up a `LucasKanadePreset` by name or legacy alias (`fast`, `balance`/`medium`, `high`/`auto`).
///
/// Mirrors Python `LucasKanade._normalize_mode`.
pub fn preset_by_name(name: &str) -> LucasKanadePreset {
    let normalized = match name.trim().to_lowercase().as_str() {
        "fast" => "fast",
        "balanced" | "balance mode" | "balance" | "normal" | "medium" => "balance",
        "high" | "auto" => "high",
        _ => "high",
    };
    LUCAS_KANADE_PRESETS
        .iter()
        .copied()
        .find(|p| p.name == normalized)
        .unwrap_or(LUCAS_KANADE_PRESETS[2])
}

/// Algorithm descriptor struct mirroring Python `class LucasKanade`.
#[derive(Debug, Default, Clone)]
pub struct LucasKanade;

impl LucasKanade {
    pub const NAME: &'static str = "Lucas Kanade Optical Flow";
    pub const KIND: &'static str = "alignment";
    pub const DESCRIPTION: &'static str = "Native Lucas-Kanade optical flow alignment.";
    pub const GPU_MODULES: &'static [&'static str] = &["common", "lucas_kanade", "pyramid", "remap"];
    pub const DEVICE_RESERVATION: &'static str = "lucas_kanade_frame";

    pub fn spec() -> &'static AlgorithmSpec {
        catalog::get_spec("alignment", "lucas_kanade")
            .expect("lucas_kanade spec must exist in catalog")
    }

    pub fn normalize_mode(mode: &str) -> &'static str {
        preset_by_name(mode).name
    }

    pub fn calculate_flow(
        &self,
        reference_gray_255: &ComputeBuffer,
        target_gray_255: &ComputeBuffer,
        preset: &LucasKanadePreset,
    ) -> (Vec<f32>, Vec<f32>) {
        compute_flow(reference_gray_255, target_gray_255, preset)
    }

    pub fn align_frame(
        &self,
        reference_rgb: &ComputeBuffer,
        target_rgb: &ComputeBuffer,
        preset: &LucasKanadePreset,
    ) -> ComputeBuffer {
        align_frame_rgb(reference_rgb, target_rgb, preset)
    }
}

/// Single grayscale pyramid level (`width * height` plane in `[0, 255]`).
struct GrayLevel {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

/// 5-tap separable Gaussian blur `[1, 4, 6, 4, 1] / 16` + 2x decimation.
fn pyr_down(src: &GrayLevel) -> GrayLevel {
    let w = src.width;
    let h = src.height;
    let mut temp = vec![0.0_f32; w * h];

    // Horizontal pass (runtime-dispatched NEON f32x4 on aarch64).
    for y in 0..h {
        let row = y * w;
        neon_kernels::pyr_down_row_h(&src.data[row..row + w], &mut temp[row..row + w]);
    }

    // Vertical pass + 2x subsample.
    let nw = (w + 1) / 2;
    let nh = (h + 1) / 2;
    let mut dst = vec![0.0_f32; nw * nh];
    for dy in 0..nh {
        let y = (dy * 2).min(h - 1);
        let ym2 = y.saturating_sub(2);
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        let yp2 = (y + 2).min(h - 1);
        for dx in 0..nw {
            let x = (dx * 2).min(w - 1);
            dst[dy * nw + dx] = (temp[ym2 * w + x]
                + 4.0 * temp[ym1 * w + x]
                + 6.0 * temp[y * w + x]
                + 4.0 * temp[yp1 * w + x]
                + temp[yp2 * w + x])
                * (1.0 / 16.0);
        }
    }

    GrayLevel {
        width: nw,
        height: nh,
        data: dst,
    }
}

/// Build a Gaussian image pyramid up to `max_level + 1` levels.
fn build_pyramid(plane: &[f32], width: usize, height: usize, max_level: usize) -> Vec<GrayLevel> {
    let mut levels = Vec::with_capacity(max_level + 1);
    levels.push(GrayLevel {
        width,
        height,
        data: plane.to_vec(),
    });
    for _ in 0..max_level {
        let prev = levels.last().unwrap();
        if prev.width < 12 || prev.height < 12 {
            break;
        }
        levels.push(pyr_down(prev));
    }
    levels
}

/// Compute central-difference spatial gradients `(ix, iy)` in pixel units.
fn compute_gradients(level: &GrayLevel) -> (Vec<f32>, Vec<f32>) {
    let w = level.width;
    let h = level.height;
    let mut ix = vec![0.0_f32; w * h];
    let mut iy = vec![0.0_f32; w * h];
    let d = &level.data;

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let dx_scale_y = if ym == yp { 0.0 } else { 1.0 / (yp - ym) as f32 };
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let dx_scale_x = if xm == xp { 0.0 } else { 1.0 / (xp - xm) as f32 };
            let idx = y * w + x;
            ix[idx] = (d[y * w + xp] - d[y * w + xm]) * dx_scale_x;
            iy[idx] = (d[yp * w + x] - d[ym * w + x]) * dx_scale_y;
        }
    }
    (ix, iy)
}

/// Upsample a flow field from `(src_w, src_h)` to `(dst_w, dst_h)` scaling vectors by axis ratio.
fn upsample_flow(
    flow_x: &[f32],
    flow_y: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<f32>, Vec<f32>) {
    let scale_x = dst_w as f32 / src_w.max(1) as f32;
    let scale_y = dst_h as f32 / src_h.max(1) as f32;
    let mut ux = vec![0.0_f32; dst_w * dst_h];
    let mut uy = vec![0.0_f32; dst_w * dst_h];

    for y in 0..dst_h {
        let sy = (y as f32) / scale_y;
        for x in 0..dst_w {
            let sx = (x as f32) / scale_x;
            let idx = y * dst_w + x;
            ux[idx] = sample_bilinear_gray(flow_x, src_w, src_h, sx, sy) * scale_x;
            uy[idx] = sample_bilinear_gray(flow_y, src_w, src_h, sx, sy) * scale_y;
        }
    }
    (ux, uy)
}

/// Light 3x3 box smoothing pass used when `preset.smooth` is enabled.
fn smooth_flow_3x3(flow: &[f32], width: usize, height: usize) -> Vec<f32> {
    if width < 3 || height < 3 {
        return flow.to_vec();
    }
    let mut out = vec![0.0_f32; width * height];
    for y in 0..height {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(height - 1);
        for x in 0..width {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(width - 1);
            let mut sum = 0.0_f32;
            let mut count = 0.0_f32;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    sum += flow[yy * width + xx];
                    count += 1.0;
                }
            }
            out[y * width + x] = sum / count;
        }
    }
    out
}

/// Build monotonically increasing grid coordinates spanning `[margin, size - 1 - margin]`.
fn build_grid_coords(size: usize, step: usize, border_margin: usize) -> Vec<usize> {
    if size == 0 {
        return Vec::new();
    }
    if size == 1 {
        return vec![0];
    }
    let max_coord = size - 1;
    let margin = if size > border_margin * 2 + 2 {
        border_margin
    } else {
        0
    };
    let start = margin;
    let end = max_coord - margin;
    let stride = step.max(1);

    let mut coords = Vec::new();
    let mut p = start;
    while p < end {
        coords.push(p);
        p = p.saturating_add(stride);
    }
    if coords.last().copied() != Some(end) {
        coords.push(end);
    }
    coords
}

/// Refine flow `(u0, v0)` at one pixel `(px, py)` using inverse-compositional Lucas-Kanade.
///
/// Returns `Some((u, v))` when the local structure tensor is well-conditioned,
/// or `None` for flat/aperture-problem regions.
#[allow(clippy::too_many_arguments)]
fn refine_point_lk(
    ref_level: &GrayLevel,
    cur_level: &GrayLevel,
    ix: &[f32],
    iy: &[f32],
    px: usize,
    py: usize,
    init_u: f32,
    init_v: f32,
    radius: usize,
    iterations: usize,
    epsilon: f32,
    max_flow: f32,
) -> Option<(f32, f32)> {
    let w = ref_level.width;
    let h = ref_level.height;
    let x0 = px.saturating_sub(radius);
    let x1 = (px + radius).min(w - 1);
    let y0 = py.saturating_sub(radius);
    let y1 = (py + radius).min(h - 1);

    let mut gxx = 0.0_f64;
    let mut gyy = 0.0_f64;
    let mut gxy = 0.0_f64;
    let mut area = 0.0_f64;

    let span_w = x1 - x0 + 1;
    for y in y0..=y1 {
        let start = y * w + x0;
        let end = start + span_w;
        neon_kernels::accumulate_structure_tensor_row(
            &ix[start..end],
            &iy[start..end],
            &mut gxx,
            &mut gyy,
            &mut gxy,
        );
        area += span_w as f64;
    }

    if area < 4.0 {
        return None;
    }
    let trace = gxx + gyy;
    let diff = gxx - gyy;
    let disc = (diff * diff + 4.0 * gxy * gxy).sqrt();
    let min_eig = 0.5 * (trace - disc);
    let det = gxx * gyy - gxy * gxy;

    // Require minimum corner/texture energy normalized per pixel.
    let min_eig_threshold = 1.0_f64 * area;
    if det <= 1e-4 || min_eig < min_eig_threshold {
        return None;
    }

    let inv_det = 1.0 / det;
    let eps_sq = epsilon * epsilon;
    let max_step = (radius as f32).max(2.0);
    let mut u = init_u;
    let mut v = init_v;

    for _ in 0..iterations.max(1) {
        let mut bx = 0.0_f64;
        let mut by = 0.0_f64;

        let mut cur_buf = [0.0_f32; neon_kernels::TILE_EDGE];
        for y in y0..=y1 {
            let row = y * w;
            let sy = y as f32 + v;
            let mut x = x0;
            while x <= x1 {
                let chunk = (x1 - x + 1).min(neon_kernels::TILE_EDGE);
                for k in 0..chunk {
                    let sx = (x + k) as f32 + u;
                    cur_buf[k] = sample_bilinear_gray(&cur_level.data, w, h, sx, sy);
                }
                let start = row + x;
                let end = start + chunk;
                // Inverse compositional LK: I_ref(x, y) - I_cur(x + u, y + v) = Ix * du + Iy * dv
                neon_kernels::accumulate_lk_row_b(
                    &ix[start..end],
                    &iy[start..end],
                    &ref_level.data[start..end],
                    &cur_buf[..chunk],
                    &mut bx,
                    &mut by,
                );
                x += chunk;
            }
        }

        let mut du = ((gyy * bx - gxy * by) * inv_det) as f32;
        let mut dv = ((-gxy * bx + gxx * by) * inv_det) as f32;
        if !du.is_finite() || !dv.is_finite() {
            break;
        }
        du = du.clamp(-max_step, max_step);
        dv = dv.clamp(-max_step, max_step);

        u = (u + du).clamp(-max_flow, max_flow);
        v = (v + dv).clamp(-max_flow, max_flow);

        if du * du + dv * dv < eps_sq {
            break;
        }
    }

    if u.is_finite() && v.is_finite() {
        Some((u, v))
    } else {
        None
    }
}

/// Bilinearly interpolate a sparse flow grid `(gx, gy)` to dense `(width, height)`.
fn interpolate_grid_to_dense(
    xs: &[usize],
    ys: &[usize],
    grid_u: &[f32],
    grid_v: &[f32],
    width: usize,
    height: usize,
) -> (Vec<f32>, Vec<f32>) {
    let gw = xs.len();
    let gh = ys.len();
    let mut dense_u = vec![0.0_f32; width * height];
    let mut dense_v = vec![0.0_f32; width * height];

    if gw == 0 || gh == 0 {
        return (dense_u, dense_v);
    }

    for y in 0..height {
        // Locate enclosing vertical grid span.
        let mut gy0 = 0;
        let mut gy1 = 0;
        let mut fy = 0.0_f32;
        if gh > 1 {
            if y <= ys[0] {
                gy0 = 0;
                gy1 = 0;
            } else if y >= ys[gh - 1] {
                gy0 = gh - 1;
                gy1 = gh - 1;
            } else {
                for j in 0..(gh - 1) {
                    if y >= ys[j] && y <= ys[j + 1] {
                        gy0 = j;
                        gy1 = j + 1;
                        let span = (ys[gy1] - ys[gy0]).max(1) as f32;
                        fy = (y - ys[gy0]) as f32 / span;
                        break;
                    }
                }
            }
        }

        for x in 0..width {
            let mut gx0 = 0;
            let mut gx1 = 0;
            let mut fx = 0.0_f32;
            if gw > 1 {
                if x <= xs[0] {
                    gx0 = 0;
                    gx1 = 0;
                } else if x >= xs[gw - 1] {
                    gx0 = gw - 1;
                    gx1 = gw - 1;
                } else {
                    for i in 0..(gw - 1) {
                        if x >= xs[i] && x <= xs[i + 1] {
                            gx0 = i;
                            gx1 = i + 1;
                            let span = (xs[gx1] - xs[gx0]).max(1) as f32;
                            fx = (x - xs[gx0]) as f32 / span;
                            break;
                        }
                    }
                }
            }

            let i00 = gy0 * gw + gx0;
            let i10 = gy0 * gw + gx1;
            let i01 = gy1 * gw + gx0;
            let i11 = gy1 * gw + gx1;

            let u_top = grid_u[i00] + (grid_u[i10] - grid_u[i00]) * fx;
            let u_bot = grid_u[i01] + (grid_u[i11] - grid_u[i01]) * fx;
            let v_top = grid_v[i00] + (grid_v[i10] - grid_v[i00]) * fx;
            let v_bot = grid_v[i01] + (grid_v[i11] - grid_v[i01]) * fx;

            let idx = y * width + x;
            dense_u[idx] = u_top + (u_bot - u_top) * fy;
            dense_v[idx] = v_top + (v_bot - v_top) * fy;
        }
    }

    (dense_u, dense_v)
}

/// Fill invalid (low-texture) grid entries from valid neighbors via iterative averaging.
fn fill_invalid_grid(grid_u: &mut [f32], grid_v: &mut [f32], valid: &mut [bool], gw: usize, gh: usize) {
    let any_valid = valid.iter().any(|&v| v);
    if !any_valid {
        return;
    }

    // Compute median of valid vectors as a robust fallback for isolated islands.
    let mut vals_u: Vec<f32> = grid_u
        .iter()
        .zip(valid.iter())
        .filter_map(|(&u, &ok)| if ok { Some(u) } else { None })
        .collect();
    let mut vals_v: Vec<f32> = grid_v
        .iter()
        .zip(valid.iter())
        .filter_map(|(&v, &ok)| if ok { Some(v) } else { None })
        .collect();
    vals_u.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    vals_v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_u = vals_u[vals_u.len() / 2];
    let med_v = vals_v[vals_v.len() / 2];

    let max_iters = gw.max(gh);
    for _ in 0..max_iters {
        let mut changed = false;
        let prev_u = grid_u.to_vec();
        let prev_v = grid_v.to_vec();
        let prev_valid = valid.to_vec();

        for gy in 0..gh {
            for gx in 0..gw {
                let idx = gy * gw + gx;
                if prev_valid[idx] {
                    continue;
                }
                let mut su = 0.0_f32;
                let mut sv = 0.0_f32;
                let mut cnt = 0.0_f32;
                for ny in gy.saturating_sub(1)..=(gy + 1).min(gh - 1) {
                    for nx in gx.saturating_sub(1)..=(gx + 1).min(gw - 1) {
                        let nidx = ny * gw + nx;
                        if prev_valid[nidx] {
                            su += prev_u[nidx];
                            sv += prev_v[nidx];
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    grid_u[idx] = su / cnt;
                    grid_v[idx] = sv / cnt;
                    valid[idx] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for i in 0..grid_u.len() {
        if !valid[i] {
            grid_u[i] = med_u;
            grid_v[i] = med_v;
        }
    }
}

/// Compute dense pyramidal Lucas-Kanade optical flow `(flow_x, flow_y)`.
///
/// Inputs `ref_gray_255` and `cur_gray_255` are single-channel `ComputeBuffer`
/// planes in `[0, 255]` intensity range (as returned by `TaichiEngine::rgb_to_gray_255`).
///
/// Returns `(flow_x, flow_y)` each of length `height * width` such that
/// `cur(x + flow_x[i], y + flow_y[i]) ≈ ref(x, y)`.
pub fn compute_flow(
    ref_gray_255: &ComputeBuffer,
    cur_gray_255: &ComputeBuffer,
    preset: &LucasKanadePreset,
) -> (Vec<f32>, Vec<f32>) {
    let h = ref_gray_255.height();
    let w = ref_gray_255.width();
    let n = h * w;
    if n == 0 || cur_gray_255.height() != h || cur_gray_255.width() != w {
        return (vec![0.0; n], vec![0.0; n]);
    }

    let ref_plane: Vec<f32> = if ref_gray_255.channels() == 1 {
        ref_gray_255.as_slice().to_vec()
    } else {
        TaichiEngine::global().rgb_to_gray_255(ref_gray_255).data
    };
    let cur_plane: Vec<f32> = if cur_gray_255.channels() == 1 {
        cur_gray_255.as_slice().to_vec()
    } else {
        TaichiEngine::global().rgb_to_gray_255(cur_gray_255).data
    };

    if w < 5 || h < 5 {
        return (vec![0.0; n], vec![0.0; n]);
    }

    let ref_pyr = build_pyramid(&ref_plane, w, h, preset.max_level);
    let cur_pyr = build_pyramid(&cur_plane, w, h, preset.max_level);
    let num_levels = ref_pyr.len().min(cur_pyr.len());

    let mut win = preset.win_size.max(5);
    if win % 2 == 0 {
        win += 1;
    }
    let radius = win / 2;

    let mut flow_x = Vec::new();
    let mut flow_y = Vec::new();

    for level_idx in (0..num_levels).rev() {
        let rl = &ref_pyr[level_idx];
        let cl = &cur_pyr[level_idx];
        let lw = rl.width;
        let lh = rl.height;

        if level_idx == num_levels - 1 {
            flow_x = vec![0.0_f32; lw * lh];
            flow_y = vec![0.0_f32; lw * lh];
        } else {
            let prev_l = &ref_pyr[level_idx + 1];
            let (ux, uy) = upsample_flow(&flow_x, &flow_y, prev_l.width, prev_l.height, lw, lh);
            flow_x = ux;
            flow_y = uy;
        }

        let (ix, iy) = compute_gradients(rl);
        let level_max_flow = preset.max_flow_px / (1usize << level_idx) as f32;
        let level_radius = radius.min(lw.min(lh).saturating_sub(1) / 2).max(2);

        // Scale grid step down on coarse levels so coarse motion estimation stays accurate.
        let scaled_step = (preset.grid_step / (1usize << level_idx)).max(2);
        let effective_step = if lw * lh <= 4096 || preset.grid_step <= 4 {
            // Very small or ultra-dense level: evaluate closely spaced grid for crisp accuracy.
            scaled_step.min(4).max(1)
        } else {
            scaled_step
        };

        let xs = build_grid_coords(lw, effective_step, preset.border_margin / (1usize << level_idx));
        let ys = build_grid_coords(lh, effective_step, preset.border_margin / (1usize << level_idx));
        let gw = xs.len();
        let gh = ys.len();

        let mut grid_u = vec![0.0_f32; gw * gh];
        let mut grid_v = vec![0.0_f32; gw * gh];
        let mut valid = vec![false; gw * gh];

        for (gy_idx, &py) in ys.iter().enumerate() {
            for (gx_idx, &px) in xs.iter().enumerate() {
                let p_idx = py * lw + px;
                let g_idx = gy_idx * gw + gx_idx;
                let init_u = flow_x[p_idx];
                let init_v = flow_y[p_idx];
                match refine_point_lk(
                    rl,
                    cl,
                    &ix,
                    &iy,
                    px,
                    py,
                    init_u,
                    init_v,
                    level_radius,
                    preset.iterations,
                    preset.epsilon,
                    level_max_flow.max(4.0),
                ) {
                    Some((u, v)) => {
                        grid_u[g_idx] = u;
                        grid_v[g_idx] = v;
                        valid[g_idx] = true;
                    }
                    None => {
                        grid_u[g_idx] = init_u;
                        grid_v[g_idx] = init_v;
                        valid[g_idx] = false;
                    }
                }
            }
        }

        fill_invalid_grid(&mut grid_u, &mut grid_v, &mut valid, gw, gh);
        let (dense_u, dense_v) = interpolate_grid_to_dense(&xs, &ys, &grid_u, &grid_v, lw, lh);
        flow_x = dense_u;
        flow_y = dense_v;

        if preset.smooth {
            flow_x = smooth_flow_3x3(&flow_x, lw, lh);
            flow_y = smooth_flow_3x3(&flow_y, lw, lh);
        }

        for u in &mut flow_x {
            *u = u.clamp(-level_max_flow.max(4.0), level_max_flow.max(4.0));
        }
        for v in &mut flow_y {
            *v = v.clamp(-level_max_flow.max(4.0), level_max_flow.max(4.0));
        }
    }

    (flow_x, flow_y)
}

/// Align `cur_rgb` to `ref_rgb` using pyramidal Lucas-Kanade optical flow.
pub fn align_frame_rgb(
    ref_rgb: &ComputeBuffer,
    cur_rgb: &ComputeBuffer,
    preset: &LucasKanadePreset,
) -> ComputeBuffer {
    let engine = TaichiEngine::global();
    let ref_gray = if ref_rgb.channels() >= 3 {
        engine.rgb_to_gray_255(ref_rgb)
    } else {
        ref_rgb.clone()
    };
    let cur_gray = if cur_rgb.channels() >= 3 {
        engine.rgb_to_gray_255(cur_rgb)
    } else {
        cur_rgb.clone()
    };
    let (flow_x, flow_y) = compute_flow(&ref_gray, &cur_gray, preset);
    warp_rgb_with_flow(cur_rgb, &flow_x, &flow_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_textured_rgb(w: usize, h: usize, shift_x: f32, shift_y: f32) -> ComputeBuffer {
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let sx = x as f32 - shift_x;
                let sy = y as f32 - shift_y;
                // Smooth multi-frequency textured pattern with clear 2D corners.
                let pattern = 0.5
                    + 0.22 * (sx * 0.21).sin() * (sy * 0.19).cos()
                    + 0.18 * (sx * 0.11 + sy * 0.13).cos()
                    + 0.10 * ((sx - 32.0).powi(2) + (sy - 32.0).powi(2))
                        .neg_exp_bump(220.0);
                let r = (pattern + 0.05 * (sx * 0.07).sin()).clamp(0.0, 1.0);
                let g = pattern.clamp(0.0, 1.0);
                let b = (pattern - 0.05 * (sy * 0.07).cos()).clamp(0.0, 1.0);
                data.push(r);
                data.push(g);
                data.push(b);
            }
        }
        TaichiEngine::global().upload(&[h, w, 3], &data, true, 3)
    }

    trait BumpExt {
        fn neg_exp_bump(self, sigma_sq: f32) -> f32;
    }
    impl BumpExt for f32 {
        fn neg_exp_bump(self, sigma_sq: f32) -> f32 {
            (-self / sigma_sq).exp()
        }
    }

    fn interior_mse(a: &ComputeBuffer, b: &ComputeBuffer, margin: usize) -> f32 {
        let h = a.height();
        let w = a.width();
        let ch = a.channels();
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for y in margin..(h - margin) {
            for x in margin..(w - margin) {
                let base = (y * w + x) * ch;
                for c in 0..ch {
                    let diff = (a.data[base + c] - b.data[base + c]) as f64;
                    sum += diff * diff;
                    count += 1;
                }
            }
        }
        (sum / count.max(1) as f64) as f32
    }

    #[test]
    fn presets_match_python_exact_values() {
        let fast = preset_by_name("fast");
        assert_eq!(fast.grid_step, 32);
        assert_eq!(fast.win_size, 13);
        assert_eq!(fast.max_level, 1);
        assert_eq!(fast.iterations, 8);
        assert!((fast.epsilon - 0.05).abs() < 1e-6);
        assert!((fast.max_flow_px - 48.0).abs() < 1e-6);
        assert!(!fast.adaptive);

        let balance = preset_by_name("medium");
        assert_eq!(balance.name, "balance");
        assert_eq!(balance.grid_step, 16);
        assert_eq!(balance.win_size, 17);
        assert_eq!(balance.max_level, 2);
        assert_eq!(balance.iterations, 16);
        assert!((balance.epsilon - 0.015).abs() < 1e-6);
        assert!((balance.max_flow_px - 64.0).abs() < 1e-6);

        let high = preset_by_name("auto");
        assert_eq!(high.name, "high");
        assert_eq!(high.grid_step, 2);
        assert_eq!(high.win_size, 25);
        assert_eq!(high.max_level, 3);
        assert_eq!(high.iterations, 32);
        assert!((high.epsilon - 0.005).abs() < 1e-6);
        assert!((high.max_flow_px - 96.0).abs() < 1e-6);
        assert!(high.adaptive);
    }

    #[test]
    fn detects_known_subpixel_and_pixel_shift_and_reduces_mse() {
        let w = 64;
        let h = 64;
        let dx = 2.4_f32;
        let dy = -1.7_f32;

        let ref_rgb = synthetic_textured_rgb(w, h, 0.0, 0.0);
        let cur_rgb = synthetic_textured_rgb(w, h, dx, dy);

        let engine = TaichiEngine::global();
        let ref_gray = engine.rgb_to_gray_255(&ref_rgb);
        let cur_gray = engine.rgb_to_gray_255(&cur_rgb);

        let preset = preset_by_name("balance");
        let (flow_x, flow_y) = compute_flow(&ref_gray, &cur_gray, &preset);

        assert_eq!(flow_x.len(), w * h);
        assert_eq!(flow_y.len(), w * h);

        // Average estimated interior flow should recover (dx, dy) accurately.
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut cnt = 0usize;
        for y in 12..(h - 12) {
            for x in 12..(w - 12) {
                let idx = y * w + x;
                sx += flow_x[idx] as f64;
                sy += flow_y[idx] as f64;
                cnt += 1;
            }
        }
        let mean_dx = (sx / cnt as f64) as f32;
        let mean_dy = (sy / cnt as f64) as f32;
        assert!(
            (mean_dx - dx).abs() < 0.35 && (mean_dy - dy).abs() < 0.35,
            "expected flow ≈ ({dx}, {dy}), got ({mean_dx}, {mean_dy})"
        );

        let aligned = align_frame_rgb(&ref_rgb, &cur_rgb, &preset);
        let unaligned_mse = interior_mse(&ref_rgb, &cur_rgb, 8);
        let aligned_mse = interior_mse(&ref_rgb, &aligned, 8);
        assert!(
            aligned_mse < unaligned_mse * 0.1,
            "expected aligned MSE ({aligned_mse}) << unaligned MSE ({unaligned_mse})"
        );
    }
}
