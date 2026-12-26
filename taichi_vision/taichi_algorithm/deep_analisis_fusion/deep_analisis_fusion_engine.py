"""Deep Analysis Fusion — Standalone Zero-Grid Sliding 4-Channel NLM GPU Engine.

Decoupled from weight generators (Spatial Fusion, FusionNet, etc.).
Uses 100% overlapping (stride=1 Bayer-plane) sliding symmetric patches with
Luma + Chroma 4-channel Bayer MSE, smooth weight gating, and flat-region
Green Equilibration to eliminate block grids, color blotching, and demosaic
maze artifacts in boosted low-light shadows while maximizing PSNR & detail.

Graphs compiled into ``deep_analisis_fusion_<target>.tcm``:
  - deep_fusion_prepare_ref          : Cache ref_planes/ref_luma and reset accumulators
  - deep_fusion_warp_flow_planes     : Nearest-neighbor CFA 4-plane flow warp + center anchor
  - deep_fusion_warp_homog_planes    : Nearest-neighbor CFA 4-plane homog warp + center anchor
  - deep_fusion_pair_diff2           : Luma + Chroma 4-channel squared difference map
  - deep_fusion_box_h                : Horizontal separable box average (O(1) vs patch size)
  - deep_fusion_box_v_accum          : Vertical box average -> soft-gated sliding NLM accum
  - deep_fusion_flush_accum_cfa      : Flush resident NLM accumulators into full CFA buffers
  - deep_fusion_green_eq_calc        : Flat-only Green1/Green2 equilibration delta
  - deep_fusion_green_eq_apply       : Apply flat-only Green1/Green2 equilibration in-place
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

_COMPILE_ONLY = os.environ.get("PIXEL_REFINE_AOT_COMPILE_ONLY", "0") == "1"
if _COMPILE_ONLY or os.environ.get("AOT_MODE", "1") == "0":
    import taichi as ti
else:
    ti = None

# Symmetric neighbor offsets in Bayer-plane coordinates (phase-safe: stride 1 in plane == stride 2 in mosaic):
#   grid "2x2" -> first 4  (orthogonal N/S/E/W)
#   grid "3x3" -> first 8  (full 3x3 ring)
#   grid "4x4" -> all 12   (3x3 + 4 orthogonal radius-2)
NEIGHBOR_OFFSETS_12 = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
]

NEIGHBOR_GRID_COUNTS = {
    "2x2": 4,
    "3x3": 8,
    "4x4": 12,
}

# Maps UI "Block Size" selection to symmetric sliding patch radius in plane coordinates:
#   "2x2" -> rad=1 (3x3 plane = 6x6 CFA) -> sharpest for fine text
#   "4x4" -> rad=2 (5x5 plane = 10x10 CFA) -> balanced default
#   "8x8" -> rad=3 (7x7 plane = 14x14 CFA) -> smoothest for low-light shadows
BLOCK_SIZE_VALUES = {
    "2x2": 2,
    "4x4": 4,
    "8x8": 8,
}

PATCH_RADIUS_MAP = {
    2: 1,
    4: 2,
    8: 3,
}


if ti is not None:

    @ti.kernel
    def deep_fusion_prepare_ref_kernel(
        p0: ti.types.ndarray(ndim=2),
        p1: ti.types.ndarray(ndim=2),
        p2: ti.types.ndarray(ndim=2),
        p3: ti.types.ndarray(ndim=2),
        rp0: ti.types.ndarray(ndim=2),
        rp1: ti.types.ndarray(ndim=2),
        rp2: ti.types.ndarray(ndim=2),
        rp3: ti.types.ndarray(ndim=2),
        ref_luma: ti.types.ndarray(ndim=2),
        ones_weight: ti.types.ndarray(ndim=2),
        acc0: ti.types.ndarray(ndim=2),
        acc1: ti.types.ndarray(ndim=2),
        acc2: ti.types.ndarray(ndim=2),
        acc3: ti.types.ndarray(ndim=2),
        acc_w: ti.types.ndarray(ndim=2),
        h_plane: ti.i32,
        w_plane: ti.i32,
    ):
        for r, c in ti.ndrange(h_plane, w_plane):
            v0 = p0[r, c]
            v1 = p1[r, c]
            v2 = p2[r, c]
            v3 = p3[r, c]
            rp0[r, c] = v0
            rp1[r, c] = v1
            rp2[r, c] = v2
            rp3[r, c] = v3
            ref_luma[r, c] = 0.25 * (v0 + v1 + v2 + v3)
            ones_weight[r, c] = 1.0
            acc0[r, c] = 0.0
            acc1[r, c] = 0.0
            acc2[r, c] = 0.0
            acc3[r, c] = 0.0
            acc_w[r, c] = 0.0

    @ti.kernel
    def deep_fusion_warp_flow_planes_kernel(
        p0: ti.types.ndarray(ndim=2),
        p1: ti.types.ndarray(ndim=2),
        p2: ti.types.ndarray(ndim=2),
        p3: ti.types.ndarray(ndim=2),
        flow_work: ti.types.ndarray(ndim=3),
        weight_map_work: ti.types.ndarray(ndim=2),
        ap0: ti.types.ndarray(ndim=2),
        ap1: ti.types.ndarray(ndim=2),
        ap2: ti.types.ndarray(ndim=2),
        ap3: ti.types.ndarray(ndim=2),
        sup_luma: ti.types.ndarray(ndim=2),
        plane_weight: ti.types.ndarray(ndim=2),
        acc0: ti.types.ndarray(ndim=2),
        acc1: ti.types.ndarray(ndim=2),
        acc2: ti.types.ndarray(ndim=2),
        acc3: ti.types.ndarray(ndim=2),
        acc_w: ti.types.ndarray(ndim=2),
        final_cfa_sum: ti.types.ndarray(ndim=2),
        final_cfa_weight: ti.types.ndarray(ndim=2),
        h_dst: ti.i32,
        w_dst: ti.i32,
        h_flow: ti.i32,
        w_flow: ti.i32,
        h_work: ti.i32,
        w_work: ti.i32,
        h_plane: ti.i32,
        w_plane: ti.i32,
        scale_x: ti.f32,
        scale_y: ti.f32,
        phase_y: ti.i32,
        phase_x: ti.i32,
    ):
        """Warp 4 Bayer planes with nearest-neighbor flow, reset local accum, and merge center anchor."""
        for r, c in ti.ndrange(h_plane, w_plane):
            acc0[r, c] = 0.0
            acc1[r, c] = 0.0
            acc2[r, c] = 0.0
            acc3[r, c] = 0.0
            acc_w[r, c] = 0.0

            flow_x_scale = (w_flow * 1.0) / ti.max(1.0, w_dst * 1.0)
            flow_y_scale = (h_flow * 1.0) / ti.max(1.0, h_dst * 1.0)
            weight_x_scale = (w_work * 1.0) / ti.max(1.0, w_dst * 1.0)
            weight_y_scale = (h_work * 1.0) / ti.max(1.0, h_dst * 1.0)

            cell_y = (r * 2 + 1) * 1.0
            cell_x = (c * 2 + 1) * 1.0
            fx_c = ti.max(0.0, ti.min((w_flow - 1) * 1.0, cell_x * flow_x_scale - 0.5))
            fy_c = ti.max(0.0, ti.min((h_flow - 1) * 1.0, cell_y * flow_y_scale - 0.5))

            fx0 = ti.min(w_flow - 1, ti.max(0, ti.cast(ti.floor(fx_c), ti.i32)))
            fy0 = ti.min(h_flow - 1, ti.max(0, ti.cast(ti.floor(fy_c), ti.i32)))
            fx1 = ti.min(w_flow - 1, fx0 + 1)
            fy1 = ti.min(h_flow - 1, fy0 + 1)
            fdx = fx_c - fx0 * 1.0
            fdy = fy_c - fy0 * 1.0
            dx_c = (
                flow_work[fy0, fx0, 0] * (1.0 - fdx) * (1.0 - fdy)
                + flow_work[fy0, fx1, 0] * fdx * (1.0 - fdy)
                + flow_work[fy1, fx0, 0] * (1.0 - fdx) * fdy
                + flow_work[fy1, fx1, 0] * fdx * fdy
            )
            dy_c = (
                flow_work[fy0, fx0, 1] * (1.0 - fdx) * (1.0 - fdy)
                + flow_work[fy0, fx1, 1] * fdx * (1.0 - fdy)
                + flow_work[fy1, fx0, 1] * (1.0 - fdx) * fdy
                + flow_work[fy1, fx1, 1] * fdx * fdy
            )

            src_x = c * 1.0 + dx_c * scale_x * 0.5
            src_y = r * 1.0 + dy_c * scale_y * 0.5

            wx_c = ti.max(0.0, ti.min((w_work - 1) * 1.0, cell_x * weight_x_scale - 0.5))
            wy_c = ti.max(0.0, ti.min((h_work - 1) * 1.0, cell_y * weight_y_scale - 0.5))
            wx0_c = ti.min(w_work - 1, ti.max(0, ti.cast(ti.floor(wx_c), ti.i32)))
            wy0_c = ti.min(h_work - 1, ti.max(0, ti.cast(ti.floor(wy_c), ti.i32)))
            wx1_c = ti.min(w_work - 1, wx0_c + 1)
            wy1_c = ti.min(h_work - 1, wy0_c + 1)
            wtx_c = wx_c - wx0_c * 1.0
            wty_c = wy_c - wy0_c * 1.0
            wm_c = ti.max(
                0.0,
                weight_map_work[wy0_c, wx0_c] * (1.0 - wtx_c) * (1.0 - wty_c)
                + weight_map_work[wy0_c, wx1_c] * wtx_c * (1.0 - wty_c)
                + weight_map_work[wy1_c, wx0_c] * (1.0 - wtx_c) * wty_c
                + weight_map_work[wy1_c, wx1_c] * wtx_c * wty_c,
            )

            if 0.0 <= src_x <= (w_plane - 1) * 1.0 and 0.0 <= src_y <= (h_plane - 1) * 1.0:
                sx = ti.min(w_plane - 1, ti.max(0, ti.cast(ti.round(src_x), ti.i32)))
                sy = ti.min(h_plane - 1, ti.max(0, ti.cast(ti.round(src_y), ti.i32)))
                v0 = p0[sy, sx]
                v1 = p1[sy, sx]
                v2 = p2[sy, sx]
                v3 = p3[sy, sx]
                ap0[r, c] = v0
                ap1[r, c] = v1
                ap2[r, c] = v2
                ap3[r, c] = v3
                sup_luma[r, c] = 0.25 * (v0 + v1 + v2 + v3)
                plane_weight[r, c] = wm_c

                for sub in ti.static(range(4)):
                    oy = (0 - phase_y) & 1 if sub < 2 else (1 - phase_y) & 1
                    ox = (0 - phase_x) & 1 if (sub & 1) == 0 else (1 - phase_x) & 1
                    v_sub = v0 if sub == 0 else (v1 if sub == 1 else (v2 if sub == 2 else v3))
                    gr = r * 2 + oy
                    gc = c * 2 + ox
                    if gr < h_dst and gc < w_dst:
                        wx_s = ti.max(0.0, ti.min((w_work - 1) * 1.0, (gc * 1.0 + 0.5) * weight_x_scale - 0.5))
                        wy_s = ti.max(0.0, ti.min((h_work - 1) * 1.0, (gr * 1.0 + 0.5) * weight_y_scale - 0.5))
                        wx0_s = ti.min(w_work - 1, ti.max(0, ti.cast(ti.floor(wx_s), ti.i32)))
                        wy0_s = ti.min(h_work - 1, ti.max(0, ti.cast(ti.floor(wy_s), ti.i32)))
                        wx1_s = ti.min(w_work - 1, wx0_s + 1)
                        wy1_s = ti.min(h_work - 1, wy0_s + 1)
                        wtx_s = wx_s - wx0_s * 1.0
                        wty_s = wy_s - wy0_s * 1.0
                        w_sub = ti.max(
                            0.0,
                            weight_map_work[wy0_s, wx0_s] * (1.0 - wtx_s) * (1.0 - wty_s)
                            + weight_map_work[wy0_s, wx1_s] * wtx_s * (1.0 - wty_s)
                            + weight_map_work[wy1_s, wx0_s] * (1.0 - wtx_s) * wty_s
                            + weight_map_work[wy1_s, wx1_s] * wtx_s * wty_s,
                        )
                        final_cfa_sum[gr, gc] += v_sub * w_sub
                        final_cfa_weight[gr, gc] += w_sub
            else:
                ap0[r, c] = 0.0
                ap1[r, c] = 0.0
                ap2[r, c] = 0.0
                ap3[r, c] = 0.0
                sup_luma[r, c] = 0.0
                plane_weight[r, c] = 0.0

    @ti.kernel
    def deep_fusion_warp_homog_planes_kernel(
        p0: ti.types.ndarray(ndim=2),
        p1: ti.types.ndarray(ndim=2),
        p2: ti.types.ndarray(ndim=2),
        p3: ti.types.ndarray(ndim=2),
        weight_map_work: ti.types.ndarray(ndim=2),
        ap0: ti.types.ndarray(ndim=2),
        ap1: ti.types.ndarray(ndim=2),
        ap2: ti.types.ndarray(ndim=2),
        ap3: ti.types.ndarray(ndim=2),
        sup_luma: ti.types.ndarray(ndim=2),
        plane_weight: ti.types.ndarray(ndim=2),
        acc0: ti.types.ndarray(ndim=2),
        acc1: ti.types.ndarray(ndim=2),
        acc2: ti.types.ndarray(ndim=2),
        acc3: ti.types.ndarray(ndim=2),
        acc_w: ti.types.ndarray(ndim=2),
        final_cfa_sum: ti.types.ndarray(ndim=2),
        final_cfa_weight: ti.types.ndarray(ndim=2),
        h_dst: ti.i32,
        w_dst: ti.i32,
        h_work: ti.i32,
        w_work: ti.i32,
        h_plane: ti.i32,
        w_plane: ti.i32,
        phase_y: ti.i32,
        phase_x: ti.i32,
        m00: ti.f32,
        m01: ti.f32,
        m02: ti.f32,
        m10: ti.f32,
        m11: ti.f32,
        m12: ti.f32,
        m20: ti.f32,
        m21: ti.f32,
        m22: ti.f32,
    ):
        """Warp 4 Bayer planes with inverse homography M, reset local accum, and merge center anchor."""
        for r, c in ti.ndrange(h_plane, w_plane):
            acc0[r, c] = 0.0
            acc1[r, c] = 0.0
            acc2[r, c] = 0.0
            acc3[r, c] = 0.0
            acc_w[r, c] = 0.0

            weight_x_scale = (w_work * 1.0) / ti.max(1.0, w_dst * 1.0)
            weight_y_scale = (h_work * 1.0) / ti.max(1.0, h_dst * 1.0)
            gx = (c * 2) * 1.0
            gy = (r * 2) * 1.0
            denom = m20 * gx + m21 * gy + m22
            valid = 0
            sx = 0
            sy = 0
            if ti.abs(denom) > 1e-7:
                src_gx = (m00 * gx + m01 * gy + m02) / denom
                src_gy = (m10 * gx + m11 * gy + m12) / denom
                src_x = src_gx * 0.5
                src_y = src_gy * 0.5
                if 0.0 <= src_x <= (w_plane - 1) * 1.0 and 0.0 <= src_y <= (h_plane - 1) * 1.0:
                    sx = ti.min(w_plane - 1, ti.max(0, ti.cast(ti.round(src_x), ti.i32)))
                    sy = ti.min(h_plane - 1, ti.max(0, ti.cast(ti.round(src_y), ti.i32)))
                    valid = 1

            if valid == 1:
                v0 = p0[sy, sx]
                v1 = p1[sy, sx]
                v2 = p2[sy, sx]
                v3 = p3[sy, sx]
                ap0[r, c] = v0
                ap1[r, c] = v1
                ap2[r, c] = v2
                ap3[r, c] = v3
                sup_luma[r, c] = 0.25 * (v0 + v1 + v2 + v3)

                cell_y = (r * 2 + 1) * 1.0
                cell_x = (c * 2 + 1) * 1.0
                wx_c = ti.max(0.0, ti.min((w_work - 1) * 1.0, cell_x * weight_x_scale - 0.5))
                wy_c = ti.max(0.0, ti.min((h_work - 1) * 1.0, cell_y * weight_y_scale - 0.5))
                wx0_c = ti.min(w_work - 1, ti.max(0, ti.cast(ti.floor(wx_c), ti.i32)))
                wy0_c = ti.min(h_work - 1, ti.max(0, ti.cast(ti.floor(wy_c), ti.i32)))
                wx1_c = ti.min(w_work - 1, wx0_c + 1)
                wy1_c = ti.min(h_work - 1, wy0_c + 1)
                wtx_c = wx_c - wx0_c * 1.0
                wty_c = wy_c - wy0_c * 1.0
                plane_weight[r, c] = ti.max(
                    0.0,
                    weight_map_work[wy0_c, wx0_c] * (1.0 - wtx_c) * (1.0 - wty_c)
                    + weight_map_work[wy0_c, wx1_c] * wtx_c * (1.0 - wty_c)
                    + weight_map_work[wy1_c, wx0_c] * (1.0 - wtx_c) * wty_c
                    + weight_map_work[wy1_c, wx1_c] * wtx_c * wty_c,
                )

                for sub in ti.static(range(4)):
                    oy = (0 - phase_y) & 1 if sub < 2 else (1 - phase_y) & 1
                    ox = (0 - phase_x) & 1 if (sub & 1) == 0 else (1 - phase_x) & 1
                    v_sub = v0 if sub == 0 else (v1 if sub == 1 else (v2 if sub == 2 else v3))
                    gr = r * 2 + oy
                    gc = c * 2 + ox
                    if gr < h_dst and gc < w_dst:
                        wx_s = ti.max(0.0, ti.min((w_work - 1) * 1.0, (gc * 1.0 + 0.5) * weight_x_scale - 0.5))
                        wy_s = ti.max(0.0, ti.min((h_work - 1) * 1.0, (gr * 1.0 + 0.5) * weight_y_scale - 0.5))
                        wx0_s = ti.min(w_work - 1, ti.max(0, ti.cast(ti.floor(wx_s), ti.i32)))
                        wy0_s = ti.min(h_work - 1, ti.max(0, ti.cast(ti.floor(wy_s), ti.i32)))
                        wx1_s = ti.min(w_work - 1, wx0_s + 1)
                        wy1_s = ti.min(h_work - 1, wy0_s + 1)
                        wtx_s = wx_s - wx0_s * 1.0
                        wty_s = wy_s - wy0_s * 1.0
                        w_sub = ti.max(
                            0.0,
                            weight_map_work[wy0_s, wx0_s] * (1.0 - wtx_s) * (1.0 - wty_s)
                            + weight_map_work[wy0_s, wx1_s] * wtx_s * (1.0 - wty_s)
                            + weight_map_work[wy1_s, wx0_s] * (1.0 - wtx_s) * wty_s
                            + weight_map_work[wy1_s, wx1_s] * wtx_s * wty_s,
                        )
                        final_cfa_sum[gr, gc] += v_sub * w_sub
                        final_cfa_weight[gr, gc] += w_sub
            else:
                ap0[r, c] = 0.0
                ap1[r, c] = 0.0
                ap2[r, c] = 0.0
                ap3[r, c] = 0.0
                sup_luma[r, c] = 0.0
                plane_weight[r, c] = 0.0

    @ti.kernel
    def deep_fusion_pair_diff2_kernel(
        rp0: ti.types.ndarray(ndim=2),
        rp1: ti.types.ndarray(ndim=2),
        rp2: ti.types.ndarray(ndim=2),
        rp3: ti.types.ndarray(ndim=2),
        ref_luma: ti.types.ndarray(ndim=2),
        ap0: ti.types.ndarray(ndim=2),
        ap1: ti.types.ndarray(ndim=2),
        ap2: ti.types.ndarray(ndim=2),
        ap3: ti.types.ndarray(ndim=2),
        sup_luma: ti.types.ndarray(ndim=2),
        d2_buf: ti.types.ndarray(ndim=2),
        h_plane: ti.i32,
        w_plane: ti.i32,
        dy: ti.i32,
        dx: ti.i32,
    ):
        """Per-pixel Luma + 0.35*Chroma 4-channel Bayer squared error for neighbor (dy, dx)."""
        for r, c in ti.ndrange(h_plane, w_plane):
            sy = ti.min(h_plane - 1, ti.max(0, r + dy))
            sx = ti.min(w_plane - 1, ti.max(0, c + dx))
            rl = ref_luma[r, c]
            sl = sup_luma[sy, sx]
            dl = rl - sl
            dc0 = (rp0[r, c] - rl) - (ap0[sy, sx] - sl)
            dc1 = (rp1[r, c] - rl) - (ap1[sy, sx] - sl)
            dc2 = (rp2[r, c] - rl) - (ap2[sy, sx] - sl)
            dc3 = (rp3[r, c] - rl) - (ap3[sy, sx] - sl)
            d2_chroma = 0.25 * (dc0 * dc0 + dc1 * dc1 + dc2 * dc2 + dc3 * dc3)
            d2_buf[r, c] = dl * dl + 0.35 * d2_chroma

    @ti.kernel
    def deep_fusion_box_h_kernel(
        d2_buf: ti.types.ndarray(ndim=2),
        mse_tmp: ti.types.ndarray(ndim=2),
        h_plane: ti.i32,
        w_plane: ti.i32,
        rad: ti.i32,
    ):
        """Horizontal separable sliding box average (stride=1, count_include_pad=False)."""
        for r, c in ti.ndrange(h_plane, w_plane):
            c0 = ti.max(0, c - rad)
            c1 = ti.min(w_plane - 1, c + rad)
            s = 0.0
            for kc in range(c0, c1 + 1):
                s = s + d2_buf[r, kc]
            mse_tmp[r, c] = s / ((c1 - c0 + 1) * 1.0)

    @ti.kernel
    def deep_fusion_box_v_accum_kernel(
        mse_tmp: ti.types.ndarray(ndim=2),
        plane_weight: ti.types.ndarray(ndim=2),
        ap0: ti.types.ndarray(ndim=2),
        ap1: ti.types.ndarray(ndim=2),
        ap2: ti.types.ndarray(ndim=2),
        ap3: ti.types.ndarray(ndim=2),
        acc0: ti.types.ndarray(ndim=2),
        acc1: ti.types.ndarray(ndim=2),
        acc2: ti.types.ndarray(ndim=2),
        acc3: ti.types.ndarray(ndim=2),
        acc_w: ti.types.ndarray(ndim=2),
        h_plane: ti.i32,
        w_plane: ti.i32,
        dy: ti.i32,
        dx: ti.i32,
        rad: ti.i32,
        noise_floor_2s2: ti.f32,
        inv_h2: ti.f32,
        nlm_strength: ti.f32,
    ):
        """Vertical sliding box average + soft smoothstep NLM accumulation (zero grid, zero atomics)."""
        for r, c in ti.ndrange(h_plane, w_plane):
            s = 0.0
            cnt = 0.0
            for kr in ti.static(range(-3, 4)):
                if kr >= -rad and kr <= rad:
                    rr = r + kr
                    if rr >= 0 and rr < h_plane:
                        s = s + mse_tmp[rr, c]
                        cnt = cnt + 1.0
            mse = s / ti.max(1.0, cnt)

            w_center = plane_weight[r, c]
            sy = r + dy
            sx = c + dx
            w_nbr = 0.0
            valid = 0
            if w_center > 0.02 and sy >= 0 and sy < h_plane and sx >= 0 and sx < w_plane:
                w_nbr = plane_weight[sy, sx]
                if w_nbr > 0.02:
                    valid = 1

            if valid == 1:
                excess = ti.max(0.0, mse - noise_floor_2s2)
                w_nlm = ti.exp(-excess * inv_h2)
                w_pair = ti.min(w_center, w_nbr)
                t = ti.max(0.0, ti.min(1.0, (w_pair - 0.02) / 0.12))
                gate = t * t * (3.0 - 2.0 * t)
                w_pix = w_pair * gate * w_nlm * nlm_strength
                if w_pix > 0.0:
                    acc0[r, c] = acc0[r, c] + w_pix * ap0[sy, sx]
                    acc1[r, c] = acc1[r, c] + w_pix * ap1[sy, sx]
                    acc2[r, c] = acc2[r, c] + w_pix * ap2[sy, sx]
                    acc3[r, c] = acc3[r, c] + w_pix * ap3[sy, sx]
                    acc_w[r, c] = acc_w[r, c] + w_pix

    @ti.kernel
    def deep_fusion_flush_accum_cfa_kernel(
        acc0: ti.types.ndarray(ndim=2),
        acc1: ti.types.ndarray(ndim=2),
        acc2: ti.types.ndarray(ndim=2),
        acc3: ti.types.ndarray(ndim=2),
        acc_w: ti.types.ndarray(ndim=2),
        final_cfa_sum: ti.types.ndarray(ndim=2),
        final_cfa_weight: ti.types.ndarray(ndim=2),
        h_dst: ti.i32,
        w_dst: ti.i32,
        h_plane: ti.i32,
        w_plane: ti.i32,
        phase_y: ti.i32,
        phase_x: ti.i32,
    ):
        """Flush resident per-frame NLM accumulators once into full-resolution CFA sum/weight buffers."""
        for r, c in ti.ndrange(h_plane, w_plane):
            w = acc_w[r, c]
            if w > 0.0:
                gr0 = r * 2 + ((0 - phase_y) & 1)
                gc0 = c * 2 + ((0 - phase_x) & 1)
                if gr0 < h_dst and gc0 < w_dst:
                    final_cfa_sum[gr0, gc0] += acc0[r, c]
                    final_cfa_weight[gr0, gc0] += w

                gr1 = r * 2 + ((0 - phase_y) & 1)
                gc1 = c * 2 + ((1 - phase_x) & 1)
                if gr1 < h_dst and gc1 < w_dst:
                    final_cfa_sum[gr1, gc1] += acc1[r, c]
                    final_cfa_weight[gr1, gc1] += w

                gr2 = r * 2 + ((1 - phase_y) & 1)
                gc2 = c * 2 + ((0 - phase_x) & 1)
                if gr2 < h_dst and gc2 < w_dst:
                    final_cfa_sum[gr2, gc2] += acc2[r, c]
                    final_cfa_weight[gr2, gc2] += w

                gr3 = r * 2 + ((1 - phase_y) & 1)
                gc3 = c * 2 + ((1 - phase_x) & 1)
                if gr3 < h_dst and gc3 < w_dst:
                    final_cfa_sum[gr3, gc3] += acc3[r, c]
                    final_cfa_weight[gr3, gc3] += w

    @ti.kernel
    def deep_fusion_green_eq_calc_kernel(
        mosaic: ti.types.ndarray(ndim=2),
        corr_buf: ti.types.ndarray(ndim=2),
        h_dst: ti.i32,
        w_dst: ti.i32,
        h_plane: ti.i32,
        w_plane: ti.i32,
        g1_oy: ti.i32,
        g1_ox: ti.i32,
        g2_oy: ti.i32,
        g2_ox: ti.i32,
        sigma_luma: ti.f32,
    ):
        """Compute flat-region-only Green1/Green2 equilibration delta (edges remain 100% untouched)."""
        for r, c in ti.ndrange(h_plane, w_plane):
            gr1 = r * 2 + g1_oy
            gc1 = c * 2 + g1_ox
            gr2 = r * 2 + g2_oy
            gc2 = c * 2 + g2_ox
            delta = 0.0
            if gr1 < h_dst and gc1 < w_dst and gr2 < h_dst and gc2 < w_dst:
                g1 = mosaic[gr1, gc1]
                g2 = mosaic[gr2, gc2]
                gr_u = ti.max(g1_oy, (r - 1) * 2 + g1_oy)
                gr_d = ti.min(h_dst - 1, (r + 1) * 2 + g1_oy)
                gc_l = ti.max(g1_ox, (c - 1) * 2 + g1_ox)
                gc_r = ti.min(w_dst - 1, (c + 1) * 2 + g1_ox)
                if gr_d >= h_dst:
                    gr_d = gr1
                if gc_r >= w_dst:
                    gc_r = gc1
                grad_g = ti.abs(mosaic[gr1, gc_r] - mosaic[gr1, gc_l]) * 0.5 + ti.abs(mosaic[gr_d, gc1] - mosaic[gr_u, gc1]) * 0.5
                sig_edge = ti.max(1e-5, 4.0 * sigma_luma)
                sig_diff = ti.max(1e-5, 5.0 * sigma_luma)
                diff_g = g1 - g2
                e1 = grad_g / sig_edge
                e2 = diff_g / sig_diff
                flat_conf = ti.exp(-(e1 * e1))
                amp_conf = ti.exp(-(e2 * e2))
                delta = 0.5 * diff_g * flat_conf * amp_conf
            corr_buf[r, c] = delta

    @ti.kernel
    def deep_fusion_green_eq_apply_kernel(
        mosaic: ti.types.ndarray(ndim=2),
        corr_buf: ti.types.ndarray(ndim=2),
        h_dst: ti.i32,
        w_dst: ti.i32,
        h_plane: ti.i32,
        w_plane: ti.i32,
        g1_oy: ti.i32,
        g1_ox: ti.i32,
        g2_oy: ti.i32,
        g2_ox: ti.i32,
    ):
        """Apply Green1/Green2 equilibration delta deterministically without read-write races."""
        for r, c in ti.ndrange(h_plane, w_plane):
            delta = corr_buf[r, c]
            if delta != 0.0:
                gr1 = r * 2 + g1_oy
                gc1 = c * 2 + g1_ox
                gr2 = r * 2 + g2_oy
                gc2 = c * 2 + g2_ox
                if gr1 < h_dst and gc1 < w_dst and gr2 < h_dst and gc2 < w_dst:
                    mosaic[gr1, gc1] = mosaic[gr1, gc1] - delta
                    mosaic[gr2, gc2] = mosaic[gr2, gc2] + delta


# ==============================================================================
# Runtime AOT Wrapper (uses taichi.aot_engine without modifying engine.py)
# ==============================================================================

def _target_id_for_arch(arch: str) -> str:
    a = str(arch or "cpu").lower()
    defaults = {
        "cpu": "cpu_x86_64_windows" if os.name == "nt" else "cpu_x86_64_linux",
        "cuda": "cuda_x86_64_windows_nvidia" if os.name == "nt" else "cuda_arm64_linux_nvidia",
        "vulkan": "vulkan_x86_64_windows" if os.name == "nt" else "vulkan_x86_64_linux",
        # [DISABLED non-stable backend] "opengl": "opengl_x86_64_windows" if os.name == "nt" else "opengl_x86_64_linux",
        # [DISABLED non-stable backend] "directx": "directx_x86_64_windows",
    }
    return defaults.get(a, f"{a}_x86_64_windows")


def resolve_deep_fusion_tcm(engine: Any) -> Path:
    """Resolve the compiled deep_analisis_fusion TCM for the active engine backend."""
    return _resolve_tcm_for_module(engine, "deep_analisis_fusion")


def _resolve_tcm_for_module(engine: Any, module_prefix: str) -> Path:
    """Resolve a compiled ``<module_prefix>_<target>.tcm`` for the active engine backend."""
    arch = str(getattr(engine, "arch", "cpu")).lower()
    target_id = _target_id_for_arch(arch)
    tcm_name = f"{module_prefix}_{target_id}.tcm"
    base = Path(__file__).resolve().parents[1]  # taichi_vision/taichi_algorithm
    candidates = [
        base / "aot_tcm" / target_id / tcm_name,
        base / "aot_tcm" / tcm_name,
        base / "bundles" / target_id / "tcm" / tcm_name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"TCM '{module_prefix}' not found for backend '{arch}' ({tcm_name}). "
        f"Searched: {[str(c) for c in candidates]}"
    )


def estimate_luma_sigma_on_engine(ref_luma_gpu: Any, engine: Any) -> float:
    """Estimate physical Bayer-luma noise sigma directly on ``engine`` from ``ref_luma_gpu``."""
    h, w = int(ref_luma_gpu.shape[0]), int(ref_luma_gpu.shape[1])
    if h < 8 or w < 8:
        return 0.005
    try:
        tcm_path = _resolve_tcm_for_module(engine, "estimate_noise")
        mod = engine.load(tcm_path)
        num_bx = max(1, w // 8)
        num_by = max(1, h // 8)
        block_mad_buf = engine.allocate((num_bx * num_by,), dtype=np.float32)
        try:
            mod.run(
                "estimate_noise_gray",
                src=ref_luma_gpu,
                block_mad_out=block_mad_buf,
                h=h,
                w=w,
                num_blocks_x=num_bx,
                num_blocks_y=num_by,
            )
            mads = np.asarray(block_mad_buf.to_numpy(), dtype=np.float32).copy()
        finally:
            try:
                block_mad_buf.destroy(force=True)
            except Exception:
                pass
        keep = min(len(mads), max(4, len(mads) // 3))
        mads.partition(keep - 1)
        mads[:keep].sort()
        best_mad = float(np.median(mads[:keep]))
        return float(np.clip(best_mad * 8.20, 1e-4, 0.25))
    except Exception:
        return 0.005


def normalize_deep_fusion_config(
    neighbor_grid: str = "3x3",
    block_size: str | int = "4x4",
    nlm_strength: float = 0.60,
    skip_threshold: float = 0.08,
) -> tuple[int, int, float, float, float]:
    """Normalize user parameters -> (n_neighbors, block_size_int, h_scale, nlm_strength, skip_thr)."""
    grid_key = str(neighbor_grid or "3x3").strip().lower()
    n_neighbors = NEIGHBOR_GRID_COUNTS.get(grid_key, 8)

    if isinstance(block_size, (int, np.integer)):
        bs_int = int(block_size)
        if bs_int not in (2, 4, 8):
            bs_int = 4
    else:
        bs_key = str(block_size or "4x4").strip().lower()
        bs_int = BLOCK_SIZE_VALUES.get(bs_key, 4)

    strength = float(np.clip(float(nlm_strength), 0.10, 1.00))
    h_scale = float(1.05 + 0.35 * strength)
    skip_thr = float(np.clip(float(skip_threshold), 0.01, 0.50))
    return n_neighbors, bs_int, h_scale, strength, skip_thr


class DeepAnalisisFusionWorkspace:
    """Reusable GPU workspace for Zero-Grid Sliding 4-Channel Deep Analysis Fusion."""

    def __init__(
        self,
        engine: Any,
        h_plane: int,
        w_plane: int,
        n_neighbors: int,
        block_size: int,
    ) -> None:
        self.engine = engine
        self.h_plane = int(h_plane)
        self.w_plane = int(w_plane)
        self.n_neighbors = int(n_neighbors)
        self.block_size = int(block_size)
        self.rad = int(PATCH_RADIUS_MAP.get(self.block_size, 2))

        shape = (self.h_plane, self.w_plane)
        self.ref_planes = tuple(engine.allocate(shape, dtype=np.float32) for _ in range(4))
        self.ref_luma = engine.allocate(shape, dtype=np.float32)
        self.ones_weight = engine.allocate(shape, dtype=np.float32)
        self.sup_luma = engine.allocate(shape, dtype=np.float32)
        self.plane_weight = engine.allocate(shape, dtype=np.float32)
        self.aligned_planes = tuple(engine.allocate(shape, dtype=np.float32) for _ in range(4))
        self.d2_buf = engine.allocate(shape, dtype=np.float32)
        self.mse_tmp = engine.allocate(shape, dtype=np.float32)
        self.acc_planes = tuple(engine.allocate(shape, dtype=np.float32) for _ in range(4))
        self.acc_w = engine.allocate(shape, dtype=np.float32)
        self.ref_prepared = False
        self.ref_accumulated = False
        self.sigma_luma: Optional[float] = None

    def matches(self, engine: Any, h_plane: int, w_plane: int, n_neighbors: int, block_size: int) -> bool:
        return (
            self.engine is engine
            and self.h_plane == int(h_plane)
            and self.w_plane == int(w_plane)
            and self.n_neighbors == int(n_neighbors)
            and self.block_size == int(block_size)
        )


def _run_sliding_neighbors_and_flush(
    mod: Any,
    workspace: DeepAnalisisFusionWorkspace,
    *,
    sup_planes: Tuple[Any, Any, Any, Any],
    sup_luma: Any,
    plane_weight: Any,
    final_cfa_sum: Any,
    final_cfa_weight: Any,
    h_dst: int,
    w_dst: int,
    phase_y: int,
    phase_x: int,
    sigma_luma: float,
    h_scale: float,
    nlm_strength: float,
) -> None:
    sig = float(max(1e-5, sigma_luma))
    nf = float(2.0 * sig * sig)
    h_val = float(max(1e-5, float(h_scale) * sig))
    inv_h2 = float(1.0 / max(1e-10, h_val * h_val))
    rp0, rp1, rp2, rp3 = workspace.ref_planes
    ap0, ap1, ap2, ap3 = sup_planes
    acc0, acc1, acc2, acc3 = workspace.acc_planes

    for dy, dx in NEIGHBOR_OFFSETS_12[: workspace.n_neighbors]:
        mod.run(
            "deep_fusion_pair_diff2",
            rp0=rp0,
            rp1=rp1,
            rp2=rp2,
            rp3=rp3,
            ref_luma=workspace.ref_luma,
            ap0=ap0,
            ap1=ap1,
            ap2=ap2,
            ap3=ap3,
            sup_luma=sup_luma,
            d2_buf=workspace.d2_buf,
            h_plane=workspace.h_plane,
            w_plane=workspace.w_plane,
            dy=int(dy),
            dx=int(dx),
        )
        mod.run(
            "deep_fusion_box_h",
            d2_buf=workspace.d2_buf,
            mse_tmp=workspace.mse_tmp,
            h_plane=workspace.h_plane,
            w_plane=workspace.w_plane,
            rad=workspace.rad,
        )
        mod.run(
            "deep_fusion_box_v_accum",
            mse_tmp=workspace.mse_tmp,
            plane_weight=plane_weight,
            ap0=ap0,
            ap1=ap1,
            ap2=ap2,
            ap3=ap3,
            acc0=acc0,
            acc1=acc1,
            acc2=acc2,
            acc3=acc3,
            acc_w=workspace.acc_w,
            h_plane=workspace.h_plane,
            w_plane=workspace.w_plane,
            dy=int(dy),
            dx=int(dx),
            rad=workspace.rad,
            noise_floor_2s2=nf,
            inv_h2=inv_h2,
            nlm_strength=float(nlm_strength),
        )

    mod.run(
        "deep_fusion_flush_accum_cfa",
        acc0=acc0,
        acc1=acc1,
        acc2=acc2,
        acc3=acc3,
        acc_w=workspace.acc_w,
        final_cfa_sum=final_cfa_sum,
        final_cfa_weight=final_cfa_weight,
        h_dst=h_dst,
        w_dst=w_dst,
        h_plane=workspace.h_plane,
        w_plane=workspace.w_plane,
        phase_y=phase_y,
        phase_x=phase_x,
    )


def prepare_reference_deep_fusion(
    ref_planes: Tuple[Any, Any, Any, Any],
    workspace: DeepAnalisisFusionWorkspace,
    *,
    final_cfa_sum: Any = None,
    final_cfa_weight: Any = None,
    full_shape: Optional[Tuple[int, int]] = None,
    phase_origin: Tuple[int, int] = (0, 0),
    sigma_luma: float = 0.005,
    h_scale: float = 1.26,
    nlm_strength: float = 0.60,
    skip_thr: float = 0.08,
    accumulate_ref_neighbors: bool = True,
) -> None:
    """Prepare reference 4 Bayer planes + luma and optionally accumulate reference self-neighbors."""
    del skip_thr
    engine = workspace.engine
    mod = engine.load(resolve_deep_fusion_tcm(engine))

    rp0, rp1, rp2, rp3 = workspace.ref_planes
    acc0, acc1, acc2, acc3 = workspace.acc_planes
    mod.run(
        "deep_fusion_prepare_ref",
        p0=ref_planes[0],
        p1=ref_planes[1],
        p2=ref_planes[2],
        p3=ref_planes[3],
        rp0=rp0,
        rp1=rp1,
        rp2=rp2,
        rp3=rp3,
        ref_luma=workspace.ref_luma,
        ones_weight=workspace.ones_weight,
        acc0=acc0,
        acc1=acc1,
        acc2=acc2,
        acc3=acc3,
        acc_w=workspace.acc_w,
        h_plane=workspace.h_plane,
        w_plane=workspace.w_plane,
    )
    workspace.ref_prepared = True

    resolved_sigma = float(sigma_luma) if float(sigma_luma) > 0.0 else 0.0
    if resolved_sigma <= 0.0:
        resolved_sigma = estimate_luma_sigma_on_engine(workspace.ref_luma, engine)
    workspace.sigma_luma = float(max(1e-5, resolved_sigma))
    print(f"[Deep Analysis Fusion] Physical Bayer-luma sigma={workspace.sigma_luma:.6f}")

    if accumulate_ref_neighbors and final_cfa_sum is not None and final_cfa_weight is not None and full_shape is not None:
        h_dst, w_dst = int(full_shape[0]), int(full_shape[1])
        phase_y, phase_x = int(phase_origin[0]) & 1, int(phase_origin[1]) & 1
        _run_sliding_neighbors_and_flush(
            mod,
            workspace,
            sup_planes=workspace.ref_planes,
            sup_luma=workspace.ref_luma,
            plane_weight=workspace.ones_weight,
            final_cfa_sum=final_cfa_sum,
            final_cfa_weight=final_cfa_weight,
            h_dst=h_dst,
            w_dst=w_dst,
            phase_y=phase_y,
            phase_x=phase_x,
            sigma_luma=workspace.sigma_luma,
            h_scale=float(h_scale),
            nlm_strength=float(nlm_strength),
        )
        workspace.ref_accumulated = True


def accumulate_deep_fusion_cfa(
    support_planes: Tuple[Any, Any, Any, Any],
    weight_map_work: Any,
    final_cfa_sum: Any,
    final_cfa_weight: Any,
    workspace: DeepAnalisisFusionWorkspace,
    *,
    transform: Any,
    full_shape: Tuple[int, int],
    phase_origin: Tuple[int, int] = (0, 0),
    sigma_luma: float = 0.005,
    h_scale: float = 1.26,
    nlm_strength: float = 0.60,
    skip_thr: float = 0.08,
) -> None:
    """Execute zero-grid sliding 4-channel Deep Analysis NLM accumulation for one aligned support frame."""
    del skip_thr
    engine = workspace.engine
    mod = engine.load(resolve_deep_fusion_tcm(engine))

    h_dst, w_dst = int(full_shape[0]), int(full_shape[1])
    h_work, w_work = int(weight_map_work.shape[0]), int(weight_map_work.shape[1])
    phase_y, phase_x = int(phase_origin[0]) & 1, int(phase_origin[1]) & 1

    ap0, ap1, ap2, ap3 = workspace.aligned_planes
    acc0, acc1, acc2, acc3 = workspace.acc_planes

    if isinstance(transform, np.ndarray) and transform.ndim == 2 and transform.shape == (3, 3):
        inv_h = np.linalg.inv(np.asarray(transform, dtype=np.float64)).astype(np.float32)
        mod.run(
            "deep_fusion_warp_homog_planes",
            p0=support_planes[0],
            p1=support_planes[1],
            p2=support_planes[2],
            p3=support_planes[3],
            weight_map_work=weight_map_work,
            ap0=ap0,
            ap1=ap1,
            ap2=ap2,
            ap3=ap3,
            sup_luma=workspace.sup_luma,
            plane_weight=workspace.plane_weight,
            acc0=acc0,
            acc1=acc1,
            acc2=acc2,
            acc3=acc3,
            acc_w=workspace.acc_w,
            final_cfa_sum=final_cfa_sum,
            final_cfa_weight=final_cfa_weight,
            h_dst=h_dst,
            w_dst=w_dst,
            h_work=h_work,
            w_work=w_work,
            h_plane=workspace.h_plane,
            w_plane=workspace.w_plane,
            phase_y=phase_y,
            phase_x=phase_x,
            m00=float(inv_h[0, 0]),
            m01=float(inv_h[0, 1]),
            m02=float(inv_h[0, 2]),
            m10=float(inv_h[1, 0]),
            m11=float(inv_h[1, 1]),
            m12=float(inv_h[1, 2]),
            m20=float(inv_h[2, 0]),
            m21=float(inv_h[2, 1]),
            m22=float(inv_h[2, 2]),
        )
    else:
        h_flow, w_flow = int(transform.shape[0]), int(transform.shape[1])
        scale_x = float(w_dst) / float(max(1, w_flow))
        scale_y = float(h_dst) / float(max(1, h_flow))
        mod.run(
            "deep_fusion_warp_flow_planes",
            p0=support_planes[0],
            p1=support_planes[1],
            p2=support_planes[2],
            p3=support_planes[3],
            flow_work=transform,
            weight_map_work=weight_map_work,
            ap0=ap0,
            ap1=ap1,
            ap2=ap2,
            ap3=ap3,
            sup_luma=workspace.sup_luma,
            plane_weight=workspace.plane_weight,
            acc0=acc0,
            acc1=acc1,
            acc2=acc2,
            acc3=acc3,
            acc_w=workspace.acc_w,
            final_cfa_sum=final_cfa_sum,
            final_cfa_weight=final_cfa_weight,
            h_dst=h_dst,
            w_dst=w_dst,
            h_flow=h_flow,
            w_flow=w_flow,
            h_work=h_work,
            w_work=w_work,
            h_plane=workspace.h_plane,
            w_plane=workspace.w_plane,
            scale_x=scale_x,
            scale_y=scale_y,
            phase_y=phase_y,
            phase_x=phase_x,
        )

    resolved_sigma = float(sigma_luma) if float(sigma_luma) > 0.0 else 0.0
    if resolved_sigma <= 0.0:
        if workspace.sigma_luma is None:
            workspace.sigma_luma = estimate_luma_sigma_on_engine(workspace.ref_luma, engine)
        resolved_sigma = float(workspace.sigma_luma)

    _run_sliding_neighbors_and_flush(
        mod,
        workspace,
        sup_planes=workspace.aligned_planes,
        sup_luma=workspace.sup_luma,
        plane_weight=workspace.plane_weight,
        final_cfa_sum=final_cfa_sum,
        final_cfa_weight=final_cfa_weight,
        h_dst=h_dst,
        w_dst=w_dst,
        phase_y=phase_y,
        phase_x=phase_x,
        sigma_luma=resolved_sigma,
        h_scale=float(h_scale),
        nlm_strength=float(nlm_strength),
    )


def apply_deep_fusion_green_equilibration(
    mosaic_gpu: Any,
    workspace: DeepAnalisisFusionWorkspace,
    *,
    cfa_pattern: Tuple[int, int, int, int],
    phase_origin: Tuple[int, int] = (0, 0),
    sigma_luma: Optional[float] = None,
) -> None:
    """Apply flat-region-only Green1/Green2 equilibration on finalized CFA mosaic to prevent AMaZE maze."""
    if mosaic_gpu is None or workspace is None or not workspace.ref_prepared:
        return
    codes = tuple(int(v) for v in cfa_pattern)
    green_coords: list[tuple[int, int]] = []
    py0, px0 = int(phase_origin[0]) & 1, int(phase_origin[1]) & 1
    for idx, code in enumerate(codes):
        if code in (1, 3):
            ry, rx = divmod(idx, 2)
            oy = (ry - py0) & 1
            ox = (rx - px0) & 1
            green_coords.append((oy, ox))
    if len(green_coords) != 2:
        return
    (g1_oy, g1_ox), (g2_oy, g2_ox) = green_coords

    sig = (
        float(sigma_luma)
        if sigma_luma is not None and float(sigma_luma) > 0.0
        else float(workspace.sigma_luma or 0.005)
    )
    h_dst, w_dst = int(mosaic_gpu.shape[0]), int(mosaic_gpu.shape[1])
    engine = workspace.engine
    mod = engine.load(resolve_deep_fusion_tcm(engine))

    mod.run(
        "deep_fusion_green_eq_calc",
        mosaic=mosaic_gpu,
        corr_buf=workspace.d2_buf,
        h_dst=h_dst,
        w_dst=w_dst,
        h_plane=workspace.h_plane,
        w_plane=workspace.w_plane,
        g1_oy=int(g1_oy),
        g1_ox=int(g1_ox),
        g2_oy=int(g2_oy),
        g2_ox=int(g2_ox),
        sigma_luma=float(max(1e-5, sig)),
    )
    mod.run(
        "deep_fusion_green_eq_apply",
        mosaic=mosaic_gpu,
        corr_buf=workspace.d2_buf,
        h_dst=h_dst,
        w_dst=w_dst,
        h_plane=workspace.h_plane,
        w_plane=workspace.w_plane,
        g1_oy=int(g1_oy),
        g1_ox=int(g1_ox),
        g2_oy=int(g2_oy),
        g2_ox=int(g2_ox),
    )
