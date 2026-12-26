"""Taichi AOT runtime wrapper for the full star_matching pipeline.

Optimized paths:
- Zero-copy host array binding on CPU (avoids 33 MB 4K frame memcpy per call).
- Unrolled branchless radius-3 separable Gaussian with fused threshold list
  (`sm_gauss_r3_thresh_f32` + `sm_filter_maxima_f32`).
- Cached triangle index combinations per star count + raw buffer handoff
  (`build_triangles_raw_taichi` -> `match_and_vote_raw_taichi`) avoiding
  2000+ Python dataclass pack/unpack round-trips on the hot path.
- 2-D CSR spatial grid hash matching + atomic voting
  (`sm_match_and_vote_grid_f32`).
"""

from __future__ import annotations

from itertools import accumulate
import math

import numpy as np

from ...alignment.star_matching.config import StarMatchConfig
from ...alignment.star_matching.result import StarKey
from ...alignment.star_matching.triangles import TriangleSignature

_SM_POOL: dict = {}
_COMBO_CACHE: dict[int, np.ndarray] = {}


def _raw_buffer(buf):
    dev = getattr(buf, "_device_array", None)
    if dev is not None:
        return dev
    host = getattr(buf, "_host_cache", None)
    if host is None:
        host = np.array(buf._readback(), dtype=buf.dtype, copy=True)
        buf._host_cache = host
    buf._rust_written = True
    return host


def _get_buf(pool, eng, gen, key, shape, dtype):
    full_key = (key, gen, shape, dtype)
    buf = pool.get(full_key)
    if buf is None:
        buf = pool[full_key] = eng.allocate(shape, dtype=dtype)
    return buf


def _upload_pooled(pool, api, gen, key, arr):
    full_key = (key, gen, arr.shape, arr.dtype)
    buf = pool.get(full_key)
    if buf is None:
        buf = pool[full_key] = api.upload(arr)
    else:
        buf.write(arr)
    return buf


def _get_combos(n_stars: int) -> np.ndarray:
    cached = _COMBO_CACHE.get(n_stars)
    if cached is not None:
        return cached
    combos_list = [
        (a, b, c)
        for a in range(n_stars - 2)
        for b in range(a + 1, n_stars - 1)
        for c in range(b + 1, n_stars)
    ]
    arr = np.array(combos_list, dtype=np.int32)
    _COMBO_CACHE[n_stars] = arr
    return arr


def _run_graph(sm_mod, rust_mod, graph_name, args_dict):
    if rust_mod is not None:
        rust_mod.run_graph(graph_name, args_dict)
    else:
        sm_mod.run(graph_name, **args_dict)


def _median_sorted(values: list[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    mid = n // 2
    if n & 1:
        return values[mid]
    return 0.5 * (values[mid - 1] + values[mid])


def _robust_stats_from_samples(samples: list[float]) -> tuple[float, float]:
    n = len(samples)
    if n == 0:
        return 0.0, 1.0e-7
    sorted_vals = sorted(samples)
    med = _median_sorted(sorted_vals)
    devs = sorted(abs(v - med) for v in sorted_vals)
    mad = _median_sorted(devs)
    sigma = 1.4826 * mad
    if not math.isfinite(sigma) or sigma <= 0.0:
        mean = sum(sorted_vals) / n
        var = sum((v - mean) * (v - mean) for v in sorted_vals) / n
        sigma = math.sqrt(max(var, 0.0))
    return med, max(sigma, 1.1920929e-7)


def _gaussian_kernel_f32(sigma: float) -> tuple[np.ndarray, int]:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float32), 0
    radius = max(int(round(3.0 * sigma)), 0)
    if radius == 0:
        return np.array([1.0], dtype=np.float32), 0
    inv_2s2 = -0.5 / (sigma * sigma)
    vals = [math.exp(k * k * inv_2s2) for k in range(-radius, radius + 1)]
    total = sum(vals)
    return np.array([v / total for v in vals], dtype=np.float32), radius


def detect_stars_taichi(
    image: np.ndarray,
    config: StarMatchConfig,
    saturation_level_override: float | None = None,
) -> list[StarKey]:
    """Detect stars using pure Taichi AOT kernels (no NumPy/cv2/scipy compute)."""
    from .. import aot_api as api

    arr = image
    if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(f"image is too small: shape {arr.shape}")
    if arr.dtype != np.float32 or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float32)

    h, w = int(arr.shape[0]), int(arr.shape[1])
    pool = _SM_POOL
    eng = api.get_live_engine()
    gen = getattr(eng, "_generation", 0)
    sm_mod = api._mod("star_matching")
    rust_mod = getattr(sm_mod, "_rust", None)
    is_cpu_rust = rust_mod is not None and str(eng.arch).lower() in ("cpu", "x64")

    # Zero-copy host ndarray binding on CPU avoids copying a 33 MB 4K frame.
    if is_cpu_rust:
        img_raw = arr
    else:
        img_buf = _upload_pooled(pool, api, gen, "img", arr)
        img_raw = _raw_buffer(img_buf) if rust_mod is not None else img_buf

    row_max_buf = _get_buf(pool, eng, gen, "row_max", (h,), np.float32)
    row_bad_buf = _get_buf(pool, eng, gen, "row_bad", (h,), np.int32)

    kernel_arr, radius = _gaussian_kernel_f32(float(config.smoothing_sigma))
    if is_cpu_rust:
        kern_raw = kernel_arr
    else:
        kern_buf = _upload_pooled(pool, api, gen, "kern", kernel_arr)
        kern_raw = _raw_buffer(kern_buf) if rust_mod is not None else kern_buf

    # 1. Strided background subsampling FIRST so threshold is ready for fused smoothing.
    step_y = max(h // 64, 1)
    step_x = max(w // 64, 1)
    n_sy = (h + step_y - 1) // step_y
    n_sx = (w + step_x - 1) // step_x
    n_samp = n_sy * n_sx
    samp_buf = _get_buf(pool, eng, gen, "samples", (n_samp,), np.float32)
    _run_graph(
        sm_mod,
        rust_mod,
        "sm_subsample_stats_f32",
        {
            "image": img_raw,
            "h": h,
            "w": w,
            "step_y": step_y,
            "step_x": step_x,
            "n_samples_y": n_sy,
            "n_samples_x": n_sx,
            "out_samples": _raw_buffer(samp_buf) if rust_mod is not None else samp_buf,
        },
    )
    background, noise_sigma = _robust_stats_from_samples(samp_buf.to_numpy().tolist())
    threshold = float(background + float(config.detection_sigma) * noise_sigma)

    sep = max(int(round(float(config.peak_min_separation))), 1)
    margin = int(config.border_margin)
    max_cands = max(int(config.max_stars) * 40, 4096)
    cand_rows_buf = _get_buf(pool, eng, gen, "cand_rows", (max_cands,), np.int32)
    cand_cols_buf = _get_buf(pool, eng, gen, "cand_cols", (max_cands,), np.int32)
    cand_vals_buf = _get_buf(pool, eng, gen, "cand_vals", (max_cands,), np.float32)
    cand_cnt_buf = _upload_pooled(pool, api, gen, "cand_cnt", np.zeros((1,), dtype=np.int32))

    rmax_raw = _raw_buffer(row_max_buf) if rust_mod is not None else row_max_buf
    rbad_raw = _raw_buffer(row_bad_buf) if rust_mod is not None else row_bad_buf
    cr_raw = _raw_buffer(cand_rows_buf) if rust_mod is not None else cand_rows_buf
    cc_raw = _raw_buffer(cand_cols_buf) if rust_mod is not None else cand_cols_buf
    cv_raw = _raw_buffer(cand_vals_buf) if rust_mod is not None else cand_vals_buf
    cnt_raw = _raw_buffer(cand_cnt_buf) if rust_mod is not None else cand_cnt_buf

    # 2. Smoothing + finiteness/max scan + threshold/local-max candidate extraction.
    if radius == 3 and h >= 7 and w >= 7:
        n_tiles = (w + 63) // 64
        tile_above_buf = _get_buf(pool, eng, gen, "tile_above", (h, n_tiles), np.int32)
        tab_raw = _raw_buffer(tile_above_buf) if rust_mod is not None else tile_above_buf

        _run_graph(
            sm_mod,
            rust_mod,
            "sm_gauss_r3_tile_detect_f32",
            {
                "image": img_raw,
                "kernel": kern_raw,
                "img_h": h,
                "img_w": w,
                "n_tiles": n_tiles,
                "tile_above": tab_raw,
                "threshold": threshold,
                "sep": sep,
                "margin": margin,
                "max_cands": max_cands,
                "row_max": rmax_raw,
                "row_bad": rbad_raw,
                "cand_rows": cr_raw,
                "cand_cols": cc_raw,
                "cand_vals": cv_raw,
                "cand_count": cnt_raw,
            },
        )
        bad_flags = row_bad_buf.to_numpy().tolist()
        if any(bad_flags):
            for ry, is_bad in enumerate(bad_flags):
                if is_bad:
                    row_vals = arr[ry].tolist()
                    if any(not math.isfinite(v) for v in row_vals):
                        raise ValueError("image contains non-finite values (NaN or Inf)")
        sat_level = (
            float(saturation_level_override)
            if saturation_level_override is not None
            else float(max(row_max_buf.to_numpy().tolist()))
        )
    else:
        vert_buf = _get_buf(pool, eng, gen, "vert", (h, w), np.float32)
        smooth_buf = _get_buf(pool, eng, gen, "smooth", (h, w), np.float32)
        vert_raw = _raw_buffer(vert_buf) if rust_mod is not None else vert_buf
        smooth_raw = _raw_buffer(smooth_buf) if rust_mod is not None else smooth_buf
        _run_graph(
            sm_mod,
            rust_mod,
            "sm_gauss_smooth_f32",
            {
                "image": img_raw,
                "kernel": kern_raw,
                "radius": radius,
                "h": h,
                "w": w,
                "out_vert": vert_raw,
                "row_max": rmax_raw,
                "row_bad": rbad_raw,
                "out_smooth": smooth_raw,
            },
        )
        if any(row_bad_buf.to_numpy().tolist()):
            raise ValueError("image contains non-finite values (NaN or Inf)")
        sat_level = (
            float(saturation_level_override)
            if saturation_level_override is not None
            else float(max(row_max_buf.to_numpy().tolist()))
        )
        _run_graph(
            sm_mod,
            rust_mod,
            "sm_detect_candidates_f32",
            {
                "smooth": smooth_raw,
                "h": h,
                "w": w,
                "threshold": threshold,
                "sep": sep,
                "margin": margin,
                "max_cands": max_cands,
                "cand_rows": cr_raw,
                "cand_cols": cc_raw,
                "cand_vals": cv_raw,
                "cand_count": cnt_raw,
            },
        )

    n_found = min(int(cand_cnt_buf.to_numpy()[0]), max_cands)
    if n_found <= 0:
        return []

    rows_list = cand_rows_buf.to_numpy()[:n_found].tolist()
    cols_list = cand_cols_buf.to_numpy()[:n_found].tolist()
    vals_list = cand_vals_buf.to_numpy()[:n_found].tolist()
    order = sorted(range(n_found), key=lambda idx: (-vals_list[idx], rows_list[idx], cols_list[idx]))
    work_limit = max(int(config.max_stars) * 20, 2000)
    order = order[:work_limit]
    n_meas = len(order)

    meas_rows_arr = np.array([rows_list[i] for i in order], dtype=np.int32)
    meas_cols_arr = np.array([cols_list[i] for i in order], dtype=np.int32)
    if is_cpu_rust:
        mr_raw = meas_rows_arr
        mc_raw = meas_cols_arr
    else:
        mr_raw = _raw_buffer(_upload_pooled(pool, api, gen, "meas_rows", meas_rows_arr))
        mc_raw = _raw_buffer(_upload_pooled(pool, api, gen, "meas_cols", meas_cols_arr))
    feat_buf = _get_buf(pool, eng, gen, "star_feat", (n_meas, 5), np.float32)
    valid_buf = _get_buf(pool, eng, gen, "star_valid", (n_meas,), np.int32)

    # 3. Parallel sub-pixel centroid, FWHM, roundness, and saturation filtering.
    _run_graph(
        sm_mod,
        rust_mod,
        "sm_measure_stars_f32",
        {
            "image": img_raw,
            "cand_rows": mr_raw,
            "cand_cols": mc_raw,
            "n_cands": n_meas,
            "h": h,
            "w": w,
            "background": float(background),
            "win": int(config.centroid_radius),
            "sat_level": sat_level,
            "max_sat_frac": float(config.max_saturated_fraction),
            "min_fwhm": float(config.min_fwhm_px),
            "max_fwhm": float(config.max_fwhm_px),
            "min_roundness": float(config.min_roundness),
            "out_features": _raw_buffer(feat_buf) if rust_mod is not None else feat_buf,
            "out_valid": _raw_buffer(valid_buf) if rust_mod is not None else valid_buf,
        },
    )

    valid_list = valid_buf.to_numpy().tolist()
    feat_list = feat_buf.to_numpy().tolist()

    stars: list[StarKey] = []
    exclusion_sq = (0.75 * max(float(config.peak_min_separation), 1.0)) ** 2
    for i in range(n_meas):
        if valid_list[i] != 1:
            continue
        cx, cy, flux, fwhm, roundness = feat_list[i]
        if flux <= 0.0 or not math.isfinite(cx) or not math.isfinite(cy):
            continue
        duplicate = False
        for accepted in stars:
            dx = accepted.x - cx
            dy = accepted.y - cy
            if dx * dx + dy * dy < exclusion_sq:
                duplicate = True
                break
        if duplicate:
            continue
        stars.append(
            StarKey(
                x=float(cx),
                y=float(cy),
                flux=float(flux),
                fwhm=float(fwhm),
                roundness=float(roundness),
            )
        )

    stars.sort(key=lambda s: (-s.flux, s.y, s.x))
    return stars[: int(config.max_stars)]


def build_triangles_raw_taichi(
    stars: list[StarKey] | tuple[StarKey, ...],
    config: StarMatchConfig,
    slot_tag: str = "src",
) -> dict | None:
    """Build canonical triangle descriptors returning raw pooled arrays (no dataclass packing)."""
    count = len(stars)
    if count < 3:
        return None
    from .. import aot_api as api

    combos = _get_combos(count)
    n_combos = int(combos.shape[0])
    if n_combos == 0:
        return None

    star_xy = np.array([(s.x, s.y) for s in stars], dtype=np.float32)

    pool = _SM_POOL
    eng = api.get_live_engine()
    gen = getattr(eng, "_generation", 0)
    sm_mod = api._mod("star_matching")
    rust_mod = getattr(sm_mod, "_rust", None)
    is_cpu_rust = rust_mod is not None and str(eng.arch).lower() in ("cpu", "x64")

    if is_cpu_rust:
        xy_raw = star_xy
        cb_raw = combos
    else:
        xy_raw = _raw_buffer(_upload_pooled(pool, api, gen, f"tri_xy_{slot_tag}", star_xy))
        cb_raw = _raw_buffer(_upload_pooled(pool, api, gen, f"tri_cb_{slot_tag}", combos))

    ratios_buf = _get_buf(pool, eng, gen, f"tri_ratios_{slot_tag}", (n_combos, 4), np.float32)
    side_buf = _get_buf(pool, eng, gen, f"tri_side_{slot_tag}", (n_combos,), np.float32)
    chir_buf = _get_buf(pool, eng, gen, f"tri_chir_{slot_tag}", (n_combos,), np.int32)
    verts_buf = _get_buf(pool, eng, gen, f"tri_verts_{slot_tag}", (n_combos, 3), np.int32)
    cnt_buf = _upload_pooled(pool, api, gen, f"tri_cnt_{slot_tag}", np.zeros((1,), dtype=np.int32))

    _run_graph(
        sm_mod,
        rust_mod,
        "sm_build_triangles_f32",
        {
            "star_xy": xy_raw,
            "combos": cb_raw,
            "n_combos": n_combos,
            "min_side_px": float(config.min_side_px),
            "min_side_ratio": float(config.min_side_ratio),
            "max_tris": n_combos,
            "out_ratios": _raw_buffer(ratios_buf) if rust_mod is not None else ratios_buf,
            "out_side": _raw_buffer(side_buf) if rust_mod is not None else side_buf,
            "out_chir": _raw_buffer(chir_buf) if rust_mod is not None else chir_buf,
            "out_verts": _raw_buffer(verts_buf) if rust_mod is not None else verts_buf,
            "out_count": _raw_buffer(cnt_buf) if rust_mod is not None else cnt_buf,
        },
    )

    n_valid = min(int(cnt_buf.to_numpy()[0]), n_combos)
    if n_valid <= 0:
        return None

    max_tris = int(config.max_triangles)
    if n_valid > max_tris:
        # Deterministic cap keeping largest ratio_c, then largest longest_side, then vertices.
        ratios_np = ratios_buf.to_numpy()
        sides_np = side_buf.to_numpy()
        chirs_np = chir_buf.to_numpy()
        verts_np = verts_buf.to_numpy()
        idx_sorted = sorted(
            range(n_valid),
            key=lambda i: (-float(ratios_np[i, 1]), -float(sides_np[i]), int(verts_np[i, 0]), int(verts_np[i, 1]), int(verts_np[i, 2])),
        )[:max_tris]
        sel_r = np.ascontiguousarray(ratios_np[idx_sorted], dtype=np.float32)
        sel_s = np.ascontiguousarray(sides_np[idx_sorted], dtype=np.float32)
        sel_c = np.ascontiguousarray(chirs_np[idx_sorted], dtype=np.int32)
        sel_v = np.ascontiguousarray(verts_np[idx_sorted], dtype=np.int32)
        ratios_buf = _upload_pooled(pool, api, gen, f"tri_sr_{slot_tag}", sel_r)
        side_buf = _upload_pooled(pool, api, gen, f"tri_ss_{slot_tag}", sel_s)
        chir_buf = _upload_pooled(pool, api, gen, f"tri_sc_{slot_tag}", sel_c)
        verts_buf = _upload_pooled(pool, api, gen, f"tri_sv_{slot_tag}", sel_v)
        n_valid = max_tris

    return {
        "ratios": ratios_buf,
        "side": side_buf,
        "chir": chir_buf,
        "verts": verts_buf,
        "n_tris": n_valid,
        "n_stars": count,
    }


def build_triangles_taichi(
    stars: list[StarKey] | tuple[StarKey, ...],
    config: StarMatchConfig,
) -> list[TriangleSignature]:
    """Build canonical-chirality triangle descriptors as Python dataclass list."""
    raw = build_triangles_raw_taichi(stars, config, slot_tag="pub")
    if raw is None:
        return []
    n_valid = raw["n_tris"]
    ratios_list = raw["ratios"].to_numpy()[:n_valid].tolist()
    sides_list = raw["side"].to_numpy()[:n_valid].tolist()
    chirs_list = raw["chir"].to_numpy()[:n_valid].tolist()
    verts_list = raw["verts"].to_numpy()[:n_valid].tolist()
    return [
        TriangleSignature(
            ratio_b=float(ratios_list[i][0]),
            ratio_c=float(ratios_list[i][1]),
            longest_angle=float(math.atan2(ratios_list[i][3], ratios_list[i][2])),
            chirality=int(chirs_list[i]),
            vertices=(int(verts_list[i][0]), int(verts_list[i][1]), int(verts_list[i][2])),
            longest_side=float(sides_list[i]),
        )
        for i in range(n_valid)
    ]


def match_and_vote_raw_taichi(
    src_raw: dict | None,
    dst_raw: dict | None,
    config: StarMatchConfig,
) -> np.ndarray:
    """Exact CSR 2-D spatial grid matching + atomic voting directly on raw triangle buffers."""
    if src_raw is None or dst_raw is None:
        return np.zeros((0, 2), dtype=np.int64)
    n_src = int(src_raw["n_tris"])
    n_dst = int(dst_raw["n_tris"])
    if n_src <= 0 or n_dst <= 0:
        return np.zeros((0, 2), dtype=np.int64)
    n_src_stars = int(src_raw["n_stars"])
    n_dst_stars = int(dst_raw["n_stars"])
    max_cands = int(config.max_candidates_per_triangle)
    tolerance = float(config.triangle_ratio_tolerance)

    # Choose cell >= tolerance so a 3x3 cell neighborhood is 100% exact.
    if tolerance <= 0.01:
        grid_n = 100
    else:
        grid_n = min(max(int(math.floor(1.0 / tolerance)), 2), 100)
    inv_cell = float(grid_n)
    if tolerance > 1.0 / inv_cell:
        inv_cell = 1.0 / tolerance
    n_cells = grid_n * grid_n

    from .. import aot_api as api

    pool = _SM_POOL
    eng = api.get_live_engine()
    gen = getattr(eng, "_generation", 0)
    sm_mod = api._mod("star_matching")
    rust_mod = getattr(sm_mod, "_rust", None)

    cell_counts_buf = _get_buf(pool, eng, gen, "g_counts", (n_cells,), np.int32)
    dst_sorted_buf = _get_buf(pool, eng, gen, "g_sorted", (n_dst,), np.int32)
    cd_buf = _get_buf(pool, eng, gen, "m_cd", (n_src, max_cands), np.float32)
    ci_buf = _get_buf(pool, eng, gen, "m_ci", (n_src, max_cands), np.int32)
    votes_buf = _get_buf(pool, eng, gen, "m_votes", (n_src_stars, n_dst_stars), np.int32)

    def rb(b):
        return _raw_buffer(b) if rust_mod is not None else b

    # 1. Clear votes/counts and count dst triangles per grid cell on Taichi.
    _run_graph(
        sm_mod,
        rust_mod,
        "sm_grid_count_graph_i32",
        {
            "votes": rb(votes_buf),
            "n_rows": n_src_stars,
            "n_cols": n_dst_stars,
            "cell_counts": rb(cell_counts_buf),
            "n_cells": n_cells,
            "dst_ratios": rb(dst_raw["ratios"]),
            "n_dst": n_dst,
            "inv_cell": inv_cell,
            "grid_n": grid_n,
        },
    )

    # 2. Exact deterministic exclusive prefix sum (no NumPy).
    counts_list = cell_counts_buf.to_numpy().tolist()
    offsets_list = [0]
    offsets_list.extend(accumulate(counts_list))
    offsets_arr = np.array(offsets_list, dtype=np.int32)
    cursor_arr = np.array(offsets_list[:-1], dtype=np.int32)
    is_cpu_rust = rust_mod is not None and str(eng.arch).lower() in ("cpu", "x64")
    if is_cpu_rust:
        off_raw = offsets_arr
        cur_raw = cursor_arr
    else:
        off_raw = rb(_upload_pooled(pool, api, gen, "g_offsets", offsets_arr))
        cur_raw = rb(_upload_pooled(pool, api, gen, "g_cursor", cursor_arr))

    # 3. Scatter dst indices + exact 3x3 CSR grid match & atomic voting on Taichi.
    _run_graph(
        sm_mod,
        rust_mod,
        "sm_match_and_vote_grid_f32",
        {
            "dst_ratios": rb(dst_raw["ratios"]),
            "n_dst": n_dst,
            "inv_cell": inv_cell,
            "grid_n": grid_n,
            "cell_cursor": cur_raw,
            "dst_sorted": rb(dst_sorted_buf),
            "src_ratios": rb(src_raw["ratios"]),
            "src_side": rb(src_raw["side"]),
            "src_chir": rb(src_raw["chir"]),
            "src_verts": rb(src_raw["verts"]),
            "n_src": n_src,
            "dst_side": rb(dst_raw["side"]),
            "dst_chir": rb(dst_raw["chir"]),
            "dst_verts": rb(dst_raw["verts"]),
            "cell_offsets": off_raw,
            "tolerance": tolerance,
            "scale_min": float(config.scale_min),
            "scale_max": float(config.scale_max),
            "allow_mirror": 1 if config.allow_mirror else 0,
            "max_cands": max_cands,
            "cand_dist": rb(cd_buf),
            "cand_idx": rb(ci_buf),
            "votes": rb(votes_buf),
        },
    )

    votes_mat = votes_buf.to_numpy().tolist()
    min_votes = int(config.min_votes)
    pairs: list[tuple[int, int, int]] = []
    peak = 0
    for r in range(n_src_stars):
        row = votes_mat[r]
        for c in range(n_dst_stars):
            cnt = int(row[c])
            if cnt >= min_votes:
                pairs.append((cnt, r, c))
                if cnt > peak:
                    peak = cnt
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    threshold = max(min_votes, int(math.ceil(float(config.vote_ratio) * peak)))
    kept = [(cnt, r, c) for cnt, r, c in pairs if cnt >= threshold]
    kept.sort(key=lambda item: (-item[0], item[1], item[2]))
    kept = kept[: int(config.max_matches)]
    return np.array([(r, c) for _, r, c in kept], dtype=np.int64)


def match_and_vote_taichi(
    src_tris: list[TriangleSignature],
    dst_tris: list[TriangleSignature],
    config: StarMatchConfig,
) -> np.ndarray:
    """Match triangle signatures and vote star pairs via Taichi AOT CSR grid hash."""
    if not src_tris or not dst_tris:
        return np.zeros((0, 2), dtype=np.int64)
    from .. import aot_api as api

    pool = _SM_POOL
    eng = api.get_live_engine()
    gen = getattr(eng, "_generation", 0)

    def _pack(tris, tag):
        n_stars = max(max(t.vertices) for t in tris) + 1
        return {
            "ratios": _upload_pooled(pool, api, gen, f"p_r_{tag}", np.array([(t.ratio_b, t.ratio_c) for t in tris], dtype=np.float32)),
            "side": _upload_pooled(pool, api, gen, f"p_s_{tag}", np.array([t.longest_side for t in tris], dtype=np.float32)),
            "chir": _upload_pooled(pool, api, gen, f"p_c_{tag}", np.array([t.chirality for t in tris], dtype=np.int32)),
            "verts": _upload_pooled(pool, api, gen, f"p_v_{tag}", np.array([t.vertices for t in tris], dtype=np.int32)),
            "n_tris": len(tris),
            "n_stars": n_stars,
        }

    return match_and_vote_raw_taichi(_pack(src_tris, "s"), _pack(dst_tris, "d"), config)
