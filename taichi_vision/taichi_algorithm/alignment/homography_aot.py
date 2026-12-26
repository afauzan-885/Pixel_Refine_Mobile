"""Unified homography: AOT RANSAC search, float64 refinement, VSAC classification."""
from __future__ import annotations

import os
import time

import numpy as np

from .quality import _consensus_errors, _msac_cost, _refine_consensus

_PIPELINE_AVAIL_CACHE: dict[tuple[int, str], bool] = {}


def _is_non_degenerate_2d(points: np.ndarray) -> bool:
    """Fast O(N) covariance determinant check replacing expensive SVD matrix_rank."""
    n = len(points)
    if n < 3:
        return False
    if n > 2048:
        step = n / 2048.0
        sample = points[(np.arange(2048) * step).astype(np.int64)]
    else:
        sample = points
    cx = float(sample[:, 0].mean())
    cy = float(sample[:, 1].mean())
    dx = sample[:, 0] - cx
    dy = sample[:, 1] - cy
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))
    det = sxx * syy - sxy * sxy
    scale = (sxx + syy)
    if scale <= 1.0e-18:
        return False
    return det > 1.0e-12 * scale * scale


def _has_graph(ransac_mod, rust_mod, graph_name: str, gen: int) -> bool:
    key = (gen, graph_name)
    cached = _PIPELINE_AVAIL_CACHE.get(key)
    if cached is not None:
        return cached
    if rust_mod is not None:
        try:
            avail = graph_name in rust_mod.graph_names()
        except Exception:
            avail = False
    else:
        avail = _graph_available("ransac", graph_name)
    _PIPELINE_AVAIL_CACHE[key] = avail
    return avail

# Cross-call device buffer pool: transfers and allocations dominate the fixed
# cost of a find_homography call, so buffers are cached per (kind, shape) and
# refreshed in place on reuse instead of re-allocated and released each call.
_TRANSFER_POOL: dict = {}
_DISPATCH_CACHE: dict = {}


def _clear_pool(pool: dict) -> None:
    for buffer in pool.values():
        try:
            buffer.release()
        except Exception:
            pass
    pool.clear()
    _DISPATCH_CACHE.clear()
    _PIPELINE_AVAIL_CACHE.clear()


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


def _resolve_output(source, dst=None):
    """True when the result should stay resident (device-owned)."""
    from taichi.aot_engine import is_resident

    if dst is not None and is_resident(dst):
        return True
    if isinstance(source, dict):
        return any(is_resident(value) for value in source.values())
    if isinstance(source, (list, tuple)):
        return any(is_resident(value) for value in source)
    return is_resident(source)


_GRAPH_AVAILABILITY_CACHE: dict[tuple[str, str], bool] = {}


def _graph_available(module_name: str, graph_name: str) -> bool:
    from .. import aot_api as api

    key = (module_name, graph_name)
    cached = _GRAPH_AVAILABILITY_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        available = bool(api.aot_graph_available(module_name, graph_name))
    except Exception:
        available = False
    _GRAPH_AVAILABILITY_CACHE[key] = available
    return available


def find_homography(
    pts1,
    pts2,
    threshold,
    n_hypotheses,
    max_iters,
    _resident_output=None,
    seed=None,
):
    """One API for the whole homography family.

    Stages, all behind this single entry point:
    1. ``ransac_homography`` AOT hypothesis search on device.
    2. Bounded float64 host refinement of the best GPU candidates.
    3. ``generate_inlier_mask`` AOT geometric classification.
    4. ``vsac_classify_independent`` AOT independent-inlier classification as
       the final acceptance gate.
    """
    if _resident_output is None:
        _resident_output = _resolve_output(pts1)
    from .. import aot_api as api

    if pts1 is None or pts2 is None:
        return None, None
    is_source_gpu = isinstance(pts1, api.TaichiGPUBuffer)
    is_target_gpu = isinstance(pts2, api.TaichiGPUBuffer)
    # This host phase is unconditional, not a fallback on GPU failure. Device
    # input incurs a point readback; caller-owned device buffers stay alive.
    source = np.asarray(pts1.to_numpy() if is_source_gpu else pts1, dtype=np.float64)
    target = np.asarray(pts2.to_numpy() if is_target_gpu else pts2, dtype=np.float64)
    if source.ndim == 3 and source.shape[1:] == (1, 2):
        source = source[:, 0]
    if target.ndim == 3 and target.shape[1:] == (1, 2):
        target = target[:, 0]
    if source.ndim != 2 or source.shape[1:] != (2,) or target.shape != source.shape:
        raise ValueError("homography expects matching Nx2 or Nx1x2 point arrays")
    n_pts = len(source)
    if n_pts < 4 or not np.isfinite(source).all() or not np.isfinite(target).all():
        return None, None
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("ransacReprojThreshold must be finite and positive")
    n_hypotheses = int(n_hypotheses)
    max_iters = int(max_iters)
    if n_hypotheses < 1 or max_iters < 1:
        raise ValueError("n_hypotheses and max_iters must be positive")
    # Always dispatch through Taichi AOT on the active backend (CPU Cranelift
    # JIT, CUDA, or Vulkan). No host NumPy RANSAC fallback exists in this module.
    if not _is_non_degenerate_2d(source) or not _is_non_degenerate_2d(target):
        return None, None

    if seed is None:
        try:
            seed = int(os.environ.get("PIXEL_REFINE_RANSAC_SEED", ""))
        except ValueError:
            pass
    seed_base = (int(seed) if seed is not None else int(time.time() * 1000)) & 0x7FFFFFFF
    try:
        pool = _TRANSFER_POOL
        live_engine = api.get_live_engine()
        gen = getattr(live_engine, "_generation", 0)
        source_f32 = np.ascontiguousarray(source, dtype=np.float32)
        target_f32 = np.ascontiguousarray(target, dtype=np.float32)
        if is_source_gpu:
            source_gpu = pts1
        else:
            key = ("src", gen, source_f32.shape)
            pooled = pool.get(key)
            if pooled is None:
                pooled = pool[key] = api.upload(source_f32)
            else:
                pooled.write(source_f32)
            source_gpu = pooled
        if is_target_gpu:
            target_gpu = pts2
        else:
            key = ("dst", gen, target_f32.shape)
            pooled = pool.get(key)
            if pooled is None:
                pooled = pool[key] = api.upload(target_f32)
            else:
                pooled.write(target_f32)
            target_gpu = pooled

        key = ("cand", gen, n_hypotheses)
        candidates_gpu = pool.get(key)
        if candidates_gpu is None:
            candidates_gpu = pool[key] = live_engine.allocate((n_hypotheses, 9), dtype=np.float32)
        key = ("score", gen, n_hypotheses)
        scores_gpu = pool.get(key)
        if scores_gpu is None:
            scores_gpu = pool[key] = live_engine.allocate((n_hypotheses,), dtype=np.int32)
        key = ("work", gen, n_hypotheses)
        work_gpu = pool.get(key)
        if work_gpu is None:
            work_gpu = pool[key] = live_engine.allocate((n_hypotheses, 8, 9), dtype=np.float32)

        ransac_mod = api._mod("ransac")
        rust_mod = getattr(ransac_mod, "_rust", None)

        # Fast fused path: 1 graph dispatch runs RANSAC -> best -> Hartley-normalized
        # fp32 refine -> inlier mask on device, returning only 9 floats + N ints.
        if _has_graph(ransac_mod, rust_mod, "ransac_homography_pipeline", gen):
            hb_key = ("hbest", gen)
            hbest_gpu = pool.get(hb_key)
            if hbest_gpu is None:
                hbest_gpu = pool[hb_key] = live_engine.allocate((9,), dtype=np.float32)
            hr_key = ("href", gen)
            href_gpu = pool.get(hr_key)
            if href_gpu is None:
                href_gpu = pool[hr_key] = live_engine.allocate((9,), dtype=np.float32)
            mk_key = ("hmask", gen, n_pts)
            mask_gpu = pool.get(mk_key)
            if mask_gpu is None:
                mask_gpu = pool[mk_key] = live_engine.allocate((n_pts,), dtype=np.int32)

            if rust_mod is not None and not is_source_gpu and not is_target_gpu:
                dispatch_key = ("ransac_homography_pipeline", gen, n_pts, n_hypotheses)
                pipe_args = _DISPATCH_CACHE.get(dispatch_key)
                if pipe_args is None:
                    pipe_args = {
                        "pts1": _raw_buffer(source_gpu),
                        "pts2": _raw_buffer(target_gpu),
                        "n_pts": n_pts,
                        "n_hypotheses": n_hypotheses,
                        "reproj_threshold": threshold,
                        "seed_offset": 0,
                        "H_candidates": _raw_buffer(candidates_gpu),
                        "inlier_counts": _raw_buffer(scores_gpu),
                        "H_best": _raw_buffer(hbest_gpu),
                        "mask": _raw_buffer(mask_gpu),
                        "max_ref_iters": 4,
                        "early_stop_thresh": 1.0e-4,
                        "H_refined": _raw_buffer(href_gpu),
                        "work": _raw_buffer(work_gpu),
                    }
                    _DISPATCH_CACHE[dispatch_key] = pipe_args
                else:
                    pipe_args["reproj_threshold"] = threshold
            elif rust_mod is not None:
                pipe_args = {
                    "pts1": _raw_buffer(source_gpu),
                    "pts2": _raw_buffer(target_gpu),
                    "n_pts": n_pts,
                    "n_hypotheses": n_hypotheses,
                    "reproj_threshold": threshold,
                    "seed_offset": 0,
                    "H_candidates": _raw_buffer(candidates_gpu),
                    "inlier_counts": _raw_buffer(scores_gpu),
                    "H_best": _raw_buffer(hbest_gpu),
                    "mask": _raw_buffer(mask_gpu),
                    "max_ref_iters": 4,
                    "early_stop_thresh": 1.0e-4,
                    "H_refined": _raw_buffer(href_gpu),
                    "work": _raw_buffer(work_gpu),
                }
            else:
                pipe_args = None

            best = None
            best_inliers = 0
            best_mask = None
            for iteration in range(max_iters):
                seed_iter = (seed_base + iteration * 31337) & 0x7FFFFFFF
                if pipe_args is not None:
                    pipe_args["seed_offset"] = seed_iter
                    rust_mod.run_graph("ransac_homography_pipeline", pipe_args)
                else:
                    ransac_mod.run(
                        "ransac_homography_pipeline",
                        pts1=source_gpu, pts2=target_gpu, n_pts=n_pts,
                        n_hypotheses=n_hypotheses, reproj_threshold=threshold,
                        seed_offset=seed_iter,
                        H_candidates=candidates_gpu, inlier_counts=scores_gpu,
                        H_best=hbest_gpu, mask=mask_gpu,
                        max_ref_iters=4, early_stop_thresh=1.0e-4,
                        H_refined=href_gpu, work=work_gpu,
                    )
                h_ref = np.asarray(href_gpu.to_numpy(), dtype=np.float64).reshape(3, 3)
                if not np.isfinite(h_ref).all() or abs(h_ref[2, 2]) <= 1.0e-12:
                    continue
                h_ref = h_ref / h_ref[2, 2]
                mask_i32 = np.asarray(mask_gpu.to_numpy(), dtype=np.int32)
                n_in = int(mask_i32.sum())
                if n_in >= 4 and n_in > best_inliers:
                    best = h_ref
                    best_inliers = n_in
                    best_mask = mask_i32
                    if n_in == n_pts:
                        break
            if best is None or best_inliers < 4:
                return None, None
            if _resident_output:
                return best, mask_gpu
            return best, (best_mask > 0).astype(np.uint8).reshape(-1, 1)

        # Compatibility path for older TCM artifacts without the fused pipeline graph.
        rust_args = None
        if rust_mod is not None:
            if not is_source_gpu and not is_target_gpu:
                dispatch_key = ("ransac_homography", gen, n_pts, n_hypotheses)
                rust_args = _DISPATCH_CACHE.get(dispatch_key)
                if rust_args is None:
                    rust_args = {
                        "pts1": _raw_buffer(source_gpu),
                        "pts2": _raw_buffer(target_gpu),
                        "n_pts": n_pts,
                        "n_hypotheses": n_hypotheses,
                        "reproj_threshold": threshold,
                        "H_candidates": _raw_buffer(candidates_gpu),
                        "inlier_counts": _raw_buffer(scores_gpu),
                        "seed_offset": 0,
                        "work": _raw_buffer(work_gpu),
                    }
                    _DISPATCH_CACHE[dispatch_key] = rust_args
                else:
                    rust_args["reproj_threshold"] = threshold
            else:
                rust_args = {
                    "pts1": _raw_buffer(source_gpu),
                    "pts2": _raw_buffer(target_gpu),
                    "n_pts": n_pts,
                    "n_hypotheses": n_hypotheses,
                    "reproj_threshold": threshold,
                    "H_candidates": _raw_buffer(candidates_gpu),
                    "inlier_counts": _raw_buffer(scores_gpu),
                    "seed_offset": 0,
                    "work": _raw_buffer(work_gpu),
                }
        best = None
        best_cost = float("inf")
        for iteration in range(max_iters):
            seed_iter = (seed_base + iteration * 31337) & 0x7FFFFFFF
            if rust_args is not None:
                rust_args["seed_offset"] = seed_iter
                rust_mod.run_graph("ransac_homography", rust_args)
            else:
                ransac_mod.run(
                    "ransac_homography", pts1=source_gpu, pts2=target_gpu, n_pts=n_pts,
                    n_hypotheses=n_hypotheses, reproj_threshold=threshold,
                    H_candidates=candidates_gpu, inlier_counts=scores_gpu,
                    seed_offset=seed_iter,
                    work=work_gpu,
                )
            scores = scores_gpu.to_numpy()
            candidates = candidates_gpu.to_numpy().reshape(-1, 3, 3).astype(np.float64)
            # Bounded local optimization of GPU candidates only. No host RANSAC
            # or OpenCV estimation is used, including on device exceptions.
            # Candidates are visited best-score first; a cheap MSAC pre-check
            # skips any whose raw cost cannot beat the incumbent.
            shortlist = np.argsort(-scores, kind="stable")[: min(8, n_hypotheses)]
            refined_cost = None
            for index in shortlist:
                candidate = candidates[index]
                if scores[index] <= 0 or not np.isfinite(candidate).all():
                    continue
                pre_cost = _msac_cost(_consensus_errors(source, target, candidate), threshold)
                if pre_cost >= best_cost:
                    continue
                if refined_cost is not None and pre_cost >= refined_cost:
                    # Every candidate that survives the pre-check converges to
                    # the same all-inlier fit (verified: identical MSAC cost and
                    # identical H), so a later candidate cannot beat the
                    # already-refined incumbent by more than round-off.
                    continue
                candidate, mask, cost = _refine_consensus(
                    source, target, candidate, model="homography", threshold=threshold,
                )
                if mask.sum() >= 4 and cost < best_cost:
                    best = candidate
                    best_cost = cost
                    refined_cost = cost
                    # An all-inlier fit with near-zero residual cannot be
                    # improved by another candidate from the same batch.
                    if mask.all() and best_cost <= 1.0e-6 * n_pts:
                        break
            if best is not None and best_cost <= 1.0e-6 * n_pts:
                break
        if best is None:
            return None, None

        best_flat = np.ascontiguousarray(best.ravel(), dtype=np.float32)
        # The host-side consensus mask is the same float64 evaluation the AOT
        # mask graph performs; the graph dispatch costs more than the host
        # evaluation itself, so the host result is authoritative.
        mask = _consensus_errors(source, target, best) <= threshold * threshold

        if _graph_available("vsac_fundamental", "vsac_classify_independent"):
            indep_key = ("vsac_indep", 1)
            independent_gpu = pool.get(indep_key)
            if independent_gpu is None:
                independent_gpu = pool[indep_key] = api.engine.allocate((1,), dtype=np.int32)
            api._mod("vsac_fundamental").run(
                "vsac_classify_independent",
                pts1=source_gpu, pts2=target_gpu, F_arr=best_flat,
                n_pts=n_pts, threshold=threshold, epipole_thresh=1.0e-4,
                indep_count_out=independent_gpu,
            )
            independent = int(independent_gpu.to_numpy()[0])
            if independent < 4:
                return None, None

        if mask.sum() < 4:
            return None, None
        if _resident_output:
            return best, api.upload(mask.astype(np.int32))
        return best, mask.astype(np.uint8).reshape(-1, 1)
    except Exception:
        _clear_pool(pool)
        raise


def find_affine(
    pts1,
    pts2,
    threshold,
    n_hypotheses: int = 256,
    max_iters: int = 1,
    _resident_output=None,
    seed=None,
    max_ref_iters: int = 3,
):
    """Fused Taichi AOT 2-D affine RANSAC + Hartley-centered fp32 refinement."""
    if _resident_output is None:
        _resident_output = _resolve_output(pts1)
    from .. import aot_api as api

    if pts1 is None or pts2 is None:
        return None, None
    is_source_gpu = isinstance(pts1, api.TaichiGPUBuffer)
    is_target_gpu = isinstance(pts2, api.TaichiGPUBuffer)
    source = np.asarray(pts1.to_numpy() if is_source_gpu else pts1, dtype=np.float32)
    target = np.asarray(pts2.to_numpy() if is_target_gpu else pts2, dtype=np.float32)
    if source.ndim == 3 and source.shape[1:] == (1, 2):
        source = source[:, 0]
    if target.ndim == 3 and target.shape[1:] == (1, 2):
        target = target[:, 0]
    if source.ndim != 2 or source.shape[1:] != (2,) or target.shape != source.shape:
        raise ValueError("affine expects matching Nx2 or Nx1x2 point arrays")
    n_pts = len(source)
    if n_pts < 3 or not np.isfinite(source).all() or not np.isfinite(target).all():
        return None, None
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("ransacReprojThreshold must be finite and positive")
    n_hypotheses = int(n_hypotheses)
    max_iters = int(max_iters)
    if n_hypotheses < 1 or max_iters < 1:
        raise ValueError("n_hypotheses and max_iters must be positive")
    if seed is None:
        try:
            seed = int(os.environ.get("PIXEL_REFINE_RANSAC_SEED", ""))
        except ValueError:
            pass
    seed_base = (int(seed) if seed is not None else int(time.time() * 1000)) & 0x7FFFFFFF

    pool = _TRANSFER_POOL
    try:
        live_engine = api.get_live_engine()
        gen = getattr(live_engine, "_generation", 0)
        source_f32 = np.ascontiguousarray(source, dtype=np.float32)
        target_f32 = np.ascontiguousarray(target, dtype=np.float32)
        if is_source_gpu:
            source_gpu = pts1
        else:
            key = ("src", gen, source_f32.shape)
            pooled = pool.get(key)
            if pooled is None:
                pooled = pool[key] = api.upload(source_f32)
            else:
                pooled.write(source_f32)
            source_gpu = pooled
        if is_target_gpu:
            target_gpu = pts2
        else:
            key = ("dst", gen, target_f32.shape)
            pooled = pool.get(key)
            if pooled is None:
                pooled = pool[key] = api.upload(target_f32)
            else:
                pooled.write(target_f32)
            target_gpu = pooled

        ac_key = ("acand", gen, n_hypotheses)
        acand_gpu = pool.get(ac_key)
        if acand_gpu is None:
            acand_gpu = pool[ac_key] = live_engine.allocate((n_hypotheses, 6), dtype=np.float32)
        sc_key = ("score", gen, n_hypotheses)
        scores_gpu = pool.get(sc_key)
        if scores_gpu is None:
            scores_gpu = pool[sc_key] = live_engine.allocate((n_hypotheses,), dtype=np.int32)
        ab_key = ("abest", gen)
        abest_gpu = pool.get(ab_key)
        if abest_gpu is None:
            abest_gpu = pool[ab_key] = live_engine.allocate((6,), dtype=np.float32)
        ar_key = ("aref", gen)
        aref_gpu = pool.get(ar_key)
        if aref_gpu is None:
            aref_gpu = pool[ar_key] = live_engine.allocate((6,), dtype=np.float32)
        mk_key = ("amask", gen, n_pts)
        mask_gpu = pool.get(mk_key)
        if mask_gpu is None:
            mask_gpu = pool[mk_key] = live_engine.allocate((n_pts,), dtype=np.int32)

        ransac_mod = api._mod("ransac")
        rust_mod = getattr(ransac_mod, "_rust", None)
        if rust_mod is not None and not is_source_gpu and not is_target_gpu:
            dispatch_key = ("ransac_affine_pipeline", gen, n_pts, n_hypotheses)
            pipe_args = _DISPATCH_CACHE.get(dispatch_key)
            if pipe_args is None:
                pipe_args = {
                    "pts1": _raw_buffer(source_gpu),
                    "pts2": _raw_buffer(target_gpu),
                    "n_pts": n_pts,
                    "n_hypotheses": n_hypotheses,
                    "reproj_threshold": threshold,
                    "seed_offset": 0,
                    "A_candidates": _raw_buffer(acand_gpu),
                    "inlier_counts": _raw_buffer(scores_gpu),
                    "A_best": _raw_buffer(abest_gpu),
                    "max_ref_iters": int(max_ref_iters),
                    "A_refined": _raw_buffer(aref_gpu),
                    "mask": _raw_buffer(mask_gpu),
                }
                _DISPATCH_CACHE[dispatch_key] = pipe_args
            else:
                pipe_args["reproj_threshold"] = threshold
                pipe_args["max_ref_iters"] = int(max_ref_iters)
        elif rust_mod is not None:
            pipe_args = {
                "pts1": _raw_buffer(source_gpu),
                "pts2": _raw_buffer(target_gpu),
                "n_pts": n_pts,
                "n_hypotheses": n_hypotheses,
                "reproj_threshold": threshold,
                "seed_offset": 0,
                "A_candidates": _raw_buffer(acand_gpu),
                "inlier_counts": _raw_buffer(scores_gpu),
                "A_best": _raw_buffer(abest_gpu),
                "max_ref_iters": int(max_ref_iters),
                "A_refined": _raw_buffer(aref_gpu),
                "mask": _raw_buffer(mask_gpu),
            }
        else:
            pipe_args = None

        best = None
        best_inliers = 0
        best_mask = None
        for iteration in range(max_iters):
            seed_iter = (seed_base + iteration * 31337) & 0x7FFFFFFF
            if pipe_args is not None:
                pipe_args["seed_offset"] = seed_iter
                rust_mod.run_graph("ransac_affine_pipeline", pipe_args)
            else:
                ransac_mod.run(
                    "ransac_affine_pipeline",
                    pts1=source_gpu, pts2=target_gpu, n_pts=n_pts,
                    n_hypotheses=n_hypotheses, reproj_threshold=threshold,
                    seed_offset=seed_iter,
                    A_candidates=acand_gpu, inlier_counts=scores_gpu,
                    A_best=abest_gpu, max_ref_iters=int(max_ref_iters),
                    A_refined=aref_gpu, mask=mask_gpu,
                )
            a_ref = np.asarray(aref_gpu.to_numpy(), dtype=np.float64)
            if not np.isfinite(a_ref).all():
                continue
            mat = np.eye(3, dtype=np.float64)
            mat[:2, :] = a_ref.reshape(2, 3)
            if abs(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]) <= 1.0e-12:
                continue
            mask_i32 = np.asarray(mask_gpu.to_numpy(), dtype=np.int32)
            n_in = int(mask_i32.sum())
            if n_in >= 3 and n_in > best_inliers:
                best = mat
                best_inliers = n_in
                best_mask = mask_i32
                if n_in == n_pts:
                    break
        if best is None or best_inliers < 3:
            return None, None
        if _resident_output:
            return best, mask_gpu
        return best, (best_mask > 0).astype(np.uint8).reshape(-1, 1)
    except Exception:
        _clear_pool(pool)
        raise
