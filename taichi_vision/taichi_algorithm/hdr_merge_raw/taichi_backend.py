"""Taichi backend for RAW bracket fusion.

Response estimation and box-blur feathering stay in NumPy because both are
histogram/global operations.  The per-pixel stages (response lookup, source
selection, composition) run through Taichi kernels.  No CPU fallback: when
Taichi is unavailable, callers get ``RuntimeError``.
"""

from __future__ import annotations

import time
from typing import Optional, Sequence

import numpy as np

from . import kernels
from .frames import order_frames, plane_map, prepare_frames
from .masks import feather_weights
from .response import estimate_response_curves
from .types import RawFusionConfig, RawFusionReport, RawFusionResult


_INITIALIZED = False


def _ensure_taichi_init():
    """Initialize Taichi once on the fastest available device."""

    global _INITIALIZED
    if _INITIALIZED:
        return
    import taichi as ti

    for arch in (ti.cuda, ti.vulkan, ti.cpu):
        try:
            ti.init(arch=arch)
            _INITIALIZED = True
            return
        except Exception:
            continue
    raise RuntimeError("no Taichi backend could be initialized")


def hdr_merge_raw_taichi(
    frames: Sequence,
    saturation_masks: Optional[Sequence[np.ndarray]] = None,
    config: Optional[RawFusionConfig] = None,
) -> RawFusionResult:
    if not kernels._TI_AVAILABLE:
        raise RuntimeError("Taichi is required for backend='taichi' but is not installed")
    _ensure_taichi_init()
    cfg = config or RawFusionConfig()
    started = time.perf_counter()
    prepared = prepare_frames(frames, saturation_masks)
    order = order_frames(prepared, cfg.assume_ordered)
    curves, models, fallbacks = estimate_response_curves(prepared, order, cfg.response)

    height, width = prepared[0].raw.shape
    count = len(order)
    planes = plane_map(height, width, prepared[0].cfa_pattern, prepared[0].phase_origin)
    # One fused pass: response lookup + source selection + compose.  Feather
    # weights are precomputed on CPU (separable box blur on a (h, w, 2) array).
    points = curves[0][0].x_grid.size
    domain = float(curves[0][0].x_grid[-1])
    scale = (points - 1) / domain
    curve_y = np.ascontiguousarray(
        np.stack(
            [
                np.stack([row.y_grid.astype(np.float32) for row in curves[rank]], axis=0)
                for rank in range(count)
            ],
            axis=0,
        )
    )
    raws = np.ascontiguousarray(
        np.stack([prepared[i].raw for i in order], axis=0).astype(np.float32)
    )
    saturated = np.ascontiguousarray(
        np.stack([prepared[i].saturated for i in order], axis=0).astype(np.int32)
    )
    # Source selection runs on GPU from the already-stacked saturated masks.
    selected = kernels.select_source_stacked(saturated)
    weights = kernels.feather_weights_gpu(selected, count, int(cfg.feather_radius))
    fused = kernels.fused_pipeline(raws, planes, curve_y, scale, saturated, weights)

    sat_stack = saturated  # already (count, h, w) uint8
    all_sat = np.all(sat_stack, axis=0)
    if np.any(all_sat):
        fused = np.where(all_sat, prepared[order[count - 1]].raw, fused)

    elapsed = time.perf_counter() - started
    source_counts = [int(np.count_nonzero(selected == rank)) for rank in range(count)]
    report = RawFusionReport(
        frame_count=count,
        order=list(order),
        backend="taichi",
        source_counts=source_counts,
        unresolved_pixels=int(np.count_nonzero(all_sat)),
        response_models=models,
        fallbacks=fallbacks,
        elapsed_s=elapsed,
    )
    return RawFusionResult(
        mosaic=np.ascontiguousarray(fused, dtype=np.float32),
        saturation_mask=np.ascontiguousarray(all_sat, dtype=bool),
        source_map=np.ascontiguousarray(selected, dtype=np.int32),
        report=report,
    )


__all__ = ["hdr_merge_raw_taichi"]
