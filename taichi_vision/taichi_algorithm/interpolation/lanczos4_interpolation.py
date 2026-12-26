"""Lanczos4 resize kernels and host API.

Weights come from a host table, never from ``sin`` inside a kernel: the CPU
backend lowers trig to libm calls, which would dominate the inner loop exactly
like ``x**3`` did for bicubic.

Parity target is ``cv2.INTER_LANCZOS4`` (a=4, 8 taps), which uses a fixed-point
table, so the tolerance is looser than bicubic's.
"""

from __future__ import annotations

import os

import numpy as np

TAICHI_AVAILABLE = False
ti = None
tm = None

if os.environ.get("AOT_MODE", "1") == "0":
    try:
        import taichi as _ti
        import taichi.math as _tm

        ti = _ti
        tm = _tm
        TAICHI_AVAILABLE = True
    except ImportError:  # pragma: no cover - taichi is a hard dependency in-tree
        pass

LANCZOS_A = 4
LANCZOS_TAPS = 2 * LANCZOS_A


def lanczos_weights(distance):
    """Lanczos kernel weight for one tap at ``distance`` samples away.

    NumPy implementation used to build host tables; ``np.sinc(x)`` is
    ``sin(pi x)/(pi x)`` with ``sinc(0) == 1``.
    """
    distance = np.asarray(distance, dtype=np.float64)
    magnitude = np.abs(distance)
    weight = np.zeros_like(magnitude)
    inside = magnitude < LANCZOS_A
    safe = np.where(inside & (magnitude > 1e-12), magnitude, 1.0)
    weight[inside] = (
        LANCZOS_A * np.sin(np.pi * safe[inside]) * np.sin(np.pi * safe[inside] / LANCZOS_A)
        / (np.pi * np.pi * safe[inside] * safe[inside])
    )
    weight[magnitude <= 1e-12] = 1.0
    return weight


def build_taps(source_size, target_size):
    """Return (first_index, weights) arrays for one axis, clamped at the border.

    ``first_index[i]`` is the leftmost/topmost source sample for output index
    ``i``; ``weights[i]`` holds the 8 taps. Clamping is baked in here so the
    kernel never has to clamp.
    """
    scale = float(source_size) / float(target_size)
    centers = (np.arange(target_size, dtype=np.float64) + 0.5) * scale - 0.5
    # 8 taps must straddle the center: floor(center) - 3 .. floor(center) + 4.
    # Using -(A // 2) + 1 shifts the window and drops the outermost tap, which
    # makes the weights non-symmetric around the center (measured 1e-1 error).
    base = np.floor(centers).astype(np.int64) - (LANCZOS_A - 1)
    offsets = np.arange(LANCZOS_TAPS, dtype=np.float64)
    distances = centers[:, None] - (base[:, None] + offsets[None, :])
    weights = lanczos_weights(distances)
    total = weights.sum(axis=1, keepdims=True)
    total[total == 0.0] = 1.0
    weights = weights / total
    indices = np.clip(
        base[:, None] + offsets[None, :].astype(np.int64), 0, source_size - 1
    ).astype(np.int32)
    return indices, weights.astype(np.float32)


def _taps_into_fields(source_size, target_size):
    indices, weights = build_taps(source_size, target_size)
    index_field = ti.Field(ti.i32, (target_size, LANCZOS_TAPS))
    index_field.from_numpy(np.ascontiguousarray(indices))
    weight_field = ti.Field(ti.f32, (target_size, LANCZOS_TAPS))
    weight_field.from_numpy(np.ascontiguousarray(weights))
    return index_field, weight_field


if TAICHI_AVAILABLE:

    @ti.kernel
    def _lanczos_fused_3d(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        rows: ti.types.ndarray(dtype=ti.i32, ndim=2),
        cols: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wrows: ti.types.ndarray(dtype=ti.f32, ndim=2),
        wcols: ti.types.ndarray(dtype=ti.f32, ndim=2),
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ):
        """Single-pass Lanczos4 for downscales: reads the 64 taps directly.

        The separable form pays a full (h_src x w_dst) temporary pass even
        though only (h_dst x w_dst) pixels survive, so its cost per output
        pixel grows as the output shrinks. This form does all the work once
        per output pixel. No `sin` in the kernel: the tap tables are host
        built, as everywhere else in this module.
        """
        for r, c in ti.ndrange(h_dst, w_dst):
            val_r = 0.0
            val_g = 0.0
            val_b = 0.0
            for m in ti.static(range(LANCZOS_TAPS)):
                row = rows[r, m]
                row_weight = wrows[r, m]
                acc_r = 0.0
                acc_g = 0.0
                acc_b = 0.0
                for n in ti.static(range(LANCZOS_TAPS)):
                    weight = wcols[c, n]
                    xx = cols[c, n]
                    acc_r += src[row, xx, 0] * weight
                    acc_g += src[row, xx, 1] * weight
                    acc_b += src[row, xx, 2] * weight
                val_r += acc_r * row_weight
                val_g += acc_g * row_weight
                val_b += acc_b * row_weight
            dst[r, c, 0] = val_r
            dst[r, c, 1] = val_g
            dst[r, c, 2] = val_b

    @ti.kernel
    def _lanczos_fused_2d(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
        rows: ti.types.ndarray(dtype=ti.i32, ndim=2),
        cols: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wrows: ti.types.ndarray(dtype=ti.f32, ndim=2),
        wcols: ti.types.ndarray(dtype=ti.f32, ndim=2),
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ):
        for r, c in ti.ndrange(h_dst, w_dst):
            total = 0.0
            for m in ti.static(range(LANCZOS_TAPS)):
                row = rows[r, m]
                row_weight = wrows[r, m]
                acc = 0.0
                for n in ti.static(range(LANCZOS_TAPS)):
                    acc += src[row, cols[c, n]] * wcols[c, n]
                total += acc * row_weight
            dst[r, c] = total

    @ti.kernel
    def _lanczos_resize_2d(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
        rows: ti.types.ndarray(dtype=ti.i32, ndim=2),
        cols: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wrows: ti.types.ndarray(dtype=ti.f32, ndim=2),
        wcols: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            total = 0.0
            for m in ti.static(range(LANCZOS_TAPS)):
                row = rows[r, m]
                row_weight = wrows[r, m]
                acc = 0.0
                for n in ti.static(range(LANCZOS_TAPS)):
                    acc += src[row, cols[c, n]] * wcols[c, n]
                total += acc * row_weight
            dst[r, c] = total

    @ti.kernel
    def _lanczos_resize_3d(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        rows: ti.types.ndarray(dtype=ti.i32, ndim=2),
        cols: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wrows: ti.types.ndarray(dtype=ti.f32, ndim=2),
        wcols: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            val_r = 0.0
            val_g = 0.0
            val_b = 0.0
            for m in ti.static(range(LANCZOS_TAPS)):
                row = rows[r, m]
                row_weight = wrows[r, m]
                acc_r = 0.0
                acc_g = 0.0
                acc_b = 0.0
                for n in ti.static(range(LANCZOS_TAPS)):
                    weight = wcols[c, n]
                    xx = cols[c, n]
                    acc_r += src[row, xx, 0] * weight
                    acc_g += src[row, xx, 1] * weight
                    acc_b += src[row, xx, 2] * weight
                val_r += acc_r * row_weight
                val_g += acc_g * row_weight
                val_b += acc_b * row_weight
            dst[r, c, 0] = val_r
            dst[r, c, 1] = val_g
            dst[r, c, 2] = val_b


    @ti.kernel
    def _lanczos_h_2d(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=2),
        cols: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wcols: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Separable pass 1: horizontal only. 8 taps instead of 64 per pixel."""
        for r, c in ti.ndrange(src.shape[0], tmp.shape[1]):
            acc = 0.0
            for n in ti.static(range(LANCZOS_TAPS)):
                acc += src[r, cols[c, n]] * wcols[c, n]
            tmp[r, c] = acc

    @ti.kernel
    def _lanczos_v_2d(
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
        rows: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wrows: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Separable pass 2: vertical only."""
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            acc = 0.0
            for m in ti.static(range(LANCZOS_TAPS)):
                acc += tmp[rows[r, m], c] * wrows[r, m]
            dst[r, c] = acc

    @ti.kernel
    def _lanczos_h_3d(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=3),
        cols: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wcols: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for r, c in ti.ndrange(src.shape[0], tmp.shape[1]):
            acc_r = 0.0
            acc_g = 0.0
            acc_b = 0.0
            for n in ti.static(range(LANCZOS_TAPS)):
                weight = wcols[c, n]
                xx = cols[c, n]
                acc_r += src[r, xx, 0] * weight
                acc_g += src[r, xx, 1] * weight
                acc_b += src[r, xx, 2] * weight
            tmp[r, c, 0] = acc_r
            tmp[r, c, 1] = acc_g
            tmp[r, c, 2] = acc_b

    @ti.kernel
    def _lanczos_v_3d(
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        rows: ti.types.ndarray(dtype=ti.i32, ndim=2),
        wrows: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            acc_r = 0.0
            acc_g = 0.0
            acc_b = 0.0
            for m in ti.static(range(LANCZOS_TAPS)):
                row = rows[r, m]
                weight = wrows[r, m]
                acc_r += tmp[row, c, 0] * weight
                acc_g += tmp[row, c, 1] * weight
                acc_b += tmp[row, c, 2] * weight
            dst[r, c, 0] = acc_r
            dst[r, c, 1] = acc_g
            dst[r, c, 2] = acc_b

def lanczos4_resize(src, target_h: int, target_w: int, dst=None):
    """JIT entry point; routes to the AOT path when AOT mode is active."""
    if os.environ.get("AOT_MODE", "1") != "0":
        from taichi_vision.taichi_algorithm import aot_api as taichi_aot

        return taichi_aot.resize(
            src, (target_w, target_h), interpolation=taichi_aot.INTER_LANCZOS4, dst=dst
        )

    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    is_3d = src.ndim == 3
    h_src, w_src = src.shape[0], src.shape[1]
    out_shape = (target_h, target_w, 3) if is_3d else (target_h, target_w)
    out = np.empty(out_shape, dtype=np.float32) if dst is None else dst

    rows, wrows = _taps_into_fields(h_src, target_h)
    cols, wcols = _taps_into_fields(w_src, target_w)

    source = ti.Field(ti.f32, src.shape)
    source.from_numpy(np.ascontiguousarray(src, dtype=np.float32))
    target = ti.Field(ti.f32, out.shape)
    kernel = _lanczos_resize_3d if is_3d else _lanczos_resize_2d
    kernel(source, target, rows, cols, wrows, wcols)
    result = target.to_numpy()
    if dst is not None:
        dst[...] = result
        return dst
    return result
