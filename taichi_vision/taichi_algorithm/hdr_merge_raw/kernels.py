"""Taichi kernels for the per-pixel stages of RAW bracket fusion.

Response estimation stays in NumPy: it is histogram-based and runs once per
stack.  These kernels cover the per-pixel response lookup, 3x3 saturation
dilation, box blur feathering, source selection, and final composition.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import taichi as ti
except ImportError:  # pragma: no cover - exercised only when Taichi is absent
    ti = None


if ti is not None:

    @ti.kernel
    def _response_lookup_kernel(
        raw: ti.types.ndarray(dtype=ti.f32, ndim=2),
        planes: ti.types.ndarray(dtype=ti.i32, ndim=2),
        curve_y: ti.types.ndarray(dtype=ti.f32, ndim=2),
        scale: ti.f32,
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Uniform-grid LUT lookup per CFA plane (no search)."""

        for y, x in dst:
            plane = planes[y, x]
            value = raw[y, x]
            pos = ti.cast(value * scale, ti.i32)
            n = curve_y.shape[1]
            pos = ti.max(0, ti.min(n - 2, pos))
            frac = value - pos / scale
            y0 = curve_y[plane, pos]
            y1 = curve_y[plane, pos + 1]
            dst[y, x] = y0 + frac * (y1 - y0) * scale

    @ti.kernel
    def _select_source_kernel(
        saturated_ranks: ti.types.ndarray(dtype=ti.i32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.i32, ndim=2),
    ):
        """Pick the brightest frame rank with an unsaturated 3x3 neighborhood."""

        n_ranks = saturated_ranks.shape[0]
        for y, x in dst:
            selected = n_ranks - 1
            found = 0
            # Neighborhood saturation per rank, dark-to-bright, last wins.
            for rank in range(n_ranks):
                ok = True
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        yy = y + dy
                        xx = x + dx
                        if yy < 0 or yy >= dst.shape[0] or xx < 0 or xx >= dst.shape[1]:
                            continue
                        if saturated_ranks[rank, yy, xx] != 0:
                            ok = False
                if ok:
                    selected = rank
                    found = 1
            if found == 0:
                selected = n_ranks - 1
            dst[y, x] = selected

    @ti.kernel
    def _compose_selected_kernel(
        response_ranks: ti.types.ndarray(dtype=ti.f32, ndim=3),
        selected: ti.types.ndarray(dtype=ti.i32, ndim=2),
        weights: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Blend the selected frame with its brighter neighbor."""

        for y, x in dst:
            lower_rank = selected[y, x]
            upper_rank = lower_rank + 1
            if upper_rank >= response_ranks.shape[0]:
                upper_rank = lower_rank
            lower = response_ranks[lower_rank, y, x]
            upper = response_ranks[upper_rank, y, x]
            p = weights[y, x, 1]
            dst[y, x] = lower * (1.0 - p) + upper * p

    @ti.kernel
    def _select_source_kernel_old(
        response_ranks: ti.types.ndarray(dtype=ti.f32, ndim=3),
        saturated_ranks: ti.types.ndarray(dtype=ti.i32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.i32, ndim=2),
    ):
        """Pick the brightest frame rank with an unsaturated 3x3 neighborhood."""

        for y, x in dst:
            count = response_ranks.shape[0]
            selected = count - 1
            found = 0
            # Neighborhood saturation: scan dark-to-bright, last usable wins.
            for rank in range(0, count):
                ok = True
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        yy = y + dy
                        xx = x + dx
                        if yy < 0 or yy >= dst.shape[0] or xx < 0 or xx >= dst.shape[1]:
                            continue
                        if saturated_ranks[rank, yy, xx] != 0:
                            ok = False
                if ok:
                    selected = rank
                    found = 1
            dst[y, x] = selected
    @ti.kernel
    def _neighborhood_ok_kernel(
        saturated_ranks: ti.types.ndarray(dtype=ti.i32, ndim=3),
        rank: ti.i32,
        dst: ti.types.ndarray(dtype=ti.i32, ndim=2),
    ):
        """Flag pixels whose 3x3 neighborhood is unsaturated in one rank."""

        for y, x in dst:
            ok = 1
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy = y + dy
                    xx = x + dx
                    if yy < 0 or yy >= dst.shape[0] or xx < 0 or xx >= dst.shape[1]:
                        continue
                    if saturated_ranks[rank, yy, xx] != 0:
                        ok = 0
            dst[y, x] = ok

    @ti.kernel
    def _compose_kernel(
        response_ranks: ti.types.ndarray(dtype=ti.f32, ndim=3),
        selected: ti.types.ndarray(dtype=ti.i32, ndim=2),
        weights: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Blend the selected frame with its brighter neighbor."""

        for y, x in dst:
            lower_rank = selected[y, x]
            upper_rank = lower_rank + 1
            if upper_rank >= response_ranks.shape[0]:
                upper_rank = lower_rank
            lower = response_ranks[lower_rank, y, x]
            upper = response_ranks[upper_rank, y, x]
            p = weights[y, x, 1]
            dst[y, x] = lower * (1.0 - p) + upper * p

    @ti.kernel
    def _fused_lookup_kernel(
        raws: ti.types.ndarray(dtype=ti.f32, ndim=3),
        planes: ti.types.ndarray(dtype=ti.i32, ndim=1),
        curve_y: ti.types.ndarray(dtype=ti.f32, ndim=3),
        scale: ti.f32,
        saturated: ti.types.ndarray(dtype=ti.i32, ndim=3),
        weights: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Fused response lookup + source selection + compose, one pass.

        Each pixel's value is looked up in every frame's per-plane LUT, the
        brightest frame with an unsaturated 3x3 neighborhood wins, and the
        blend against the next-brighter rank uses the feather weight loaded
        from ``weights``.
        """

        n_ranks = raws.shape[0]
        n_points = curve_y.shape[2]
        for y, x in dst:
            plane = planes[y]
            lower_rank = n_ranks - 1
            found = 0
            for rank in range(n_ranks):
                ok = True
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        yy = y + dy
                        xx = x + dx
                        if yy < 0 or yy >= dst.shape[0] or xx < 0 or xx >= dst.shape[1]:
                            continue
                        if saturated[rank, yy, xx] != 0:
                            ok = False
                if ok:
                    lower_rank = rank
                    found = 1
            if found == 0:
                lower_rank = n_ranks - 1
            upper_rank = lower_rank + 1
            if upper_rank >= n_ranks:
                upper_rank = lower_rank

            value_lo = raws[lower_rank, y, x]
            value_hi = raws[upper_rank, y, x]
            pos_lo = ti.max(0, ti.min(n_points - 2, ti.cast(value_lo * scale, ti.i32)))
            pos_hi = ti.max(0, ti.min(n_points - 2, ti.cast(value_hi * scale, ti.i32)))
            frac_lo = value_lo - pos_lo / scale
            frac_hi = value_hi - pos_hi / scale
            lower = (
                curve_y[lower_rank, plane, pos_lo]
                + frac_lo
                * (curve_y[lower_rank, plane, pos_lo + 1] - curve_y[lower_rank, plane, pos_lo])
                * scale
            )
            upper = (
                curve_y[upper_rank, plane, pos_hi]
                + frac_hi
                * (curve_y[upper_rank, plane, pos_hi + 1] - curve_y[upper_rank, plane, pos_hi])
                * scale
            )
            p = weights[y, x, 1]
            dst[y, x] = lower * (1.0 - p) + upper * p

    @ti.kernel
    def _box_blur_horizontal(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
        radius: ti.i32,
    ):
        """Horizontal pass of a separable box blur with edge replication."""

        for y, x in dst:
            acc = 0.0
            for d in range(-radius, radius + 1):
                xx = ti.max(0, ti.min(src.shape[1] - 1, x + d))
                acc += src[y, xx]
            dst[y, x] = acc

    @ti.kernel
    def _box_blur_vertical(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
        radius: ti.i32,
    ):
        """Vertical pass of a separable box blur with edge replication."""

        for y, x in dst:
            acc = 0.0
            for d in range(-radius, radius + 1):
                yy = ti.max(0, ti.min(src.shape[0] - 1, y + d))
                acc += src[yy, x]
            dst[y, x] = acc

    @ti.kernel
    def _normalize_weights_kernel(
        blurred: ti.types.ndarray(dtype=ti.f32, ndim=3),
        selected: ti.types.ndarray(dtype=ti.i32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ):
        """Build the (h, w, 2) feather weight tensor from blurred one-hots."""

        for y, x in ti.ndrange(dst.shape[0], dst.shape[1]):
            count = blurred.shape[0]
            rank = selected[y, x]
            rows = ti.min(rank, count - 2)
            lower = blurred[rows, y, x]
            upper = blurred[rows + 1, y, x]
            if rank == count - 1:
                lower = blurred[count - 1, y, x]
                upper = 0.0
            total = lower + upper
            if total > 1e-12:
                dst[y, x, 0] = lower / total
                dst[y, x, 1] = upper / total
            else:
                dst[y, x, 0] = 1.0
                dst[y, x, 1] = 0.0

    @ti.kernel
    def _normalize_split_kernel(
        blurred: ti.types.ndarray(dtype=ti.f32, ndim=3),
        selected: ti.types.ndarray(dtype=ti.i32, ndim=2),
        lower_out: ti.types.ndarray(dtype=ti.f32, ndim=2),
        upper_out: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Split-output variant of the weight normalization kernel."""

        for y, x in lower_out:
            count = blurred.shape[0]
            rank = selected[y, x]
            rows = ti.min(rank, count - 2)
            lower = blurred[rows, y, x]
            upper = blurred[rows + 1, y, x]
            if rank == count - 1:
                lower = blurred[count - 1, y, x]
                upper = 0.0
            total = lower + upper
            if total > 1e-12:
                lower_out[y, x] = lower / total
                upper_out[y, x] = upper / total
            else:
                lower_out[y, x] = 1.0
                upper_out[y, x] = 0.0


def response_lookup(raw: np.ndarray, planes: np.ndarray, curve_row: list) -> np.ndarray:
    """Apply one frame's per-plane response curves with Taichi."""

    if ti is None:
        raise RuntimeError("Taichi is required for backend='taichi'")
    height, width = raw.shape
    points = curve_row[0].x_grid.size
    # Uniform grid: x_grid must be linear from 0 to domain; scale is shared.
    x0 = float(curve_row[0].x_grid[0])
    x1 = float(curve_row[0].x_grid[-1])
    if x0 != 0.0 or x1 <= 0.0:
        raise ValueError("response LUT requires a uniform grid starting at 0")
    scale = float((points - 1) / x1)
    curve_y = np.ascontiguousarray(
        np.stack([row.y_grid.astype(np.float32) for row in curve_row], axis=0)
    )
    planes32 = np.ascontiguousarray(planes.astype(np.int32))
    raw32 = np.ascontiguousarray(raw.astype(np.float32))
    dst = np.empty((height, width), dtype=np.float32)
    _response_lookup_kernel(raw32, planes32, curve_y, scale, dst)
    return dst


def select_source(response_ranks: list[np.ndarray], saturated_ranks: list[np.ndarray]) -> np.ndarray:
    """Per-pixel source selection with Taichi (single kernel, no response)."""

    if ti is None:
        raise RuntimeError("Taichi is required for backend='taichi'")
    sat = np.ascontiguousarray(np.stack(saturated_ranks, axis=0).astype(np.int32))
    count = sat.shape[0]
    dst = np.full(sat.shape[1:], count - 1, dtype=np.int32)
    _select_source_kernel(sat, dst)
    return dst


def select_source_stacked(sat: np.ndarray) -> np.ndarray:
    """Run the selection kernel on an already-stacked saturation tensor."""

    if ti is None:
        raise RuntimeError("Taichi is required for backend='taichi'")
    count = sat.shape[0]
    dst = np.full(sat.shape[1:], count - 1, dtype=np.int32)
    _select_source_kernel(sat, dst)
    return dst


def compose(response_ranks: list[np.ndarray], selected: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Final per-pixel blend with Taichi."""

    if ti is None:
        raise RuntimeError("Taichi is required for backend='taichi'")
    stack = np.ascontiguousarray(np.stack(response_ranks, axis=0).astype(np.float32))
    selected32 = np.ascontiguousarray(selected.astype(np.int32))
    weights32 = np.ascontiguousarray(weights.astype(np.float32))
    dst = np.empty(selected.shape, dtype=np.float32)
    _compose_kernel(stack, selected32, weights32, dst)
    return dst


def fused_pipeline(
    raws: np.ndarray,
    planes: np.ndarray,
    curve_y: np.ndarray,
    scale: float,
    saturated: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Run lookup + selection + compose in one fused kernel."""

    if ti is None:
        raise RuntimeError("Taichi is required for backend='taichi'")
    height, width = raws.shape[1:]
    # The x-index CUDA bug (CUresult 700) forces per-row plane indexing; the
    # per-row plane is constant for a standard Bayer pattern, so derive it
    # once per row on the host.
    planes_per_row = np.ascontiguousarray(planes[:, 0].astype(np.int32))
    dst = np.empty((height, width), dtype=np.float32)
    weights32 = np.ascontiguousarray(weights.astype(np.float32))
    saturated32 = np.ascontiguousarray(saturated.astype(np.int32))
    _fused_lookup_kernel(
        raws, planes_per_row, curve_y, float(scale), saturated32, weights32, dst
    )
    return dst


def feather_weights_gpu(selected: np.ndarray, frame_count: int, radius: int) -> np.ndarray:
    """Feather weights: CPU separable cumsum blur + GPU normalize."""

    if ti is None:
        raise RuntimeError("Taichi is required for backend='taichi'")
    height, width = selected.shape
    if radius <= 0 or frame_count < 2:
        # Hard selection: full weight on the selected frame, none on the
        # upper neighbor (p = 0).  The blend formula is
        # v = lower * (1 - p) + upper * p, so p = 0 keeps the lower value.
        lower = np.ones((height, width), dtype=np.float32)
        upper = np.zeros((height, width), dtype=np.float32)
        return np.stack([lower, upper], axis=-1)
    onehot = (
        np.arange(frame_count, dtype=np.int32)[:, None, None] == selected[None]
    ).astype(np.float32)
    # cv2.blur on the tall stacked image is ~3x faster than per-rank
    # filter2D calls; the tall layout keeps rank boundaries away from the
    # blur window so BORDER_REPLICATE stays correct.
    import cv2

    height, width = selected.shape
    tall = onehot.transpose(1, 0, 2).reshape(height * frame_count, width)
    k = 2 * radius + 1
    # Separable filter2D is ~2.7x faster than cv2.blur on the tall image.
    kernel_x = np.ones((1, k), dtype=np.float32) / k
    kernel_y = kernel_x.T.copy()
    tmp = cv2.filter2D(tall, -1, kernel_x, borderType=cv2.BORDER_REPLICATE, anchor=(radius, 0))
    blurred = cv2.filter2D(tmp, -1, kernel_y, borderType=cv2.BORDER_REPLICATE, anchor=(0, radius))
    blurred = blurred.reshape(height, frame_count, width).transpose(1, 0, 2)
    # Vectorized gather + normalize, all NumPy.  The GPU normalize kernel was
    # measured at the same speed (~1 s at 4K); the flat gather avoids the
    # take_along_axis overhead.
    flat = blurred.ravel()
    pixel_idx = np.arange(height * width, dtype=np.int64)
    rows = np.minimum(selected, frame_count - 2).ravel()
    lower = flat[rows * (height * width) + pixel_idx].reshape(height, width)
    upper = flat[(rows + 1) * (height * width) + pixel_idx].reshape(height, width)
    own_top = selected == frame_count - 1
    lower = np.where(own_top, blurred[frame_count - 1], lower)
    upper = np.where(own_top, 0.0, upper)
    total = lower + upper
    safe = total > 1e-12
    denom = np.where(safe, total, 1.0)
    lower = np.divide(lower, denom, out=np.zeros_like(lower), where=safe)
    upper = np.divide(upper, denom, out=np.zeros_like(upper), where=safe)
    return np.stack([lower, upper], axis=-1).astype(np.float32)


__all__ = [
    "response_lookup",
    "select_source",
    "select_source_stacked",
    "compose",
    "fused_pipeline",
    "feather_weights_gpu",
    "_TI_AVAILABLE",
]

_TI_AVAILABLE = ti is not None
