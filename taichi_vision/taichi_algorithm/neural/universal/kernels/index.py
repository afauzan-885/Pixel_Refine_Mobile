"""Index and generation universal kernels: range, fill, top-k, prefix helpers."""

import taichi as ti


@ti.kernel
def nu_fill_f32(
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    value: ti.f32,
):
    for i in range(n):
        y[i] = value


@ti.kernel
def nu_fill_i32(
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    value: ti.i32,
):
    for i in range(n):
        y[i] = value


@ti.kernel
def nu_fill_i64(
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
    value: ti.i64,
):
    for i in range(n):
        y[i] = value


@ti.kernel
def nu_range_f32(
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    start: ti.f32,
    delta: ti.f32,
):
    for i in range(n):
        y[i] = start + ti.cast(i, ti.f32) * delta


@ti.kernel
def nu_range_i32(
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    start: ti.i32,
    delta: ti.i32,
):
    for i in range(n):
        y[i] = start + i * delta


@ti.kernel
def nu_range_i64(
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
    start: ti.i64,
    delta: ti.i64,
):
    for i in range(n):
        y[i] = start + ti.cast(i, ti.i64) * delta


@ti.kernel
def nu_topk_last(
    x: ti.types.ndarray(ti.f32, 1),
    values: ti.types.ndarray(ti.f32, 1),
    indices: ti.types.ndarray(ti.i32, 1),
    taken: ti.types.ndarray(ti.i32, 1),
    rows: ti.i32,
    cols: ti.i32,
    k: ti.i32,
    largest: ti.i32,
):
    """Exact top-k over the last axis using k selection passes.

    ``taken`` is a per-row scratch of length ``cols`` reused between rows; only
    one thread owns a row, so the scratch is not shared concurrently.
    """
    r = 0
    while r < rows:
        # Serial over rows on purpose: a top-level `for r in range(rows)` is
        # parallelised across threads in this AOT subset, and the scalar locals
        # (`best`, `best_i`, `taken_base`) are one slot per kernel, not per thread.
        # Two rows racing on the same slot picked indices from each other's row
        # (LightGlue row 1 returned 118.421 before 118.796). `while` keeps the loop
        # serial, which is cheap here because k passes already dominate.
        #
        # `taken` is one scratch row per output row: the kernel clears and rewrites a
        # full row of marks, so sharing a single buffer across rows let row 1 wipe
        # row 0's marks mid-pass and return indices from the wrong row.
        taken_base = r * cols
        c0 = 0
        while c0 < cols:
            taken[taken_base + c0] = 0
            c0 += 1
        row_base = r * cols
        j = 0
        while j < k:
            best = 0.0
            best_i = -1
            c = 0
            while c < cols:
                if taken[taken_base + c] == 0:
                    v = x[row_base + c]
                    if best_i < 0:
                        best = v
                        best_i = c
                    elif largest != 0:
                        if v > best:
                            best = v
                            best_i = c
                    else:
                        if v < best:
                            best = v
                            best_i = c
                c += 1
            values[r * k + j] = best
            indices[r * k + j] = best_i
            if best_i >= 0:
                taken[taken_base + best_i] = 1
            j += 1
        r += 1


@ti.kernel
def nu_gather_axis0_i32(
    src: ti.types.ndarray(ti.i32, 1),
    indices: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = src[indices[i]]


@ti.func
def _nth_i32(v0: ti.i32, v1: ti.i32, v2: ti.i32, v3: ti.i32,
             v4: ti.i32, v5: ti.i32, v6: ti.i32, v7: ti.i32, axis: ti.i32) -> ti.i32:
    out = 1
    if axis == 0:
        out = v0
    elif axis == 1:
        out = v1
    elif axis == 2:
        out = v2
    elif axis == 3:
        out = v3
    elif axis == 4:
        out = v4
    elif axis == 5:
        out = v5
    elif axis == 6:
        out = v6
    elif axis == 7:
        out = v7
    return out


@ti.kernel
def nu_scatter_nd_f32(
    base: ti.types.ndarray(ti.f32, 1),
    indices: ti.types.ndarray(ti.i32, 1),
    updates: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    total: ti.i32,
    k: ti.i32,
    rows: ti.i32,
    inner: ti.i32,
    rank_base: ti.i32,
    d0: ti.i32, d1: ti.i32, d2: ti.i32, d3: ti.i32,
    d4: ti.i32, d5: ti.i32, d6: ti.i32, d7: ti.i32,
):
    """ONNX ScatterND, reduction=none, contiguous updates.

    ``indices`` is a ``[..., k]`` tensor flattened to ``rows * k``: row ``i``
    names ``base[i0, ..., ik-1]`` for the first ``k`` axes, and ``updates`` row
    ``i`` supplies the contiguous ``inner`` values for the remaining axes.

    Dimensions arrive as ``d0..d7`` right-aligned (``pad_to`` pads the front), so
    axis ``a`` of a rank-``r`` tensor lives at slot ``rank_base + a`` where
    ``rank_base = 8 - r``. Strides are walked from the last named axis backwards.
    """
    for i in range(total):
        y[i] = base[i]
    for row in range(rows):
        offset = 0
        stride = inner
        for axis in range(k):
            j = k - 1 - axis
            coord = indices[row * k + j]
            dim = _nth_i32(d0, d1, d2, d3, d4, d5, d6, d7, rank_base + j)
            if coord < 0:
                coord += dim
            offset += coord * stride
            stride *= dim
        for j in range(inner):
            y[offset + j] = updates[row * inner + j]


ALL_INDEX_KERNELS = [
    nu_fill_f32,
    nu_fill_i32,
    nu_fill_i64,
    nu_range_f32,
    nu_range_i32,
    nu_range_i64,
    nu_topk_last,
    nu_gather_axis0_i32,
    nu_scatter_nd_f32,
]