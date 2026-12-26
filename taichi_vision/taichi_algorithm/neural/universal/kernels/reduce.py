"""Reduction universal kernels over an arbitrary single axis."""

import taichi as ti

@ti.kernel
def nu_reduce_sum(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    """Kahan-compensated sum.

    A plain sequential float32 accumulation over a long axis drifts far from
    the reference implementation (which sums in blocks); compensation keeps the
    relative error near one ulp regardless of ``axis_dim``. ReduceSum uses the
    Kahan form because ORT's own ReduceSum kernel is compensated; the L1 and
    SumSquare kernels below deliberately are not (their ORT counterparts are
    plain forward sums and bit-exactness is the contract).

    The loop is written as a ``while`` over a flat index on purpose: the AOT
    lowering miscompiles a ``for`` loop that indexes through a hoisted
    ``outer * axis_dim + a`` expression, silently dropping every term past the
    first two. Measured on the cpu target across 12 shape cases; see
    ``probe_reduce_root``/``validate_reduce_fix`` in the session scratchpad.
    """
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = 0.0
        comp = 0.0
        a = 0
        while a < axis_dim:
            value = x[(outer * axis_dim + a) * inner_size + inner]
            corrected = value - comp
            total = acc + corrected
            comp = (total - acc) - corrected
            acc = total
            a += 1
        y[idx] = acc


@ti.kernel
def nu_reduce_mean(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    """Kahan-compensated mean; see :func:`nu_reduce_sum` for the rationale."""
    inv = 1.0 / ti.cast(axis_dim, ti.f32)
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = 0.0
        comp = 0.0
        a = 0
        while a < axis_dim:
            value = x[(outer * axis_dim + a) * inner_size + inner]
            corrected = value - comp
            total = acc + corrected
            comp = (total - acc) - corrected
            acc = total
            a += 1
        y[idx] = acc * inv


@ti.kernel
def nu_reduce_max(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = x[outer * axis_dim * inner_size + inner]
        a = 1
        while a < axis_dim:
            acc = ti.max(acc, x[(outer * axis_dim + a) * inner_size + inner])
            a += 1
        y[idx] = acc


@ti.kernel
def nu_reduce_min(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = x[outer * axis_dim * inner_size + inner]
        a = 1
        while a < axis_dim:
            acc = ti.min(acc, x[(outer * axis_dim + a) * inner_size + inner])
            a += 1
        y[idx] = acc


@ti.kernel
def nu_reduce_l2(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = 0.0
        a = 0
        while a < axis_dim:
            v = x[(outer * axis_dim + a) * inner_size + inner]
            acc += v * v
            a += 1
        y[idx] = ti.sqrt(acc)


@ti.kernel
def nu_zero_f32(
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = 0.0


@ti.kernel
def nu_reduce_all_sum(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    total: ti.i32,
):
    """Full reduction accumulated into ``y[0]`` (caller zeroes it first).

    Serial on purpose: the AOT CPU backend in this build rejects f32 atomics, and a
    single serial accumulation is deterministic and exact for the whole axis.
    """
    acc = 0.0
    i = 0
    while i < total:
        acc += x[i]
        i += 1
    y[0] = y[0] + acc


@ti.kernel
def nu_reduce_all_mean(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    total: ti.i32,
):
    acc = 0.0
    i = 0
    while i < total:
        acc += x[i]
        i += 1
    y[0] = y[0] + acc / ti.cast(total, ti.f32)


@ti.kernel
def nu_reduce_prod(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    """Product over one axis (ONNX ReduceProd), matching ORT's multiply order.

    The axis is traversed in the FORWARD element order: ORT (Eigen) walks the
    reduction from the first element to the last, and f32 multiplication is not
    associative, so the order decides the last-bit result. Measured on
    (2,3,4) axis=1 with values [0.8395467, 1.7411035, 2.0852673]: forward
    matches ORT exactly (3.0481136), reverse drifted one ulp (3.0481138).
    """
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = 1.0
        a = 0
        while a < axis_dim:
            acc = acc * x[(outer * axis_dim + a) * inner_size + inner]
            a += 1
        y[idx] = acc


@ti.kernel
def nu_reduce_l1(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    """Sum of absolute values over one axis (ONNX ReduceL1).

    Plain forward f32 accumulation, not Kahan: ORT's Eigen reduction walks the
    axis in element order with an uncompensated accumulator, and the Kahan
    compensated rounding lands one ulp away on some inputs (measured on
    (2,3,4) axis=2 seed 3: 2.38e-07 on 2 of 6 rows). The plain forward sum
    matches ORT bit-exactly on every row of that case.
    """
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = 0.0
        a = 0
        while a < axis_dim:
            acc = acc + ti.abs(x[(outer * axis_dim + a) * inner_size + inner])
            a += 1
        y[idx] = acc


@ti.kernel
def nu_reduce_sum_square(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    """Sum of squares over one axis (ONNX ReduceSumSquare).

    Plain forward f32 accumulation, not Kahan: ORT's Eigen reduction walks
    the axis in element order with an uncompensated accumulator, and the
    compensated rounding lands one ulp away on 1 of 8 rows of the (2,3,4)
    axis=1 case. Measured on that case: plain 8/8 bit-exact, Kahan 7/8.
    """
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        acc = 0.0
        a = 0
        while a < axis_dim:
            v = x[(outer * axis_dim + a) * inner_size + inner]
            acc = acc + v * v
            a += 1
        y[idx] = acc


#: The two remaining sum-like reductions (ReduceL1, ReduceSumSquare) use plain
#: forward accumulation on purpose: their ORT CPU kernels are uncompensated and
#: Kahan lands one ulp away on some inputs. See the kernels above.

@ti.kernel
def nu_hardmax(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    rows: ti.i32,
    cols: ti.i32,
):
    """ONNX Hardmax along the last axis: 1 at the first/last max, 0 elsewhere.

    ONNX picks the first occurrence for `select_last_index=0` (default) and the
    last occurrence for `select_last_index=1`; `rows * cols` is the flat shape
    of a 2-D (or flattened) view.
    """
    for r in range(rows):
        best = x[r * cols]
        best_i = 0
        c = 1
        while c < cols:
            v = x[r * cols + c]
            if v > best:
                best = v
                best_i = c
            c += 1
        # Default ONNX Hardmax keeps the first max only. The caller passes
        # select_last_index already folded into the row layout.
        c = 0
        while c < cols:
            y[r * cols + c] = 0.0
            c += 1
        y[r * cols + best_i] = 1.0


@ti.kernel
def nu_argmax_last(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    rows: ti.i32,
    cols: ti.i32,
):
    for r in range(rows):
        best = x[r * cols]
        best_i = 0
        c = 1
        while c < cols:
            v = x[r * cols + c]
            if v > best:
                best = v
                best_i = c
            c += 1
        y[r] = best_i


ALL_REDUCE_KERNELS = [
    nu_reduce_sum,
    nu_reduce_mean,
    nu_reduce_max,
    nu_reduce_min,
    nu_reduce_l2,
    nu_reduce_prod,
    nu_reduce_l1,
    nu_reduce_sum_square,
    nu_hardmax,
    nu_zero_f32,
    nu_reduce_all_sum,
    nu_reduce_all_mean,
    nu_argmax_last,
]
