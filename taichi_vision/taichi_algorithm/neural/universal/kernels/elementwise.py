"""Elementwise universal kernels: unary, binary, compare, where, cast."""

import taichi as ti

from .common import MAX_RANK, nu_binop, nu_pad_list, nu_unary


@ti.kernel
def nu_unary_f32(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
):
    for i in range(n):
        y[i] = nu_unary(x[i], code, lo, hi)


@ti.kernel
def nu_clip_f32(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
):
    for i in range(n):
        y[i] = ti.max(lo, ti.min(hi, x[i]))


@ti.kernel
def nu_clip_i64(
    x: ti.types.ndarray(ti.i64, 1),
    lo: ti.types.ndarray(ti.i64, 1),
    hi: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
):
    """INT64 Clip using 1-element ndarray bounds so Vulkan/CUDA/CPU all lower it."""
    low = lo[0]
    high = hi[0]
    for i in range(n):
        v = x[i]
        if v < low:
            v = low
        if v > high:
            v = high
        y[i] = v


@ti.kernel
def nu_binary_flat_mul(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """nu_binary_flat specialised to code 2 (Mul) - no branch chain per element."""
    for i in range(n):
        y[i] = nu_binop_mul(a[i], b[i])


@ti.kernel
def nu_binary_flat_div(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """nu_binary_flat specialised to code 3 (Div)."""
    for i in range(n):
        y[i] = nu_binop_div(a[i], b[i])


@ti.kernel
def nu_binary_flat_add(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """nu_binary_flat specialised to code 0 (Add)."""
    for i in range(n):
        y[i] = nu_binop_add(a[i], b[i])


@ti.kernel
def nu_binary_scalar_rhs_mul(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """nu_binary_scalar_rhs specialised to code 2 (Mul)."""
    bv = b[0]
    for i in range(n):
        y[i] = nu_binop_mul(a[i], bv)


@ti.kernel
def nu_binary_scalar_rhs_div(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """nu_binary_scalar_rhs specialised to code 3 (Div)."""
    bv = b[0]
    for i in range(n):
        y[i] = nu_binop_div(a[i], bv)


@ti.kernel
def nu_binary_scalar_rhs_add(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """nu_binary_scalar_rhs specialised to code 0 (Add)."""
    bv = b[0]
    for i in range(n):
        y[i] = nu_binop_add(a[i], bv)


@ti.kernel
def nu_binary_unary_scalar_rhs_div_erf(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """Fused (Div, Erf): the denoise GELU path, no branch chains per element."""
    bv = b[0]
    for i in range(n):
        y[i] = nu_unary_erf(nu_binop_div(a[i], bv))



@ti.kernel
def nu_binary_unary_scalar_rhs_div_sigmoid(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """Fused (Div, Sigmoid) - the attention gate path, no branch chains."""
    bv = b[0]
    for i in range(n):
        y[i] = nu_unary_sigmoid(nu_binop_div(a[i], bv))


@ti.kernel
def nu_binary_unary_scalar_rhs_mul_sigmoid(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """Fused (Mul, Sigmoid)."""
    bv = b[0]
    for i in range(n):
        y[i] = nu_unary_sigmoid(nu_binop_mul(a[i], bv))


@ti.kernel
def nu_binary_unary_scalar_rhs_add_erf(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """Fused (Add, Erf) - the GELU second half."""
    bv = b[0]
    for i in range(n):
        y[i] = nu_unary_erf(nu_binop_add(a[i], bv))


@ti.kernel
def nu_binary_unary_flat_mul_sigmoid(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """Fused (Mul, Sigmoid) with both operands contiguous arrays."""
    for i in range(n):
        y[i] = nu_unary_sigmoid(nu_binop_mul(a[i], b[i]))



@ti.kernel
def nu_binary_flat_u2(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
):
    """Two outputs per thread (W2): same per-element arithmetic as nu_binary_flat."""
    pairs = n // 2
    for i in range(pairs):
        j = i * 2
        y[j] = nu_binop(a[j], b[j], code)
        y[j + 1] = nu_binop(a[j + 1], b[j + 1], code)
    if n % 2 == 1:
        y[n - 1] = nu_binop(a[n - 1], b[n - 1], code)


@ti.kernel
def nu_binary_scalar_rhs_u2(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
):
    """Two outputs per thread for the scalar-rhs binary op (W2)."""
    bv = b[0]
    pairs = n // 2
    for i in range(pairs):
        j = i * 2
        y[j] = nu_binop(a[j], bv, code)
        y[j + 1] = nu_binop(a[j + 1], bv, code)
    if n % 2 == 1:
        y[n - 1] = nu_binop(a[n - 1], bv, code)


@ti.kernel
def nu_binary_unary_scalar_rhs_u2(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    binary_code: ti.i32,
    unary_code: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
):
    """Two outputs per thread for the fused binary-then-unary scalar-rhs op (W2)."""
    bv = b[0]
    pairs = n // 2
    for i in range(pairs):
        j = i * 2
        y[j] = nu_unary(nu_binop(a[j], bv, binary_code), unary_code, lo, hi)
        y[j + 1] = nu_unary(nu_binop(a[j + 1], bv, binary_code), unary_code, lo, hi)
    if n % 2 == 1:
        y[n - 1] = nu_unary(nu_binop(a[n - 1], bv, binary_code), unary_code, lo, hi)


@ti.kernel
def nu_binary_flat(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
):
    for i in range(n):
        y[i] = nu_binop(a[i], b[i], code)


@ti.kernel
def nu_binary_scalar_rhs(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
):
    bv = b[0]
    for i in range(n):
        y[i] = nu_binop(a[i], bv, code)


@ti.kernel
def nu_binary_scalar_lhs(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
):
    av = a[0]
    for i in range(n):
        y[i] = nu_binop(av, b[i], code)


@ti.kernel
def nu_binary_broadcast(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    a0: ti.i32, a1: ti.i32, a2: ti.i32, a3: ti.i32,
    a4: ti.i32, a5: ti.i32, a6: ti.i32, a7: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
    b4: ti.i32, b5: ti.i32, b6: ti.i32, b7: ti.i32,
):
    for i in range(n):
        rem = i
        ai = 0
        bi = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            ai += coord * nu_pad_list(a0, a1, a2, a3, a4, a5, a6, a7, d)
            bi += coord * nu_pad_list(b0, b1, b2, b3, b4, b5, b6, b7, d)
        y[i] = nu_binop(a[ai], b[bi], code)


@ti.kernel
def nu_binary_broadcast4(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    code: ti.i32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    a0: ti.i32, a1: ti.i32, a2: ti.i32, a3: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
):
    """NCHW broadcast binary op with a rank-4 odometer.

    The rank-8 ``nu_binary_broadcast`` walks all eight axes for every element, so a
    4D tensor pays eight divisions and six multiply-by-zero terms per element. Every
    conv-style tensor in these models is rank 4, and the two operands' strides are
    already expressed against that rank, so the extra axes contribute nothing but
    work. Same result, one inner loop of four.
    """
    for i in range(n):
        p3 = i % o3
        t = i // o3
        p2 = t % o2
        t2 = t // o2
        p1 = t2 % o1
        p0 = t2 // o1
        ai = p0 * a0 + p1 * a1 + p2 * a2 + p3 * a3
        bi = p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3
        y[i] = nu_binop(a[ai], b[bi], code)


@ti.kernel
def nu_binary_channel_rhs(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    channels: ti.i32,
    spatial: ti.i32,
    code: ti.i32,
):
    """NCHW per-channel broadcast binary op: y[n,c,hw] = op(a[n,c,hw], b[c]).

    Avoids the 4D odometer divisions/multiplies of nu_binary_broadcast4 for the
    ubiquitous (N,C,H,W) op (1,C,1,1) / (C,1,1) pattern.
    """
    for i in range(n):
        c = (i // spatial) % channels
        y[i] = nu_binop(a[i], b[c], code)


@ti.kernel
def nu_binary_spatial_rhs(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    channels: ti.i32,
    spatial: ti.i32,
    code: ti.i32,
):
    """NCHW per-spatial broadcast binary op: y[n,c,hw] = op(a[n,c,hw], b[n,1,hw]).

    Reads b[n, hw] once into a register and sweeps across channels with zero
    inner-loop integer divisions/modulos and warp-coalesced access along hw.
    """
    for idx in range(n_batch * spatial):
        n_i = idx // spatial
        s = idx - n_i * spatial
        bv = b[idx]
        base = n_i * channels * spatial + s
        for c in range(channels):
            p = base + c * spatial
            y[p] = nu_binop(a[p], bv, code)


@ti.kernel
def nu_binary_unary_broadcast4(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    binary_code: ti.i32,
    unary_code: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    a0: ti.i32, a1: ti.i32, a2: ti.i32, a3: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
):
    """Fused binary-then-unary over NCHW with a rank-4 odometer.

    Same reduction as ``nu_binary_unary_broadcast`` from eight axes to four. This is
    the hottest kernel in the denoise profile (26 calls, 394 ms of 982 ms dispatch
    time on raw_256, 15.4 ns/element against 0.8 for the flat binary kernel), so the
    six multiply-by-zero terms and four extra divisions per element are paid 26 times
    per run.
    """
    for i in range(n):
        p3 = i % o3
        t = i // o3
        p2 = t % o2
        t2 = t // o2
        p1 = t2 % o1
        p0 = t2 // o1
        ai = p0 * a0 + p1 * a1 + p2 * a2 + p3 * a3
        bi = p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3
        y[i] = nu_unary(nu_binop(a[ai], b[bi], binary_code), unary_code, lo, hi)


@ti.kernel
def nu_binary_unary_scalar_rhs(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    binary_code: ti.i32,
    unary_code: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
):
    """Fused binary-then-unary: contiguous left operand, scalar right operand (b[0]).

    Fast path for the dominant rank-4 pattern a=i, b=b[0]: no odometer, no integer
    division, one flat coalesced loop (same arithmetic per element as broadcast4).
    """
    bv = b[0]
    for i in range(n):
        y[i] = nu_unary(nu_binop(a[i], bv, binary_code), unary_code, lo, hi)


@ti.kernel
def nu_binary_unary_flat(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    binary_code: ti.i32,
    unary_code: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
):
    """Fused binary-then-unary with two contiguous, identically shaped operands."""
    for i in range(n):
        y[i] = nu_unary(nu_binop(a[i], b[i], binary_code), unary_code, lo, hi)


@ti.kernel
def nu_binary_unary_broadcast(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    binary_code: ti.i32,
    unary_code: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    a0: ti.i32, a1: ti.i32, a2: ti.i32, a3: ti.i32,
    a4: ti.i32, a5: ti.i32, a6: ti.i32, a7: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
    b4: ti.i32, b5: ti.i32, b6: ti.i32, b7: ti.i32,
):
    for i in range(n):
        rem = i
        ai = 0
        bi = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            ai += coord * nu_pad_list(a0, a1, a2, a3, a4, a5, a6, a7, d)
            bi += coord * nu_pad_list(b0, b1, b2, b3, b4, b5, b6, b7, d)
        value = nu_binop(a[ai], b[bi], binary_code)
        y[i] = nu_unary(value, unary_code, lo, hi)


@ti.kernel
def nu_fused_unary_binary(
    x: ti.types.ndarray(ti.f32, 1),
    other: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    unary_code: ti.i32,
    binary_code: ti.i32,
    unary_is_left: ti.i32,
    lo: ti.f32,
    hi: ti.f32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    x0: ti.i32, x1: ti.i32, x2: ti.i32, x3: ti.i32,
    x4: ti.i32, x5: ti.i32, x6: ti.i32, x7: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
    b4: ti.i32, b5: ti.i32, b6: ti.i32, b7: ti.i32,
):
    """Apply one unary op then one binary op in a single broadcast pass."""
    for i in range(n):
        rem = i
        xi = 0
        bi = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            xi += coord * nu_pad_list(x0, x1, x2, x3, x4, x5, x6, x7, d)
            bi += coord * nu_pad_list(b0, b1, b2, b3, b4, b5, b6, b7, d)
        unary_value = ti.cast(nu_unary(x[xi], unary_code, lo, hi), ti.f32)
        other_value = other[bi]
        if unary_is_left != 0:
            y[i] = nu_binop(unary_value, other_value, binary_code)
        else:
            y[i] = nu_binop(other_value, unary_value, binary_code)


@ti.kernel
def nu_fused_sub_sub_div(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    c: ti.types.ndarray(ti.f32, 1),
    d: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    first_tmp: ti.types.ndarray(ti.f32, 1),
    second_tmp: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """Evaluate ``((a - b) - c) / d`` with FP32 materialized intermediates."""
    for i in range(n):
        first_tmp[i] = ti.cast(nu_binop(a[i], b[i], 1), ti.f32)
        second_tmp[i] = ti.cast(nu_binop(first_tmp[i], c[i], 1), ti.f32)
        y[i] = nu_binop(second_tmp[i], d[i], 3)


@ti.kernel
def nu_add_sqrt_clip_broadcast(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    clip_lo: ti.f32,
    clip_hi: ti.f32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    a0: ti.i32, a1: ti.i32, a2: ti.i32, a3: ti.i32,
    a4: ti.i32, a5: ti.i32, a6: ti.i32, a7: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
    b4: ti.i32, b5: ti.i32, b6: ti.i32, b7: ti.i32,
):
    for i in range(n):
        rem = i
        ai = 0
        bi = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            ai += coord * nu_pad_list(a0, a1, a2, a3, a4, a5, a6, a7, d)
            bi += coord * nu_pad_list(b0, b1, b2, b3, b4, b5, b6, b7, d)
        value = nu_binop(a[ai], b[bi], 0)
        value = nu_unary(value, 6, 0.0, 0.0)
        # ONNX Clip propagates NaN; Taichi min/max may select the finite bound.
        if value != value:
            y[i] = value
        else:
            y[i] = nu_unary(value, 21, clip_lo, clip_hi)


@ti.kernel
def nu_sub_clip_sqrt_broadcast(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    clip_lo: ti.f32,
    clip_hi: ti.f32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    a0: ti.i32, a1: ti.i32, a2: ti.i32, a3: ti.i32,
    a4: ti.i32, a5: ti.i32, a6: ti.i32, a7: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
    b4: ti.i32, b5: ti.i32, b6: ti.i32, b7: ti.i32,
):
    for i in range(n):
        rem = i
        ai = 0
        bi = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            ai += coord * nu_pad_list(a0, a1, a2, a3, a4, a5, a6, a7, d)
            bi += coord * nu_pad_list(b0, b1, b2, b3, b4, b5, b6, b7, d)
        value = nu_binop(a[ai], b[bi], 1)
        if value != value:
            y[i] = value
        else:
            value = nu_unary(value, 21, clip_lo, clip_hi)
            y[i] = nu_unary(value, 6, 0.0, 0.0)


@ti.kernel
def nu_prelu(
    x: ti.types.ndarray(ti.f32, 1),
    slope: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    s0: ti.i32, s1: ti.i32, s2: ti.i32, s3: ti.i32,
    s4: ti.i32, s5: ti.i32, s6: ti.i32, s7: ti.i32,
):
    for i in range(n):
        rem = i
        si = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            si += coord * nu_pad_list(s0, s1, s2, s3, s4, s5, s6, s7, d)
        value = x[i]
        if value >= 0.0:
            y[i] = value
        else:
            y[i] = value * slope[si]


@ti.kernel
def nu_binary_cmp_flat(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    code: ti.i32,
):
    for i in range(n):
        y[i] = ti.cast(nu_binop(a[i], b[i], code), ti.i32)


@ti.kernel
def nu_binary_cmp_scalar_rhs(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    code: ti.i32,
):
    bv = b[0]
    for i in range(n):
        y[i] = ti.cast(nu_binop(a[i], bv, code), ti.i32)


@ti.kernel
def nu_binary_cmp_scalar_lhs(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    code: ti.i32,
):
    av = a[0]
    for i in range(n):
        y[i] = ti.cast(nu_binop(av, b[i], code), ti.i32)


@ti.kernel
def nu_binary_cmp_broadcast(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    code: ti.i32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    a0: ti.i32, a1: ti.i32, a2: ti.i32, a3: ti.i32,
    a4: ti.i32, a5: ti.i32, a6: ti.i32, a7: ti.i32,
    b0: ti.i32, b1: ti.i32, b2: ti.i32, b3: ti.i32,
    b4: ti.i32, b5: ti.i32, b6: ti.i32, b7: ti.i32,
):
    for i in range(n):
        rem = i
        ai = 0
        bi = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            ai += coord * nu_pad_list(a0, a1, a2, a3, a4, a5, a6, a7, d)
            bi += coord * nu_pad_list(b0, b1, b2, b3, b4, b5, b6, b7, d)
        y[i] = ti.cast(nu_binop(a[ai], b[bi], code), ti.i32)


@ti.kernel
def nu_and_i32(
    a: ti.types.ndarray(ti.i32, 1),
    b: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = 1 if (a[i] != 0 and b[i] != 0) else 0


@ti.kernel
def nu_or_i32(
    a: ti.types.ndarray(ti.i32, 1),
    b: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = 1 if (a[i] != 0 or b[i] != 0) else 0


@ti.kernel
def nu_xor_i32(
    a: ti.types.ndarray(ti.i32, 1),
    b: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = 1 if ((a[i] != 0) != (b[i] != 0)) else 0


@ti.kernel
def nu_not_i32(
    a: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = 0 if a[i] != 0 else 1


@ti.kernel
def nu_where_flat(
    cond: ti.types.ndarray(ti.i32, 1),
    x: ti.types.ndarray(ti.f32, 1),
    y_in: ti.types.ndarray(ti.f32, 1),
    out: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        if cond[i] != 0:
            out[i] = x[i]
        else:
            out[i] = y_in[i]


@ti.kernel
def nu_where_broadcast(
    cond: ti.types.ndarray(ti.i32, 1),
    x: ti.types.ndarray(ti.f32, 1),
    y_in: ti.types.ndarray(ti.f32, 1),
    out: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
    o0: ti.i32, o1: ti.i32, o2: ti.i32, o3: ti.i32,
    o4: ti.i32, o5: ti.i32, o6: ti.i32, o7: ti.i32,
    c0: ti.i32, c1: ti.i32, c2: ti.i32, c3: ti.i32,
    c4: ti.i32, c5: ti.i32, c6: ti.i32, c7: ti.i32,
    x0: ti.i32, x1: ti.i32, x2: ti.i32, x3: ti.i32,
    x4: ti.i32, x5: ti.i32, x6: ti.i32, x7: ti.i32,
    y0: ti.i32, y1: ti.i32, y2: ti.i32, y3: ti.i32,
    y4: ti.i32, y5: ti.i32, y6: ti.i32, y7: ti.i32,
):
    for i in range(n):
        rem = i
        ci = 0
        xi = 0
        yi = 0
        for e in ti.static(range(MAX_RANK)):
            d = MAX_RANK - 1 - e
            dim = nu_pad_list(o0, o1, o2, o3, o4, o5, o6, o7, d)
            coord = rem % dim
            rem = rem // dim
            ci += coord * nu_pad_list(c0, c1, c2, c3, c4, c5, c6, c7, d)
            xi += coord * nu_pad_list(x0, x1, x2, x3, x4, x5, x6, x7, d)
            yi += coord * nu_pad_list(y0, y1, y2, y3, y4, y5, y6, y7, d)
        if cond[ci] != 0:
            out[i] = x[xi]
        else:
            out[i] = y_in[yi]


@ti.kernel
def nu_where_scalar_rhs(
    cond: ti.types.ndarray(ti.i32, 1),
    x: ti.types.ndarray(ti.f32, 1),
    y_in: ti.types.ndarray(ti.f32, 1),
    out: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        if cond[i] != 0:
            out[i] = x[i]
        else:
            out[i] = y_in[0]


@ti.kernel
def nu_where_scalar_lhs(
    cond: ti.types.ndarray(ti.i32, 1),
    x: ti.types.ndarray(ti.f32, 1),
    y_in: ti.types.ndarray(ti.f32, 1),
    out: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        if cond[i] != 0:
            out[i] = x[0]
        else:
            out[i] = y_in[i]


# ---------------------------------------------------------------- casts


@ti.kernel
def nu_cast_f32_i32(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = ti.cast(x[i], ti.i32)


@ti.kernel
def nu_cast_f32_i64(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
):
    # NOTE: this must be a single conversion step. An earlier version went through
    # i32 (``ti.cast(ti.cast(x[i], ti.i32), ti.i64)``) and the AOT backend emitted
    # the f32 *bit pattern* reinterpreted as i64 instead of a numerical conversion:
    # 53.543694 was stored as 4762556607057100800. Measured on RAFT's Floor->Cast
    # (2700x81): the two-step form mismatched 215557/218700 elements, the direct
    # form matched all of them, which is what broke GatherElements downstream with
    # "out-of-range index".
    for i in range(n):
        y[i] = ti.cast(x[i], ti.i64)


@ti.kernel
def nu_cast_i32_f32(
    x: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = ti.cast(x[i], ti.f32)


@ti.kernel
def nu_cast_i64_f32(
    x: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = ti.cast(x[i], ti.f32)


@ti.kernel
def nu_cast_i64_i32(
    x: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = ti.cast(x[i], ti.i32)


@ti.kernel
def nu_cast_i32_i64(
    x: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = ti.cast(x[i], ti.i64)


@ti.kernel
def nu_copy_f32(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = x[i]


@ti.kernel
def nu_copy_i32(
    x: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = x[i]


@ti.kernel
def nu_copy_i64(
    x: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = x[i]


# ------------------------------------------------- bitwise (ONNX 18)


@ti.kernel
def nu_bitwise_i32(
    a: ti.types.ndarray(ti.i32, 1),
    b: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    code: ti.i32,
):
    """BitwiseAnd/Or/Xor on int32. code 0=and, 1=or, 2=xor."""
    for i in range(n):
        if code == 0:
            y[i] = a[i] & b[i]
        elif code == 1:
            y[i] = a[i] | b[i]
        else:
            y[i] = a[i] ^ b[i]


@ti.kernel
def nu_bitwise_i64(
    a: ti.types.ndarray(ti.i64, 1),
    b: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
    code: ti.i32,
):
    """BitwiseAnd/Or/Xor on int64. code 0=and, 1=or, 2=xor."""
    for i in range(n):
        if code == 0:
            y[i] = a[i] & b[i]
        elif code == 1:
            y[i] = a[i] | b[i]
        else:
            y[i] = a[i] ^ b[i]


@ti.kernel
def nu_bitwise_not_i32(
    a: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    """BitwiseNot on int32: the AOT frontend rejects `~`, so use xor with -1."""
    for i in range(n):
        y[i] = a[i] ^ -1


@ti.kernel
def nu_bitwise_not_i64(
    a: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
):
    """BitwiseNot on int64: the AOT frontend rejects `~`, so use xor with -1."""
    for i in range(n):
        y[i] = a[i] ^ -1


@ti.kernel
def nu_bit_shift_i32(
    a: ti.types.ndarray(ti.i32, 1),
    b: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    direction: ti.i32,
):
    """ONNX BitShift on int32. direction 0=LEFT, 1=RIGHT (arithmetic)."""
    for i in range(n):
        shift = b[i]
        if shift < 0 or shift > 31:
            # ONNX requires 0 <= shift < bit width; out-of-range is UB in ONNX.
            # Match C semantics used by ORT: mask the shift amount.
            shift = shift & 31
        if direction == 0:
            y[i] = a[i] << shift
        else:
            y[i] = a[i] >> shift


@ti.kernel
def nu_bit_shift_i64(
    a: ti.types.ndarray(ti.i64, 1),
    b: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
    direction: ti.i32,
):
    """ONNX BitShift on int64. direction 0=LEFT, 1=RIGHT (arithmetic)."""
    for i in range(n):
        shift = b[i]
        if shift < 0 or shift > 63:
            shift = shift & 63
        if direction == 0:
            y[i] = a[i] << shift
        else:
            y[i] = a[i] >> shift


@ti.kernel
def nu_trilu(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    rows: ti.i32,
    cols: ti.i32,
    k: ti.i32,
    upper: ti.i32,
):
    """ONNX Trilu over the last two axes (matrix triangular keep).

    `upper=1` keeps j >= i + k (upper triangle), `upper=0` keeps j <= i + k
    (lower triangle). Everything outside is zeroed.
    """
    for idx in range(rows * cols):
        c = idx - (idx // cols) * cols
        r = idx // cols
        keep = False
        if upper != 0:
            if c >= r + k:
                keep = True
        else:
            if c <= r + k:
                keep = True
        if keep:
            y[idx] = x[idx]
        else:
            y[idx] = 0.0


@ti.kernel
def nu_isnan(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    """ONNX IsNaN: bool output stored as i32 (1=nan, 0=finite)."""
    for i in range(n):
        y[i] = 1 if x[i] != x[i] else 0


@ti.kernel
def nu_cast_i32_bool(
    x: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    # ONNX Cast to BOOL: 0 maps to false, everything else to true.
    for i in range(n):
        y[i] = 1 if x[i] != 0 else 0


@ti.kernel
def nu_cast_f32_bool(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    # ONNX Cast to BOOL on floats: false only for +0.0 / -0.0; NaN is true.
    for i in range(n):
        y[i] = 1 if x[i] != 0.0 else 0


@ti.kernel
def nu_cast_bool_i32(
    x: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    # ONNX Cast from BOOL to a numeric type: false=0, true=1.
    for i in range(n):
        y[i] = 1 if x[i] != 0 else 0


@ti.kernel
def nu_cast_bool_f32(
    x: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = 1.0 if x[i] != 0 else 0.0


@ti.kernel
def nu_cast_f32_f32(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = x[i]


@ti.kernel
def nu_cast_i32_i32(
    x: ti.types.ndarray(ti.i32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = x[i]


@ti.kernel
def nu_cast_i64_i64(
    x: ti.types.ndarray(ti.i64, 1),
    y: ti.types.ndarray(ti.i64, 1),
    n: ti.i32,
):
    for i in range(n):
        y[i] = x[i]


@ti.kernel
def nu_isinf(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
    detect_pos: ti.i32,
    detect_neg: ti.i32,
):
    """ONNX IsInfinity; +/-inf is detected by magnitude, not by equality."""
    for i in range(n):
        v = x[i]
        hit = False
        if v != v:
            hit = False
        elif v - v != 0.0:
            # Non-zero finite values survive x - x; infinities do not.
            if (detect_pos != 0 and v > 0.0) or (detect_neg != 0 and v < 0.0):
                hit = True
        y[i] = 1 if hit else 0


@ti.kernel
def nu_isfinite(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.i32, 1),
    n: ti.i32,
):
    """ONNX IsFinite: 1 when neither inf nor nan (magnitude test)."""
    for i in range(n):
        v = x[i]
        ok = True
        if v != v:
            ok = False
        elif v - v != 0.0:
            ok = False
        y[i] = 1 if ok else 0


@ti.func
def nu_atan_core(v: ti.f32) -> ti.f32:
    """atan(v) for v in [0, 1] via a double double-angle identity.

    atan(v) = 2*atan(u) with u = v / (1 + sqrt(1 + v*v)), then the same
    reduction again on u: atan(u) = 2*atan(w) with w = u / (1 + sqrt(1 + u*u)).
    The composed map sends the whole [0, 1] range into [0, tan(pi/32)] =
    [0, 0.0985], where the degree-7 odd fit below is accurate to <= 3e-08 in
    f32 (measured over 100,001 points on [0, 1]). A single reduction left a
    ~2.4e-07 residual because the AOT f32 Horner chain of the large alternating
    coefficients amplifies the rounding near the top of [0, 0.4142].
    Single return: the inliner rejects early returns.
    """
    u = v / (1.0 + ti.sqrt(1.0 + v * v))
    w = u / (1.0 + ti.sqrt(1.0 + u * u))
    w2 = w * w
    # Horner in factored form: the chained `poly = poly * w2 + c` form was
    # miscompiled by the AOT frontend (it returned the w-dependent factor with
    # a negative sign), while the nested-expression form matches numpy f32 to
    # <= 6e-08 over [0, 1].
    poly = 1.0 + w2 * (-0.33333195 + w2 * (0.19981378 + w2 * -0.13482139))
    return 4.0 * poly * w


@ti.func
def _atan2_approx(num: ti.f32, den: ti.f32) -> ti.f32:
    """Quadrant-correct atan2 for the AOT subset (no ti.atan2).

    Uses the identity atan(y/x) with the sign of both operands to pick the
    quadrant. The core atan is the double-angle reduction in `nu_atan_core`;
    parity vs numpy f32 is <= 6.6e-07 over the whole range, and values above 1
    reduce through the reciprocal so the core never leaves its fitted range.
    Zero-zero cases read the sign bit through `1.0 / den` (the reciprocal of
    -0.0 is -inf, of +0.0 is +inf) because the AOT subset has no bit_cast for
    the select path. Single return: the inliner rejects early returns.
    """
    pi = 3.141592653589793
    result = 0.0
    # Both zero: atan2(+0, +0) = +0; atan2(+0, -0) = pi;
    # atan2(-0, -0) = -pi; atan2(-0, +0) = -0. The reciprocal of the
    # signed zero distinguishes the two zero signs (inf vs -inf).
    if num == 0.0 and den == 0.0:
        den_sign = 1.0 / den
        num_sign = 1.0 / num
        if den_sign > 0.0:
            result = 0.0 if num_sign > 0.0 else -0.0
        else:
            result = pi if num_sign > 0.0 else -pi
    # One zero: atan2(+y, +0) = +pi/2.
    elif den == 0.0:
        result = (pi / 2.0) if num > 0.0 else -(pi / 2.0)
    else:
        # General case: reduce to atan(t) with t in [0, 1].
        abs_num = ti.abs(num)
        abs_den = ti.abs(den)
        swapped = abs_num > abs_den
        t = ti.select(swapped, abs_den / abs_num, abs_num / abs_den)
        result = nu_atan_core(t)
        result = ti.select(swapped, pi / 2.0 - result, result)
        # Restore the quadrant from the signs of the two operands.
        if den < 0.0:
            result = pi - result if num >= 0.0 else result - pi
        if num < 0.0 and result > 0.0:
            result = -result
    return result


@ti.kernel
def nu_atan2(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n: ti.i32,
):
    """ONNX Atan2(y, x) elementwise with quadrant-correct approximation."""
    for i in range(n):
        y[i] = _atan2_approx(a[i], b[i])


ALL_ELEMENTWISE_KERNELS = [
    nu_binary_unary_scalar_rhs_div_sigmoid,
    nu_binary_unary_scalar_rhs_mul_sigmoid,
    nu_binary_unary_scalar_rhs_add_erf,
    nu_binary_unary_flat_mul_sigmoid,
    nu_binary_flat_mul,
    nu_binary_flat_div,
    nu_binary_flat_add,
    nu_binary_scalar_rhs_mul,
    nu_binary_scalar_rhs_div,
    nu_binary_scalar_rhs_add,
    nu_binary_unary_scalar_rhs_div_erf,
    nu_binary_flat_u2,
    nu_binary_scalar_rhs_u2,
    nu_binary_unary_scalar_rhs_u2,
    nu_unary_f32,
    nu_clip_f32,
    nu_clip_i64,
    nu_binary_flat,
    nu_binary_scalar_rhs,
    nu_binary_scalar_lhs,
    nu_binary_broadcast,
    nu_binary_broadcast4,
    nu_binary_channel_rhs,
    nu_binary_spatial_rhs,
    nu_binary_unary_broadcast,
    nu_binary_unary_broadcast4,
    nu_binary_unary_scalar_rhs,
    nu_binary_unary_flat,
    nu_add_sqrt_clip_broadcast,
    nu_sub_clip_sqrt_broadcast,
    nu_prelu,
    nu_binary_cmp_flat,
    nu_binary_cmp_scalar_rhs,
    nu_binary_cmp_scalar_lhs,
    nu_binary_cmp_broadcast,
    nu_and_i32,
    nu_or_i32,
        nu_xor_i32,
        nu_not_i32,
    nu_where_flat,
    nu_where_broadcast,
    nu_where_scalar_rhs,
    nu_where_scalar_lhs,
    nu_cast_f32_i32,
    nu_cast_f32_i64,
    nu_cast_i32_f32,
    nu_cast_i64_f32,
    nu_cast_i64_i32,
    nu_cast_i32_i64,
    nu_cast_i32_bool,
    nu_cast_f32_bool,
    nu_cast_bool_i32,
    nu_cast_bool_f32,
    nu_cast_f32_f32,
    nu_cast_i32_i32,
    nu_cast_i64_i64,
    nu_copy_f32,
    nu_copy_i32,
    nu_copy_i64,
    nu_bitwise_i32,
    nu_bitwise_i64,
    nu_bitwise_not_i32,
    nu_bitwise_not_i64,
    nu_bit_shift_i32,
    nu_bit_shift_i64,
    nu_isnan,
    nu_isinf,
    nu_isfinite,
    nu_atan2,
]
