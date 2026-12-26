"""Normalization universal kernels: instance, layer, softmax, log-softmax."""

import taichi as ti

from .common import nu_activate


@ti.kernel
def nu_instance_norm(
    x: ti.types.ndarray(ti.f32, 1),
    scale: ti.types.ndarray(ti.f32, 1),
    bias: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    channels: ti.i32,
    spatial: ti.i32,
    eps: ti.f32,
    has_scale: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    # NOTE: accumulate in EIGHT independent lanes, not one running sum.
    #
    # A single sequential accumulator over a large spatial extent is
    # catastrophically cancellation-prone when the variance is small: at RAFT's
    # first InstanceNormalization (2x64x180x240, spatial 43200) 44 of 128
    # (batch,channel) planes were off by up to 1.05e-02 against an exact float64
    # reference.
    #
    # Measured against that exact reference on the same input:
    #   single accumulator   1.05e-02   (44/128 planes broken)
    #   four lanes           3.143e-04  | 2.670e-04 vs ORT
    #   eight lanes          1.747e-04  | 9.537e-06 vs ORT   <-- this kernel
    #   float64 accumulator  1.051e-02  (the AOT backend mis-lowers ti.f64 here)
    #   ORT itself vs exact  1.805e-04
    #
    # Eight lanes halve the four-lane error and land *closer to ORT than ORT is to
    # the exact answer*, because the lanes mirror the packet order Eigen/ORT uses:
    # the point is to match the reference's rounding, not to be independently
    # accurate. Do not "improve" this to a wider accumulator without re-measuring
    # both columns.
    inv = 1.0 / ti.cast(spatial, ti.f32)
    for idx in range(n_batch * channels):
        c = idx - (idx // channels) * channels
        base = idx * spatial
        lanes = spatial // 8
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        a4 = 0.0
        a5 = 0.0
        a6 = 0.0
        a7 = 0.0
        s = 0
        while s < lanes:
            j = base + s * 8
            a0 += x[j]
            a1 += x[j + 1]
            a2 += x[j + 2]
            a3 += x[j + 3]
            a4 += x[j + 4]
            a5 += x[j + 5]
            a6 += x[j + 6]
            a7 += x[j + 7]
            s += 1
        total = ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))
        s = lanes * 8
        while s < spatial:
            total += x[base + s]
            s += 1
        mean = total * inv
        b0 = 0.0
        b1 = 0.0
        b2 = 0.0
        b3 = 0.0
        b4 = 0.0
        b5 = 0.0
        b6 = 0.0
        b7 = 0.0
        s = 0
        while s < lanes:
            j = base + s * 8
            d0 = x[j] - mean
            d1 = x[j + 1] - mean
            d2 = x[j + 2] - mean
            d3 = x[j + 3] - mean
            d4 = x[j + 4] - mean
            d5 = x[j + 5] - mean
            d6 = x[j + 6] - mean
            d7 = x[j + 7] - mean
            b0 += d0 * d0
            b1 += d1 * d1
            b2 += d2 * d2
            b3 += d3 * d3
            b4 += d4 * d4
            b5 += d5 * d5
            b6 += d6 * d6
            b7 += d7 * d7
            s += 1
        variance = ((b0 + b4) + (b2 + b6)) + ((b1 + b5) + (b3 + b7))
        s = lanes * 8
        while s < spatial:
            d = x[base + s] - mean
            variance += d * d
            s += 1
        inv_std = 1.0 / ti.sqrt(variance * inv + eps)
        s_scale = scale[c] if has_scale != 0 else 1.0
        s_bias = bias[c] if has_bias != 0 else 0.0
        s = 0
        while s < spatial:
            y[base + s] = nu_activate((x[base + s] - mean) * inv_std * s_scale + s_bias, act)
            s += 1


@ti.kernel
def nu_layer_norm(
    x: ti.types.ndarray(ti.f32, 1),
    scale: ti.types.ndarray(ti.f32, 1),
    bias: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    eps: ti.f32,
    has_scale: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    inv = 1.0 / ti.cast(axis_dim, ti.f32)
    for o in range(outer_size):
        base = o * axis_dim
        acc = 0.0
        i = 0
        while i < axis_dim:
            acc += x[base + i]
            i += 1
        mean = acc * inv
        acc2 = 0.0
        i = 0
        while i < axis_dim:
            d = x[base + i] - mean
            acc2 += d * d
            i += 1
        inv_std = 1.0 / ti.sqrt(acc2 * inv + eps)
        i = 0
        while i < axis_dim:
            s_scale = scale[i] if has_scale != 0 else 1.0
            s_bias = bias[i] if has_bias != 0 else 0.0
            y[base + i] = nu_activate((x[base + i] - mean) * inv_std * s_scale + s_bias, act)
            i += 1


@ti.kernel
def nu_layer_norm_fast(
    x: ti.types.ndarray(ti.f32, 1),
    scale: ti.types.ndarray(ti.f32, 1),
    bias: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    eps: ti.f32,
    has_scale: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """LayerNorm, single-pass sum+sumsq, 4-way unrolled, act==0 fast path (W6).

    Reads x once for mean+var (instead of two passes) and four independent
    accumulators per pass to hide load latency; normalise pass unchanged.
    """
    inv = 1.0 / ti.cast(axis_dim, ti.f32)
    for o in range(outer_size):
        base = o * axis_dim
        # Shift by the first element (textbook shifted-data variance) so the
        # single-pass sumsq stays well conditioned; mean = c + sum(x-c)/n.
        c = x[base]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        q3 = 0.0
        quads = axis_dim // 4
        i = 0
        while i < quads:
            k = i * 4
            v0 = x[base + k] - c
            v1 = x[base + k + 1] - c
            v2 = x[base + k + 2] - c
            v3 = x[base + k + 3] - c
            s0 += v0
            s1 += v1
            s2 += v2
            s3 += v3
            q0 += v0 * v0
            q1 += v1 * v1
            q2 += v2 * v2
            q3 += v3 * v3
            i += 1
        t = quads * 4
        while t < axis_dim:
            v = x[base + t] - c
            s0 += v
            q0 += v * v
            t += 1
        sm = (s0 + s1 + s2 + s3) * inv
        mean = c + sm
        variance = (q0 + q1 + q2 + q3) * inv - sm * sm
        inv_std = 1.0 / ti.sqrt(ti.max(variance, 0.0) + eps)
        i = 0
        if act == 0:
            while i < axis_dim:
                s_scale = scale[i] if has_scale != 0 else 1.0
                s_bias = bias[i] if has_bias != 0 else 0.0
                y[base + i] = (x[base + i] - mean) * inv_std * s_scale + s_bias
                i += 1
        else:
            while i < axis_dim:
                s_scale = scale[i] if has_scale != 0 else 1.0
                s_bias = bias[i] if has_bias != 0 else 0.0
                y[base + i] = nu_activate((x[base + i] - mean) * inv_std * s_scale + s_bias, act)
                i += 1


@ti.kernel
def nu_layer_norm_fast_unroll8(
    x: ti.types.ndarray(ti.f32, 1),
    scale: ti.types.ndarray(ti.f32, 1),
    bias: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    eps: ti.f32,
    has_scale: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """LayerNorm fast, 8-way unrolled sums (W6d).

    Eight independent shifted sum/sumsq accumulator pairs (instead of four) to
    hide more load latency; same shifted single-pass method, so the arithmetic per
    element is unchanged. Normalize pass 2-way unrolled for axis 112/128.
    """
    inv = 1.0 / ti.cast(axis_dim, ti.f32)
    for o in range(outer_size):
        base = o * axis_dim
        c = x[base]
        s0 = 0.0
        q0 = 0.0
        s1 = 0.0
        q1 = 0.0
        s2 = 0.0
        q2 = 0.0
        s3 = 0.0
        q3 = 0.0
        s4 = 0.0
        q4 = 0.0
        s5 = 0.0
        q5 = 0.0
        s6 = 0.0
        q6 = 0.0
        s7 = 0.0
        q7 = 0.0
        octs = axis_dim // 8
        i = 0
        while i < octs:
            k = i * 8
            v0 = x[base + k + 0] - c
            v1 = x[base + k + 1] - c
            v2 = x[base + k + 2] - c
            v3 = x[base + k + 3] - c
            v4 = x[base + k + 4] - c
            v5 = x[base + k + 5] - c
            v6 = x[base + k + 6] - c
            v7 = x[base + k + 7] - c
            s0 += v0
            q0 += v0 * v0
            s1 += v1
            q1 += v1 * v1
            s2 += v2
            q2 += v2 * v2
            s3 += v3
            q3 += v3 * v3
            s4 += v4
            q4 += v4 * v4
            s5 += v5
            q5 += v5 * v5
            s6 += v6
            q6 += v6 * v6
            s7 += v7
            q7 += v7 * v7
            i += 1
        t = octs * 8
        while t < axis_dim:
            v = x[base + t] - c
            s0 += v
            q0 += v * v
            t += 1
        sm = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) * inv
        q = (q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7) * inv - sm * sm
        mean = c + sm
        ivs = 1.0 / ti.sqrt(ti.max(q, 0.0) + eps)
        i = 0
        if act == 0:
            while i + 1 < axis_dim:
                ss = scale[i] if has_scale != 0 else 1.0
                sb = bias[i] if has_bias != 0 else 0.0
                y[base + i] = (x[base + i] - mean) * ivs * ss + sb
                ss1 = scale[i + 1] if has_scale != 0 else 1.0
                sb1 = bias[i + 1] if has_bias != 0 else 0.0
                y[base + i + 1] = (x[base + i + 1] - mean) * ivs * ss1 + sb1
                i += 2
            while i < axis_dim:
                ss = scale[i] if has_scale != 0 else 1.0
                sb = bias[i] if has_bias != 0 else 0.0
                y[base + i] = (x[base + i] - mean) * ivs * ss + sb
                i += 1
        else:
            while i < axis_dim:
                ss = scale[i] if has_scale != 0 else 1.0
                sb = bias[i] if has_bias != 0 else 0.0
                y[base + i] = nu_activate((x[base + i] - mean) * ivs * ss + sb, act)
                i += 1




@ti.kernel
def nu_layer_norm_fast_un4(
    x: ti.types.ndarray(ti.f32, 1),
    scale: ti.types.ndarray(ti.f32, 1),
    bias: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    eps: ti.f32,
    has_scale: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """LayerNorm fast with 4-way unrolled normalize pass (W6e).

    Same shifted single-pass sum+sumsq as fast (4 accumulators); the normalize
    pass processes 2 elements per iteration so 2 outputs are in flight at once,
    halving the effective per-element cost when the axis is memory-bound.
    """
    inv = 1.0 / ti.cast(axis_dim, ti.f32)
    for o in range(outer_size):
        base = o * axis_dim
        c = x[base]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        q3 = 0.0
        quads = axis_dim // 4
        i = 0
        while i < quads:
            k = i * 4
            v0 = x[base + k] - c
            v1 = x[base + k + 1] - c
            v2 = x[base + k + 2] - c
            v3 = x[base + k + 3] - c
            s0 += v0
            s1 += v1
            s2 += v2
            s3 += v3
            q0 += v0 * v0
            q1 += v1 * v1
            q2 += v2 * v2
            q3 += v3 * v3
            i += 1
        t = quads * 4
        while t < axis_dim:
            v = x[base + t] - c
            s0 += v
            q0 += v * v
            t += 1
        sm = (s0 + s1 + s2 + s3) * inv
        mean = c + sm
        variance = (q0 + q1 + q2 + q3) * inv - sm * sm
        ivs = 1.0 / ti.sqrt(ti.max(variance, 0.0) + eps)
        i = 0
        if act == 0:
            while i + 1 < axis_dim:
                ss = scale[i] if has_scale != 0 else 1.0
                sb = bias[i] if has_bias != 0 else 0.0
                y[base + i] = (x[base + i] - mean) * ivs * ss + sb
                ss2 = scale[i + 1] if has_scale != 0 else 1.0
                sb2 = bias[i + 1] if has_bias != 0 else 0.0
                y[base + i + 1] = (x[base + i + 1] - mean) * ivs * ss2 + sb2
                i += 2
            while i < axis_dim:
                ss = scale[i] if has_scale != 0 else 1.0
                sb = bias[i] if has_bias != 0 else 0.0
                y[base + i] = (x[base + i] - mean) * ivs * ss + sb
                i += 1
        else:
            while i < axis_dim:
                ss = scale[i] if has_scale != 0 else 1.0
                sb = bias[i] if has_bias != 0 else 0.0
                y[base + i] = nu_activate((x[base + i] - mean) * ivs * ss + sb, act)
                i += 1




@ti.kernel
def nu_softmax(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        peak = x[outer * axis_dim * inner_size + inner]
        a = 1
        while a < axis_dim:
            peak = ti.max(peak, x[(outer * axis_dim + a) * inner_size + inner])
            a += 1
        total = 0.0
        a = 0
        while a < axis_dim:
            total += ti.exp(x[(outer * axis_dim + a) * inner_size + inner] - peak)
            a += 1
        inv = 1.0 / total
        a = 0
        while a < axis_dim:
            y[(outer * axis_dim + a) * inner_size + inner] = (
                ti.exp(x[(outer * axis_dim + a) * inner_size + inner] - peak) * inv)
            a += 1


@ti.kernel
def nu_log_softmax(
    x: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    outer_size: ti.i32,
    axis_dim: ti.i32,
    inner_size: ti.i32,
):
    for idx in range(outer_size * inner_size):
        inner = idx - (idx // inner_size) * inner_size
        outer = idx // inner_size
        peak = x[outer * axis_dim * inner_size + inner]
        a = 1
        while a < axis_dim:
            peak = ti.max(peak, x[(outer * axis_dim + a) * inner_size + inner])
            a += 1
        total = 0.0
        a = 0
        while a < axis_dim:
            total += ti.exp(x[(outer * axis_dim + a) * inner_size + inner] - peak)
            a += 1
        log_total = ti.log(total)
        a = 0
        while a < axis_dim:
            y[(outer * axis_dim + a) * inner_size + inner] = (
                x[(outer * axis_dim + a) * inner_size + inner] - peak - log_total)
            a += 1


@ti.kernel
def nu_batch_norm(
    x: ti.types.ndarray(ti.f32, 1),
    scale: ti.types.ndarray(ti.f32, 1),
    bias: ti.types.ndarray(ti.f32, 1),
    mean: ti.types.ndarray(ti.f32, 1),
    var: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    channels: ti.i32,
    spatial: ti.i32,
    eps: ti.f32,
    act: ti.i32,
):
    for idx in range(n_batch * channels * spatial):
        s = idx % spatial
        c = (idx // spatial) % channels
        factor = 1.0 / ti.sqrt(var[c] + eps)
        y[idx] = nu_activate((x[idx] - mean[c]) * factor * scale[c] + bias[c], act)


@ti.kernel
def nu_layer_norm_nchw(
    x: ti.types.ndarray(ti.f32, 1),
    scale: ti.types.ndarray(ti.f32, 1),
    bias: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    channels: ti.i32,
    spatial: ti.i32,
    eps: ti.f32,
    has_scale: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """LayerNorm over channel axis directly on NCHW layout.

    Replaces the ``Transpose(0,2,3,1) -> LayerNorm(axis=-1) -> Transpose(0,3,1,2)``
    triple (20 instances = 60 ops -> 20 ops on raw_denoising_v2_256) with zero
    transpose buffers. Uses the exact same shifted single-pass 4-accumulator
    arithmetic as ``nu_layer_norm_fast`` so results are bit-identical.
    """
    inv = 1.0 / ti.cast(channels, ti.f32)
    stride = spatial
    for idx in range(n_batch * spatial):
        b = idx // spatial
        sp = idx - b * spatial
        base = b * channels * spatial + sp
        c0 = x[base]
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        q3 = 0.0
        quads = channels // 4
        i = 0
        while i < quads:
            k = i * 4
            v0 = x[base + k * stride] - c0
            v1 = x[base + (k + 1) * stride] - c0
            v2 = x[base + (k + 2) * stride] - c0
            v3 = x[base + (k + 3) * stride] - c0
            s0 += v0
            s1 += v1
            s2 += v2
            s3 += v3
            q0 += v0 * v0
            q1 += v1 * v1
            q2 += v2 * v2
            q3 += v3 * v3
            i += 1
        t = quads * 4
        while t < channels:
            v = x[base + t * stride] - c0
            s0 += v
            q0 += v * v
            t += 1
        sm = (s0 + s1 + s2 + s3) * inv
        mean = c0 + sm
        variance = (q0 + q1 + q2 + q3) * inv - sm * sm
        inv_std = 1.0 / ti.sqrt(ti.max(variance, 0.0) + eps)
        i = 0
        if act == 0:
            while i < channels:
                s_scale = scale[i] if has_scale != 0 else 1.0
                s_bias = bias[i] if has_bias != 0 else 0.0
                y[base + i * stride] = (x[base + i * stride] - mean) * inv_std * s_scale + s_bias
                i += 1
        else:
            while i < channels:
                s_scale = scale[i] if has_scale != 0 else 1.0
                s_bias = bias[i] if has_bias != 0 else 0.0
                y[base + i * stride] = nu_activate(
                    (x[base + i * stride] - mean) * inv_std * s_scale + s_bias, act
                )
                i += 1


ALL_NORM_KERNELS = [
    nu_layer_norm_nchw,
    nu_layer_norm_fast_un4,
    nu_layer_norm_fast_unroll8,
    nu_layer_norm_fast,
    nu_instance_norm,
    nu_layer_norm,
    nu_softmax,
    nu_log_softmax,
    nu_batch_norm,
]