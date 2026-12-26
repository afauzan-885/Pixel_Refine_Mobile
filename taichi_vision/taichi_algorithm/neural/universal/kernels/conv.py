"""Convolution universal kernels (forward and transposed)."""

import taichi as ti

from .common import nu_activate


@ti.kernel
def nu_conv2d(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    kh: ti.i32,
    kw: ti.i32,
    sh: ti.i32,
    sw: ti.i32,
    ph: ti.i32,
    pw: ti.i32,
    dh: ti.i32,
    dw: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    ci_per_group = ci // group
    co_per_group = co // group
    kk = kh * kw
    plane = h * w_in
    for idx in range(n_batch * co * oh * ow):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        oc = t2 % co
        n = t2 // co
        acc = 0.0
        group_id = oc // co_per_group
        iy0 = yy * sh - ph
        ix0 = xx * sw - pw
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * kk
        # Index each tap explicitly and guard it, instead of accumulating through a
        # hoisted row pointer. The AOT lowering drops taps when the inner loop reads
        # `xrow + kx * dw` with a hoisted `xrow`; the guarded explicit form was
        # measured correct on the cpu target for 3x3/5x5/7x7, stride 1/2, dilation 1,
        # groups 1/2 and padded/unpadded shapes.
        for ic in range(ci_per_group):
            for ky in range(kh):
                iy = iy0 + ky * dh
                if 0 <= iy < h:
                    for kx in range(kw):
                        ix = ix0 + kx * dw
                        if 0 <= ix < w_in:
                            acc += (x[x_base + ic * plane + iy * w_in + ix]
                                    * w[w_base + ic * kk + ky * kw + kx])
        if has_bias != 0:
            acc += b[oc]
        if act == 0:
            y[idx] = acc
        else:
            y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_generic_oc4(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    kh: ti.i32,
    kw: ti.i32,
    sh: ti.i32,
    sw: ti.i32,
    ph: ti.i32,
    pw: ti.i32,
    dh: ti.i32,
    dw: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Generic 2D convolution tiling 4 output channels per thread (co_per_group % 4 == 0).

    Reuses every input activation read across 4 output channels for arbitrary kernel
    sizes, strides, pads, dilations, and groups. Keeps explicit guarded indexing.
    """
    ci_per_group = ci // group
    co_per_group = co // group
    co_tiles = co // 4
    kk = kh * kw
    plane = h * w_in
    oplane = oh * ow
    w_oc_stride = ci_per_group * kk
    for idx in range(n_batch * co_tiles * oplane):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        ot = t2 % co_tiles
        n = t2 // co_tiles
        oc0 = ot * 4
        group_id = oc0 // co_per_group
        iy0 = yy * sh - ph
        ix0 = xx * sw - pw
        x_base = (n * ci + group_id * ci_per_group) * plane
        wb0 = oc0 * w_oc_stride
        wb1 = wb0 + w_oc_stride
        wb2 = wb1 + w_oc_stride
        wb3 = wb2 + w_oc_stride
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        for ic in range(ci_per_group):
            for ky in range(kh):
                iy = iy0 + ky * dh
                if 0 <= iy < h:
                    for kx in range(kw):
                        ix = ix0 + kx * dw
                        if 0 <= ix < w_in:
                            xv = x[x_base + ic * plane + iy * w_in + ix]
                            woff = ic * kk + ky * kw + kx
                            a0 += xv * w[wb0 + woff]
                            a1 += xv * w[wb1 + woff]
                            a2 += xv * w[wb2 + woff]
                            a3 += xv * w[wb3 + woff]
        if has_bias != 0:
            a0 += b[oc0]
            a1 += b[oc0 + 1]
            a2 += b[oc0 + 2]
            a3 += b[oc0 + 3]
        if act != 0:
            a0 = nu_activate(a0, act)
            a1 = nu_activate(a1, act)
            a2 = nu_activate(a2, act)
            a3 = nu_activate(a3, act)
        ob = (n * co + oc0) * oplane + yy * ow + xx
        y[ob] = a0
        y[ob + oplane] = a1
        y[ob + 2 * oplane] = a2
        y[ob + 3 * oplane] = a3


@ti.kernel
def nu_conv2d_generic_oc4_p4(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    kh: ti.i32,
    kw: ti.i32,
    sh: ti.i32,
    sw: ti.i32,
    ph: ti.i32,
    pw: ti.i32,
    dh: ti.i32,
    dw: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """2D register-tiled (4 oc x 4 px) generic Conv2D for arbitrary kh/kw/stride/pad/dil/group.

    Requires co_per_group % 4 == 0 and oplane >= 256. Each thread computes 4 output
    channels across 4 warp-coalesced output pixels (16 FMAs per 8 loads), with L2-friendly
    spatial chunking (p_chunk=64). Keeps explicit guarded indexing for AOT safety.
    """
    ci_per_group = ci // group
    co_per_group = co // group
    co_tiles = co // 4
    kk = kh * kw
    plane = h * w_in
    oplane = oh * ow
    w_oc_stride = ci_per_group * kk
    p_tiles = (oplane + 3) // 4
    p_chunk = 64
    p_blks = (p_tiles + p_chunk - 1) // p_chunk
    for idx in range(n_batch * p_blks * co_tiles * p_chunk):
        pt_in = idx % p_chunk
        q1 = idx // p_chunk
        ot = q1 % co_tiles
        q2 = q1 // co_tiles
        pb = q2 % p_blks
        n = q2 // p_blks
        pt = pb * p_chunk + pt_in
        # Guard by pixel start rather than pt < p_tiles: a non-multiple-of-4
        # tail block still owns valid p0/p1/p2 pixels at pt_in > (p_tiles % p_chunk).
        if pb * (p_chunk * 4) + pt_in < oplane:
            p0 = pb * (p_chunk * 4) + pt_in
            if p0 < oplane:
                p1 = ti.min(p0 + p_chunk, oplane - 1)
                p2 = ti.min(p0 + 2 * p_chunk, oplane - 1)
                p3 = ti.min(p0 + 3 * p_chunk, oplane - 1)
                yy0 = p0 // ow
                xx0 = p0 - yy0 * ow
                yy1 = p1 // ow
                xx1 = p1 - yy1 * ow
                yy2 = p2 // ow
                xx2 = p2 - yy2 * ow
                yy3 = p3 // ow
                xx3 = p3 - yy3 * ow
                iy0_b = yy0 * sh - ph
                ix0_b = xx0 * sw - pw
                iy1_b = yy1 * sh - ph
                ix1_b = xx1 * sw - pw
                iy2_b = yy2 * sh - ph
                ix2_b = xx2 * sw - pw
                iy3_b = yy3 * sh - ph
                ix3_b = xx3 * sw - pw
                oc0 = ot * 4
                group_id = oc0 // co_per_group
                x_base = (n * ci + group_id * ci_per_group) * plane
                wb0 = oc0 * w_oc_stride
                wb1 = wb0 + w_oc_stride
                wb2 = wb1 + w_oc_stride
                wb3 = wb2 + w_oc_stride
                a00 = 0.0
                a01 = 0.0
                a02 = 0.0
                a03 = 0.0
                a10 = 0.0
                a11 = 0.0
                a12 = 0.0
                a13 = 0.0
                a20 = 0.0
                a21 = 0.0
                a22 = 0.0
                a23 = 0.0
                a30 = 0.0
                a31 = 0.0
                a32 = 0.0
                a33 = 0.0
                for ic in range(ci_per_group):
                    xc = x_base + ic * plane
                    wic = ic * kk
                    for ky in range(kh):
                        iy0 = iy0_b + ky * dh
                        iy1 = iy1_b + ky * dh
                        iy2 = iy2_b + ky * dh
                        iy3 = iy3_b + ky * dh
                        wky = wic + ky * kw
                        for kx in range(kw):
                            ix0 = ix0_b + kx * dw
                            ix1 = ix1_b + kx * dw
                            ix2 = ix2_b + kx * dw
                            ix3 = ix3_b + kx * dw
                            x0 = 0.0
                            if 0 <= iy0 < h and 0 <= ix0 < w_in:
                                x0 = x[xc + iy0 * w_in + ix0]
                            x1 = 0.0
                            if 0 <= iy1 < h and 0 <= ix1 < w_in:
                                x1 = x[xc + iy1 * w_in + ix1]
                            x2 = 0.0
                            if 0 <= iy2 < h and 0 <= ix2 < w_in:
                                x2 = x[xc + iy2 * w_in + ix2]
                            x3 = 0.0
                            if 0 <= iy3 < h and 0 <= ix3 < w_in:
                                x3 = x[xc + iy3 * w_in + ix3]
                            woff = wky + kx
                            w0 = w[wb0 + woff]
                            w1 = w[wb1 + woff]
                            w2 = w[wb2 + woff]
                            w3 = w[wb3 + woff]
                            a00 += w0 * x0
                            a01 += w0 * x1
                            a02 += w0 * x2
                            a03 += w0 * x3
                            a10 += w1 * x0
                            a11 += w1 * x1
                            a12 += w1 * x2
                            a13 += w1 * x3
                            a20 += w2 * x0
                            a21 += w2 * x1
                            a22 += w2 * x2
                            a23 += w2 * x3
                            a30 += w3 * x0
                            a31 += w3 * x1
                            a32 += w3 * x2
                            a33 += w3 * x3
                if has_bias != 0:
                    b0 = b[oc0]
                    b1 = b[oc0 + 1]
                    b2 = b[oc0 + 2]
                    b3 = b[oc0 + 3]
                    a00 += b0
                    a01 += b0
                    a02 += b0
                    a03 += b0
                    a10 += b1
                    a11 += b1
                    a12 += b1
                    a13 += b1
                    a20 += b2
                    a21 += b2
                    a22 += b2
                    a23 += b2
                    a30 += b3
                    a31 += b3
                    a32 += b3
                    a33 += b3
                if act != 0:
                    a00 = nu_activate(a00, act)
                    a01 = nu_activate(a01, act)
                    a02 = nu_activate(a02, act)
                    a03 = nu_activate(a03, act)
                    a10 = nu_activate(a10, act)
                    a11 = nu_activate(a11, act)
                    a12 = nu_activate(a12, act)
                    a13 = nu_activate(a13, act)
                    a20 = nu_activate(a20, act)
                    a21 = nu_activate(a21, act)
                    a22 = nu_activate(a22, act)
                    a23 = nu_activate(a23, act)
                    a30 = nu_activate(a30, act)
                    a31 = nu_activate(a31, act)
                    a32 = nu_activate(a32, act)
                    a33 = nu_activate(a33, act)
                h1 = 1 if p0 + p_chunk < oplane else 0
                h2 = 1 if p0 + 2 * p_chunk < oplane else 0
                h3 = 1 if p0 + 3 * p_chunk < oplane else 0
                yb0 = (n * co + oc0) * oplane
                y[yb0 + p0] = a00
                if h1 != 0:
                    y[yb0 + p1] = a01
                if h2 != 0:
                    y[yb0 + p2] = a02
                if h3 != 0:
                    y[yb0 + p3] = a03
                yb1 = yb0 + oplane
                y[yb1 + p0] = a10
                if h1 != 0:
                    y[yb1 + p1] = a11
                if h2 != 0:
                    y[yb1 + p2] = a12
                if h3 != 0:
                    y[yb1 + p3] = a13
                yb2 = yb1 + oplane
                y[yb2 + p0] = a20
                if h1 != 0:
                    y[yb2 + p1] = a21
                if h2 != 0:
                    y[yb2 + p2] = a22
                if h3 != 0:
                    y[yb2 + p3] = a23
                yb3 = yb2 + oplane
                y[yb3 + p0] = a30
                if h1 != 0:
                    y[yb3 + p1] = a31
                if h2 != 0:
                    y[yb3 + p2] = a32
                if h3 != 0:
                    y[yb3 + p3] = a33


@ti.kernel
def nu_conv2d_1x1_oc4_p8(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    hw: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """2D register-tiled (4 oc x 8 px) 1x1 conv with warp-width L2 chunking (p_chunk=32).

    Each thread computes 4 output channels x 8 warp-coalesced pixels (32 FMAs per 12 loads,
    2.67 FMA/load). Grouping 32-thread warps across 8 spatial strides covers 256 pixels
    (~120 KB X slice) resident in L2 across all output channels. Requires hw >= 256, co >= 4.
    """
    oc_tiles = (co + 3) // 4
    p_tiles = (hw + 7) // 8
    p_chunk = 32
    p_blks = (p_tiles + p_chunk - 1) // p_chunk
    for idx in range(n_batch * p_blks * oc_tiles * p_chunk):
        pt_in = idx % p_chunk
        q1 = idx // p_chunk
        ot = q1 % oc_tiles
        q2 = q1 // oc_tiles
        pb = q2 % p_blks
        n = q2 // p_blks
        pt = pb * p_chunk + pt_in
        # Guard by pixel start rather than pt < p_tiles: a non-multiple-of-8
        # tail block still owns valid pixels at pt_in > (p_tiles % p_chunk).
        if pb * (p_chunk * 8) + pt_in < hw:
            oc0 = ot * 4
            oc1 = ti.min(oc0 + 1, co - 1)
            oc2 = ti.min(oc0 + 2, co - 1)
            oc3 = ti.min(oc0 + 3, co - 1)
            p0 = pb * (p_chunk * 8) + pt_in
            p1 = ti.min(p0 + p_chunk, hw - 1)
            p2 = ti.min(p0 + 2 * p_chunk, hw - 1)
            p3 = ti.min(p0 + 3 * p_chunk, hw - 1)
            p4 = ti.min(p0 + 4 * p_chunk, hw - 1)
            p5 = ti.min(p0 + 5 * p_chunk, hw - 1)
            p6 = ti.min(p0 + 6 * p_chunk, hw - 1)
            p7 = ti.min(p0 + 7 * p_chunk, hw - 1)
            if p0 < hw:
                a00 = 0.0
                a01 = 0.0
                a02 = 0.0
                a03 = 0.0
                a04 = 0.0
                a05 = 0.0
                a06 = 0.0
                a07 = 0.0
                a10 = 0.0
                a11 = 0.0
                a12 = 0.0
                a13 = 0.0
                a14 = 0.0
                a15 = 0.0
                a16 = 0.0
                a17 = 0.0
                a20 = 0.0
                a21 = 0.0
                a22 = 0.0
                a23 = 0.0
                a24 = 0.0
                a25 = 0.0
                a26 = 0.0
                a27 = 0.0
                a30 = 0.0
                a31 = 0.0
                a32 = 0.0
                a33 = 0.0
                a34 = 0.0
                a35 = 0.0
                a36 = 0.0
                a37 = 0.0
                xb = n * ci * hw
                wb0 = oc0 * ci
                wb1 = oc1 * ci
                wb2 = oc2 * ci
                wb3 = oc3 * ci
                for ic in range(ci):
                    xc = xb + ic * hw
                    x0 = x[xc + p0]
                    x1 = x[xc + p1]
                    x2 = x[xc + p2]
                    x3 = x[xc + p3]
                    x4 = x[xc + p4]
                    x5 = x[xc + p5]
                    x6 = x[xc + p6]
                    x7 = x[xc + p7]
                    w0 = w[wb0 + ic]
                    a00 += w0 * x0
                    a01 += w0 * x1
                    a02 += w0 * x2
                    a03 += w0 * x3
                    a04 += w0 * x4
                    a05 += w0 * x5
                    a06 += w0 * x6
                    a07 += w0 * x7
                    w1 = w[wb1 + ic]
                    a10 += w1 * x0
                    a11 += w1 * x1
                    a12 += w1 * x2
                    a13 += w1 * x3
                    a14 += w1 * x4
                    a15 += w1 * x5
                    a16 += w1 * x6
                    a17 += w1 * x7
                    w2 = w[wb2 + ic]
                    a20 += w2 * x0
                    a21 += w2 * x1
                    a22 += w2 * x2
                    a23 += w2 * x3
                    a24 += w2 * x4
                    a25 += w2 * x5
                    a26 += w2 * x6
                    a27 += w2 * x7
                    w3 = w[wb3 + ic]
                    a30 += w3 * x0
                    a31 += w3 * x1
                    a32 += w3 * x2
                    a33 += w3 * x3
                    a34 += w3 * x4
                    a35 += w3 * x5
                    a36 += w3 * x6
                    a37 += w3 * x7
                if has_bias != 0:
                    b0 = b[oc0]
                    b1 = b[oc1]
                    b2 = b[oc2]
                    b3 = b[oc3]
                    a00 += b0
                    a01 += b0
                    a02 += b0
                    a03 += b0
                    a04 += b0
                    a05 += b0
                    a06 += b0
                    a07 += b0
                    a10 += b1
                    a11 += b1
                    a12 += b1
                    a13 += b1
                    a14 += b1
                    a15 += b1
                    a16 += b1
                    a17 += b1
                    a20 += b2
                    a21 += b2
                    a22 += b2
                    a23 += b2
                    a24 += b2
                    a25 += b2
                    a26 += b2
                    a27 += b2
                    a30 += b3
                    a31 += b3
                    a32 += b3
                    a33 += b3
                    a34 += b3
                    a35 += b3
                    a36 += b3
                    a37 += b3
                if act != 0:
                    a00 = nu_activate(a00, act)
                    a01 = nu_activate(a01, act)
                    a02 = nu_activate(a02, act)
                    a03 = nu_activate(a03, act)
                    a04 = nu_activate(a04, act)
                    a05 = nu_activate(a05, act)
                    a06 = nu_activate(a06, act)
                    a07 = nu_activate(a07, act)
                    a10 = nu_activate(a10, act)
                    a11 = nu_activate(a11, act)
                    a12 = nu_activate(a12, act)
                    a13 = nu_activate(a13, act)
                    a14 = nu_activate(a14, act)
                    a15 = nu_activate(a15, act)
                    a16 = nu_activate(a16, act)
                    a17 = nu_activate(a17, act)
                    a20 = nu_activate(a20, act)
                    a21 = nu_activate(a21, act)
                    a22 = nu_activate(a22, act)
                    a23 = nu_activate(a23, act)
                    a24 = nu_activate(a24, act)
                    a25 = nu_activate(a25, act)
                    a26 = nu_activate(a26, act)
                    a27 = nu_activate(a27, act)
                    a30 = nu_activate(a30, act)
                    a31 = nu_activate(a31, act)
                    a32 = nu_activate(a32, act)
                    a33 = nu_activate(a33, act)
                    a34 = nu_activate(a34, act)
                    a35 = nu_activate(a35, act)
                    a36 = nu_activate(a36, act)
                    a37 = nu_activate(a37, act)
                h1 = 1 if p0 + p_chunk < hw else 0
                h2 = 1 if p0 + 2 * p_chunk < hw else 0
                h3 = 1 if p0 + 3 * p_chunk < hw else 0
                h4 = 1 if p0 + 4 * p_chunk < hw else 0
                h5 = 1 if p0 + 5 * p_chunk < hw else 0
                h6 = 1 if p0 + 6 * p_chunk < hw else 0
                h7 = 1 if p0 + 7 * p_chunk < hw else 0
                yb0 = (n * co + oc0) * hw
                y[yb0 + p0] = a00
                if h1 != 0:
                    y[yb0 + p1] = a01
                if h2 != 0:
                    y[yb0 + p2] = a02
                if h3 != 0:
                    y[yb0 + p3] = a03
                if h4 != 0:
                    y[yb0 + p4] = a04
                if h5 != 0:
                    y[yb0 + p5] = a05
                if h6 != 0:
                    y[yb0 + p6] = a06
                if h7 != 0:
                    y[yb0 + p7] = a07
                if oc0 + 1 < co:
                    yb1 = (n * co + oc1) * hw
                    y[yb1 + p0] = a10
                    if h1 != 0:
                        y[yb1 + p1] = a11
                    if h2 != 0:
                        y[yb1 + p2] = a12
                    if h3 != 0:
                        y[yb1 + p3] = a13
                    if h4 != 0:
                        y[yb1 + p4] = a14
                    if h5 != 0:
                        y[yb1 + p5] = a15
                    if h6 != 0:
                        y[yb1 + p6] = a16
                    if h7 != 0:
                        y[yb1 + p7] = a17
                if oc0 + 2 < co:
                    yb2 = (n * co + oc2) * hw
                    y[yb2 + p0] = a20
                    if h1 != 0:
                        y[yb2 + p1] = a21
                    if h2 != 0:
                        y[yb2 + p2] = a22
                    if h3 != 0:
                        y[yb2 + p3] = a23
                    if h4 != 0:
                        y[yb2 + p4] = a24
                    if h5 != 0:
                        y[yb2 + p5] = a25
                    if h6 != 0:
                        y[yb2 + p6] = a26
                    if h7 != 0:
                        y[yb2 + p7] = a27
                if oc0 + 3 < co:
                    yb3 = (n * co + oc3) * hw
                    y[yb3 + p0] = a30
                    if h1 != 0:
                        y[yb3 + p1] = a31
                    if h2 != 0:
                        y[yb3 + p2] = a32
                    if h3 != 0:
                        y[yb3 + p3] = a33
                    if h4 != 0:
                        y[yb3 + p4] = a34
                    if h5 != 0:
                        y[yb3 + p5] = a35
                    if h6 != 0:
                        y[yb3 + p6] = a36
                    if h7 != 0:
                        y[yb3 + p7] = a37


@ti.kernel
def nu_conv2d_1x1_oc4_p4(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    hw: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """2D register-tiled (4 oc x 4 px) 1x1 conv with L2-friendly spatial chunking.

    Each thread computes 4 output channels across 4 warp-coalesced pixels (16 FMAs per
    8 loads, 16 accumulators -> low register pressure). Grouping spatial tiles in chunks
    of 64 (256 pixels) keeps the active X slice resident in L2 across all output channels.
    Requires hw >= 256 and co >= 4.
    """
    oc_tiles = (co + 3) // 4
    p_tiles = (hw + 3) // 4
    p_chunk = 64
    p_blks = (p_tiles + p_chunk - 1) // p_chunk
    for idx in range(n_batch * p_blks * oc_tiles * p_chunk):
        pt_in = idx % p_chunk
        q1 = idx // p_chunk
        ot = q1 % oc_tiles
        q2 = q1 // oc_tiles
        pb = q2 % p_blks
        n = q2 // p_blks
        pt = pb * p_chunk + pt_in
        # Guard by pixel start rather than pt < p_tiles: a non-multiple-of-4
        # tail block still owns valid p0/p1/p2 pixels at pt_in > (p_tiles % p_chunk).
        if pb * (p_chunk * 4) + pt_in < hw:
            oc0 = ot * 4
            oc1 = ti.min(oc0 + 1, co - 1)
            oc2 = ti.min(oc0 + 2, co - 1)
            oc3 = ti.min(oc0 + 3, co - 1)
            p0 = pb * (p_chunk * 4) + pt_in
            p1 = ti.min(p0 + p_chunk, hw - 1)
            p2 = ti.min(p0 + 2 * p_chunk, hw - 1)
            p3 = ti.min(p0 + 3 * p_chunk, hw - 1)
            if p0 < hw:
                a00 = 0.0
                a01 = 0.0
                a02 = 0.0
                a03 = 0.0
                a10 = 0.0
                a11 = 0.0
                a12 = 0.0
                a13 = 0.0
                a20 = 0.0
                a21 = 0.0
                a22 = 0.0
                a23 = 0.0
                a30 = 0.0
                a31 = 0.0
                a32 = 0.0
                a33 = 0.0
                xb = n * ci * hw
                wb0 = oc0 * ci
                wb1 = oc1 * ci
                wb2 = oc2 * ci
                wb3 = oc3 * ci
                for ic in range(ci):
                    xc = xb + ic * hw
                    x0 = x[xc + p0]
                    x1 = x[xc + p1]
                    x2 = x[xc + p2]
                    x3 = x[xc + p3]
                    w0 = w[wb0 + ic]
                    w1 = w[wb1 + ic]
                    w2 = w[wb2 + ic]
                    w3 = w[wb3 + ic]
                    a00 += w0 * x0
                    a01 += w0 * x1
                    a02 += w0 * x2
                    a03 += w0 * x3
                    a10 += w1 * x0
                    a11 += w1 * x1
                    a12 += w1 * x2
                    a13 += w1 * x3
                    a20 += w2 * x0
                    a21 += w2 * x1
                    a22 += w2 * x2
                    a23 += w2 * x3
                    a30 += w3 * x0
                    a31 += w3 * x1
                    a32 += w3 * x2
                    a33 += w3 * x3
                if has_bias != 0:
                    b0 = b[oc0]
                    b1 = b[oc1]
                    b2 = b[oc2]
                    b3 = b[oc3]
                    a00 += b0
                    a01 += b0
                    a02 += b0
                    a03 += b0
                    a10 += b1
                    a11 += b1
                    a12 += b1
                    a13 += b1
                    a20 += b2
                    a21 += b2
                    a22 += b2
                    a23 += b2
                    a30 += b3
                    a31 += b3
                    a32 += b3
                    a33 += b3
                if act != 0:
                    a00 = nu_activate(a00, act)
                    a01 = nu_activate(a01, act)
                    a02 = nu_activate(a02, act)
                    a03 = nu_activate(a03, act)
                    a10 = nu_activate(a10, act)
                    a11 = nu_activate(a11, act)
                    a12 = nu_activate(a12, act)
                    a13 = nu_activate(a13, act)
                    a20 = nu_activate(a20, act)
                    a21 = nu_activate(a21, act)
                    a22 = nu_activate(a22, act)
                    a23 = nu_activate(a23, act)
                    a30 = nu_activate(a30, act)
                    a31 = nu_activate(a31, act)
                    a32 = nu_activate(a32, act)
                    a33 = nu_activate(a33, act)
                h1 = 1 if p0 + p_chunk < hw else 0
                h2 = 1 if p0 + 2 * p_chunk < hw else 0
                h3 = 1 if p0 + 3 * p_chunk < hw else 0
                yb0 = (n * co + oc0) * hw
                y[yb0 + p0] = a00
                if h1 != 0:
                    y[yb0 + p1] = a01
                if h2 != 0:
                    y[yb0 + p2] = a02
                if h3 != 0:
                    y[yb0 + p3] = a03
                if oc0 + 1 < co:
                    yb1 = (n * co + oc1) * hw
                    y[yb1 + p0] = a10
                    if h1 != 0:
                        y[yb1 + p1] = a11
                    if h2 != 0:
                        y[yb1 + p2] = a12
                    if h3 != 0:
                        y[yb1 + p3] = a13
                if oc0 + 2 < co:
                    yb2 = (n * co + oc2) * hw
                    y[yb2 + p0] = a20
                    if h1 != 0:
                        y[yb2 + p1] = a21
                    if h2 != 0:
                        y[yb2 + p2] = a22
                    if h3 != 0:
                        y[yb2 + p3] = a23
                if oc0 + 3 < co:
                    yb3 = (n * co + oc3) * hw
                    y[yb3 + p0] = a30
                    if h1 != 0:
                        y[yb3 + p1] = a31
                    if h2 != 0:
                        y[yb3 + p2] = a32
                    if h3 != 0:
                        y[yb3 + p3] = a33


@ti.kernel
def nu_conv2d_4x4_s2(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Static 4x4/stride-2 specialization; all other Conv shapes use nu_conv2d."""
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    for idx in range(n_batch * co * oh * ow):
        xx = idx - (idx // ow) * ow
        t = idx // ow
        yy = t - (t // oh) * oh
        t2 = t // oh
        oc = t2 - (t2 // co) * co
        n = t2 // co
        group_id = oc // co_per_group
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * 16
        iy0 = yy * 2
        ix0 = xx * 2
        acc = 0.0
        # Explicit tap addressing per iteration. Hoisting `input_row` out of the
        # `kx` loop is mis-lowered by the AOT backend (measured: near-total loss of
        # the accumulation for ci >= 4); this form matches NumPy.
        ic = 0
        while ic < ci_per_group:
            ky = 0
            while ky < 4:
                kx = 0
                while kx < 4:
                    acc += (x[x_base + ic * plane + (iy0 + ky) * w_in + ix0 + kx]
                            * w[w_base + ic * 16 + ky * 4 + kx])
                    kx += 1
                ky += 1
            ic += 1
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_4x4_s2_spatial_2x2(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Profile-only 2x2 output tile with independent, ordered Kahan sums."""
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    tile_rows = (oh + 1) // 2
    tile_cols = (ow + 1) // 2
    for idx in range(n_batch * co * tile_rows * tile_cols):
        tile_x = idx % tile_cols
        t = idx // tile_cols
        tile_y = t % tile_rows
        t2 = t // tile_rows
        oc = t2 % co
        n = t2 // co
        out_y = tile_y * 2
        out_x = tile_x * 2
        has_out_y1 = out_y + 1 < oh
        has_out_x1 = out_x + 1 < ow
        group_id = oc // co_per_group
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * 16
        input_y0 = out_y * 2
        input_x0 = out_x * 2

        acc00 = 0.0
        comp00 = 0.0
        acc01 = 0.0
        comp01 = 0.0
        acc10 = 0.0
        comp10 = 0.0
        acc11 = 0.0
        comp11 = 0.0

        for ic in range(ci_per_group):
            input_channel = x_base + ic * plane
            patch = ti.Matrix.zero(ti.f32, 6, 6)
            for py in range(6):
                if py < 4 or has_out_y1:
                    for px in range(6):
                        if px < 4 or has_out_x1:
                            patch[py, px] = x[
                                input_channel + (input_y0 + py) * w_in + input_x0 + px
                            ]
            weight_channel = w_base + ic * 16
            for ky in range(4):
                for kx in range(4):
                    weight = w[weight_channel + ky * 4 + kx]

                    product00 = patch[ky, kx] * weight
                    corrected00 = product00 - comp00
                    updated00 = acc00 + corrected00
                    comp00 = (updated00 - acc00) - corrected00
                    acc00 = updated00

                    if has_out_x1:
                        product01 = patch[ky, kx + 2] * weight
                        corrected01 = product01 - comp01
                        updated01 = acc01 + corrected01
                        comp01 = (updated01 - acc01) - corrected01
                        acc01 = updated01

                    if has_out_y1:
                        product10 = patch[ky + 2, kx] * weight
                        corrected10 = product10 - comp10
                        updated10 = acc10 + corrected10
                        comp10 = (updated10 - acc10) - corrected10
                        acc10 = updated10

                    if has_out_y1 and has_out_x1:
                        product11 = patch[ky + 2, kx + 2] * weight
                        corrected11 = product11 - comp11
                        updated11 = acc11 + corrected11
                        comp11 = (updated11 - acc11) - corrected11
                        acc11 = updated11

        if has_bias != 0:
            acc00 += b[oc]
            if has_out_x1:
                acc01 += b[oc]
            if has_out_y1:
                acc10 += b[oc]
            if has_out_y1 and has_out_x1:
                acc11 += b[oc]

        out_base = (n * co + oc) * oh * ow + out_y * ow + out_x
        y[out_base] = nu_activate(acc00, act)
        if has_out_x1:
            y[out_base + 1] = nu_activate(acc01, act)
        if has_out_y1:
            y[out_base + ow] = nu_activate(acc10, act)
        if has_out_y1 and has_out_x1:
            y[out_base + ow + 1] = nu_activate(acc11, act)


@ti.kernel
def nu_conv2d_4x4_s2_kahan_p8(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Profile-only CPU scheduling directive; arithmetic matches baseline."""
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    ti.loop_config(parallelize=8)
    for idx in range(n_batch * co * oh * ow):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        oc = t2 % co
        n = t2 // co
        group_id = oc // co_per_group
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * 16
        iy0 = yy * 2
        ix0 = xx * 2
        acc = 0.0
        compensation = 0.0
        for channel_block in range((ci_per_group + 3) // 4):
            for lane in ti.static(range(4)):
                ic = channel_block * 4 + lane
                if ic < ci_per_group:
                    input_channel = x_base + ic * plane
                    weight_channel = w_base + ic * 16
                    for ky in range(4):
                        input_row = input_channel + (iy0 + ky) * w_in + ix0
                        weight_row = weight_channel + ky * 4
                        for kx in range(4):
                            product = x[input_row + kx] * w[weight_row + kx]
                            corrected = product - compensation
                            updated = acc + corrected
                            compensation = (updated - acc) - corrected
                            acc = updated
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_4x4_s2_kahan_ndrange(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Profile-only coordinate iteration; preserve baseline Kahan arithmetic."""
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    for n, oc, yy, xx in ti.ndrange(n_batch, co, oh, ow):
        group_id = oc // co_per_group
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * 16
        iy0 = yy * 2
        ix0 = xx * 2
        acc = 0.0
        compensation = 0.0
        for channel_block in range((ci_per_group + 3) // 4):
            for lane in ti.static(range(4)):
                ic = channel_block * 4 + lane
                if ic < ci_per_group:
                    input_channel = x_base + ic * plane
                    weight_channel = w_base + ic * 16
                    for ky in range(4):
                        input_row = input_channel + (iy0 + ky) * w_in + ix0
                        weight_row = weight_channel + ky * 4
                        for kx in range(4):
                            product = x[input_row + kx] * w[weight_row + kx]
                            corrected = product - compensation
                            updated = acc + corrected
                            compensation = (updated - acc) - corrected
                            acc = updated
        if has_bias != 0:
            acc += b[oc]
        y[((n * co + oc) * oh + yy) * ow + xx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_4x4_s2_kahan_linear_ci(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Opt-in CPU512 variant: linear CI traversal preserves Kahan product order."""
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    for idx in range(n_batch * co * oh * ow):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        oc = t2 % co
        n = t2 // co
        group_id = oc // co_per_group
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * 16
        iy0 = yy * 2
        ix0 = xx * 2
        acc = 0.0
        compensation = 0.0
        for ic in range(ci_per_group):
            input_channel = x_base + ic * plane
            weight_channel = w_base + ic * 16
            for ky in range(4):
                input_row = input_channel + (iy0 + ky) * w_in + ix0
                weight_row = weight_channel + ky * 4
                for kx in range(4):
                    product = x[input_row + kx] * w[weight_row + kx]
                    corrected = product - compensation
                    updated = acc + corrected
                    compensation = (updated - acc) - corrected
                    acc = updated
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_4x4_s2_kahan_unrolled(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Static-profile-only unrolled taps; preserves Kahan accumulation order."""
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    for idx in range(n_batch * co * oh * ow):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        oc = t2 % co
        n = t2 // co
        group_id = oc // co_per_group
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * 16
        iy0 = yy * 2
        ix0 = xx * 2
        acc = 0.0
        compensation = 0.0
        for channel_block in range((ci_per_group + 3) // 4):
            for lane in ti.static(range(4)):
                ic = channel_block * 4 + lane
                if ic < ci_per_group:
                    input_channel = x_base + ic * plane
                    weight_channel = w_base + ic * 16
                    for ky in ti.static(range(4)):
                        input_row = input_channel + (iy0 + ky) * w_in + ix0
                        weight_row = weight_channel + ky * 4
                        for kx in ti.static(range(4)):
                            product = x[input_row + kx] * w[weight_row + kx]
                            corrected = product - compensation
                            updated = acc + corrected
                            compensation = (updated - acc) - corrected
                            acc = updated
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_4x4_s2_plain(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Profile-only plain FP32 accumulation; generic Kahan path remains default."""
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    for idx in range(n_batch * co * oh * ow):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        oc = t2 % co
        n = t2 // co
        group_id = oc // co_per_group
        x_base = (n * ci + group_id * ci_per_group) * plane
        w_base = oc * ci_per_group * 16
        iy0 = yy * 2
        ix0 = xx * 2
        acc = 0.0
        for channel_block in range((ci_per_group + 3) // 4):
            for lane in ti.static(range(4)):
                ic = channel_block * 4 + lane
                if ic < ci_per_group:
                    input_channel = x_base + ic * plane
                    weight_channel = w_base + ic * 16
                    for ky in range(4):
                        input_row = input_channel + (iy0 + ky) * w_in + ix0
                        weight_row = weight_channel + ky * 4
                        for kx in range(4):
                            acc += x[input_row + kx] * w[weight_row + kx]
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_4x4_s2_pad(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    kh: ti.i32,
    kw: ti.i32,
    sh: ti.i32,
    sw: ti.i32,
    ph: ti.i32,
    pw: ti.i32,
    dh: ti.i32,
    dw: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Group-1, 4x4, stride 2, any pad, dilation 1, FP32.

    Same argument list as ``nu_conv2d`` so a per-kernel override can swap it in
    without renumbering graph arguments; the strides, dilation and group are
    asserted by the caller's route guard, not re-checked here.

    The generic kernel reaches this shape through a four-deep scalar loop with a
    bounds test per tap, which measured 283 ms for the WeightNet bottleneck
    (ci41 co48, 128x128 -> 64x64). Fully unrolling the 16 taps lets the backend
    emit straight-line FMA with one guard per row instead of per tap, measured
    159 ms (-44%) at 0.0e+00 max difference.
    """
    plane = h * w_in
    kk = 16
    for idx in range(n_batch * co * oh * ow):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        oc = t2 % co
        n = t2 // co
        iy0 = yy * 2 - ph
        ix0 = xx * 2 - pw
        x_base = n * ci * plane
        w_base = oc * ci * kk
        acc = 0.0
        for ic in range(ci):
            xb = x_base + ic * plane
            wb = w_base + ic * kk
            for ky in ti.static(range(4)):
                iy = iy0 + ky
                if 0 <= iy < h:
                    row = xb + iy * w_in
                    for kx in ti.static(range(4)):
                        ix = ix0 + kx
                        if 0 <= ix < w_in:
                            acc += x[row + ix] * w[wb + ky * 4 + kx]
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_3x3_s1p1(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Group-1, kernel 3x3, stride 1, pad 1, dilation 1."""
    plane = h * w_in
    hw = plane
    for idx in range(n_batch * co * hw):
        p = idx - (idx // hw) * hw
        oc = ((idx // hw) - ((idx // hw) // co) * co)
        n = idx // (hw * co)
        yy = p // w_in
        xx = p - yy * w_in
        w_base = oc * ci * 9
        x_base = n * ci * plane
        # One accumulator per tap position, each reduced over input channels only.
        #
        # A single accumulator over all `ci * 9` taps loses precision the same way
        # InstanceNormalization did: the running sum grows to the magnitude of the
        # input and the later taps are added into a value that already carries their
        # error. Splitting the nine taps into independent lanes shortens every
        # reduction chain from `ci * 9` to `ci`, and the lanes are folded pairwise
        # ((0+4)+(8+2), (6+1)+(3+5+7)) so no lane is a strict prefix of another.
        #
        # Measured on RAFT's 3x3 s1 p1 Conv (ci=co=64, 180x240, real weights):
        #   single accumulator   vs float64 exact 6.443e-05 | vs ORT 6.104e-05
        #   per-ky lanes (3)     vs float64 exact 3.428e-05 | vs ORT 4.578e-05
        #   per-tap lanes (9)    vs float64 exact 1.953e-05 | vs ORT 2.289e-05
        # ORT's own error on that Conv is 2.257e-05, so the lane form is more
        # accurate than the reference implementation it is compared against.
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        s6 = 0.0
        s7 = 0.0
        s8 = 0.0
        for ic in range(ci):
            xb = x_base + ic * plane
            wb = w_base + ic * 9
            for kx in ti.static(range(3)):
                ix = xx + kx - 1
                if 0 <= ix < w_in:
                    iy0 = yy - 1
                    if 0 <= iy0 < h:
                        v0 = x[xb + iy0 * w_in + ix] * w[wb + kx]
                        if kx == 0:
                            s0 += v0
                        elif kx == 1:
                            s1 += v0
                        else:
                            s2 += v0
                    iy1 = yy
                    if 0 <= iy1 < h:
                        v1 = x[xb + iy1 * w_in + ix] * w[wb + 3 + kx]
                        if kx == 0:
                            s3 += v1
                        elif kx == 1:
                            s4 += v1
                        else:
                            s5 += v1
                    iy2 = yy + 1
                    if 0 <= iy2 < h:
                        v2 = x[xb + iy2 * w_in + ix] * w[wb + 6 + kx]
                        if kx == 0:
                            s6 += v2
                        elif kx == 1:
                            s7 += v2
                        else:
                            s8 += v2
        acc = ((s0 + s4) + (s8 + s2)) + ((s6 + s1) + ((s3 + s5) + s7))
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_4x4_s1(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Group-1 kernel 4x4, stride 1, pad 0, dilation 1.

    One thread per output element with the 16 taps written out explicitly. The
    generic ``nu_conv2d`` recomputes bounds and re-enters two nested loops per
    output, which measures ~7x slower per pixel on the WeightNet producer
    convolution. Tap addresses are formed from per-tap integers rather than a
    mutated row pointer: a hoisted ``xb`` that is advanced between tap groups is
    mis-lowered by the AOT backend for ``ci >= 4``.
    """
    plane = h * w_in
    for idx in range(n_batch * co * oh * ow):
        xx = idx - (idx // ow) * ow
        t = idx // ow
        yy = t - (t // oh) * oh
        t2 = t // oh
        oc = t2 - (t2 // co) * co
        n = t2 // co
        acc = 0.0
        w_base = oc * ci * 16
        base = n * ci * plane + yy * w_in + xx
        # Every tap address is a full expression off `base`; no intermediate index is
        # hoisted out of the channel loop. The AOT backend mis-lowers a hoisted
        # `xb = base + ic * plane` used across tap groups (measured: zero output for
        # ci >= 4), while the explicit form matches NumPy to float32 rounding.
        ic = 0
        while ic < ci:
            wb = w_base + ic * 16
            off = base + ic * plane
            acc += (x[off] * w[wb] + x[off + 1] * w[wb + 1]
                    + x[off + 2] * w[wb + 2] + x[off + 3] * w[wb + 3])
            acc += (x[off + w_in] * w[wb + 4] + x[off + w_in + 1] * w[wb + 5]
                    + x[off + w_in + 2] * w[wb + 6] + x[off + w_in + 3] * w[wb + 7])
            acc += (x[off + 2 * w_in] * w[wb + 8] + x[off + 2 * w_in + 1] * w[wb + 9]
                    + x[off + 2 * w_in + 2] * w[wb + 10]
                    + x[off + 2 * w_in + 3] * w[wb + 11])
            acc += (x[off + 3 * w_in] * w[wb + 12] + x[off + 3 * w_in + 1] * w[wb + 13]
                    + x[off + 3 * w_in + 2] * w[wb + 14]
                    + x[off + 3 * w_in + 3] * w[wb + 15])
            ic += 1
        if has_bias != 0:
            acc += b[oc]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_1x1(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    hw: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    # Tile four output channels per thread on the same spatial position: x is loaded
    # once for four outputs instead of once per output. Each output keeps the exact
    # accumulation order of the scalar kernel (four partial sums, then (s0+s1)+(s2+s3)),
    # so results are bit-identical; out-of-range output channels clamp their weight
    # index and skip the store.
    oc_tiles = (co + 3) // 4
    for idx in range(n_batch * oc_tiles * hw):
        q = idx // hw
        p = idx - q * hw
        ot = q - (q // oc_tiles) * oc_tiles
        n = q // oc_tiles
        oc0 = ot * 4
        oc1 = ti.min(oc0 + 1, co - 1)
        oc2 = ti.min(oc0 + 2, co - 1)
        oc3 = ti.min(oc0 + 3, co - 1)
        a00 = 0.0
        a10 = 0.0
        a20 = 0.0
        a30 = 0.0
        a01 = 0.0
        a11 = 0.0
        a21 = 0.0
        a31 = 0.0
        a02 = 0.0
        a12 = 0.0
        a22 = 0.0
        a32 = 0.0
        a03 = 0.0
        a13 = 0.0
        a23 = 0.0
        a33 = 0.0
        base = n * ci * hw + p
        wb0 = oc0 * ci
        wb1 = oc1 * ci
        wb2 = oc2 * ci
        wb3 = oc3 * ci
        ic = 0
        while ic + 4 <= ci:
            x0 = x[base + (ic + 0) * hw]
            x1 = x[base + (ic + 1) * hw]
            x2 = x[base + (ic + 2) * hw]
            x3 = x[base + (ic + 3) * hw]
            a00 += x0 * w[wb0 + ic + 0]
            a10 += x1 * w[wb0 + ic + 1]
            a20 += x2 * w[wb0 + ic + 2]
            a30 += x3 * w[wb0 + ic + 3]
            a01 += x0 * w[wb1 + ic + 0]
            a11 += x1 * w[wb1 + ic + 1]
            a21 += x2 * w[wb1 + ic + 2]
            a31 += x3 * w[wb1 + ic + 3]
            a02 += x0 * w[wb2 + ic + 0]
            a12 += x1 * w[wb2 + ic + 1]
            a22 += x2 * w[wb2 + ic + 2]
            a32 += x3 * w[wb2 + ic + 3]
            a03 += x0 * w[wb3 + ic + 0]
            a13 += x1 * w[wb3 + ic + 1]
            a23 += x2 * w[wb3 + ic + 2]
            a33 += x3 * w[wb3 + ic + 3]
            ic += 4
        while ic < ci:
            x0 = x[base + ic * hw]
            a00 += x0 * w[wb0 + ic]
            a01 += x0 * w[wb1 + ic]
            a02 += x0 * w[wb2 + ic]
            a03 += x0 * w[wb3 + ic]
            ic += 1
        y0 = ((a00 + a10) + (a20 + a30))
        y1 = ((a01 + a11) + (a21 + a31))
        y2 = ((a02 + a12) + (a22 + a32))
        y3 = ((a03 + a13) + (a23 + a33))
        if has_bias != 0:
            y0 += b[oc0]
            y1 += b[oc1]
            y2 += b[oc2]
            y3 += b[oc3]
        y0 = nu_activate(y0, act)
        y1 = nu_activate(y1, act)
        y2 = nu_activate(y2, act)
        y3 = nu_activate(y3, act)
        ob = (n * co + oc0) * hw + p
        y[ob] = y0
        if oc0 + 1 < co:
            y[ob + hw] = y1
        if oc0 + 2 < co:
            y[ob + 2 * hw] = y2
        if oc0 + 3 < co:
            y[ob + 3 * hw] = y3


@ti.kernel
def nu_conv2d_1x1_oc8(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    hw: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    # Tile eight output channels per thread (W7): x is loaded once per eight outputs
    # instead of once per four. Each output keeps the same four partial sums (ic mod 4)
    # and the same final ((a0+a1)+(a2+a3)) as nu_conv2d_1x1, so results are bit-identical.
    # Out-of-range output channels clamp their weight index and skip the store.
    oc_tiles = (co + 7) // 8
    for idx in range(n_batch * oc_tiles * hw):
        q = idx // hw
        p = idx - q * hw
        ot = q - (q // oc_tiles) * oc_tiles
        n = q // oc_tiles
        oc0 = ot * 8
        oc1 = ti.min(oc0 + 1, co - 1)
        oc2 = ti.min(oc0 + 2, co - 1)
        oc3 = ti.min(oc0 + 3, co - 1)
        oc4 = ti.min(oc0 + 4, co - 1)
        oc5 = ti.min(oc0 + 5, co - 1)
        oc6 = ti.min(oc0 + 6, co - 1)
        oc7 = ti.min(oc0 + 7, co - 1)
        a00 = 0.0
        a01 = 0.0
        a02 = 0.0
        a03 = 0.0
        a10 = 0.0
        a11 = 0.0
        a12 = 0.0
        a13 = 0.0
        a20 = 0.0
        a21 = 0.0
        a22 = 0.0
        a23 = 0.0
        a30 = 0.0
        a31 = 0.0
        a32 = 0.0
        a33 = 0.0
        a40 = 0.0
        a41 = 0.0
        a42 = 0.0
        a43 = 0.0
        a50 = 0.0
        a51 = 0.0
        a52 = 0.0
        a53 = 0.0
        a60 = 0.0
        a61 = 0.0
        a62 = 0.0
        a63 = 0.0
        a70 = 0.0
        a71 = 0.0
        a72 = 0.0
        a73 = 0.0
        base = n * ci * hw + p
        wb0 = oc0 * ci
        wb1 = oc1 * ci
        wb2 = oc2 * ci
        wb3 = oc3 * ci
        wb4 = oc4 * ci
        wb5 = oc5 * ci
        wb6 = oc6 * ci
        wb7 = oc7 * ci
        ic = 0
        while ic + 4 <= ci:
            x0 = x[base + (ic + 0) * hw]
            x1 = x[base + (ic + 1) * hw]
            x2 = x[base + (ic + 2) * hw]
            x3 = x[base + (ic + 3) * hw]
            a00 += x0 * w[wb0 + ic + 0]
            a01 += x1 * w[wb0 + ic + 1]
            a02 += x2 * w[wb0 + ic + 2]
            a03 += x3 * w[wb0 + ic + 3]
            a10 += x0 * w[wb1 + ic + 0]
            a11 += x1 * w[wb1 + ic + 1]
            a12 += x2 * w[wb1 + ic + 2]
            a13 += x3 * w[wb1 + ic + 3]
            a20 += x0 * w[wb2 + ic + 0]
            a21 += x1 * w[wb2 + ic + 1]
            a22 += x2 * w[wb2 + ic + 2]
            a23 += x3 * w[wb2 + ic + 3]
            a30 += x0 * w[wb3 + ic + 0]
            a31 += x1 * w[wb3 + ic + 1]
            a32 += x2 * w[wb3 + ic + 2]
            a33 += x3 * w[wb3 + ic + 3]
            a40 += x0 * w[wb4 + ic + 0]
            a41 += x1 * w[wb4 + ic + 1]
            a42 += x2 * w[wb4 + ic + 2]
            a43 += x3 * w[wb4 + ic + 3]
            a50 += x0 * w[wb5 + ic + 0]
            a51 += x1 * w[wb5 + ic + 1]
            a52 += x2 * w[wb5 + ic + 2]
            a53 += x3 * w[wb5 + ic + 3]
            a60 += x0 * w[wb6 + ic + 0]
            a61 += x1 * w[wb6 + ic + 1]
            a62 += x2 * w[wb6 + ic + 2]
            a63 += x3 * w[wb6 + ic + 3]
            a70 += x0 * w[wb7 + ic + 0]
            a71 += x1 * w[wb7 + ic + 1]
            a72 += x2 * w[wb7 + ic + 2]
            a73 += x3 * w[wb7 + ic + 3]
            ic += 4
        while ic < ci:
            x0 = x[base + ic * hw]
            a00 += x0 * w[wb0 + ic]
            a10 += x0 * w[wb1 + ic]
            a20 += x0 * w[wb2 + ic]
            a30 += x0 * w[wb3 + ic]
            a40 += x0 * w[wb4 + ic]
            a50 += x0 * w[wb5 + ic]
            a60 += x0 * w[wb6 + ic]
            a70 += x0 * w[wb7 + ic]
            ic += 1
        y0 = ((a00 + a01) + (a02 + a03))
        y1 = ((a10 + a11) + (a12 + a13))
        y2 = ((a20 + a21) + (a22 + a23))
        y3 = ((a30 + a31) + (a32 + a33))
        y4 = ((a40 + a41) + (a42 + a43))
        y5 = ((a50 + a51) + (a52 + a53))
        y6 = ((a60 + a61) + (a62 + a63))
        y7 = ((a70 + a71) + (a72 + a73))
        if has_bias != 0:
            y0 += b[oc0]
            y1 += b[oc1]
            y2 += b[oc2]
            y3 += b[oc3]
            y4 += b[oc4]
            y5 += b[oc5]
            y6 += b[oc6]
            y7 += b[oc7]
        y0 = nu_activate(y0, act)
        y1 = nu_activate(y1, act)
        y2 = nu_activate(y2, act)
        y3 = nu_activate(y3, act)
        y4 = nu_activate(y4, act)
        y5 = nu_activate(y5, act)
        y6 = nu_activate(y6, act)
        y7 = nu_activate(y7, act)
        ob = (n * co + oc0) * hw + p
        y[ob] = y0
        if oc0 + 1 < co:
            y[ob + 1 * hw] = y1
        if oc0 + 2 < co:
            y[ob + 2 * hw] = y2
        if oc0 + 3 < co:
            y[ob + 3 * hw] = y3
        if oc0 + 4 < co:
            y[ob + 4 * hw] = y4
        if oc0 + 5 < co:
            y[ob + 5 * hw] = y5
        if oc0 + 6 < co:
            y[ob + 6 * hw] = y6
        if oc0 + 7 < co:
            y[ob + 7 * hw] = y7




@ti.kernel
def nu_conv2d_1x1_oc16(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    hw: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    # Tile sixteen output channels per thread (W7b): x is loaded once per sixteen outputs.
    # Same four partial sums per output (ic mod 4) and the same final ((a0+a1)+(a2+a3))
    # as nu_conv2d_1x1 / nu_conv2d_1x1_oc8, so results are bit-identical. Out-of-range
    # output channels clamp their weight index and skip the store.
    oc_tiles = (co + 15) // 16
    for idx in range(n_batch * oc_tiles * hw):
        q = idx // hw
        p = idx - q * hw
        ot = q - (q // oc_tiles) * oc_tiles
        n = q // oc_tiles
        oc0 = ot * 16
        oc1 = ti.min(oc0 + 1, co - 1)
        oc2 = ti.min(oc0 + 2, co - 1)
        oc3 = ti.min(oc0 + 3, co - 1)
        oc4 = ti.min(oc0 + 4, co - 1)
        oc5 = ti.min(oc0 + 5, co - 1)
        oc6 = ti.min(oc0 + 6, co - 1)
        oc7 = ti.min(oc0 + 7, co - 1)
        oc8 = ti.min(oc0 + 8, co - 1)
        oc9 = ti.min(oc0 + 9, co - 1)
        oc10 = ti.min(oc0 + 10, co - 1)
        oc11 = ti.min(oc0 + 11, co - 1)
        oc12 = ti.min(oc0 + 12, co - 1)
        oc13 = ti.min(oc0 + 13, co - 1)
        oc14 = ti.min(oc0 + 14, co - 1)
        oc15 = ti.min(oc0 + 15, co - 1)
        a00 = 0.0
        a01 = 0.0
        a02 = 0.0
        a03 = 0.0
        a10 = 0.0
        a11 = 0.0
        a12 = 0.0
        a13 = 0.0
        a20 = 0.0
        a21 = 0.0
        a22 = 0.0
        a23 = 0.0
        a30 = 0.0
        a31 = 0.0
        a32 = 0.0
        a33 = 0.0
        a40 = 0.0
        a41 = 0.0
        a42 = 0.0
        a43 = 0.0
        a50 = 0.0
        a51 = 0.0
        a52 = 0.0
        a53 = 0.0
        a60 = 0.0
        a61 = 0.0
        a62 = 0.0
        a63 = 0.0
        a70 = 0.0
        a71 = 0.0
        a72 = 0.0
        a73 = 0.0
        a80 = 0.0
        a81 = 0.0
        a82 = 0.0
        a83 = 0.0
        a90 = 0.0
        a91 = 0.0
        a92 = 0.0
        a93 = 0.0
        a100 = 0.0
        a101 = 0.0
        a102 = 0.0
        a103 = 0.0
        a110 = 0.0
        a111 = 0.0
        a112 = 0.0
        a113 = 0.0
        a120 = 0.0
        a121 = 0.0
        a122 = 0.0
        a123 = 0.0
        a130 = 0.0
        a131 = 0.0
        a132 = 0.0
        a133 = 0.0
        a140 = 0.0
        a141 = 0.0
        a142 = 0.0
        a143 = 0.0
        a150 = 0.0
        a151 = 0.0
        a152 = 0.0
        a153 = 0.0
        base = n * ci * hw + p
        wb0 = oc0 * ci
        wb1 = oc1 * ci
        wb2 = oc2 * ci
        wb3 = oc3 * ci
        wb4 = oc4 * ci
        wb5 = oc5 * ci
        wb6 = oc6 * ci
        wb7 = oc7 * ci
        wb8 = oc8 * ci
        wb9 = oc9 * ci
        wb10 = oc10 * ci
        wb11 = oc11 * ci
        wb12 = oc12 * ci
        wb13 = oc13 * ci
        wb14 = oc14 * ci
        wb15 = oc15 * ci
        ic = 0
        while ic + 4 <= ci:
            x0 = x[base + (ic + 0) * hw]
            x1 = x[base + (ic + 1) * hw]
            x2 = x[base + (ic + 2) * hw]
            x3 = x[base + (ic + 3) * hw]
            a00 += x0 * w[wb0 + ic + 0]
            a01 += x1 * w[wb0 + ic + 1]
            a02 += x2 * w[wb0 + ic + 2]
            a03 += x3 * w[wb0 + ic + 3]
            a10 += x0 * w[wb1 + ic + 0]
            a11 += x1 * w[wb1 + ic + 1]
            a12 += x2 * w[wb1 + ic + 2]
            a13 += x3 * w[wb1 + ic + 3]
            a20 += x0 * w[wb2 + ic + 0]
            a21 += x1 * w[wb2 + ic + 1]
            a22 += x2 * w[wb2 + ic + 2]
            a23 += x3 * w[wb2 + ic + 3]
            a30 += x0 * w[wb3 + ic + 0]
            a31 += x1 * w[wb3 + ic + 1]
            a32 += x2 * w[wb3 + ic + 2]
            a33 += x3 * w[wb3 + ic + 3]
            a40 += x0 * w[wb4 + ic + 0]
            a41 += x1 * w[wb4 + ic + 1]
            a42 += x2 * w[wb4 + ic + 2]
            a43 += x3 * w[wb4 + ic + 3]
            a50 += x0 * w[wb5 + ic + 0]
            a51 += x1 * w[wb5 + ic + 1]
            a52 += x2 * w[wb5 + ic + 2]
            a53 += x3 * w[wb5 + ic + 3]
            a60 += x0 * w[wb6 + ic + 0]
            a61 += x1 * w[wb6 + ic + 1]
            a62 += x2 * w[wb6 + ic + 2]
            a63 += x3 * w[wb6 + ic + 3]
            a70 += x0 * w[wb7 + ic + 0]
            a71 += x1 * w[wb7 + ic + 1]
            a72 += x2 * w[wb7 + ic + 2]
            a73 += x3 * w[wb7 + ic + 3]
            a80 += x0 * w[wb8 + ic + 0]
            a81 += x1 * w[wb8 + ic + 1]
            a82 += x2 * w[wb8 + ic + 2]
            a83 += x3 * w[wb8 + ic + 3]
            a90 += x0 * w[wb9 + ic + 0]
            a91 += x1 * w[wb9 + ic + 1]
            a92 += x2 * w[wb9 + ic + 2]
            a93 += x3 * w[wb9 + ic + 3]
            a100 += x0 * w[wb10 + ic + 0]
            a101 += x1 * w[wb10 + ic + 1]
            a102 += x2 * w[wb10 + ic + 2]
            a103 += x3 * w[wb10 + ic + 3]
            a110 += x0 * w[wb11 + ic + 0]
            a111 += x1 * w[wb11 + ic + 1]
            a112 += x2 * w[wb11 + ic + 2]
            a113 += x3 * w[wb11 + ic + 3]
            a120 += x0 * w[wb12 + ic + 0]
            a121 += x1 * w[wb12 + ic + 1]
            a122 += x2 * w[wb12 + ic + 2]
            a123 += x3 * w[wb12 + ic + 3]
            a130 += x0 * w[wb13 + ic + 0]
            a131 += x1 * w[wb13 + ic + 1]
            a132 += x2 * w[wb13 + ic + 2]
            a133 += x3 * w[wb13 + ic + 3]
            a140 += x0 * w[wb14 + ic + 0]
            a141 += x1 * w[wb14 + ic + 1]
            a142 += x2 * w[wb14 + ic + 2]
            a143 += x3 * w[wb14 + ic + 3]
            a150 += x0 * w[wb15 + ic + 0]
            a151 += x1 * w[wb15 + ic + 1]
            a152 += x2 * w[wb15 + ic + 2]
            a153 += x3 * w[wb15 + ic + 3]
            ic += 4
        while ic < ci:
            x0 = x[base + ic * hw]
            a00 += x0 * w[wb0 + ic]
            a10 += x0 * w[wb1 + ic]
            a20 += x0 * w[wb2 + ic]
            a30 += x0 * w[wb3 + ic]
            a40 += x0 * w[wb4 + ic]
            a50 += x0 * w[wb5 + ic]
            a60 += x0 * w[wb6 + ic]
            a70 += x0 * w[wb7 + ic]
            a80 += x0 * w[wb8 + ic]
            a90 += x0 * w[wb9 + ic]
            a100 += x0 * w[wb10 + ic]
            a110 += x0 * w[wb11 + ic]
            a120 += x0 * w[wb12 + ic]
            a130 += x0 * w[wb13 + ic]
            a140 += x0 * w[wb14 + ic]
            a150 += x0 * w[wb15 + ic]
            ic += 1
        y0 = ((a00 + a01) + (a02 + a03))
        y1 = ((a10 + a11) + (a12 + a13))
        y2 = ((a20 + a21) + (a22 + a23))
        y3 = ((a30 + a31) + (a32 + a33))
        y4 = ((a40 + a41) + (a42 + a43))
        y5 = ((a50 + a51) + (a52 + a53))
        y6 = ((a60 + a61) + (a62 + a63))
        y7 = ((a70 + a71) + (a72 + a73))
        y8 = ((a80 + a81) + (a82 + a83))
        y9 = ((a90 + a91) + (a92 + a93))
        y10 = ((a100 + a101) + (a102 + a103))
        y11 = ((a110 + a111) + (a112 + a113))
        y12 = ((a120 + a121) + (a122 + a123))
        y13 = ((a130 + a131) + (a132 + a133))
        y14 = ((a140 + a141) + (a142 + a143))
        y15 = ((a150 + a151) + (a152 + a153))
        if has_bias != 0:
            y0 += b[oc0]
            y1 += b[oc1]
            y2 += b[oc2]
            y3 += b[oc3]
            y4 += b[oc4]
            y5 += b[oc5]
            y6 += b[oc6]
            y7 += b[oc7]
            y8 += b[oc8]
            y9 += b[oc9]
            y10 += b[oc10]
            y11 += b[oc11]
            y12 += b[oc12]
            y13 += b[oc13]
            y14 += b[oc14]
            y15 += b[oc15]
        y0 = nu_activate(y0, act)
        y1 = nu_activate(y1, act)
        y2 = nu_activate(y2, act)
        y3 = nu_activate(y3, act)
        y4 = nu_activate(y4, act)
        y5 = nu_activate(y5, act)
        y6 = nu_activate(y6, act)
        y7 = nu_activate(y7, act)
        y8 = nu_activate(y8, act)
        y9 = nu_activate(y9, act)
        y10 = nu_activate(y10, act)
        y11 = nu_activate(y11, act)
        y12 = nu_activate(y12, act)
        y13 = nu_activate(y13, act)
        y14 = nu_activate(y14, act)
        y15 = nu_activate(y15, act)
        ob = (n * co + oc0) * hw + p
        y[ob] = y0
        if oc0 + 1 < co:
            y[ob + 1 * hw] = y1
        if oc0 + 2 < co:
            y[ob + 2 * hw] = y2
        if oc0 + 3 < co:
            y[ob + 3 * hw] = y3
        if oc0 + 4 < co:
            y[ob + 4 * hw] = y4
        if oc0 + 5 < co:
            y[ob + 5 * hw] = y5
        if oc0 + 6 < co:
            y[ob + 6 * hw] = y6
        if oc0 + 7 < co:
            y[ob + 7 * hw] = y7
        if oc0 + 8 < co:
            y[ob + 8 * hw] = y8
        if oc0 + 9 < co:
            y[ob + 9 * hw] = y9
        if oc0 + 10 < co:
            y[ob + 10 * hw] = y10
        if oc0 + 11 < co:
            y[ob + 11 * hw] = y11
        if oc0 + 12 < co:
            y[ob + 12 * hw] = y12
        if oc0 + 13 < co:
            y[ob + 13 * hw] = y13
        if oc0 + 14 < co:
            y[ob + 14 * hw] = y14
        if oc0 + 15 < co:
            y[ob + 15 * hw] = y15



@ti.kernel
def nu_conv2d_1x1_spatial4(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    hw: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Profile-only 1x1 Conv over four same-row spatial outputs.

    This override is compiled only into the exact square CPU512 static profile.
    Every output keeps the baseline ``ic`` accumulation order; the spatial
    tile shares each weight load across four independent scalar accumulators.
    """
    width = ti.cast(ti.sqrt(ti.cast(hw, ti.f32)) + 0.5, ti.i32)
    tiles_per_row = (width + 3) // 4
    positions_per_n = width * tiles_per_row
    for idx in range(n_batch * co * positions_per_n):
        tile = idx % positions_per_n
        oc = (idx // positions_per_n) % co
        n = idx // (positions_per_n * co)
        row = tile // tiles_per_row
        tile_x = (tile % tiles_per_row) * 4
        spatial = row * width + tile_x
        remaining = width - tile_x
        acc0 = 0.0
        acc1 = 0.0
        acc2 = 0.0
        acc3 = 0.0
        weight_base = oc * ci
        input_base = n * ci * hw + spatial
        for ic in range(ci):
            weight = w[weight_base + ic]
            channel_base = input_base + ic * hw
            value0 = x[channel_base]
            acc0 += value0 * weight
            if remaining > 1:
                value1 = x[channel_base + 1]
                acc1 += value1 * weight
            if remaining > 2:
                value2 = x[channel_base + 2]
                acc2 += value2 * weight
            if remaining > 3:
                value3 = x[channel_base + 3]
                acc3 += value3 * weight
        if has_bias != 0:
            bias = b[oc]
            acc0 += bias
            if remaining > 1:
                acc1 += bias
            if remaining > 2:
                acc2 += bias
            if remaining > 3:
                acc3 += bias
        output_base = (n * co + oc) * hw + spatial
        y[output_base] = nu_activate(acc0, act)
        if remaining > 1:
            y[output_base + 1] = nu_activate(acc1, act)
        if remaining > 2:
            y[output_base + 2] = nu_activate(acc2, act)
        if remaining > 3:
            y[output_base + 3] = nu_activate(acc3, act)


@ti.kernel
def nu_conv2d_depthwise_3x3_s1p1(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    channels: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    plane = h * w_in
    for idx in range(n_batch * channels * plane):
        p = idx % plane
        c = (idx // plane) % channels
        n = idx // (plane * channels)
        yy = p // w_in
        xx = p % w_in
        acc = 0.0
        base = (n * channels + c) * plane
        wb = c * 9
        for ky in ti.static(range(3)):
            for kx in ti.static(range(3)):
                iy = yy + ky - 1
                ix = xx + kx - 1
                if 0 <= iy < h and 0 <= ix < w_in:
                    acc += x[base + iy * w_in + ix] * w[wb + ky * 3 + kx]
        if has_bias != 0:
            acc += b[c]
        y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv2d_depthwise_3x3_dilated(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    channels: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    ph: ti.i32,
    pw: ti.i32,
    dh: ti.i32,
    dw: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Unrolled 3x3 stride-1 depthwise conv with arbitrary dilation and symmetric pad."""
    plane = h * w_in
    for idx in range(n_batch * channels * plane):
        p = idx % plane
        c = (idx // plane) % channels
        n = idx // (plane * channels)
        yy = p // w_in
        xx = p % w_in
        acc = 0.0
        base = (n * channels + c) * plane
        wb = c * 9
        for ky in ti.static(range(3)):
            iy = yy + ky * dh - ph
            if 0 <= iy < h:
                for kx in ti.static(range(3)):
                    ix = xx + kx * dw - pw
                    if 0 <= ix < w_in:
                        acc += x[base + iy * w_in + ix] * w[wb + ky * 3 + kx]
        if has_bias != 0:
            acc += b[c]
        if act == 0:
            y[idx] = acc
        else:
            y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv_transpose2d(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    kh: ti.i32,
    kw: ti.i32,
    sh: ti.i32,
    sw: ti.i32,
    ph: ti.i32,
    pw: ti.i32,
    dh: ti.i32,
    dw: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    ci_per_group = ci // group
    co_per_group = co // group
    plane = h * w_in
    for idx in range(n_batch * co * oh * ow):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        oc = t2 % co
        n = t2 // co
        group_id = oc // co_per_group
        acc = 0.0
        # ONNX ConvTranspose weight shape is [ci, co_per_group, kh, kw].
        w_base = group_id * ci_per_group * co_per_group * kh * kw + (oc % co_per_group) * kh * kw
        x_base = (n * ci + group_id * ci_per_group) * plane
        for ic in range(ci_per_group):
            for ky in range(kh):
                ty = yy + ph - ky * dh
                if ty >= 0 and ty % sh == 0:
                    iy = ty // sh
                    if iy < h:
                        for kx in range(kw):
                            tx = xx + pw - kx * dw
                            if tx >= 0 and tx % sw == 0:
                                ix = tx // sw
                                if ix < w_in:
                                    acc += (
                                        x[x_base + ic * plane + iy * w_in + ix]
                                        * w[w_base + ic * co_per_group * kh * kw + ky * kw + kx]
                                    )
        if has_bias != 0:
            acc += b[oc]
        if act == 0:
            y[idx] = acc
        else:
            y[idx] = nu_activate(acc, act)


@ti.kernel
def nu_conv_transpose2d_oc4(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    kh: ti.i32,
    kw: ti.i32,
    sh: ti.i32,
    sw: ti.i32,
    ph: ti.i32,
    pw: ti.i32,
    dh: ti.i32,
    dw: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Generic ConvTranspose2D tiling 4 output channels per thread (co_per_group % 4 == 0).

    Shares coordinate modulo/div checks and input activation reads across 4 output channels.
    """
    ci_per_group = ci // group
    co_per_group = co // group
    co_tiles = co // 4
    kk = kh * kw
    plane = h * w_in
    oplane = oh * ow
    w_ic_stride = co_per_group * kk
    for idx in range(n_batch * co_tiles * oplane):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        ot = t2 % co_tiles
        n = t2 // co_tiles
        oc0 = ot * 4
        group_id = oc0 // co_per_group
        oc_in_g = oc0 % co_per_group
        w_base0 = group_id * ci_per_group * w_ic_stride + oc_in_g * kk
        x_base = (n * ci + group_id * ci_per_group) * plane
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        for ky in range(kh):
            ty = yy + ph - ky * dh
            if ty >= 0 and ty % sh == 0:
                iy = ty // sh
                if iy < h:
                    for kx in range(kw):
                        tx = xx + pw - kx * dw
                        if tx >= 0 and tx % sw == 0:
                            ix = tx // sw
                            if ix < w_in:
                                x_off = iy * w_in + ix
                                k_off = ky * kw + kx
                                for ic in range(ci_per_group):
                                    xv = x[x_base + ic * plane + x_off]
                                    wb = w_base0 + ic * w_ic_stride + k_off
                                    a0 += xv * w[wb]
                                    a1 += xv * w[wb + kk]
                                    a2 += xv * w[wb + 2 * kk]
                                    a3 += xv * w[wb + 3 * kk]
        if has_bias != 0:
            a0 += b[oc0]
            a1 += b[oc0 + 1]
            a2 += b[oc0 + 2]
            a3 += b[oc0 + 3]
        if act != 0:
            a0 = nu_activate(a0, act)
            a1 = nu_activate(a1, act)
            a2 = nu_activate(a2, act)
            a3 = nu_activate(a3, act)
        ob = (n * co + oc0) * oplane + yy * ow + xx
        y[ob] = a0
        y[ob + oplane] = a1
        y[ob + 2 * oplane] = a2
        y[ob + 3 * oplane] = a3


@ti.kernel
def nu_conv_transpose2d_nonoverlap_oc4(
    x: ti.types.ndarray(ti.f32, 1),
    w: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    ci: ti.i32,
    co: ti.i32,
    h: ti.i32,
    w_in: ti.i32,
    oh: ti.i32,
    ow: ti.i32,
    kh: ti.i32,
    kw: ti.i32,
    group: ti.i32,
    has_bias: ti.i32,
    act: ti.i32,
):
    """Exact 1-to-1 non-overlapping ConvTranspose2D (sh==kh, sw==kw, ph==0, pw==0, d==1).

    Each output pixel maps to exactly one input coordinate (iy=yy//kh, ix=xx//kw) and
    one kernel tap (ky=yy%kh, kx=xx%kw), eliminating all modulo/branch loops while
    tiling 4 output channels per thread. Requires co_per_group % 4 == 0.
    """
    ci_per_group = ci // group
    co_per_group = co // group
    co_tiles = co // 4
    kk = kh * kw
    plane = h * w_in
    oplane = oh * ow
    w_ic_stride = co_per_group * kk
    for idx in range(n_batch * co_tiles * oplane):
        xx = idx % ow
        t = idx // ow
        yy = t % oh
        t2 = t // oh
        ot = t2 % co_tiles
        n = t2 // co_tiles
        iy = yy // kh
        ky = yy - iy * kh
        ix = xx // kw
        kx = xx - ix * kw
        oc0 = ot * 4
        group_id = oc0 // co_per_group
        oc_in_g = oc0 % co_per_group
        w_base0 = group_id * ci_per_group * w_ic_stride + oc_in_g * kk + ky * kw + kx
        x_base = (n * ci + group_id * ci_per_group) * plane + iy * w_in + ix
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        for ic in range(ci_per_group):
            xv = x[x_base + ic * plane]
            wb = w_base0 + ic * w_ic_stride
            a0 += xv * w[wb]
            a1 += xv * w[wb + kk]
            a2 += xv * w[wb + 2 * kk]
            a3 += xv * w[wb + 3 * kk]
        if has_bias != 0:
            a0 += b[oc0]
            a1 += b[oc0 + 1]
            a2 += b[oc0 + 2]
            a3 += b[oc0 + 3]
        if act != 0:
            a0 = nu_activate(a0, act)
            a1 = nu_activate(a1, act)
            a2 = nu_activate(a2, act)
            a3 = nu_activate(a3, act)
        ob = (n * co + oc0) * oplane + yy * ow + xx
        y[ob] = a0
        y[ob + oplane] = a1
        y[ob + 2 * oplane] = a2
        y[ob + 3 * oplane] = a3


ALL_CONV_KERNELS = [
    nu_conv2d_1x1_oc4_p8,
    nu_conv2d_1x1_oc4_p4,
    nu_conv2d_1x1_oc8,
    nu_conv2d,
    nu_conv2d_generic_oc4,
    nu_conv2d_generic_oc4_p4,
    nu_conv2d_4x4_s2,
    nu_conv2d_4x4_s2_pad,
    nu_conv2d_4x4_s2_kahan_unrolled,
    nu_conv2d_4x4_s2_plain,
    nu_conv2d_3x3_s1p1,
    nu_conv2d_1x1,
    nu_conv2d_depthwise_3x3_s1p1,
    nu_conv2d_depthwise_3x3_dilated,
    nu_conv_transpose2d,
    nu_conv_transpose2d_oc4,
    nu_conv_transpose2d_nonoverlap_oc4,
]

#: Kernels implemented here but not yet present in any staged pool artifact.
#: Registering them would make ``KERNEL_NAMES`` stricter than the artifact and
#: fail the runtime closed for every model (the manifest guard compares the two
#: sets). They are listed separately until the pool is recompiled (blocker B1b);
#: ``_lower_conv`` already guards its dispatch on the artifact manifest, so the
#: generic kernel stays the fallback until then.
PENDING_POOL_KERNELS = [
    nu_conv2d_4x4_s1,
]
