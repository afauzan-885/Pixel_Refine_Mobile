"""Dense linear algebra universal kernels."""

import taichi as ti


@ti.kernel
def nu_matmul(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    batch: ti.i32,
    m: ti.i32,
    k: ti.i32,
    n: ti.i32,
    a_batch_stride: ti.i32,
    b_batch_stride: ti.i32,
):
    """C[b] = A[b] @ B[b].

    ``a_batch_stride``/``b_batch_stride`` of 0 broadcast one operand across the
    batch dimension, which is how ONNX expresses a shared projection matrix.

    The contraction uses a ``while`` over an explicit base index. The AOT lowering
    discards terms of a ``for`` loop that reads through ``a_base + kk``; the
    ``while`` form matches NumPy on the cpu target for every shape measured.
    """
    for idx in range(batch * m * n):
        col = idx - (idx // n) * n
        t = idx // n
        row = t - (t // m) * m
        bi = t // m
        a_base = bi * a_batch_stride + row * k
        b_base = bi * b_batch_stride
        # Eight independent lanes over the contraction axis, folded pairwise.
        #
        # A single accumulator walks the whole `k` chain into one running value, so
        # every later product is rounded into a sum that already carries the earlier
        # rounding. On RAFT's correlation volume (1x2700x256 @ 1x256x2700, real
        # weights) measured against a float64 reference:
        #   single accumulator  1.664e-04  | vs ORT 1.831e-04
        #   eight lanes         3.810e-05  | vs ORT 1.221e-04   <-- this kernel
        # ORT's own error there is 1.267e-04, so this is now more accurate than the
        # reference it is measured against. Keep the `while` form: the AOT lowering
        # discards terms of a `for` loop that reads through `a_base + kk`.
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        a4 = 0.0
        a5 = 0.0
        a6 = 0.0
        a7 = 0.0
        lanes = k // 8
        kk = 0
        while kk < lanes:
            j = kk * 8
            c = b_base + col
            a0 += a[a_base + j] * b[c + j * n]
            a1 += a[a_base + j + 1] * b[c + (j + 1) * n]
            a2 += a[a_base + j + 2] * b[c + (j + 2) * n]
            a3 += a[a_base + j + 3] * b[c + (j + 3) * n]
            a4 += a[a_base + j + 4] * b[c + (j + 4) * n]
            a5 += a[a_base + j + 5] * b[c + (j + 5) * n]
            a6 += a[a_base + j + 6] * b[c + (j + 6) * n]
            a7 += a[a_base + j + 7] * b[c + (j + 7) * n]
            kk += 1
        acc = ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))
        kk = lanes * 8
        while kk < k:
            acc += a[a_base + kk] * b[b_base + kk * n + col]
            kk += 1
        y[idx] = acc


@ti.kernel
def nu_matmul_transb(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    batch: ti.i32,
    m: ti.i32,
    k: ti.i32,
    n: ti.i32,
    a_batch_stride: ti.i32,
    b_batch_stride: ti.i32,
):
    """C[b] = A[b] @ B[b]^T where B is [n, k].

    ``while`` form for the same reason as :func:`nu_matmul`.
    """
    for idx in range(batch * m * n):
        col = idx - (idx // n) * n
        t = idx // n
        row = t - (t // m) * m
        bi = t // m
        acc = 0.0
        a_base = bi * a_batch_stride + row * k
        b_base = bi * b_batch_stride + col * k
        kk = 0
        while kk < k:
            acc += a[a_base + kk] * b[b_base + kk]
            kk += 1
        y[idx] = acc


@ti.kernel
def nu_gemm(
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    c: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    m: ti.i32,
    k: ti.i32,
    n: ti.i32,
    trans_a: ti.i32,
    trans_b: ti.i32,
    alpha: ti.f32,
    beta: ti.f32,
    has_c: ti.i32,
):
    for idx in range(m * n):
        col = idx % n
        row = idx // n
        acc = 0.0
        for kk in range(k):
            av = a[kk * m + row] if trans_a != 0 else a[row * k + kk]
            bv = b[col * k + kk] if trans_b != 0 else b[kk * n + col]
            acc += av * bv
        if has_c != 0:
            y[idx] = alpha * acc + beta * c[idx]
        else:
            y[idx] = alpha * acc


ALL_LINEAR_KERNELS = [
    nu_matmul,
    nu_matmul_transb,
    nu_gemm,
]