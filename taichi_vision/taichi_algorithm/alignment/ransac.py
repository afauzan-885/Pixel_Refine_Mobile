# Marker: GPU_NATIVE_MARKER_V3
"""
RANSAC - Taichi GPU Implementation
==================================
GPU-accelerated RANSAC for optical flow outlier removal.

Simple translation/affine model fitting with parallel inlier counting.
"""

import numpy as np

import os
import importlib

TAICHI_AVAILABLE = False
ti = None
tm = None

if os.environ.get("AOT_MODE", "1") == "0":
    try:
        ti = importlib.import_module("taichi")
        tm = importlib.import_module("taichi.math")
        TAICHI_AVAILABLE = True
    except ImportError:
        pass

try:
    from .. import common
except ImportError:
    pass


if TAICHI_AVAILABLE:

    @ti.kernel
    def _compute_mean_flow_kernel(
        flow: ti.types.ndarray(dtype=ti.f32, ndim=3),
        mean_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
        h: int,
        w: int,
        stride: int,
    ):
        """Compute mean flow vector with stride."""
        sum_x = 0.0
        sum_y = 0.0
        count = 0.0
        for y, x in ti.ndrange((h + stride - 1) // stride, (w + stride - 1) // stride):
            iy = y * stride
            ix = x * stride
            if iy < h and ix < w:
                sum_x += flow[iy, ix, 0]
                sum_y += flow[iy, ix, 1]
                count += 1.0
        if count > 0:
            mean_out[0] = sum_x / count
            mean_out[1] = sum_y / count

    @ti.kernel
    def _compute_median_flow_kernel(
        flow: ti.types.ndarray(dtype=ti.f32, ndim=3),
        sorted_x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        sorted_y: ti.types.ndarray(dtype=ti.f32, ndim=1),
        h: int,
        w: int,
    ):
        """Copy flow values to separate arrays for sorting."""
        for y, x in ti.ndrange(h, w):
            idx = y * w + x
            sorted_x[idx] = flow[y, x, 0]
            sorted_y[idx] = flow[y, x, 1]

    @ti.kernel
    def _count_inliers_kernel(
        flow: ti.types.ndarray(dtype=ti.f32, ndim=3),
        model: ti.types.ndarray(dtype=ti.f32, ndim=1),
        threshold: float,
        inlier_mask: ti.types.ndarray(dtype=ti.i32, ndim=2),
        h: int,
        w: int,
        stride: int,
    ):
        model_x = model[0]
        model_y = model[1]
        for y, x in ti.ndrange((h + stride - 1) // stride, (w + stride - 1) // stride):
            iy = y * stride
            ix = x * stride
            if iy < h and ix < w:
                dx = flow[iy, ix, 0] - model_x
                dy = flow[iy, ix, 1] - model_y
                if dx * dx + dy * dy < threshold * threshold:
                    inlier_mask[iy, ix] = 1
                else:
                    inlier_mask[iy, ix] = 0

    @ti.kernel
    def _compute_inlier_mean_kernel(
        flow: ti.types.ndarray(dtype=ti.f32, ndim=3),
        inlier_mask: ti.types.ndarray(dtype=ti.i32, ndim=2),
        mean_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
        h: int,
        w: int,
        stride: int,
    ):
        """Compute mean flow of inliers with stride support."""
        sum_x = 0.0
        sum_y = 0.0
        count = 0.0
        for y, x in ti.ndrange((h + stride - 1) // stride, (w + stride - 1) // stride):
            iy = y * stride
            ix = x * stride
            if iy < h and ix < w:
                if inlier_mask[iy, ix] == 1:
                    sum_x += flow[iy, ix, 0]
                    sum_y += flow[iy, ix, 1]
                    count += 1.0
        if count > 0:
            mean_out[0] = sum_x / count
            mean_out[1] = sum_y / count

    @ti.kernel
    def _apply_ransac_result_kernel(
        flow: ti.types.ndarray(dtype=ti.f32, ndim=3),
        inlier_mask: ti.types.ndarray(dtype=ti.i32, ndim=2),
        model: ti.types.ndarray(dtype=ti.f32, ndim=1), # [model_x, model_y]
        output: ti.types.ndarray(dtype=ti.f32, ndim=3),
        h: int,
        w: int,
    ):
        """Replace outlier flow with model prediction."""
        model_x = model[0]
        model_y = model[1]
        for y, x in ti.ndrange(h, w):
            if inlier_mask[y, x] == 1:
                # Keep inlier values
                output[y, x, 0] = flow[y, x, 0]
                output[y, x, 1] = flow[y, x, 1]
            else:
                # Replace outlier with model
                output[y, x, 0] = model_x
                output[y, x, 1] = model_y

    # ===== MOTION-AWARE RANSAC KERNELS =====
    @ti.kernel
    def _detect_local_motion_kernel(
        flow: ti.types.ndarray(dtype=ti.f32, ndim=3),
        motion_mask: ti.types.ndarray(dtype=ti.i32, ndim=2),
        global_dx: float,
        global_dy: float,
        threshold: float,
        h: int,
        w: int,
    ):
        """
        Detect pixels with motion significantly different from global motion.
        motion_mask: 1 = local motion (protect), 0 = global motion (allow RANSAC)
        """
        for y, x in ti.ndrange(h, w):
            dx = flow[y, x, 0] - global_dx
            dy = flow[y, x, 1] - global_dy
            deviation = ti.sqrt(dx * dx + dy * dy)

            if deviation > threshold:
                motion_mask[y, x] = 1  # Local motion - protect from RANSAC
            else:
                motion_mask[y, x] = 0  # Global motion - allow RANSAC

    @ti.kernel
    def _selective_ransac_apply_kernel(
        flow: ti.types.ndarray(dtype=ti.f32, ndim=3),
        motion_mask: ti.types.ndarray(dtype=ti.i32, ndim=2),
        inlier_mask: ti.types.ndarray(dtype=ti.i32, ndim=2),
        model_x: float,
        model_y: float,
        output: ti.types.ndarray(dtype=ti.f32, ndim=3),
        h: int,
        w: int,
    ):
        """
        Apply RANSAC result only to global motion regions.
        Local motion regions keep their original flow.
        """
        for y, x in ti.ndrange(h, w):
            if motion_mask[y, x] == 1:
                # Local motion - keep original flow (moving objects)
                output[y, x, 0] = flow[y, x, 0]
                output[y, x, 1] = flow[y, x, 1]
            else:
                # Global motion - apply RANSAC
                if inlier_mask[y, x] == 1:
                    # Inlier: keep original
                    output[y, x, 0] = flow[y, x, 0]
                    output[y, x, 1] = flow[y, x, 1]
                else:
                    # Outlier: replace with model
                    output[y, x, 0] = model_x
                    output[y, x, 1] = model_y

    # =========================================================================
    # GPU MAGSAC++ HOMOGRAPHY SOLVER (KUSTOM)
    # Paralel GPU RANSAC + Tukey's Biweight soft scoring + Weighted Least Squares
    # =========================================================================

    @ti.func
    def _lcg_rand(seed: ti.i32) -> ti.i32:
        return seed * 1664525 + 1013904223

    @ti.func
    def _solve_8x8(M: ti.types.matrix(8, 8, ti.f32), b: ti.types.vector(8, ti.f32)) -> ti.types.vector(8, ti.f32):
        A = ti.Matrix([[0.0] * 9 for _ in range(8)])
        for r in ti.static(range(8)):
            for c in ti.static(range(8)):
                A[r, c] = M[r, c]
            A[r, 8] = b[r]

        is_singular = 0
        for col in ti.static(range(8)):
            max_val = ti.abs(A[col, col])
            max_row = col
            for row in range(col + 1, 8):
                v = ti.abs(A[row, col])
                if v > max_val:
                    max_val = v
                    max_row = row

            if max_row != col:
                for c in ti.static(range(9)):
                    tmp = A[col, c]
                    A[col, c] = A[max_row, c]
                    A[max_row, c] = tmp

            pivot = A[col, col]
            if ti.abs(pivot) < 1e-9:
                is_singular = 1

            if is_singular == 0:
                for c in range(col, 9):
                    A[col, c] /= pivot
                for row in range(col + 1, 8):
                    factor = A[row, col]
                    for c in range(col, 9):
                        A[row, c] -= factor * A[col, c]

        x = ti.Vector([0.0] * 8)
        if is_singular == 0:
            for step in range(8):
                row = 7 - step
                x[row] = A[row, 8]
                for c in range(row + 1, 8):
                    x[row] -= A[row, c] * x[c]
        return x

    @ti.func
    def _build_and_solve_homography(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        i0: int, i1: int, i2: int, i3: int,
        n_pts: int
    ) -> ti.types.matrix(3, 3, ti.f32):
        M = ti.Matrix([[0.0] * 8 for _ in range(8)])
        b_vec = ti.Vector([0.0] * 8)
        indices = ti.Vector([i0, i1, i2, i3])
        center1 = ti.Vector([0.0, 0.0])
        center2 = ti.Vector([0.0, 0.0])
        for r in range(4):
            idx = indices[r]
            center1 += ti.Vector([pts1[idx, 0], pts1[idx, 1]]) * 0.25
            center2 += ti.Vector([pts2[idx, 0], pts2[idx, 1]]) * 0.25
        radius1 = 0.0
        radius2 = 0.0
        for r in range(4):
            idx = indices[r]
            radius1 += (ti.Vector([pts1[idx, 0], pts1[idx, 1]]) - center1).norm_sqr() * 0.25
            radius2 += (ti.Vector([pts2[idx, 0], pts2[idx, 1]]) - center2).norm_sqr() * 0.25
        scale1 = ti.sqrt(2.0 / ti.max(radius1, 1.e-20))
        scale2 = ti.sqrt(2.0 / ti.max(radius2, 1.e-20))
        for r in range(4):
            idx = indices[r]
            x1 = (pts1[idx, 0] - center1[0]) * scale1
            y1 = (pts1[idx, 1] - center1[1]) * scale1
            x2 = (pts2[idx, 0] - center2[0]) * scale2
            y2 = (pts2[idx, 1] - center2[1]) * scale2

            row0 = r * 2
            M[row0, 0] = x1; M[row0, 1] = y1; M[row0, 2] = 1.0
            M[row0, 3] = 0.0; M[row0, 4] = 0.0; M[row0, 5] = 0.0
            M[row0, 6] = -x2 * x1; M[row0, 7] = -x2 * y1
            b_vec[row0] = x2

            row1 = r * 2 + 1
            M[row1, 0] = 0.0; M[row1, 1] = 0.0; M[row1, 2] = 0.0
            M[row1, 3] = x1;  M[row1, 4] = y1;  M[row1, 5] = 1.0
            M[row1, 6] = -y2 * x1; M[row1, 7] = -y2 * y1
            b_vec[row1] = y2

        h = _solve_8x8(M, b_vec)
        H = ti.Matrix([[0.0] * 3 for _ in range(3)])
        H[0, 0] = h[0]; H[0, 1] = h[1]; H[0, 2] = h[2]
        H[1, 0] = h[3]; H[1, 1] = h[4]; H[1, 2] = h[5]
        H[2, 0] = h[6]; H[2, 1] = h[7]; H[2, 2] = 1.0
        source_t = ti.Matrix([[scale1, 0.0, -scale1 * center1[0]],
                              [0.0, scale1, -scale1 * center1[1]], [0.0, 0.0, 1.0]])
        target_inv = ti.Matrix([[1.0 / scale2, 0.0, center2[0]],
                                [0.0, 1.0 / scale2, center2[1]], [0.0, 0.0, 1.0]])
        H = target_inv @ H @ source_t
        if ti.abs(H[2, 2]) > 1.e-12:
            H /= H[2, 2]
        return H

    @ti.func
    def _check_collinear(pts: ti.types.ndarray(ti.f32, ndim=2), i0: int, i1: int, i2: int, i3: int) -> ti.i32:
        """1 bila keempat titik (hampir) kolinear, 0 sebaliknya."""
        x0 = pts[i0, 0]
        y0 = pts[i0, 1]
        x1 = pts[i1, 0]
        y1 = pts[i1, 1]
        x2 = pts[i2, 0]
        y2 = pts[i2, 1]
        x3 = pts[i3, 0]
        y3 = pts[i3, 1]

        a1 = ti.abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
        a2 = ti.abs((x1 - x0) * (y3 - y0) - (x3 - x0) * (y1 - y0))
        a3 = ti.abs((x2 - x0) * (y3 - y0) - (x3 - x0) * (y2 - y0))
        a4 = ti.abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

        d1 = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0)
        d2 = (x2 - x0) * (x2 - x0) + (y2 - y0) * (y2 - y0)
        d3 = (x3 - x0) * (x3 - x0) + (y3 - y0) * (y3 - y0)
        d4 = (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1)
        d5 = (x3 - x1) * (x3 - x1) + (y3 - y1) * (y3 - y1)
        d6 = (x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2)
        span_sq = ti.max(ti.max(ti.max(d1, d2), ti.max(d3, d4)), ti.max(d5, d6))
        eps = ti.max(span_sq * 1.0e-6, 1.0e-20)

        collinear = 0
        if a1 < eps:
            collinear = 1
        if a2 < eps:
            collinear = 1
        if a3 < eps:
            collinear = 1
        if a4 < eps:
            collinear = 1
        return collinear

    @ti.func
    def _homography_rand(seed: ti.i32) -> ti.i32:
        # Avalanche all bits before modulo. The old LCG low bits forced each
        # sample position into a fixed residue class when N was divisible by 4.
        # Perhitungan memakai bitmap u32 lewat casting; hasil dijaga positif
        # sehingga pemakaian modulo pada indeks titik aman (tanpa abs(INT_MIN)
        # yang undefined / berbeda antar backend).
        value = seed + ti.cast(0x9e3779b9, ti.i32)
        value = (value ^ (value >> 16)) * ti.cast(0x85ebca6b, ti.i32)
        value = (value ^ (value >> 13)) * ti.cast(0xc2b2ae35, ti.i32)
        value = value ^ (value >> 16)
        return ti.cast(value & ti.cast(0x7FFFFFFF, ti.i32), ti.i32)

    @ti.func
    def _h_row_x(index: ti.i32, x1: ti.f32, y1: ti.f32, x2: ti.f32) -> ti.f32:
        """Komponen baris DLT-X (x1, y1, 1, 0, 0, 0, -x2*x1, -x2*y1)."""
        value = 0.0
        if index == 0:
            value = x1
        if index == 1:
            value = y1
        if index == 2:
            value = 1.0
        if index == 6:
            value = -x2 * x1
        if index == 7:
            value = -x2 * y1
        return value

    @ti.func
    def _h_row_y(index: ti.i32, x1: ti.f32, y1: ti.f32, y2: ti.f32) -> ti.f32:
        """Komponen baris DLT-Y (0, 0, 0, x1, y1, 1, -y2*x1, -y2*y1)."""
        value = 0.0
        if index == 3:
            value = x1
        if index == 4:
            value = y1
        if index == 5:
            value = 1.0
        if index == 6:
            value = -y2 * x1
        if index == 7:
            value = -y2 * y1
        return value

    @ti.func
    def _gauss8(work: ti.types.ndarray(ti.f32, ndim=3), slot: ti.i32) -> ti.i32:
        """Eliminasi Gauss 8x9 di scratch; solusi ditulis ke kolom 8."""
        singular = 0
        for col in ti.static(range(8)):
            max_val = ti.abs(work[slot, col, col])
            max_row = col
            for row in range(col + 1, 8):
                v = ti.abs(work[slot, row, col])
                if v > max_val:
                    max_val = v
                    max_row = row
            if max_row != col:
                for c in ti.static(range(9)):
                    tmp = work[slot, col, c]
                    work[slot, col, c] = work[slot, max_row, c]
                    work[slot, max_row, c] = tmp
            pivot = work[slot, col, col]
            if ti.abs(pivot) < 1.0e-9:
                singular = 1
            if singular == 0:
                for c in range(col, 9):
                    work[slot, col, c] /= pivot
                for row in range(col + 1, 8):
                    factor = work[slot, row, col]
                    for c in range(col, 9):
                        work[slot, row, c] -= factor * work[slot, col, c]
        if singular == 1:
            for r in ti.static(range(8)):
                work[slot, r, 8] = 0.0
        else:
            for step in ti.static(range(8)):
                row = 7 - step
                value = work[slot, row, 8]
                for c in range(row + 1, 8):
                    value -= work[slot, row, c] * work[slot, c, 8]
                work[slot, row, 8] = value
        return singular

    @ti.func
    def _build_homography_scratch(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        i0: ti.i32,
        i1: ti.i32,
        i2: ti.i32,
        i3: ti.i32,
        work: ti.types.ndarray(ti.f32, ndim=3),
        slot: ti.i32,
        H_out: ti.types.ndarray(ti.f32, ndim=2),
        hyp: ti.i32,
    ) -> ti.i32:
        """Bangun sistem 8x8 ternormalisasi, selesaikan, tulis H ke H_out[hyp]."""
        x10 = pts1[i0, 0]
        y10 = pts1[i0, 1]
        x11 = pts1[i1, 0]
        y11 = pts1[i1, 1]
        x12 = pts1[i2, 0]
        y12 = pts1[i2, 1]
        x13 = pts1[i3, 0]
        y13 = pts1[i3, 1]
        x20 = pts2[i0, 0]
        y20 = pts2[i0, 1]
        x21 = pts2[i1, 0]
        y21 = pts2[i1, 1]
        x22 = pts2[i2, 0]
        y22 = pts2[i2, 1]
        x23 = pts2[i3, 0]
        y23 = pts2[i3, 1]

        c1x = (x10 + x11 + x12 + x13) * 0.25
        c1y = (y10 + y11 + y12 + y13) * 0.25
        c2x = (x20 + x21 + x22 + x23) * 0.25
        c2y = (y20 + y21 + y22 + y23) * 0.25

        r10 = (x10 - c1x) * (x10 - c1x) + (y10 - c1y) * (y10 - c1y)
        r11 = (x11 - c1x) * (x11 - c1x) + (y11 - c1y) * (y11 - c1y)
        r12 = (x12 - c1x) * (x12 - c1x) + (y12 - c1y) * (y12 - c1y)
        r13 = (x13 - c1x) * (x13 - c1x) + (y13 - c1y) * (y13 - c1y)
        r20 = (x20 - c2x) * (x20 - c2x) + (y20 - c2y) * (y20 - c2y)
        r21 = (x21 - c2x) * (x21 - c2x) + (y21 - c2y) * (y21 - c2y)
        r22 = (x22 - c2x) * (x22 - c2x) + (y22 - c2y) * (y22 - c2y)
        r23 = (x23 - c2x) * (x23 - c2x) + (y23 - c2y) * (y23 - c2y)

        s1 = ti.sqrt(2.0 / ti.max((r10 + r11 + r12 + r13) * 0.25, 1.0e-20))
        s2 = ti.sqrt(2.0 / ti.max((r20 + r21 + r22 + r23) * 0.25, 1.0e-20))

        n10x = (x10 - c1x) * s1
        n10y = (y10 - c1y) * s1
        n11x = (x11 - c1x) * s1
        n11y = (y11 - c1y) * s1
        n12x = (x12 - c1x) * s1
        n12y = (y12 - c1y) * s1
        n13x = (x13 - c1x) * s1
        n13y = (y13 - c1y) * s1
        n20x = (x20 - c2x) * s2
        n20y = (y20 - c2y) * s2
        n21x = (x21 - c2x) * s2
        n21y = (y21 - c2y) * s2
        n22x = (x22 - c2x) * s2
        n22y = (y22 - c2y) * s2
        n23x = (x23 - c2x) * s2
        n23y = (y23 - c2y) * s2

        # Baris 0/1 untuk titik i0.
        work[slot, 0, 0] = n10x
        work[slot, 0, 1] = n10y
        work[slot, 0, 2] = 1.0
        work[slot, 0, 3] = 0.0
        work[slot, 0, 4] = 0.0
        work[slot, 0, 5] = 0.0
        work[slot, 0, 6] = -n20x * n10x
        work[slot, 0, 7] = -n20x * n10y
        work[slot, 0, 8] = n20x
        work[slot, 1, 0] = 0.0
        work[slot, 1, 1] = 0.0
        work[slot, 1, 2] = 0.0
        work[slot, 1, 3] = n10x
        work[slot, 1, 4] = n10y
        work[slot, 1, 5] = 1.0
        work[slot, 1, 6] = -n20y * n10x
        work[slot, 1, 7] = -n20y * n10y
        work[slot, 1, 8] = n20y

        work[slot, 2, 0] = n11x
        work[slot, 2, 1] = n11y
        work[slot, 2, 2] = 1.0
        work[slot, 2, 3] = 0.0
        work[slot, 2, 4] = 0.0
        work[slot, 2, 5] = 0.0
        work[slot, 2, 6] = -n21x * n11x
        work[slot, 2, 7] = -n21x * n11y
        work[slot, 2, 8] = n21x
        work[slot, 3, 0] = 0.0
        work[slot, 3, 1] = 0.0
        work[slot, 3, 2] = 0.0
        work[slot, 3, 3] = n11x
        work[slot, 3, 4] = n11y
        work[slot, 3, 5] = 1.0
        work[slot, 3, 6] = -n21y * n11x
        work[slot, 3, 7] = -n21y * n11y
        work[slot, 3, 8] = n21y

        work[slot, 4, 0] = n12x
        work[slot, 4, 1] = n12y
        work[slot, 4, 2] = 1.0
        work[slot, 4, 3] = 0.0
        work[slot, 4, 4] = 0.0
        work[slot, 4, 5] = 0.0
        work[slot, 4, 6] = -n22x * n12x
        work[slot, 4, 7] = -n22x * n12y
        work[slot, 4, 8] = n22x
        work[slot, 5, 0] = 0.0
        work[slot, 5, 1] = 0.0
        work[slot, 5, 2] = 0.0
        work[slot, 5, 3] = n12x
        work[slot, 5, 4] = n12y
        work[slot, 5, 5] = 1.0
        work[slot, 5, 6] = -n22y * n12x
        work[slot, 5, 7] = -n22y * n12y
        work[slot, 5, 8] = n22y

        work[slot, 6, 0] = n13x
        work[slot, 6, 1] = n13y
        work[slot, 6, 2] = 1.0
        work[slot, 6, 3] = 0.0
        work[slot, 6, 4] = 0.0
        work[slot, 6, 5] = 0.0
        work[slot, 6, 6] = -n23x * n13x
        work[slot, 6, 7] = -n23x * n13y
        work[slot, 6, 8] = n23x
        work[slot, 7, 0] = 0.0
        work[slot, 7, 1] = 0.0
        work[slot, 7, 2] = 0.0
        work[slot, 7, 3] = n13x
        work[slot, 7, 4] = n13y
        work[slot, 7, 5] = 1.0
        work[slot, 7, 6] = -n23y * n13x
        work[slot, 7, 7] = -n23y * n13y
        work[slot, 7, 8] = n23y

        singular = _gauss8(work, slot)

        h0 = work[slot, 0, 8]
        h1 = work[slot, 1, 8]
        h2 = work[slot, 2, 8]
        h3 = work[slot, 3, 8]
        h4 = work[slot, 4, 8]
        h5 = work[slot, 5, 8]
        h6 = work[slot, 6, 8]
        h7 = work[slot, 7, 8]

        # H = target_inv @ Hn @ source_t (dihitung skalar).
        m00 = h0 * s1
        m01 = h1 * s1
        m02 = -h0 * s1 * c1x - h1 * s1 * c1y + h2
        m10 = h3 * s1
        m11 = h4 * s1
        m12 = -h3 * s1 * c1x - h4 * s1 * c1y + h5
        m20 = h6 * s1
        m21 = h7 * s1
        m22 = -h6 * s1 * c1x - h7 * s1 * c1y + 1.0

        inv_s2 = 1.0 / s2
        f00 = inv_s2 * m00 + c2x * m20
        f01 = inv_s2 * m01 + c2x * m21
        f02 = inv_s2 * m02 + c2x * m22
        f10 = inv_s2 * m10 + c2y * m20
        f11 = inv_s2 * m11 + c2y * m21
        f12 = inv_s2 * m12 + c2y * m22
        f20 = m20
        f21 = m21
        f22 = m22

        norm = 1.0
        if ti.abs(f22) > 1.0e-12:
            norm = f22
        H_out[hyp, 0] = f00 / norm
        H_out[hyp, 1] = f01 / norm
        H_out[hyp, 2] = f02 / norm
        H_out[hyp, 3] = f10 / norm
        H_out[hyp, 4] = f11 / norm
        H_out[hyp, 5] = f12 / norm
        H_out[hyp, 6] = f20 / norm
        H_out[hyp, 7] = f21 / norm
        H_out[hyp, 8] = f22 / norm
        return singular

    @ti.func
    def _det_h(H: ti.types.ndarray(ti.f32, ndim=2), hyp: ti.i32) -> ti.f32:
        d0 = H[hyp, 4] * H[hyp, 8] - H[hyp, 5] * H[hyp, 7]
        d1 = H[hyp, 3] * H[hyp, 8] - H[hyp, 5] * H[hyp, 6]
        d2 = H[hyp, 3] * H[hyp, 7] - H[hyp, 4] * H[hyp, 6]
        return H[hyp, 0] * d0 - H[hyp, 1] * d1 + H[hyp, 2] * d2

    @ti.kernel
    def ransac_homography_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        n_pts: int,
        n_hypotheses: int,
        reproj_threshold: ti.f32,
        H_candidates: ti.types.ndarray(ti.f32, ndim=2),
        inlier_counts: ti.types.ndarray(ti.i32, ndim=1),
        seed_offset: int,
        work: ti.types.ndarray(ti.f32, ndim=3),
    ):
        """Hipotesis homografi paralel; solver memakai scratch (n_hyp, 8, 9)."""
        thresh_sq = reproj_threshold * reproj_threshold

        for hyp_idx in range(n_hypotheses):
            seed = _homography_rand(ti.cast(hyp_idx, ti.i32) + ti.cast(seed_offset, ti.i32))
            i0 = 0
            i1 = 0
            i2 = 0
            i3 = 0
            sampled = 0
            for retry in range(16):
                if sampled == 0:
                    seed = _homography_rand(seed)
                    i0 = seed % ti.cast(n_pts, ti.i32)
                    seed = _homography_rand(seed)
                    i1 = seed % ti.cast(n_pts, ti.i32)
                    seed = _homography_rand(seed)
                    i2 = seed % ti.cast(n_pts, ti.i32)
                    seed = _homography_rand(seed)
                    i3 = seed % ti.cast(n_pts, ti.i32)

                    distinct = 1
                    if i0 == i1:
                        distinct = 0
                    if i0 == i2:
                        distinct = 0
                    if i0 == i3:
                        distinct = 0
                    if i1 == i2:
                        distinct = 0
                    if i1 == i3:
                        distinct = 0
                    if i2 == i3:
                        distinct = 0
                    if distinct == 1:
                        col1 = _check_collinear(pts1, i0, i1, i2, i3)
                        col2 = _check_collinear(pts2, i0, i1, i2, i3)
                        if col1 == 0:
                            if col2 == 0:
                                sampled = 1

            valid = 0
            if sampled == 1:
                singular = _build_homography_scratch(
                    pts1, pts2, i0, i1, i2, i3, work, hyp_idx, H_candidates, hyp_idx
                )
                if singular == 0:
                    det = _det_h(H_candidates, hyp_idx)
                    if ti.abs(det) > 1.0e-12:
                        valid = 1
            if valid == 0:
                for j in ti.static(range(9)):
                    H_candidates[hyp_idx, j] = 0.0

            score_acc = 0.0
            for pt_idx in range(n_pts):
                x1 = pts1[pt_idx, 0]
                y1 = pts1[pt_idx, 1]
                x2 = pts2[pt_idx, 0]
                y2 = pts2[pt_idx, 1]

                denom = H_candidates[hyp_idx, 6] * x1 + H_candidates[hyp_idx, 7] * y1 + H_candidates[hyp_idx, 8]
                proj_x = (H_candidates[hyp_idx, 0] * x1 + H_candidates[hyp_idx, 1] * y1 + H_candidates[hyp_idx, 2]) / (denom + 1.0e-9)
                proj_y = (H_candidates[hyp_idx, 3] * x1 + H_candidates[hyp_idx, 4] * y1 + H_candidates[hyp_idx, 5]) / (denom + 1.0e-9)

                dx = proj_x - x2
                dy = proj_y - y2
                err_sq = dx * dx + dy * dy

                counted = 0
                if valid == 1:
                    if ti.abs(denom) > 1.0e-10:
                        if err_sq < thresh_sq:
                            counted = 1
                if counted == 1:
                    diff = 1.0 - err_sq / thresh_sq
                    score_acc += diff * diff

            inlier_counts[hyp_idx] = int(score_acc * 1000.0)

    @ti.kernel
    def find_best_candidate_kernel(
        H_candidates: ti.types.ndarray(ti.f32, ndim=2),
        inlier_counts: ti.types.ndarray(ti.i32, ndim=1),
        n_hypotheses: int,
        H_best_out: ti.types.ndarray(ti.f32, ndim=1)
    ):
        for _ in range(1):
            best_val = -1
            best_idx = 0
            for i in range(n_hypotheses):
                if inlier_counts[i] > best_val:
                    best_val = inlier_counts[i]
                    best_idx = i
            for j in ti.static(range(9)):
                H_best_out[j] = H_candidates[best_idx, j]

    @ti.func
    def _h_jac_x(
        index: ti.i32,
        x1: ti.f32,
        y1: ti.f32,
        px: ti.f32,
        inv_d: ti.f32,
    ) -> ti.f32:
        value = 0.0
        if index == 0:
            value = x1 * inv_d
        if index == 1:
            value = y1 * inv_d
        if index == 2:
            value = inv_d
        if index == 6:
            value = -px * x1 * inv_d
        if index == 7:
            value = -px * y1 * inv_d
        return value

    @ti.func
    def _h_jac_y(
        index: ti.i32,
        x1: ti.f32,
        y1: ti.f32,
        py: ti.f32,
        inv_d: ti.f32,
    ) -> ti.f32:
        value = 0.0
        if index == 3:
            value = x1 * inv_d
        if index == 4:
            value = y1 * inv_d
        if index == 5:
            value = inv_d
        if index == 6:
            value = -py * x1 * inv_d
        if index == 7:
            value = -py * y1 * inv_d
        return value

    @ti.kernel
    def refine_homography_iterative_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        H_best: ti.types.ndarray(ti.f32, ndim=1),
        n_pts: int,
        reproj_threshold: ti.f32,
        max_ref_iters: int,
        early_stop_thresh: ti.f32,
        H_refined_out: ti.types.ndarray(ti.f32, ndim=1),
        work: ti.types.ndarray(ti.f32, ndim=3),
    ):
        """Hartley-normalized fp32 homography refinement (DLT + damped GN/LM).

        Iter 0 re-estimates H from the full inlier set using Hartley-normalized
        DLT normal equations (cond ~ 15-1000 instead of 1e15 in raw pixels).
        Subsequent iterations run damped Gauss-Newton / Levenberg-Marquardt in
        the normalized frame and accept updates only when the pixel-space MSAC
        cost improves.
        """
        h0 = H_best[0]
        h1 = H_best[1]
        h2 = H_best[2]
        h3 = H_best[3]
        h4 = H_best[4]
        h5 = H_best[5]
        h6 = H_best[6]
        h7 = H_best[7]
        h8 = H_best[8]

        thresh_sq = reproj_threshold * reproj_threshold
        # Initial MSAC cost in pixel space.
        best_cost = 0.0
        for i in range(n_pts):
            x1 = pts1[i, 0]
            y1 = pts1[i, 1]
            x2 = pts2[i, 0]
            y2 = pts2[i, 1]
            denom = h6 * x1 + h7 * y1 + h8
            err_sq = thresh_sq
            if ti.abs(denom) > 1.0e-10:
                dx = (h0 * x1 + h1 * y1 + h2) / denom - x2
                dy = (h3 * x1 + h4 * y1 + h5) / denom - y2
                d2 = dx * dx + dy * dy
                if d2 < thresh_sq:
                    err_sq = d2
            best_cost += err_sq

        damping = 1.0e-4
        stopped = 0
        for iter_idx in range(max_ref_iters):
            if stopped == 0:
                # 1. Compute inlier centroids.
                c1x = 0.0
                c1y = 0.0
                c2x = 0.0
                c2y = 0.0
                inliers_count = 0
                sum_err = 0.0
                for i in range(n_pts):
                    x1 = pts1[i, 0]
                    y1 = pts1[i, 1]
                    x2 = pts2[i, 0]
                    y2 = pts2[i, 1]
                    denom = h6 * x1 + h7 * y1 + h8
                    if ti.abs(denom) > 1.0e-10:
                        dx = (h0 * x1 + h1 * y1 + h2) / denom - x2
                        dy = (h3 * x1 + h4 * y1 + h5) / denom - y2
                        err_sq = dx * dx + dy * dy
                        if err_sq < thresh_sq:
                            c1x += x1
                            c1y += y1
                            c2x += x2
                            c2y += y2
                            inliers_count += 1
                            sum_err += ti.sqrt(err_sq)

                mean_err = 1.0e9
                if inliers_count > 0:
                    mean_err = sum_err / ti.cast(inliers_count, ti.f32)
                if inliers_count < 4 or mean_err < early_stop_thresh:
                    stopped = 1

                if stopped == 0:
                    inv_n = 1.0 / ti.cast(inliers_count, ti.f32)
                    c1x *= inv_n
                    c1y *= inv_n
                    c2x *= inv_n
                    c2y *= inv_n

                    # 2. Compute Hartley scales (mean Euclidean distance -> sqrt(2)).
                    avg1 = 0.0
                    avg2 = 0.0
                    for i in range(n_pts):
                        x1 = pts1[i, 0]
                        y1 = pts1[i, 1]
                        x2 = pts2[i, 0]
                        y2 = pts2[i, 1]
                        denom = h6 * x1 + h7 * y1 + h8
                        if ti.abs(denom) > 1.0e-10:
                            dx = (h0 * x1 + h1 * y1 + h2) / denom - x2
                            dy = (h3 * x1 + h4 * y1 + h5) / denom - y2
                            if dx * dx + dy * dy < thresh_sq:
                                d1x = x1 - c1x
                                d1y = y1 - c1y
                                d2x = x2 - c2x
                                d2y = y2 - c2y
                                avg1 += ti.sqrt(d1x * d1x + d1y * d1y)
                                avg2 += ti.sqrt(d2x * d2x + d2y * d2y)
                    avg1 *= inv_n
                    avg2 *= inv_n
                    s1 = 1.41421356 / ti.max(avg1, 1.0e-6)
                    s2 = 1.41421356 / ti.max(avg2, 1.0e-6)
                    inv_s1 = 1.0 / s1
                    inv_s2 = 1.0 / s2

                    # 3. Map current H into normalized frame: Hn = T2 @ H @ T1^-1.
                    # T1^-1 maps (u, v, 1) -> (u/s1 + c1x, v/s1 + c1y, 1).
                    t00 = h0 * inv_s1
                    t01 = h1 * inv_s1
                    t02 = h0 * c1x + h1 * c1y + h2
                    t10 = h3 * inv_s1
                    t11 = h4 * inv_s1
                    t12 = h3 * c1x + h4 * c1y + h5
                    t20 = h6 * inv_s1
                    t21 = h7 * inv_s1
                    t22 = h6 * c1x + h7 * c1y + h8

                    n00 = s2 * (t00 - c2x * t20)
                    n01 = s2 * (t01 - c2x * t21)
                    n02 = s2 * (t02 - c2x * t22)
                    n10 = s2 * (t10 - c2y * t20)
                    n11 = s2 * (t11 - c2y * t21)
                    n12 = s2 * (t12 - c2y * t22)
                    n20 = t20
                    n21 = t21
                    n22 = t22
                    use_gn = 0
                    if iter_idx > 0 and ti.abs(n22) > 1.0e-9:
                        inv_n22 = 1.0 / n22
                        n00 *= inv_n22
                        n01 *= inv_n22
                        n02 *= inv_n22
                        n10 *= inv_n22
                        n11 *= inv_n22
                        n12 *= inv_n22
                        n20 *= inv_n22
                        n21 *= inv_n22
                        n22 = 1.0
                        use_gn = 1

                    # 4. Reset 8x9 normal equations in scratch slot 0.
                    for r in ti.static(range(8)):
                        for c in ti.static(range(8)):
                            work[0, r, c] = 0.0
                        work[0, r, 8] = 0.0

                    # 5. Accumulate normalized DLT (iter 0) or GN Jacobian (iter 1+).
                    for i in range(n_pts):
                        x1 = pts1[i, 0]
                        y1 = pts1[i, 1]
                        x2 = pts2[i, 0]
                        y2 = pts2[i, 1]
                        denom = h6 * x1 + h7 * y1 + h8
                        if ti.abs(denom) > 1.0e-10:
                            dx = (h0 * x1 + h1 * y1 + h2) / denom - x2
                            dy = (h3 * x1 + h4 * y1 + h5) / denom - y2
                            if dx * dx + dy * dy < thresh_sq:
                                nx1 = (x1 - c1x) * s1
                                ny1 = (y1 - c1y) * s1
                                nx2 = (x2 - c2x) * s2
                                ny2 = (y2 - c2y) * s2
                                if use_gn == 0:
                                    for r in ti.static(range(8)):
                                        rx_r = _h_row_x(r, nx1, ny1, nx2)
                                        ry_r = _h_row_y(r, nx1, ny1, ny2)
                                        for c in ti.static(range(8)):
                                            work[0, r, c] += (
                                                rx_r * _h_row_x(c, nx1, ny1, nx2)
                                                + ry_r * _h_row_y(c, nx1, ny1, ny2)
                                            )
                                        work[0, r, 8] += rx_r * nx2 + ry_r * ny2
                                else:
                                    nd = n20 * nx1 + n21 * ny1 + 1.0
                                    if ti.abs(nd) > 1.0e-6:
                                        inv_d = 1.0 / nd
                                        px = (n00 * nx1 + n01 * ny1 + n02) * inv_d
                                        py = (n10 * nx1 + n11 * ny1 + n12) * inv_d
                                        ex = px - nx2
                                        ey = py - ny2
                                        for r in ti.static(range(8)):
                                            jx_r = _h_jac_x(r, nx1, ny1, px, inv_d)
                                            jy_r = _h_jac_y(r, nx1, ny1, py, inv_d)
                                            for c in ti.static(range(8)):
                                                work[0, r, c] += (
                                                    jx_r * _h_jac_x(c, nx1, ny1, px, inv_d)
                                                    + jy_r * _h_jac_y(c, nx1, ny1, py, inv_d)
                                                )
                                            work[0, r, 8] += -(jx_r * ex + jy_r * ey)

                    # Mild diagonal damping for stability.
                    if use_gn == 0:
                        for r in ti.static(range(8)):
                            work[0, r, r] += 1.0e-7
                    else:
                        for r in ti.static(range(8)):
                            diag_val = ti.max(work[0, r, r], 1.0e-8)
                            work[0, r, r] += damping * diag_val

                    singular = _gauss8(work, 0)
                    if singular == 0:
                        p0 = work[0, 0, 8]
                        p1 = work[0, 1, 8]
                        p2 = work[0, 2, 8]
                        p3 = work[0, 3, 8]
                        p4 = work[0, 4, 8]
                        p5 = work[0, 5, 8]
                        p6 = work[0, 6, 8]
                        p7 = work[0, 7, 8]
                        if use_gn == 1:
                            p0 += n00
                            p1 += n01
                            p2 += n02
                            p3 += n10
                            p4 += n11
                            p5 += n12
                            p6 += n20
                            p7 += n21

                        # 6. Denormalize: H_new = T2^-1 @ Hn @ T1.
                        m00 = p0 * s1
                        m01 = p1 * s1
                        m02 = -p0 * s1 * c1x - p1 * s1 * c1y + p2
                        m10 = p3 * s1
                        m11 = p4 * s1
                        m12 = -p3 * s1 * c1x - p4 * s1 * c1y + p5
                        m20 = p6 * s1
                        m21 = p7 * s1
                        m22 = -p6 * s1 * c1x - p7 * s1 * c1y + 1.0

                        c00 = inv_s2 * m00 + c2x * m20
                        c01 = inv_s2 * m01 + c2x * m21
                        c02 = inv_s2 * m02 + c2x * m22
                        c10 = inv_s2 * m10 + c2y * m20
                        c11 = inv_s2 * m11 + c2y * m21
                        c12 = inv_s2 * m12 + c2y * m22
                        c20 = m20
                        c21 = m21
                        c22 = m22
                        if ti.abs(c22) > 1.0e-12:
                            inv_c22 = 1.0 / c22
                            c00 *= inv_c22
                            c01 *= inv_c22
                            c02 *= inv_c22
                            c10 *= inv_c22
                            c11 *= inv_c22
                            c12 *= inv_c22
                            c20 *= inv_c22
                            c21 *= inv_c22
                            c22 = 1.0

                            # 7. Accept only if pixel-space MSAC cost improves.
                            prop_cost = 0.0
                            for i in range(n_pts):
                                x1 = pts1[i, 0]
                                y1 = pts1[i, 1]
                                x2 = pts2[i, 0]
                                y2 = pts2[i, 1]
                                denom = c20 * x1 + c21 * y1 + c22
                                err_sq = thresh_sq
                                if ti.abs(denom) > 1.0e-10:
                                    dx = (c00 * x1 + c01 * y1 + c02) / denom - x2
                                    dy = (c10 * x1 + c11 * y1 + c12) / denom - y2
                                    d2 = dx * dx + dy * dy
                                    if d2 < thresh_sq:
                                        err_sq = d2
                                prop_cost += err_sq

                            if prop_cost < best_cost:
                                h0 = c00
                                h1 = c01
                                h2 = c02
                                h3 = c10
                                h4 = c11
                                h5 = c12
                                h6 = c20
                                h7 = c21
                                h8 = c22
                                if best_cost - prop_cost < 1.0e-4:
                                    stopped = 1
                                best_cost = prop_cost
                                damping = ti.max(damping * 0.2, 1.0e-7)
                            else:
                                damping *= 10.0
                    else:
                        stopped = 1

        H_refined_out[0] = h0
        H_refined_out[1] = h1
        H_refined_out[2] = h2
        H_refined_out[3] = h3
        H_refined_out[4] = h4
        H_refined_out[5] = h5
        H_refined_out[6] = h6
        H_refined_out[7] = h7
        H_refined_out[8] = h8

    # --- AFFINE RANSAC + HARTLEY-NORMALIZED FP32 REFINE ---

    @ti.kernel
    def ransac_affine_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        n_pts: int,
        n_hypotheses: int,
        reproj_threshold: ti.f32,
        A_candidates: ti.types.ndarray(ti.f32, ndim=2),
        inlier_counts: ti.types.ndarray(ti.i32, ndim=1),
        seed_offset: int,
    ):
        """Parallel 2-D affine RANSAC with centered 2x2 closed-form minimal solver."""
        thresh_sq = reproj_threshold * reproj_threshold
        for hyp_idx in range(n_hypotheses):
            seed = _homography_rand(ti.cast(hyp_idx, ti.i32) + ti.cast(seed_offset, ti.i32))
            i0 = 0
            i1 = 0
            i2 = 0
            sampled = 0
            for retry in range(16):
                if sampled == 0:
                    seed = _homography_rand(seed)
                    i0 = seed % ti.cast(n_pts, ti.i32)
                    seed = _homography_rand(seed)
                    i1 = seed % ti.cast(n_pts, ti.i32)
                    seed = _homography_rand(seed)
                    i2 = seed % ti.cast(n_pts, ti.i32)
                    if i0 != i1 and i0 != i2 and i1 != i2:
                        ax = pts1[i1, 0] - pts1[i0, 0]
                        ay = pts1[i1, 1] - pts1[i0, 1]
                        bx = pts1[i2, 0] - pts1[i0, 0]
                        by = pts1[i2, 1] - pts1[i0, 1]
                        if ti.abs(ax * by - ay * bx) > 1.0e-5:
                            sampled = 1

            a00 = 1.0
            a01 = 0.0
            a02 = 0.0
            a10 = 0.0
            a11 = 1.0
            a12 = 0.0
            valid = 0
            if sampled == 1:
                x0 = pts1[i0, 0]
                y0 = pts1[i0, 1]
                x1 = pts1[i1, 0]
                y1 = pts1[i1, 1]
                x2 = pts1[i2, 0]
                y2 = pts1[i2, 1]
                u0 = pts2[i0, 0]
                v0 = pts2[i0, 1]
                u1 = pts2[i1, 0]
                v1 = pts2[i1, 1]
                u2 = pts2[i2, 0]
                v2 = pts2[i2, 1]
                # Shift origin to p0 (translation-invariant 2x2 solve).
                dx1 = x1 - x0
                dy1 = y1 - y0
                dx2 = x2 - x0
                dy2 = y2 - y0
                det = dx1 * dy2 - dy1 * dx2
                if ti.abs(det) > 1.0e-6:
                    inv_det = 1.0 / det
                    du1 = u1 - u0
                    dv1 = v1 - v0
                    du2 = u2 - u0
                    dv2 = v2 - v0
                    a00 = (du1 * dy2 - du2 * dy1) * inv_det
                    a01 = (dx1 * du2 - dx2 * du1) * inv_det
                    a10 = (dv1 * dy2 - dv2 * dy1) * inv_det
                    a11 = (dx1 * dv2 - dx2 * dv1) * inv_det
                    a02 = u0 - (a00 * x0 + a01 * y0)
                    a12 = v0 - (a10 * x0 + a11 * y0)
                    valid = 1

            if valid == 1:
                A_candidates[hyp_idx, 0] = a00
                A_candidates[hyp_idx, 1] = a01
                A_candidates[hyp_idx, 2] = a02
                A_candidates[hyp_idx, 3] = a10
                A_candidates[hyp_idx, 4] = a11
                A_candidates[hyp_idx, 5] = a12
                score_acc = 0.0
                for pt_idx in range(n_pts):
                    px = pts1[pt_idx, 0]
                    py = pts1[pt_idx, 1]
                    ex = (a00 * px + a01 * py + a02) - pts2[pt_idx, 0]
                    ey = (a10 * px + a11 * py + a12) - pts2[pt_idx, 1]
                    err_sq = ex * ex + ey * ey
                    if err_sq < thresh_sq:
                        diff = 1.0 - err_sq / thresh_sq
                        score_acc += diff * diff
                inlier_counts[hyp_idx] = int(score_acc * 1000.0)
            else:
                for j in ti.static(range(6)):
                    A_candidates[hyp_idx, j] = 0.0
                inlier_counts[hyp_idx] = 0

    @ti.kernel
    def find_best_affine_kernel(
        A_candidates: ti.types.ndarray(ti.f32, ndim=2),
        inlier_counts: ti.types.ndarray(ti.i32, ndim=1),
        n_hypotheses: int,
        A_best_out: ti.types.ndarray(ti.f32, ndim=1),
    ):
        for _ in range(1):
            best_val = -1
            best_idx = 0
            for i in range(n_hypotheses):
                if inlier_counts[i] > best_val:
                    best_val = inlier_counts[i]
                    best_idx = i
            for j in ti.static(range(6)):
                A_best_out[j] = A_candidates[best_idx, j]

    @ti.kernel
    def refine_affine_iterative_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        A_best: ti.types.ndarray(ti.f32, ndim=1),
        n_pts: int,
        reproj_threshold: ti.f32,
        max_ref_iters: int,
        A_refined_out: ti.types.ndarray(ti.f32, ndim=1),
    ):
        """Hartley-centered fp32 affine least-squares refinement (closed-form 2x2 Gram)."""
        a00 = A_best[0]
        a01 = A_best[1]
        a02 = A_best[2]
        a10 = A_best[3]
        a11 = A_best[4]
        a12 = A_best[5]
        thresh_sq = reproj_threshold * reproj_threshold

        best_cost = 0.0
        for i in range(n_pts):
            px = pts1[i, 0]
            py = pts1[i, 1]
            ex = (a00 * px + a01 * py + a02) - pts2[i, 0]
            ey = (a10 * px + a11 * py + a12) - pts2[i, 1]
            err_sq = ex * ex + ey * ey
            if err_sq < thresh_sq:
                best_cost += err_sq
            else:
                best_cost += thresh_sq

        stopped = 0
        for _ in range(max_ref_iters):
            if stopped == 0:
                c1x = 0.0
                c1y = 0.0
                c2x = 0.0
                c2y = 0.0
                cnt = 0
                for i in range(n_pts):
                    px = pts1[i, 0]
                    py = pts1[i, 1]
                    ex = (a00 * px + a01 * py + a02) - pts2[i, 0]
                    ey = (a10 * px + a11 * py + a12) - pts2[i, 1]
                    if ex * ex + ey * ey < thresh_sq:
                        c1x += px
                        c1y += py
                        c2x += pts2[i, 0]
                        c2y += pts2[i, 1]
                        cnt += 1
                if cnt < 3:
                    stopped = 1
                else:
                    inv_n = 1.0 / ti.cast(cnt, ti.f32)
                    c1x *= inv_n
                    c1y *= inv_n
                    c2x *= inv_n
                    c2y *= inv_n
                    sxx = 0.0
                    sxy = 0.0
                    syy = 0.0
                    sxu = 0.0
                    syu = 0.0
                    sxv = 0.0
                    syv = 0.0
                    for i in range(n_pts):
                        px = pts1[i, 0]
                        py = pts1[i, 1]
                        ex = (a00 * px + a01 * py + a02) - pts2[i, 0]
                        ey = (a10 * px + a11 * py + a12) - pts2[i, 1]
                        if ex * ex + ey * ey < thresh_sq:
                            dx = px - c1x
                            dy = py - c1y
                            du = pts2[i, 0] - c2x
                            dv = pts2[i, 1] - c2y
                            sxx += dx * dx
                            sxy += dx * dy
                            syy += dy * dy
                            sxu += dx * du
                            syu += dy * du
                            sxv += dx * dv
                            syv += dy * dv
                    det = sxx * syy - sxy * sxy
                    if ti.abs(det) <= 1.0e-12:
                        stopped = 1
                    else:
                        inv_det = 1.0 / det
                        p00 = (syy * sxu - sxy * syu) * inv_det
                        p01 = (-sxy * sxu + sxx * syu) * inv_det
                        p10 = (syy * sxv - sxy * syv) * inv_det
                        p11 = (-sxy * sxv + sxx * syv) * inv_det
                        p02 = c2x - (p00 * c1x + p01 * c1y)
                        p12 = c2y - (p10 * c1x + p11 * c1y)
                        prop_cost = 0.0
                        for i in range(n_pts):
                            px = pts1[i, 0]
                            py = pts1[i, 1]
                            ex = (p00 * px + p01 * py + p02) - pts2[i, 0]
                            ey = (p10 * px + p11 * py + p12) - pts2[i, 1]
                            err_sq = ex * ex + ey * ey
                            if err_sq < thresh_sq:
                                prop_cost += err_sq
                            else:
                                prop_cost += thresh_sq
                        if prop_cost < best_cost:
                            a00 = p00
                            a01 = p01
                            a02 = p02
                            a10 = p10
                            a11 = p11
                            a12 = p12
                            if best_cost - prop_cost < 1.0e-4:
                                stopped = 1
                            best_cost = prop_cost
                        else:
                            stopped = 1

        A_refined_out[0] = a00
        A_refined_out[1] = a01
        A_refined_out[2] = a02
        A_refined_out[3] = a10
        A_refined_out[4] = a11
        A_refined_out[5] = a12

    @ti.kernel
    def generate_affine_inlier_mask_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        A_best: ti.types.ndarray(ti.f32, ndim=1),
        n_pts: int,
        reproj_threshold: ti.f32,
        mask_out: ti.types.ndarray(ti.i32, ndim=1),
    ):
        thresh_sq = reproj_threshold * reproj_threshold
        for i in range(n_pts):
            px = pts1[i, 0]
            py = pts1[i, 1]
            ex = (A_best[0] * px + A_best[1] * py + A_best[2]) - pts2[i, 0]
            ey = (A_best[3] * px + A_best[4] * py + A_best[5]) - pts2[i, 1]
            mask_out[i] = 1 if (ex * ex + ey * ey) < thresh_sq else 0

    @ti.kernel
    def generate_inlier_mask_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        H_best: ti.types.ndarray(ti.f32, ndim=1),
        n_pts: int,
        reproj_threshold: ti.f32,
        mask_out: ti.types.ndarray(ti.i32, ndim=1)
    ):
        for i in range(n_pts):
            x1 = pts1[i, 0]; y1 = pts1[i, 1]
            x2 = pts2[i, 0]; y2 = pts2[i, 1]

            denom = H_best[6] * x1 + H_best[7] * y1 + H_best[8]
            proj_x = (H_best[0] * x1 + H_best[1] * y1 + H_best[2]) / (denom + 1e-9)
            proj_y = (H_best[3] * x1 + H_best[4] * y1 + H_best[5]) / (denom + 1e-9)

            dx = proj_x - x2
            dy = proj_y - y2
            err = dx * dx + dy * dy

            mask_out[i] = 1 if err < reproj_threshold * reproj_threshold else 0

    @ti.kernel
    def refine_homography_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        mask: ti.types.ndarray(ti.i32, ndim=1),
        n_pts: int,
        reproj_threshold: ti.f32,
        ATA_out: ti.types.ndarray(ti.f32, ndim=2),
        ATb_out: ti.types.ndarray(ti.f32, ndim=1)
    ):
        for idx in range(64):
            ATA_out[idx // 8, idx % 8] = 0.0
        for idx in range(8):
            ATb_out[idx] = 0.0

        for i in range(n_pts):
            if mask[i] == 1:
                x1 = pts1[i, 0]; y1 = pts1[i, 1]
                x2 = pts2[i, 0]; y2 = pts2[i, 1]

                weight = 1.0

                for r in ti.static(range(8)):
                    rx_r = _h_row_x(r, x1, y1, x2)
                    ry_r = _h_row_y(r, x1, y1, y2)
                    for c in ti.static(range(8)):
                        ti.atomic_add(
                            ATA_out[r, c],
                            weight
                            * (
                                rx_r * _h_row_x(c, x1, y1, x2)
                                + ry_r * _h_row_y(c, x1, y1, y2)
                            ),
                        )
                    ti.atomic_add(ATb_out[r], weight * (rx_r * x2 + ry_r * y2))

    # --- LOCAL RANSAC KERNELS (MOVED HERE TO FIX SCOPE) ---

    @ti.kernel
    def _local_ransac_init_means(
        flow: ti.types.ndarray(),
        block_means: ti.types.ndarray(),
        block_counts_buffer: ti.types.ndarray(),
        h: int,
        w: int,
        block_size: int,
    ):
        for y, x in ti.ndrange(h, w):
            by = y // block_size
            bx = x // block_size

            # Atomic add to global memory (high contention but better than PCI-e sync)
            ti.atomic_add(block_means[by, bx, 0], flow[y, x, 0])
            ti.atomic_add(block_means[by, bx, 1], flow[y, x, 1])
            ti.atomic_add(block_counts_buffer[by, bx], 1.0)

    @ti.kernel
    def _local_ransac_normalize_means(
        block_means: ti.types.ndarray(),
        block_counts_buffer: ti.types.ndarray(),
        grid_h: int,
        grid_w: int,
    ):
        for by, bx in ti.ndrange(grid_h, grid_w):
            count = block_counts_buffer[by, bx]
            if count > 0:
                block_means[by, bx, 0] /= count
                block_means[by, bx, 1] /= count
            else:
                block_means[by, bx, 0] = 0.0
                block_means[by, bx, 1] = 0.0

    @ti.kernel
    def _local_ransac_count_inliers(
        flow: ti.types.ndarray(),
        block_models: ti.types.ndarray(),
        inlier_counts: ti.types.ndarray(),
        inlier_sums: ti.types.ndarray(),  # reusing for next mean calc
        threshold: float,
        h: int,
        w: int,
        block_size: int,
    ):
        for y, x in ti.ndrange(h, w):
            by = y // block_size
            bx = x // block_size

            model_x = block_models[by, bx, 0]
            model_y = block_models[by, bx, 1]

            dx = flow[y, x, 0] - model_x
            dy = flow[y, x, 1] - model_y

            if dx * dx + dy * dy < threshold * threshold:
                ti.atomic_add(inlier_counts[by, bx], 1)
                # Accumulate for next mean update here to save a pass
                ti.atomic_add(inlier_sums[by, bx, 0], flow[y, x, 0])
                ti.atomic_add(inlier_sums[by, bx, 1], flow[y, x, 1])

    @ti.kernel
    def _local_ransac_update_best(
        block_models: ti.types.ndarray(),  # Current models
        inlier_counts: ti.types.ndarray(),  # Current counts
        inlier_sums: ti.types.ndarray(),  # Current sums (for next iter)
        best_models: ti.types.ndarray(),
        best_counts: ti.types.ndarray(),
        next_models: ti.types.ndarray(),  # Output for next iter
        grid_h: int,
        grid_w: int,
    ):
        for by, bx in ti.ndrange(grid_h, grid_w):
            count = inlier_counts[by, bx]

            # Update Best
            if count > best_counts[by, bx]:
                best_counts[by, bx] = count
                best_models[by, bx, 0] = block_models[by, bx, 0]
                best_models[by, bx, 1] = block_models[by, bx, 1]

            # Prepare Next Model (Mean of Inliers)
            if count > 0:
                next_models[by, bx, 0] = inlier_sums[by, bx, 0] / count
                next_models[by, bx, 1] = inlier_sums[by, bx, 1] / count
            else:
                next_models[by, bx, 0] = block_models[by, bx, 0]
                next_models[by, bx, 1] = block_models[by, bx, 1]

    @ti.kernel
    def _local_ransac_apply(
        flow: ti.types.ndarray(),
        best_models: ti.types.ndarray(),
        output: ti.types.ndarray(),
        threshold: float,
        h: int,
        w: int,
        block_size: int,
    ):
        for y, x in ti.ndrange(h, w):
            by = y // block_size
            bx = x // block_size

            model_x = best_models[by, bx, 0]
            model_y = best_models[by, bx, 1]

            dx = flow[y, x, 0] - model_x
            dy = flow[y, x, 1] - model_y

            if dx * dx + dy * dy < threshold * threshold:
                # Keep
                output[y, x, 0] = flow[y, x, 0]
                output[y, x, 1] = flow[y, x, 1]
            else:
                # Replace
                output[y, x, 0] = model_x
                output[y, x, 1] = model_y

    # =========================================================================
    # GPU VSAC FUNDAMENTAL MATRIX SOLVER
    # 8-point algorithm + Sampson distance + VSAC independent inlier classification
    # =========================================================================

    @ti.func
    def _solve_9x9_homogeneous(M: ti.types.matrix(9, 9, ti.f32)) -> ti.types.vector(9, ti.f32):
        """Solve Mx=0 via Gaussian elimination with partial pivoting. x[8]=1."""
        A = ti.Matrix([[0.0] * 10 for _ in range(9)])
        for r in ti.static(range(9)):
            for c in ti.static(range(9)):
                A[r, c] = M[r, c]
            A[r, 9] = 0.0

        is_singular = 0
        for col in ti.static(range(8)):
            max_val = ti.abs(A[col, col])
            max_row = col
            for row in range(col + 1, 9):
                v = ti.abs(A[row, col])
                if v > max_val:
                    max_val = v
                    max_row = row
            if max_row != col:
                for c in ti.static(range(10)):
                    tmp = A[col, c]
                    A[col, c] = A[max_row, c]
                    A[max_row, c] = tmp
            pivot = A[col, col]
            if ti.abs(pivot) < 1e-9:
                is_singular = 1
            if is_singular == 0:
                for c in range(col, 10):
                    A[col, c] /= pivot
                for row in range(col + 1, 9):
                    factor = A[row, col]
                    for c in range(col, 10):
                        A[row, c] -= factor * A[col, c]

        x = ti.Vector([0.0] * 9)
        x[8] = 1.0
        if is_singular == 0:
            for step in ti.static(range(8)):
                row = 7 - step
                x[row] = A[row, 9]
                for c in range(row + 1, 8):
                    x[row] -= A[row, c] * x[c]
        return x

    @ti.func
    def _f_row(index: ti.i32, x1: ti.f32, y1: ti.f32, x2: ti.f32, y2: ti.f32) -> ti.f32:
        """Komponen baris desain 8-titik (x2x1, x2y1, x2, y2x1, y2y1, y2, x1, y1, 1)."""
        value = 0.0
        if index == 0:
            value = x2 * x1
        if index == 1:
            value = x2 * y1
        if index == 2:
            value = x2
        if index == 3:
            value = y2 * x1
        if index == 4:
            value = y2 * y1
        if index == 5:
            value = y2
        if index == 6:
            value = x1
        if index == 7:
            value = y1
        if index == 8:
            value = 1.0
        return value

    # -----------------------------------------------------------------------
    # A136 BELUM SELESAI (2026-11-23)
    # Solver homogeneous 9x9 (Jacobi) belum stabil di kernel f32, sehingga F yang
    # dihasilkan belum benar. Kernel dipertahankan (tidak dihapus) dan graph-nya
    # dinonaktifkan di compile_ransac_tcm.py / compile_vsac_tcm.py. Jangan aktifkan
    # sampai eigensolver stabil (host f64 atau Householder) tersedia.
    # -----------------------------------------------------------------------

    @ti.func
    def _jacobi9(work: ti.types.ndarray(ti.f32, ndim=3), slot: ti.i32) -> ti.i32:
        """Eigensolve Jacobi simetris 9x9 di scratch; kembalikan indeks eigen terkecil.

        Layout: kolom 0..8 = matriks ATA, kolom 9..17 = vektor eigen (identitas awal).
        Solusi homogeneous 8-titik adalah eigenvector dengan eigenvalue terkecil,
        setara dengan pemilihan singular vector terkecil pada SVD.
        """
        for r in ti.static(range(9)):
            for c in ti.static(range(9)):
                ev = 0.0
                if r == c:
                    ev = 1.0
                work[slot, r, 9 + c] = ev

        for sweep in range(16):
            for p in range(9):
                for q in range(p + 1, 9):
                    apq = work[slot, p, q]
                    if ti.abs(apq) > 1.0e-10:
                        app = work[slot, p, p]
                        aqq = work[slot, q, q]
                        tau = (aqq - app) / (2.0 * apq)
                        tau_clamped = ti.max(ti.min(tau, 1.0e6), -1.0e6)
                        root = ti.sqrt(1.0 + tau_clamped * tau_clamped)
                        denom = ti.abs(tau_clamped) + root
                        t = 1.0 / denom
                        if tau_clamped < 0.0:
                            t = -t
                        c_val = 1.0 / ti.sqrt(1.0 + t * t)
                        s_val = t * c_val
                        for k in range(9):
                            if k != p and k != q:
                                akp = work[slot, k, p]
                                akq = work[slot, k, q]
                                work[slot, k, p] = c_val * akp - s_val * akq
                                work[slot, p, k] = work[slot, k, p]
                                work[slot, k, q] = s_val * akp + c_val * akq
                                work[slot, q, k] = work[slot, k, q]
                            vkp = work[slot, k, 9 + p]
                            vkq = work[slot, k, 9 + q]
                            work[slot, k, 9 + p] = c_val * vkp - s_val * vkq
                            work[slot, k, 9 + q] = s_val * vkp + c_val * vkq
                        work[slot, p, p] = app - t * apq
                        work[slot, q, q] = aqq + t * apq
                        work[slot, p, q] = 0.0
                        work[slot, q, p] = 0.0

        min_index = 0
        min_value = work[slot, 0, 0]
        for i in ti.static(range(1, 9)):
            if work[slot, i, i] < min_value:
                min_value = work[slot, i, i]
                min_index = i
        return min_index

    @ti.kernel
    def ransac_fundamental_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        n_pts: int,
        n_hypotheses: int,
        threshold: ti.f32,
        F_candidates: ti.types.ndarray(ti.f32, ndim=2),
        scores: ti.types.ndarray(ti.i32, ndim=1),
        seed_offset: int,
        work: ti.types.ndarray(ti.f32, ndim=3),
    ):
        """RANSAC fundamental 8-titik; normal equations 9x9 di scratch `work`."""
        thresh_sq = threshold * threshold

        for hyp_idx in range(n_hypotheses):
            seed = _lcg_rand(ti.cast(hyp_idx, ti.i32) + ti.cast(seed_offset, ti.i32) + ti.cast(2654435769, ti.i32))
            # LCG bisa menghasilkan INT_MIN; ti.abs(INT_MIN) tidak terdefinisi
            # dan modulo bilangan negatif berbeda antar backend. Mask bit atas
            # menjaga seed positif sebelum dipakai sebagai indeks.
            seed = seed & ti.cast(0x7FFFFFFF, ti.i32)

            start_idx = seed % ti.cast(n_pts, ti.i32)
            for s in range(8):
                seed = _lcg_rand(seed + ti.cast(s, ti.i32) * ti.cast(2654435761, ti.i32))
                seed = seed & ti.cast(0x7FFFFFFF, ti.i32)
                cand = seed % ti.cast(n_pts, ti.i32)
                for probe in range(8):
                    clash = 0
                    for p in range(s):
                        if int(work[hyp_idx, 0, 18 + p]) == cand:
                            clash = 1
                    if clash == 1:
                        cand = (cand + 1) % ti.cast(n_pts, ti.i32)
                if s == 0:
                    start_idx = cand
                work[hyp_idx, 0, 18 + s] = ti.cast(cand, ti.f32)

            for r in range(9):
                for c in range(9):
                    total = 0.0
                    for s in range(8):
                        point = ti.cast(work[hyp_idx, 0, 18 + s], ti.i32)
                        px1 = pts1[point, 0]
                        py1 = pts1[point, 1]
                        px2 = pts2[point, 0]
                        py2 = pts2[point, 1]
                        total += _f_row(r, px1, py1, px2, py2) * _f_row(c, px1, py1, px2, py2)
                    work[hyp_idx, r, c] = total

            scale_max = ti.abs(work[hyp_idx, 0, 0])
            for r in ti.static(range(9)):
                for c in ti.static(range(9)):
                    if ti.abs(work[hyp_idx, r, c]) > scale_max:
                        scale_max = ti.abs(work[hyp_idx, r, c])
            inv_scale = 1.0 / ti.max(scale_max, 1.0e-20)
            for r in ti.static(range(9)):
                for c in ti.static(range(9)):
                    work[hyp_idx, r, c] = work[hyp_idx, r, c] * inv_scale

            eig_index = _jacobi9(work, hyp_idx)
            eig_col = 9 + eig_index

            f00 = work[hyp_idx, 0, eig_col]
            f01 = work[hyp_idx, 1, eig_col]
            f02 = work[hyp_idx, 2, eig_col]
            f10 = work[hyp_idx, 3, eig_col]
            f11 = work[hyp_idx, 4, eig_col]
            f12 = work[hyp_idx, 5, eig_col]
            f20 = work[hyp_idx, 6, eig_col]
            f21 = work[hyp_idx, 7, eig_col]
            f22 = work[hyp_idx, 8, eig_col]

            score_acc = 0.0
            for pt_idx in range(n_pts):
                x1 = pts1[pt_idx, 0]
                y1 = pts1[pt_idx, 1]
                x2 = pts2[pt_idx, 0]
                y2 = pts2[pt_idx, 1]
                c_val = x2 * (f00 * x1 + f01 * y1 + f02) + y2 * (f10 * x1 + f11 * y1 + f12) + (f20 * x1 + f21 * y1 + f22)
                fx1_0 = f00 * x1 + f01 * y1 + f02
                fx1_1 = f10 * x1 + f11 * y1 + f12
                ftx2_0 = f00 * x2 + f10 * y2 + f20
                ftx2_1 = f01 * x2 + f11 * y2 + f21
                denom = fx1_0 * fx1_0 + fx1_1 * fx1_1 + ftx2_0 * ftx2_0 + ftx2_1 * ftx2_1 + 1.0e-12
                sampson = c_val * c_val / denom
                if sampson < thresh_sq:
                    diff = 1.0 - sampson / thresh_sq
                    score_acc += diff * diff

            scores[hyp_idx] = int(score_acc * 1000.0)
            F_candidates[hyp_idx, 0] = f00
            F_candidates[hyp_idx, 1] = f01
            F_candidates[hyp_idx, 2] = f02
            F_candidates[hyp_idx, 3] = f10
            F_candidates[hyp_idx, 4] = f11
            F_candidates[hyp_idx, 5] = f12
            F_candidates[hyp_idx, 6] = f20
            F_candidates[hyp_idx, 7] = f21
            F_candidates[hyp_idx, 8] = f22

    @ti.kernel
    def generate_fundamental_inlier_mask_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        F_best: ti.types.ndarray(ti.f32, ndim=1),
        n_pts: int,
        threshold: ti.f32,
        mask_out: ti.types.ndarray(ti.i32, ndim=1),
    ):
        """Generate inlier mask using Sampson distance for best fundamental matrix."""
        thresh_sq = threshold * threshold
        F00 = F_best[0]; F01 = F_best[1]; F02 = F_best[2]
        F10 = F_best[3]; F11 = F_best[4]; F12 = F_best[5]
        F20 = F_best[6]; F21 = F_best[7]; F22 = F_best[8]
        for i in range(n_pts):
            x1 = pts1[i, 0]; y1 = pts1[i, 1]
            x2 = pts2[i, 0]; y2 = pts2[i, 1]
            c_val = x2*(F00*x1 + F01*y1 + F02) + y2*(F10*x1 + F11*y1 + F12) + (F20*x1 + F21*y1 + F22)
            Fx1_0 = F00*x1 + F01*y1 + F02
            Fx1_1 = F10*x1 + F11*y1 + F12
            Ftx2_0 = F00*x2 + F10*y2 + F20
            Ftx2_1 = F01*x2 + F11*y2 + F21
            denom = Fx1_0*Fx1_0 + Fx1_1*Fx1_1 + Ftx2_0*Ftx2_0 + Ftx2_1*Ftx2_1 + 1e-12
            sampson = c_val * c_val / denom
            mask_out[i] = 1 if sampson < thresh_sq else 0

    @ti.kernel
    def vsac_classify_independent_kernel(
        pts1: ti.types.ndarray(ti.f32, ndim=2),
        pts2: ti.types.ndarray(ti.f32, ndim=2),
        F_arr: ti.types.ndarray(ti.f32, ndim=1),
        n_pts: int,
        threshold: ti.f32,
        epipole_thresh: ti.f32,
        indep_count_out: ti.types.ndarray(ti.i32, ndim=1),
    ):
        """VSAC: Count independent inliers — exclude points too close to epipoles."""
        thresh_sq = threshold * threshold
        F00 = F_arr[0]; F01 = F_arr[1]; F02 = F_arr[2]
        F10 = F_arr[3]; F11 = F_arr[4]; F12 = F_arr[5]
        F20 = F_arr[6]; F21 = F_arr[7]; F22 = F_arr[8]
        total = 0
        for i in range(n_pts):
            x1 = pts1[i, 0]; y1 = pts1[i, 1]
            x2 = pts2[i, 0]; y2 = pts2[i, 1]
            c_val = x2*(F00*x1 + F01*y1 + F02) + y2*(F10*x1 + F11*y1 + F12) + (F20*x1 + F21*y1 + F22)
            Fx1_0 = F00*x1 + F01*y1 + F02
            Fx1_1 = F10*x1 + F11*y1 + F12
            Ftx2_0 = F00*x2 + F10*y2 + F20
            Ftx2_1 = F01*x2 + F11*y2 + F21
            denom = Fx1_0*Fx1_0 + Fx1_1*Fx1_1 + Ftx2_0*Ftx2_0 + Ftx2_1*Ftx2_1 + 1e-12
            sampson = c_val * c_val / denom
            if sampson < thresh_sq:
                l2_sq_1 = Ftx2_0*Ftx2_0 + Ftx2_1*Ftx2_1
                l2_sq_2 = Fx1_0*Fx1_0 + Fx1_1*Fx1_1
                if l2_sq_1 > epipole_thresh and l2_sq_2 > epipole_thresh:
                    total += 1
        indep_count_out[0] = total


def ransac_flow_cleanup(
    flow,  # Can be np.ndarray or ti.ndarray
    threshold: float = 3.0,
    n_iterations: int = 10,
    buffer_provider="pool",
):
    """
    RANSAC-based outlier removal for optical flow.
    Supports both NumPy and Taichi ndarrays natively.
    """
    if os.environ.get("AOT_MODE", "1") == "1":
        from taichi_vision.taichi_algorithm import aot_api as taichi_aot
        return taichi_aot.ransac_flow_cleanup(flow, threshold=threshold )

    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    h, w = flow.shape[:2]

    # Handle Input
    is_numpy = isinstance(flow, np.ndarray)
    flow_gpu = flow
    if is_numpy:
        flow_gpu = common.get_temp_buffer((h, w, 2), ti.f32, buffer_provider)
        flow_gpu.from_numpy(flow.astype(np.float32))

    # Allocate buffers on GPU via pool
    inlier_mask = common.get_temp_buffer((h, w), ti.i32, buffer_provider)
    mean_out = common.get_temp_buffer((2,), ti.f32, buffer_provider)
    model_buf = common.get_temp_buffer((2,), ti.f32, buffer_provider)
    output_gpu = common.get_temp_buffer((h, w, 2), ti.f32, buffer_provider)

    # Step 1: Initial model
    _compute_mean_flow_kernel(flow_gpu, mean_out, h, w, 1)
    mean_out_np = mean_out.to_numpy()
    model_x = float(mean_out_np[0])
    model_y = float(mean_out_np[1])

    # Step 2: Iterative refinement
    best_inlier_count = 0
    best_model_x = model_x
    best_model_y = model_y

    for _ in range(n_iterations):
        model_buf.from_numpy(np.asarray([model_x, model_y], dtype=np.float32))
        _count_inliers_kernel(flow_gpu, model_buf, threshold, inlier_mask, h, w, 1)
        inlier_count = int(np.sum(inlier_mask.to_numpy()))

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_model_x = model_x
            best_model_y = model_y

        _compute_inlier_mean_kernel(flow_gpu, inlier_mask, mean_out, h, w, 1)
        mean_out_np = mean_out.to_numpy()
        model_x = float(mean_out_np[0])
        model_y = float(mean_out_np[1])

    # Step 3+4: Final pass and apply
    model_buf.from_numpy(np.asarray([best_model_x, best_model_y], dtype=np.float32))
    _count_inliers_kernel(flow_gpu, model_buf, threshold, inlier_mask, h, w, 1)
    _apply_ransac_result_kernel(
        flow_gpu, inlier_mask, model_buf, output_gpu, h, w
    )

    # Release temporary buffers
    common.release_temp_buffer(inlier_mask)
    common.release_temp_buffer(mean_out)
    common.release_temp_buffer(model_buf)

    if is_numpy:
        result = output_gpu.to_numpy()
        common.release_temp_buffer(flow_gpu)
        common.release_temp_buffer(output_gpu)
        return result

    # If input was not numpy, we return the GPU buffer (it's up to caller to release it)
    return output_gpu


def ransac_flow_cleanup_motion_aware(
    flow,  # Can be np.ndarray or ti.ndarray
    threshold: float = 3.0,
    motion_threshold: float = 2.0,
    n_iterations: int = 10,
    buffer_provider="pool",
):
    """
    Motion-aware RANSAC: Preserves local motion while cleaning global outliers.

    Args:
        flow: Input flow field
        threshold: RANSAC inlier threshold for global motion
        motion_threshold: Deviation threshold to classify local vs global motion
        n_iterations: Number of RANSAC iterations
        buffer_provider: Buffer allocation strategy

    Returns:
        Cleaned flow with local motion preserved
    """
    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    h, w = flow.shape[:2]

    # Handle Input
    is_numpy = isinstance(flow, np.ndarray)
    flow_gpu = flow
    if is_numpy:
        flow_gpu = common.get_temp_buffer((h, w, 2), ti.f32, buffer_provider)
        flow_gpu.from_numpy(flow.astype(np.float32))

    # Allocate buffers
    motion_mask = common.get_temp_buffer((h, w), ti.i32, buffer_provider)
    inlier_mask = common.get_temp_buffer((h, w), ti.i32, buffer_provider)
    mean_out = common.get_temp_buffer((2,), ti.f32, buffer_provider)
    model_buf = common.get_temp_buffer((2,), ti.f32, buffer_provider)
    output_gpu = common.get_temp_buffer((h, w, 2), ti.f32, buffer_provider)

    # Step 1: Compute global motion (median - robust to outliers)
    # For GPU efficiency, we use mean as approximation to median
    _compute_mean_flow_kernel(flow_gpu, mean_out, h, w, 1)
    mean_out_np = mean_out.to_numpy()
    global_dx = float(mean_out_np[0])
    global_dy = float(mean_out_np[1])

    # Step 2: Detect local motion regions
    _detect_local_motion_kernel(
        flow_gpu, motion_mask, global_dx, global_dy, motion_threshold, h, w
    )

    # Step 3: Run RANSAC on global motion regions
    model_x = global_dx
    model_y = global_dy
    best_inlier_count = 0
    best_model_x = model_x
    best_model_y = model_y

    for _ in range(n_iterations):
        model_buf.from_numpy(np.asarray([model_x, model_y], dtype=np.float32))
        _count_inliers_kernel(flow_gpu, model_buf, threshold, inlier_mask, h, w, 1)
        inlier_count = int(np.sum(inlier_mask.to_numpy()))

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_model_x = model_x
            best_model_y = model_y

        _compute_inlier_mean_kernel(flow_gpu, inlier_mask, mean_out, h, w, 1)
        mean_out_np = mean_out.to_numpy()
        model_x = float(mean_out_np[0])
        model_y = float(mean_out_np[1])

    # Step 4: Final pass and selective apply
    model_buf.from_numpy(np.asarray([best_model_x, best_model_y], dtype=np.float32))
    _count_inliers_kernel(flow_gpu, model_buf, threshold, inlier_mask, h, w, 1)
    _selective_ransac_apply_kernel(
        flow_gpu, motion_mask, inlier_mask, best_model_x, best_model_y, output_gpu, h, w
    )

    # Release temporary buffers
    common.release_temp_buffer(motion_mask)
    common.release_temp_buffer(inlier_mask)
    common.release_temp_buffer(mean_out)
    common.release_temp_buffer(model_buf)

    if is_numpy:
        result = output_gpu.to_numpy()
        common.release_temp_buffer(flow_gpu)
        common.release_temp_buffer(output_gpu)
        return result

    # If input was not numpy, return GPU buffer
    return output_gpu


def ransac_flow_cleanup_local(
    flow,
    block_size: int = 64,
    threshold: float = 2.0,
    n_iterations: int = 5,
    buffer_provider="pool",
):
    """
    Local RANSAC - GPU Accelerated.
    """
    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    h, w = flow.shape[:2]

    # Handle Input
    is_numpy = isinstance(flow, np.ndarray)
    flow_gpu = flow
    if is_numpy:
        flow_gpu = common.get_temp_buffer((h, w, 2), ti.f32, buffer_provider)
        flow_gpu.from_numpy(flow.astype(np.float32))

    output_gpu = common.get_temp_buffer((h, w, 2), ti.f32, buffer_provider)

    # Grid sizes
    grid_h = (h + block_size - 1) // block_size
    grid_w = (w + block_size - 1) // block_size

    # Allocations
    # Current State
    current_models = common.get_temp_buffer(
        (grid_h, grid_w, 2), ti.f32, buffer_provider
    )
    inlier_counts = common.get_temp_buffer((grid_h, grid_w), ti.i32, buffer_provider)
    inlier_sums = common.get_temp_buffer((grid_h, grid_w, 2), ti.f32, buffer_provider)

    # Best State
    best_models = common.get_temp_buffer((grid_h, grid_w, 2), ti.f32, buffer_provider)
    best_counts = common.get_temp_buffer((grid_h, grid_w), ti.i32, buffer_provider)
    best_counts.fill(-1)

    # Helper for init
    block_counts_buf = common.get_temp_buffer((grid_h, grid_w), ti.f32, buffer_provider)

    # 1. Initial Mean
    block_counts_buf.fill(0)
    current_models.fill(0)
    _local_ransac_init_means(
        flow_gpu, current_models, block_counts_buf, h, w, block_size
    )
    _local_ransac_normalize_means(current_models, block_counts_buf, grid_h, grid_w)

    # 2. Iterations
    for _ in range(n_iterations):
        # Reset counters
        inlier_counts.fill(0)
        inlier_sums.fill(0)

        # Count Inliers & Accumulate Sums
        _local_ransac_count_inliers(
            flow_gpu,
            current_models,
            inlier_counts,
            inlier_sums,
            threshold,
            h,
            w,
            block_size,
        )

        # Update Best & Compute Next Model
        _local_ransac_update_best(
            current_models,
            inlier_counts,
            inlier_sums,
            best_models,
            best_counts,
            current_models,
            grid_h,
            grid_w,
        )

    # 3. Apply
    _local_ransac_apply(flow_gpu, best_models, output_gpu, threshold, h, w, block_size)

    # Cleanup internal temp buffers
    common.release_temp_buffer(current_models)
    common.release_temp_buffer(inlier_counts)
    common.release_temp_buffer(inlier_sums)
    common.release_temp_buffer(best_models)
    common.release_temp_buffer(best_counts)
    common.release_temp_buffer(block_counts_buf)

    if is_numpy:
        result = output_gpu.to_numpy()
        common.release_temp_buffer(flow_gpu)
        common.release_temp_buffer(output_gpu)
        return result

    common.release_temp_buffer(block_counts_buf)

    if is_numpy:
        result = output_gpu.to_numpy()
        common.release_temp_buffer(flow_gpu)
        common.release_temp_buffer(output_gpu)
        return result

    return output_gpu


def vsac_fundamental(pts1, pts2, confidence=0.999, threshold=1.0, max_lo=1, n_hypotheses=1024):
    """
    GPU-accelerated VSAC for fundamental matrix estimation.

    Uses 8-point algorithm on GPU for hypothesis generation, Sampson distance
    for scoring, and VSAC independent inlier classification for robustness
    against degenerate dominant-plane configurations.

    Args:
        pts1, pts2: (N, 2) point correspondences. Accepts float32/float64/int, list, or ndarray.
        confidence: RANSAC confidence level (default 0.999)
        threshold: Inlier Sampson distance threshold (default 1.0)
        max_lo: Number of local optimization passes (default 1)
        n_hypotheses: Number of parallel RANSAC hypotheses on GPU (default 1024)

    Returns:
        (F, inlier_mask, stats)
        F: (3, 3) fundamental matrix (float64)
        inlier_mask: (N,) boolean mask of inliers
        stats: dict with timing and quality metrics
    """
    import time
    t0 = time.time()

    # Robust auto-repair: validate and repair point correspondences
    pts1, pts2 = common.validate_point_correspondences(pts1, pts2, min_points=8, name="vsac_points")
    n_pts = len(pts1)

    if n_pts < 8:
        return np.eye(3, dtype=np.float64), np.zeros(n_pts, dtype=np.bool_), {"error": "Need >= 8 points"}

    if os.environ.get("AOT_MODE", "1") == "1" or not TAICHI_AVAILABLE:
        try:
            import cv2
            F_cv, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, threshold, confidence)
            if F_cv is not None and F_cv.shape == (3, 3):
                inlier_mask = mask.ravel().astype(np.bool_)
                return F_cv.astype(np.float64), inlier_mask, {"time_ms": (time.time() - t0) * 1000, "n_inliers": int(inlier_mask.sum())}
        except Exception:
            pass
        return np.eye(3, dtype=np.float64), np.zeros(n_pts, dtype=np.bool_), {"error": "No backend available"}

    pts1_gpu = ti.ndarray(dtype=ti.f32, shape=(n_pts, 2))
    pts2_gpu = ti.ndarray(dtype=ti.f32, shape=(n_pts, 2))
    pts1_gpu.from_numpy(pts1)
    pts2_gpu.from_numpy(pts2)

    F_candidates = ti.ndarray(dtype=ti.f32, shape=(n_hypotheses, 9))
    scores = ti.ndarray(dtype=ti.i32, shape=(n_hypotheses,))

    ransac_fundamental_kernel(pts1_gpu, pts2_gpu, n_pts, n_hypotheses, threshold, F_candidates, scores, 42)

    F_cand_np = F_candidates.to_numpy()
    scores_np = scores.to_numpy()
    best_idx = int(np.argmax(scores_np))
    F_best = F_cand_np[best_idx].reshape(3, 3).astype(np.float64)

    F_best_flat = ti.ndarray(dtype=ti.f32, shape=(9,))
    F_best_flat.from_numpy(F_best.astype(np.float32).ravel())
    mask_gpu = ti.ndarray(dtype=ti.i32, shape=(n_pts,))
    generate_fundamental_inlier_mask_kernel(pts1_gpu, pts2_gpu, F_best_flat, n_pts, threshold, mask_gpu)
    inlier_mask = mask_gpu.to_numpy().astype(np.bool_)

    if max_lo > 0 and inlier_mask.sum() >= 8:
        pts1_in = pts1[inlier_mask]
        pts2_in = pts2[inlier_mask]
        if len(pts1_in) >= 8:
            pts1_in_gpu = ti.ndarray(dtype=ti.f32, shape=(len(pts1_in), 2))
            pts2_in_gpu = ti.ndarray(dtype=ti.f32, shape=(len(pts2_in), 2))
            pts1_in_gpu.from_numpy(pts1_in)
            pts2_in_gpu.from_numpy(pts2_in)
            F_refined = ti.ndarray(dtype=ti.f32, shape=(1, 9))
            scores_refined = ti.ndarray(dtype=ti.i32, shape=(1,))
            ransac_fundamental_kernel(pts1_in_gpu, pts2_in_gpu, len(pts1_in), 1, threshold, F_refined, scores_refined, 999)
            F_refined_np = F_refined.to_numpy().reshape(3, 3).astype(np.float64)
            if scores_refined.to_numpy()[0] > scores_np[best_idx]:
                F_best = F_refined_np

    indep_count_gpu = ti.ndarray(dtype=ti.i32, shape=(1,))
    F_best_flat2 = ti.ndarray(dtype=ti.f32, shape=(9,))
    F_best_flat2.from_numpy(F_best.astype(np.float32).ravel())
    vsac_classify_independent_kernel(pts1_gpu, pts2_gpu, F_best_flat2, n_pts, threshold, 1e-4, indep_count_gpu)
    n_independent = int(indep_count_gpu.to_numpy()[0])

    elapsed = (time.time() - t0) * 1000
    stats = {
        "time_ms": elapsed,
        "n_inliers": int(inlier_mask.sum()),
        "n_independent": n_independent,
        "inlier_ratio": float(inlier_mask.sum()) / max(n_pts, 1),
    }
    return F_best, inlier_mask, stats
