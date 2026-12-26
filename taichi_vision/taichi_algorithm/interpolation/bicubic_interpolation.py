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
    from ..taichi_worker import ti_thread
except ImportError:
    pass

if TAICHI_AVAILABLE:
    # ... (Kernels remain the same but will be executed via @ti_thread)
    @ti.func
    def cubic_hermite(A, B, C, D, t):
        a = -A / 2.0 + (3.0 * B) / 2.0 - (3.0 * C) / 2.0 + D / 2.0
        b = A - (5.0 * B) / 2.0 + 2.0 * C - D / 2.0
        c = -A / 2.0 + C / 2.0
        d = B
        return a * t * t * t + b * t * t + c * t + d

    @ti.func
    def cubic_hermite_weights(t):
        """OpenCV-compatible Bicubic Weights (Catmull-Rom with a=-0.75).

        Powers are written as repeated multiplications on purpose: the CPU
        backend lowers ``x**3`` to a libm ``pow`` call, which was 14-28 calls
        per pixel in the resize inner loop. ``x*x*x`` is the same number.
        """
        t = ti.abs(t)
        w = ti.Vector([0.0, 0.0, 0.0, 0.0])
        # W(x) = (a+2)|x|^3 - (a+3)|x|^2 + 1 for |x| <= 1
        # W(x) = a|x|^3 - 5a|x|^2 + 8a|x| - 4a for 1 < |x| < 2
        a = -0.75

        # We need weights for t-1, t, t+1, t+2 (relative to floor)
        # But actually for floor-1, floor, floor+1, floor+2 relative to sample point
        # Let d = x - floor(x). Points are at -1-d, -d, 1-d, 2-d relative to x.
        # |x-p| values: |d+1|, |d|, |1-d|, |2-d|

        d = t
        # p0: |d+1|
        x = d + 1.0
        x2 = x * x
        w[0] = a * x2 * x - 5.0 * a * x2 + 8.0 * a * x - 4.0 * a
        # p1: |d|
        x = d
        x2 = x * x
        w[1] = (a + 2.0) * x2 * x - (a + 3.0) * x2 + 1.0
        # p2: |1-d|
        x = 1.0 - d
        x2 = x * x
        w[2] = (a + 2.0) * x2 * x - (a + 3.0) * x2 + 1.0
        # p3: |2-d|
        x = 2.0 - d
        x2 = x * x
        w[3] = a * x2 * x - 5.0 * a * x2 + 8.0 * a * x - 4.0 * a

        return w

    @ti.kernel
    def _bicubic_fused_vec3(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ):
        """Single-pass bicubic: reads the 16 taps directly, no intermediate.

        For downscales the separable form still pays a full (h_src x w_dst)
        temporary pass even though only (h_dst x w_dst) pixels survive, so the
        cost per *output* pixel grows as the output shrinks (measured: CUDA
        4.37 -> 87.40 ns/px from 768 to 128). This form does all the work once
        per output pixel. More memory traffic per pixel, but no pass whose
        result is mostly discarded.
        """
        scale_x = float(w_src) / float(w_dst)
        scale_y = float(h_src) / float(h_dst)
        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = (float(r) + 0.5) * scale_y - 0.5
            x_src = (float(c) + 0.5) * scale_x - 0.5
            y_int = int(ti.floor(y_src))
            x_int = int(ti.floor(x_src))
            w_y = cubic_hermite_weights(y_src - y_int)
            w_x = cubic_hermite_weights(x_src - x_int)
            for ch in ti.static(range(3)):
                val = 0.0
                for m in ti.static(range(-1, 3)):
                    yy = tm.clamp(y_int + m, 0, h_src - 1)
                    row = 0.0
                    for n in ti.static(range(-1, 3)):
                        xx = tm.clamp(x_int + n, 0, w_src - 1)
                        row += src[yy, xx, ch] * w_x[n + 1]
                    val += row * w_y[m + 1]
                dst[r, c, ch] = val

    @ti.kernel
    def _bicubic_fused_2d(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ):
        scale_x = float(w_src) / float(w_dst)
        scale_y = float(h_src) / float(h_dst)
        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = (float(r) + 0.5) * scale_y - 0.5
            x_src = (float(c) + 0.5) * scale_x - 0.5
            y_int = int(ti.floor(y_src))
            x_int = int(ti.floor(x_src))
            w_y = cubic_hermite_weights(y_src - y_int)
            w_x = cubic_hermite_weights(x_src - x_int)
            val = 0.0
            for m in ti.static(range(-1, 3)):
                yy = tm.clamp(y_int + m, 0, h_src - 1)
                row = 0.0
                for n in ti.static(range(-1, 3)):
                    xx = tm.clamp(x_int + n, 0, w_src - 1)
                    row += src[yy, xx] * w_x[n + 1]
                val += row * w_y[m + 1]
            dst[r, c] = val

    @ti.kernel
    def _bicubic_resize_h_kernel_vec3(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        h_src: int,
        w_src: int,
        w_dst: int,
    ):
        """Pass 1 of separable resize: horizontal only (h_src x w_dst temporary)."""
        scale_x = float(w_src) / float(w_dst)
        for r, c in ti.ndrange(h_src, w_dst):
            x_src = (float(c) + 0.5) * scale_x - 0.5
            x_int = int(ti.floor(x_src))
            w_x = cubic_hermite_weights(x_src - x_int)
            val_r = 0.0
            val_g = 0.0
            val_b = 0.0
            for n in ti.static(range(-1, 3)):
                xx = tm.clamp(x_int + n, 0, w_src - 1)
                weight = w_x[n + 1]
                val_r += src[r, xx, 0] * weight
                val_g += src[r, xx, 1] * weight
                val_b += src[r, xx, 2] * weight
            dst[r, c, 0] = val_r
            dst[r, c, 1] = val_g
            dst[r, c, 2] = val_b

    @ti.kernel
    def _bicubic_resize_v_kernel_vec3(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        h_src: int,
        h_dst: int,
        w_dst: int,
    ):
        """Pass 2 of separable resize: vertical only (h_dst x w_dst output)."""
        scale_y = float(h_src) / float(h_dst)
        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = (float(r) + 0.5) * scale_y - 0.5
            y_int = int(ti.floor(y_src))
            w_y = cubic_hermite_weights(y_src - y_int)
            val_r = 0.0
            val_g = 0.0
            val_b = 0.0
            for m in ti.static(range(-1, 3)):
                yy = tm.clamp(y_int + m, 0, h_src - 1)
                weight = w_y[m + 1]
                val_r += src[yy, c, 0] * weight
                val_g += src[yy, c, 1] * weight
                val_b += src[yy, c, 2] * weight
            dst[r, c, 0] = val_r
            dst[r, c, 1] = val_g
            dst[r, c, 2] = val_b

    @ti.kernel
    def _bicubic_resize_h_kernel_2d(
        src: ti.types.ndarray(),
        dst: ti.types.ndarray(),
        h_src: int,
        w_src: int,
        w_dst: int,
    ):
        scale_x = float(w_src) / float(w_dst)
        for r, c in ti.ndrange(h_src, w_dst):
            x_src = (float(c) + 0.5) * scale_x - 0.5
            x_int = int(ti.floor(x_src))
            w_x = cubic_hermite_weights(x_src - x_int)
            val = 0.0
            for n in ti.static(range(-1, 3)):
                xx = tm.clamp(x_int + n, 0, w_src - 1)
                val += src[r, xx] * w_x[n + 1]
            dst[r, c] = val

    @ti.kernel
    def _bicubic_resize_v_kernel_2d(
        src: ti.types.ndarray(),
        dst: ti.types.ndarray(),
        h_src: int,
        h_dst: int,
        w_dst: int,
    ):
        scale_y = float(h_src) / float(h_dst)
        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = (float(r) + 0.5) * scale_y - 0.5
            y_int = int(ti.floor(y_src))
            w_y = cubic_hermite_weights(y_src - y_int)
            val = 0.0
            for m in ti.static(range(-1, 3)):
                yy = tm.clamp(y_int + m, 0, h_src - 1)
                val += src[yy, c] * w_y[m + 1]
            dst[r, c] = val

    @ti.kernel
    def _bicubic_resize_kernel_2d(
        src: ti.types.ndarray(),
        dst: ti.types.ndarray(),
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ):
        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = (r + 0.5) * (float(h_src) / float(h_dst)) - 0.5
            x_src = (c + 0.5) * (float(w_src) / float(w_dst)) - 0.5

            x_int = int(ti.floor(x_src))
            y_int = int(ti.floor(y_src))
            dx = x_src - x_int
            dy = y_src - y_int

            w_x = cubic_hermite_weights(dx)
            w_y = cubic_hermite_weights(dy)

            val = 0.0
            for m in ti.static(range(-1, 3)):
                row_res = 0.0
                yy = tm.clamp(y_int + m, 0, h_src - 1)
                for n in ti.static(range(-1, 3)):
                    xx = tm.clamp(x_int + n, 0, w_src - 1)
                    row_res += src[yy, xx] * w_x[n + 1]
                val += row_res * w_y[m + 1]
            
            dst[r, c] = val

    @ti.kernel
    def _bicubic_resize_kernel_3d(
        src: ti.types.ndarray(),
        dst: ti.types.ndarray(),
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ):
        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = (r + 0.5) * (float(h_src) / float(h_dst)) - 0.5
            x_src = (c + 0.5) * (float(w_src) / float(w_dst)) - 0.5

            x_int = int(ti.floor(x_src))
            y_int = int(ti.floor(y_src))
            dx = x_src - x_int
            dy = y_src - y_int

            w_x = cubic_hermite_weights(dx)
            w_y = cubic_hermite_weights(dy)

            for ch in ti.static(range(3)):
                val = 0.0
                for m in ti.static(range(-1, 3)):
                    row_res = 0.0
                    yy = tm.clamp(y_int + m, 0, h_src - 1)
                    for n in ti.static(range(-1, 3)):
                        xx = tm.clamp(x_int + n, 0, w_src - 1)
                        row_res += src[yy, xx, ch] * w_x[n + 1]
                    val += row_res * w_y[m + 1]
                dst[r, c, ch] = val

    @ti.kernel
    def _bicubic_resize_kernel_vec3(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ):
        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = (r + 0.5) * (float(h_src) / float(h_dst)) - 0.5
            x_src = (c + 0.5) * (float(w_src) / float(w_dst)) - 0.5
            x_int = int(ti.floor(x_src))
            y_int = int(ti.floor(y_src))
            dx = x_src - x_int
            dy = y_src - y_int
            w_x = cubic_hermite_weights(dx)
            w_y = cubic_hermite_weights(dy)
            # Component form: the AOT front end stores scalars into buffer elements, so a vec3
            # accumulator is spelled as three scalars (identical arithmetic, measured on `area`).
            val_r = 0.0
            val_g = 0.0
            val_b = 0.0
            for m in ti.static(range(-1, 3)):
                row_r = 0.0
                row_g = 0.0
                row_b = 0.0
                yy = tm.clamp(y_int + m, 0, h_src - 1)
                for n in ti.static(range(-1, 3)):
                    xx = tm.clamp(x_int + n, 0, w_src - 1)
                    weight = w_x[n + 1]
                    row_r += src[yy, xx, 0] * weight
                    row_g += src[yy, xx, 1] * weight
                    row_b += src[yy, xx, 2] * weight
                row_weight = w_y[m + 1]
                val_r += row_r * row_weight
                val_g += row_g * row_weight
                val_b += row_b * row_weight
            dst[r, c, 0] = val_r
            dst[r, c, 1] = val_g
            dst[r, c, 2] = val_b

    @ti.kernel
    def _bicubic_resize_offset_kernel_2d(
        src: ti.types.ndarray(), dst: ti.types.ndarray(), h_src: int, w_src: int,
        h_dst: int, w_dst: int, offset_y: int, offset_x: int,
    ):
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            gr, gc = r + offset_y, c + offset_x
            y = (float(gr) + 0.5) * (float(h_src) / float(h_dst)) - 0.5
            x = (float(gc) + 0.5) * (float(w_src) / float(w_dst)) - 0.5
            xi, yi = int(ti.floor(x)), int(ti.floor(y))
            wx, wy = cubic_hermite_weights(x - xi), cubic_hermite_weights(y - yi)
            val = 0.0
            for j in ti.static(range(-1, 3)):
                row = 0.0
                yy = tm.clamp(yi + j, 0, h_src - 1)
                for i in ti.static(range(-1, 3)):
                    row += src[yy, tm.clamp(xi + i, 0, w_src - 1)] * wx[i + 1]
                val += row * wy[j + 1]
            dst[r, c] = val

    @ti.kernel
    def _bicubic_resize_offset_kernel_vec3(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        h_src: int, w_src: int, h_dst: int, w_dst: int,
        offset_y: int, offset_x: int,
    ):
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            gr, gc = r + offset_y, c + offset_x
            y = (float(gr) + 0.5) * (float(h_src) / float(h_dst)) - 0.5
            x = (float(gc) + 0.5) * (float(w_src) / float(w_dst)) - 0.5
            xi, yi = int(ti.floor(x)), int(ti.floor(y))
            wx, wy = cubic_hermite_weights(x - xi), cubic_hermite_weights(y - yi)
            val_r = 0.0
            val_g = 0.0
            val_b = 0.0
            for j in ti.static(range(-1, 3)):
                row_r = 0.0
                row_g = 0.0
                row_b = 0.0
                yy = tm.clamp(yi + j, 0, h_src - 1)
                for i in ti.static(range(-1, 3)):
                    xx = tm.clamp(xi + i, 0, w_src - 1)
                    weight = wx[i + 1]
                    row_r += src[yy, xx, 0] * weight
                    row_g += src[yy, xx, 1] * weight
                    row_b += src[yy, xx, 2] * weight
                row_weight = wy[j + 1]
                val_r += row_r * row_weight
                val_g += row_g * row_weight
                val_b += row_b * row_weight
            dst[r, c, 0] = val_r
            dst[r, c, 1] = val_g
            dst[r, c, 2] = val_b

    @ti.kernel
    def _bicubic_sample_kernel_2d(
        src: ti.types.ndarray(),
        coords: ti.types.ndarray(),
        results: ti.types.ndarray(),
        n_samples: int,
        h_src: int,
        w_src: int,
    ):
        for i in range(n_samples):
            x_src = coords[i, 0]
            y_src = coords[i, 1]

            x_int = int(ti.floor(x_src))
            y_int = int(ti.floor(y_src))
            dx = x_src - x_int
            dy = y_src - y_int

            # Scalar taps: `p` was a vec4 written with a runtime index, which the AOT front end
            # refuses on an aggregate. Same arithmetic, spelled per tap (see the 3-D variant).
            c0 = 0.0
            c1 = 0.0
            c2 = 0.0
            c3 = 0.0
            for m in range(-1, 3):
                p0 = 0.0
                p1 = 0.0
                p2 = 0.0
                p3 = 0.0
                y_idx = tm.clamp(y_int + m, 0, h_src - 1)
                for n in range(-1, 3):
                    x_idx = tm.clamp(x_int + n, 0, w_src - 1)
                    if n == -1:
                        p0 = src[y_idx, x_idx]
                    elif n == 0:
                        p1 = src[y_idx, x_idx]
                    elif n == 1:
                        p2 = src[y_idx, x_idx]
                    else:
                        p3 = src[y_idx, x_idx]
                tap = cubic_hermite(p0, p1, p2, p3, dx)
                if m == -1:
                    c0 = tap
                elif m == 0:
                    c1 = tap
                elif m == 1:
                    c2 = tap
                else:
                    c3 = tap

            val = cubic_hermite(c0, c1, c2, c3, dy)
            results[i] = val

    @ti.kernel
    def _bicubic_sample_kernel_3d(
        src: ti.types.ndarray(),
        coords: ti.types.ndarray(),
        results: ti.types.ndarray(),
        n_samples: int,
        h_src: int,
        w_src: int,
    ):
        for i in range(n_samples):
            x_src = coords[i, 0]
            y_src = coords[i, 1]

            x_int = int(ti.floor(x_src))
            y_int = int(ti.floor(y_src))
            dx = x_src - x_int
            dy = y_src - y_int

            for ch in ti.static(range(3)):
                # Scalar taps: `p` was a vec4 indexed with a runtime loop variable, which the
                # AOT front end refuses on an aggregate (`p is a vector, so its index must be an
                # integer literal`). Same arithmetic, spelled per tap.
                p0 = 0.0
                p1 = 0.0
                p2 = 0.0
                p3 = 0.0
                c0 = 0.0
                c1 = 0.0
                c2 = 0.0
                c3 = 0.0
                for m in range(-1, 3):
                    y_idx = tm.clamp(y_int + m, 0, h_src - 1)
                    for n in range(-1, 3):
                        x_idx = tm.clamp(x_int + n, 0, w_src - 1)
                        if n == -1:
                            p0 = src[y_idx, x_idx, ch]
                        elif n == 0:
                            p1 = src[y_idx, x_idx, ch]
                        elif n == 1:
                            p2 = src[y_idx, x_idx, ch]
                        else:
                            p3 = src[y_idx, x_idx, ch]
                    tap = cubic_hermite(p0, p1, p2, p3, dx)
                    if m == -1:
                        c0 = tap
                    elif m == 0:
                        c1 = tap
                    elif m == 1:
                        c2 = tap
                    else:
                        c3 = tap

                val = cubic_hermite(c0, c1, c2, c3, dy)
                results[i, ch] = val

    @ti.kernel
    def _bicubic_sample_kernel_vec3(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        coords: ti.types.ndarray(),
        results: ti.types.ndarray(dtype=ti.f32, ndim=2),
        n_samples: int,
        h_src: int,
        w_src: int,
    ):
        for i in range(n_samples):
            x_src = coords[i, 0]
            y_src = coords[i, 1]
            x_int = int(ti.floor(x_src))
            y_int = int(ti.floor(y_src))
            dx = x_src - x_int
            dy = y_src - y_int
            # Per-channel scalars: the matrix/list-comprehension spelling and the vector store
            # (`results[i] = val`) are both outside the AOT front end's subset, and the Hermite
            # interpolation is per component anyway. Same arithmetic, both front ends.
            for ch in ti.static(range(3)):
                c0 = 0.0
                c1 = 0.0
                c2 = 0.0
                c3 = 0.0
                for m in range(4):
                    p0 = 0.0
                    p1 = 0.0
                    p2 = 0.0
                    p3 = 0.0
                    y_idx = tm.clamp(y_int + m - 1, 0, h_src - 1)
                    for n in range(4):
                        x_idx = tm.clamp(x_int + n - 1, 0, w_src - 1)
                        if n == 0:
                            p0 = src[y_idx, x_idx, ch]
                        elif n == 1:
                            p1 = src[y_idx, x_idx, ch]
                        elif n == 2:
                            p2 = src[y_idx, x_idx, ch]
                        else:
                            p3 = src[y_idx, x_idx, ch]
                    tap = cubic_hermite(p0, p1, p2, p3, dx)
                    if m == 0:
                        c0 = tap
                    elif m == 1:
                        c1 = tap
                    elif m == 2:
                        c2 = tap
                    else:
                        c3 = tap
                results[i, ch] = cubic_hermite(c0, c1, c2, c3, dy)


def bicubic_resize(
    src=None, 
    target_h: int = 0, 
    target_w: int = 0, 
    dst=None, 
    buffer_provider="pool",
    # === AOT RECORDING ARGUMENTS ===
    g=None,
    src_arg=None,
    dst_arg=None,
    h_src_arg=None,
    w_src_arg=None,
    h_dst_arg=None,
    w_dst_arg=None,
    is_rgb_aot=False,
):
    """
    Smart bicubic resize API that auto-detects input type and returns appropriate output.

    **Full GPU Pipeline Support:**
    - If input is Taichi field → stays on GPU, returns Taichi field
    - If input is NumPy array → uploads to GPU, processes, downloads to NumPy

    All Taichi operations are synchronized via @ti_thread.

    Args:
        src: Input image (NumPy array or Taichi field)
        target_h: Target height
        target_w: Target width
        dst: Optional pre-allocated output buffer
        buffer_provider: Pool provider for GPU allocations

    Returns:
        Resized image (same type as input unless dst is provided)
    """
    if os.environ.get("AOT_MODE", "1") == "1":
        from taichi_vision.taichi_algorithm import aot_api as taichi_aot
        return taichi_aot.resize(src, (target_w, target_h), interpolation=taichi_aot.INTER_CUBIC,  dst=dst)

    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    from .. import common

    if g is not None:
        if is_rgb_aot:
            target = _bicubic_resize_kernel_vec3
        else:
            target = _bicubic_resize_kernel_2d
        g.dispatch(target, src_arg, dst_arg, h_src_arg, w_src_arg, h_dst_arg, w_dst_arg)
        return None

    # Detect input type
    is_taichi_input = hasattr(src, "to_numpy")

    @ti_thread
    def _run_gpu_bicubic_resize(src_data, h_dst, w_dst, dst_data=None):
        src_gpu, src_is_temp = common.ensure_taichi_field(
            src_data, dtype=ti.f32, buffer_provider=buffer_provider
        )
        h_src, w_src = src_gpu.shape[:2]

        is_3d = len(src_gpu.shape) == 3
        c_count = src_gpu.shape[2] if is_3d else 1

        # Determine output buffer
        if dst_data is None:
            if is_taichi_input:
                # Input is GPU → output should be GPU field from pool
                shape = (h_dst, w_dst, c_count) if is_3d else (h_dst, w_dst)
                dst_gpu = common.get_temp_buffer(shape, ti.f32, buffer_provider)
            else:
                # Input is NumPy → output will be NumPy (allocated as temp GPU buffer)
                dst_gpu = np.zeros((h_dst, w_dst), dtype=np.float32)
        else:
            dst_gpu, _ = common.ensure_taichi_field(
                dst_data, dtype=ti.f32, buffer_provider=buffer_provider
            )

        # Run kernel (works with both NumPy and Taichi fields)
        if is_3d:
            _bicubic_resize_kernel_3d(src_gpu, dst_gpu, h_src, w_src, h_dst, w_dst)
        else:
            _bicubic_resize_kernel_2d(src_gpu, dst_gpu, h_src, w_src, h_dst, w_dst)

        # Cleanup temp src
        if src_is_temp:
            common.release_temp_buffer(src_gpu)

        if not is_taichi_input:
            # If input was NumPy, dst_gpu is likely NumPy or result was written to NumPy
            # If dst_gpu is a field, we need to download it
            if hasattr(dst_gpu, "to_numpy"):
                res = dst_gpu.to_numpy()
                common.release_temp_buffer(dst_gpu)
                return res
            return dst_gpu

        return dst_gpu

    return _run_gpu_bicubic_resize(src, target_h, target_w, dst)


def sample_at_bicubic(img, x, y, channel=None):
    """
    Sample image at fractional coordinates using bicubic interpolation.

    High-level API for point-wise bicubic sampling - perfect for:
    - Warping with optical flow
    - Subpixel refinement in alignment
    - Custom geometric transformations

    Args:
        img: Input image (H, W) for grayscale or (H, W, C) for color
        x: X coordinate (can be fractional, e.g., 10.5)
        y: Y coordinate (can be fractional, e.g., 20.3)
        channel: Optional channel index for multi-channel images (0, 1, 2, etc.)
                If None and image is multi-channel, returns all channels as array

    Returns:
        Interpolated pixel value(s) at (x, y)

    Note:
        For faster (but lower quality) sampling, use ta.sample_at_bilinear()

    Example:
        >>> # Single point sampling for warping
        >>> value = ta.sample_at_bicubic(image, 10.5, 20.3)
        >>>
        >>> # Sample specific channel (e.g., green channel)
        >>> green_val = ta.sample_at_bicubic(rgb_image, 10.5, 20.3, channel=1)
    """
    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    from .. import common

    # Use common.bicubic_at for the actual implementation
    # This is a user-friendly wrapper
    if len(img.shape) == 2:
        # Grayscale image
        return common.bicubic_at(img, x, y)
    elif len(img.shape) == 3:
        # Multi-channel image
        if channel is not None:
            # Sample specific channel
            return common.bicubic_at(img[:, :, channel], x, y)
        else:
            # Sample all channels
            return np.array(
                [common.bicubic_at(img[:, :, c], x, y) for c in range(img.shape[2])]
            )
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")


# Alias for backward compatibility and convenience
def sample_at(img, x, y, channel=None):
    """
    Alias for sample_at_bicubic() for backward compatibility.

    Note: Use sample_at_bicubic() for explicit algorithm specification.
    """
    return sample_at_bicubic(img, x, y, channel)


# Legacy alias
def bicubic_resize_gpu(src_gpu, target_h: int, target_w: int, dst_gpu=None):
    return bicubic_resize(src_gpu, target_h, target_w, dst_gpu)


@ti.func
def _bicubic_h_4tap(p0: ti.f32, p1: ti.f32, p2: ti.f32, p3: ti.f32,
                    w0: ti.f32, w1: ti.f32, w2: ti.f32, w3: ti.f32) -> ti.f32:
    return p0 * w0 + p1 * w1 + p2 * w2 + p3 * w3


@ti.kernel
def _bicubic_resize_h_tables_kernel_2d(
    src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    tmp: ti.types.ndarray(dtype=ti.f32, ndim=2),
    taps: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Horizontal pass with one packed tap table: taps[c] = (i0,i1,i2,i3,w0..w3)."""
    h = src.shape[0]
    w_dst = tmp.shape[1]
    for r, c in ti.ndrange(h, w_dst):
        i0 = int(taps[c, 0])
        i1 = int(taps[c, 1])
        i2 = int(taps[c, 2])
        i3 = int(taps[c, 3])
        tmp[r, c] = _bicubic_h_4tap(src[r, i0], src[r, i1], src[r, i2], src[r, i3],
                                    taps[c, 4], taps[c, 5], taps[c, 6], taps[c, 7])


@ti.kernel
def _bicubic_resize_h_tables_kernel_vec3(
    src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    tmp: ti.types.ndarray(dtype=ti.f32, ndim=3),
    taps: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Horizontal pass with one packed tap table, interleaved channels."""
    h = src.shape[0]
    w_dst = tmp.shape[1]
    for r, c in ti.ndrange(h, w_dst):
        i0 = int(taps[c, 0])
        i1 = int(taps[c, 1])
        i2 = int(taps[c, 2])
        i3 = int(taps[c, 3])
        w0 = taps[c, 4]
        w1 = taps[c, 5]
        w2 = taps[c, 6]
        w3 = taps[c, 7]
        for ch in ti.static(range(3)):
            tmp[r, c, ch] = _bicubic_h_4tap(src[r, i0, ch], src[r, i1, ch],
                                            src[r, i2, ch], src[r, i3, ch],
                                            w0, w1, w2, w3)


@ti.kernel
def _bicubic_resize_v_tables_kernel_2d(
    tmp: ti.types.ndarray(dtype=ti.f32, ndim=2),
    dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    taps: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Vertical pass with one packed tap table: taps[r] = (i0,i1,i2,i3,w0..w3)."""
    h_dst = dst.shape[0]
    w = dst.shape[1]
    for r, c in ti.ndrange(h_dst, w):
        i0 = int(taps[r, 0])
        i1 = int(taps[r, 1])
        i2 = int(taps[r, 2])
        i3 = int(taps[r, 3])
        dst[r, c] = _bicubic_h_4tap(tmp[i0, c], tmp[i1, c], tmp[i2, c], tmp[i3, c],
                                    taps[r, 4], taps[r, 5], taps[r, 6], taps[r, 7])


@ti.kernel
def _bicubic_resize_v_tables_kernel_vec3(
    tmp: ti.types.ndarray(dtype=ti.f32, ndim=3),
    dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    taps: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Vertical pass with one packed tap table, interleaved channels."""
    h_dst = dst.shape[0]
    w = dst.shape[1]
    for r, c in ti.ndrange(h_dst, w):
        i0 = int(taps[r, 0])
        i1 = int(taps[r, 1])
        i2 = int(taps[r, 2])
        i3 = int(taps[r, 3])
        w0 = taps[r, 4]
        w1 = taps[r, 5]
        w2 = taps[r, 6]
        w3 = taps[r, 7]
        for ch in ti.static(range(3)):
            dst[r, c, ch] = _bicubic_h_4tap(tmp[i0, c, ch], tmp[i1, c, ch],
                                            tmp[i2, c, ch], tmp[i3, c, ch],
                                            w0, w1, w2, w3)

if not TAICHI_AVAILABLE:
    def cubic_hermite(*args, **kwargs):
        raise ImportError("Taichi JIT is not available")
