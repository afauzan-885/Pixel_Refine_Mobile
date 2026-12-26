# Marker: GPU_NATIVE_MARKER_V3
"""
Area Interpolation (INTER_AREA) - Taichi AOT Implementation
===========================================================
High-quality downscaling using pixel area relation.
Prevents aliasing by integrating contribution of source pixels.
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

if TAICHI_AVAILABLE:

    @ti.kernel
    def _inter_area_1ch_kernel(
        src: ti.types.ndarray(), 
        dst: ti.types.ndarray(), 
        sh: int, sw: int, dh: int, dw: int
    ):
        scale_x = float(sw) / float(dw)
        scale_y = float(sh) / float(dh)
        
        # Norm factor is the area of one destination pixel in source coordinates
        inv_norm = 1.0 / (scale_x * scale_y)
        
        for y, x in dst:
            x_start = float(x) * scale_x
            x_end = float(x + 1) * scale_x
            y_start = float(y) * scale_y
            y_end = float(y + 1) * scale_y
            
            acc = 0.0
            sum_w = 0.0
            
            y_min = int(ti.floor(y_start))
            y_max = int(ti.ceil(y_end))
            x_min = int(ti.floor(x_start))
            x_max = int(ti.ceil(x_end))
            
            for iy in range(y_min, y_max):
                for ix in range(x_min, x_max):
                    iy_c = tm.clamp(iy, 0, sh - 1)
                    ix_c = tm.clamp(ix, 0, sw - 1)
                    
                    w_x = ti.max(0.0, ti.min(float(ix + 1), x_end) - ti.max(float(ix), x_start))
                    w_y = ti.max(0.0, ti.min(float(iy + 1), y_end) - ti.max(float(iy), y_start))
                    w = w_x * w_y
                    
                    acc += float(src[iy_c, ix_c]) * w
                    sum_w += w
            
            dst[y, x] = acc / ti.max(sum_w, 1e-9)

    @ti.kernel
    def _inter_area_vec3_kernel(
        src: ti.types.ndarray(), 
        dst: ti.types.ndarray(), 
        sh: int, sw: int, dh: int, dw: int
    ):
        scale_x = float(sw) / float(dw)
        scale_y = float(sh) / float(dh)
        
        for y, x in dst:
            x_start = float(x) * scale_x
            x_end = float(x + 1) * scale_x
            y_start = float(y) * scale_y
            y_end = float(y + 1) * scale_y
            
            # Component accumulators: a vector declared outside a nested block cannot be assigned
            # inside it in the AOT front end (measured: `acc is a vector declared outside this
            # block`). Component scalars are identical arithmetic for both front ends.
            acc_r = 0.0
            acc_g = 0.0
            acc_b = 0.0
            sum_w = 0.0

            y_min = int(ti.floor(y_start))
            y_max = int(ti.ceil(y_end))
            x_min = int(ti.floor(x_start))
            x_max = int(ti.ceil(x_end))

            for iy in range(y_min, y_max):
                for ix in range(x_min, x_max):
                    iy_c = tm.clamp(iy, 0, sh - 1)
                    ix_c = tm.clamp(ix, 0, sw - 1)

                    w_x = ti.max(0.0, ti.min(float(ix + 1), x_end) - ti.max(float(ix), x_start))
                    w_y = ti.max(0.0, ti.min(float(iy + 1), y_end) - ti.max(float(iy), y_start))
                    w = w_x * w_y

                    acc_r += src[iy_c, ix_c, 0] * w
                    acc_g += src[iy_c, ix_c, 1] * w
                    acc_b += src[iy_c, ix_c, 2] * w
                    sum_w += w

            inv = 1.0 / ti.max(sum_w, 1e-9)
            dst[y, x, 0] = acc_r * inv
            dst[y, x, 1] = acc_g * inv
            dst[y, x, 2] = acc_b * inv

    @ti.kernel
    def _inter_area_offset_1ch_kernel(
        src: ti.types.ndarray(), dst: ti.types.ndarray(),
        sh: int, sw: int, dh: int, dw: int, offset_y: int, offset_x: int,
    ):
        scale_x, scale_y = float(sw) / float(dw), float(sh) / float(dh)
        for y, x in ti.ndrange(dst.shape[0], dst.shape[1]):
            gy, gx = y + offset_y, x + offset_x
            xs, xe = float(gx) * scale_x, float(gx + 1) * scale_x
            ys, ye = float(gy) * scale_y, float(gy + 1) * scale_y
            acc, sum_w = 0.0, 0.0
            for iy in range(int(ti.floor(ys)), int(ti.ceil(ye))):
                for ix in range(int(ti.floor(xs)), int(ti.ceil(xe))):
                    wx = ti.max(0.0, ti.min(float(ix + 1), xe) - ti.max(float(ix), xs))
                    wy = ti.max(0.0, ti.min(float(iy + 1), ye) - ti.max(float(iy), ys))
                    weight = wx * wy
                    acc += float(src[tm.clamp(iy, 0, sh - 1), tm.clamp(ix, 0, sw - 1)]) * weight
                    sum_w += weight
            dst[y, x] = acc / ti.max(sum_w, 1e-9)

    @ti.kernel
    def _inter_area_offset_vec3_kernel(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        sh: int, sw: int, dh: int, dw: int, offset_y: int, offset_x: int,
    ):
        scale_x, scale_y = float(sw) / float(dw), float(sh) / float(dh)
        for y, x in ti.ndrange(dst.shape[0], dst.shape[1]):
            gy, gx = y + offset_y, x + offset_x
            xs, xe = float(gx) * scale_x, float(gx + 1) * scale_x
            ys, ye = float(gy) * scale_y, float(gy + 1) * scale_y
            acc_r, acc_g, acc_b, sum_w = 0.0, 0.0, 0.0, 0.0
            for iy in range(int(ti.floor(ys)), int(ti.ceil(ye))):
                for ix in range(int(ti.floor(xs)), int(ti.ceil(xe))):
                    wx = ti.max(0.0, ti.min(float(ix + 1), xe) - ti.max(float(ix), xs))
                    wy = ti.max(0.0, ti.min(float(iy + 1), ye) - ti.max(float(iy), ys))
                    weight = wx * wy
                    acc_r += src[tm.clamp(iy, 0, sh - 1), tm.clamp(ix, 0, sw - 1), 0] * weight
                    acc_g += src[tm.clamp(iy, 0, sh - 1), tm.clamp(ix, 0, sw - 1), 1] * weight
                    acc_b += src[tm.clamp(iy, 0, sh - 1), tm.clamp(ix, 0, sw - 1), 2] * weight
                    sum_w += weight
            inv = 1.0 / ti.max(sum_w, 1e-9)
            dst[y, x, 0] = acc_r * inv
            dst[y, x, 1] = acc_g * inv
            dst[y, x, 2] = acc_b * inv
