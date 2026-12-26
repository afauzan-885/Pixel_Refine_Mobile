# Marker: GPU_NATIVE_MARKER_V2
"""Median Filter - Taichi GPU"""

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
    from ..taichi_worker import ti_thread
except ImportError:
    pass

if TAICHI_AVAILABLE:

    @ti.kernel
    def _median_filter_3x3_kernel(
        src: ti.types.ndarray(), dst: ti.types.ndarray(), h: int, w: int
    ):
        for y, x in ti.ndrange(h, w):
            v0 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            v1 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            v2 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            v3 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            v4 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            v5 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            v6 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            v7 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            v8 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            if v1 < v0:
                tmp = v0
                v0 = v1
                v1 = tmp
            if v2 < v0:
                tmp = v0
                v0 = v2
                v2 = tmp
            if v3 < v0:
                tmp = v0
                v0 = v3
                v3 = tmp
            if v4 < v0:
                tmp = v0
                v0 = v4
                v4 = tmp
            if v5 < v0:
                tmp = v0
                v0 = v5
                v5 = tmp
            if v6 < v0:
                tmp = v0
                v0 = v6
                v6 = tmp
            if v7 < v0:
                tmp = v0
                v0 = v7
                v7 = tmp
            if v8 < v0:
                tmp = v0
                v0 = v8
                v8 = tmp
            if v2 < v1:
                tmp = v1
                v1 = v2
                v2 = tmp
            if v3 < v1:
                tmp = v1
                v1 = v3
                v3 = tmp
            if v4 < v1:
                tmp = v1
                v1 = v4
                v4 = tmp
            if v5 < v1:
                tmp = v1
                v1 = v5
                v5 = tmp
            if v6 < v1:
                tmp = v1
                v1 = v6
                v6 = tmp
            if v7 < v1:
                tmp = v1
                v1 = v7
                v7 = tmp
            if v8 < v1:
                tmp = v1
                v1 = v8
                v8 = tmp
            if v3 < v2:
                tmp = v2
                v2 = v3
                v3 = tmp
            if v4 < v2:
                tmp = v2
                v2 = v4
                v4 = tmp
            if v5 < v2:
                tmp = v2
                v2 = v5
                v5 = tmp
            if v6 < v2:
                tmp = v2
                v2 = v6
                v6 = tmp
            if v7 < v2:
                tmp = v2
                v2 = v7
                v7 = tmp
            if v8 < v2:
                tmp = v2
                v2 = v8
                v8 = tmp
            if v4 < v3:
                tmp = v3
                v3 = v4
                v4 = tmp
            if v5 < v3:
                tmp = v3
                v3 = v5
                v5 = tmp
            if v6 < v3:
                tmp = v3
                v3 = v6
                v6 = tmp
            if v7 < v3:
                tmp = v3
                v3 = v7
                v7 = tmp
            if v8 < v3:
                tmp = v3
                v3 = v8
                v8 = tmp
            if v5 < v4:
                tmp = v4
                v4 = v5
                v5 = tmp
            if v6 < v4:
                tmp = v4
                v4 = v6
                v6 = tmp
            if v7 < v4:
                tmp = v4
                v4 = v7
                v7 = tmp
            if v8 < v4:
                tmp = v4
                v4 = v8
                v8 = tmp
            if v6 < v5:
                tmp = v5
                v5 = v6
                v6 = tmp
            if v7 < v5:
                tmp = v5
                v5 = v7
                v7 = tmp
            if v8 < v5:
                tmp = v5
                v5 = v8
                v8 = tmp
            if v7 < v6:
                tmp = v6
                v6 = v7
                v7 = tmp
            if v8 < v6:
                tmp = v6
                v6 = v8
                v8 = tmp
            if v8 < v7:
                tmp = v7
                v7 = v8
                v8 = tmp
            dst[y, x] = v4

    @ti.kernel
    def _median_filter_flow_3x3_kernel(
        src: ti.types.ndarray(), dst: ti.types.ndarray(), h: int, w: int
    ):
        for y, x in ti.ndrange(h, w):
            vx0 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vx1 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vx2 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            vx3 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vx4 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vx5 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            vx6 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vx7 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vx8 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            if vx1 < vx0:
                tmp = vx0
                vx0 = vx1
                vx1 = tmp
            if vx2 < vx0:
                tmp = vx0
                vx0 = vx2
                vx2 = tmp
            if vx3 < vx0:
                tmp = vx0
                vx0 = vx3
                vx3 = tmp
            if vx4 < vx0:
                tmp = vx0
                vx0 = vx4
                vx4 = tmp
            if vx5 < vx0:
                tmp = vx0
                vx0 = vx5
                vx5 = tmp
            if vx6 < vx0:
                tmp = vx0
                vx0 = vx6
                vx6 = tmp
            if vx7 < vx0:
                tmp = vx0
                vx0 = vx7
                vx7 = tmp
            if vx8 < vx0:
                tmp = vx0
                vx0 = vx8
                vx8 = tmp
            if vx2 < vx1:
                tmp = vx1
                vx1 = vx2
                vx2 = tmp
            if vx3 < vx1:
                tmp = vx1
                vx1 = vx3
                vx3 = tmp
            if vx4 < vx1:
                tmp = vx1
                vx1 = vx4
                vx4 = tmp
            if vx5 < vx1:
                tmp = vx1
                vx1 = vx5
                vx5 = tmp
            if vx6 < vx1:
                tmp = vx1
                vx1 = vx6
                vx6 = tmp
            if vx7 < vx1:
                tmp = vx1
                vx1 = vx7
                vx7 = tmp
            if vx8 < vx1:
                tmp = vx1
                vx1 = vx8
                vx8 = tmp
            if vx3 < vx2:
                tmp = vx2
                vx2 = vx3
                vx3 = tmp
            if vx4 < vx2:
                tmp = vx2
                vx2 = vx4
                vx4 = tmp
            if vx5 < vx2:
                tmp = vx2
                vx2 = vx5
                vx5 = tmp
            if vx6 < vx2:
                tmp = vx2
                vx2 = vx6
                vx6 = tmp
            if vx7 < vx2:
                tmp = vx2
                vx2 = vx7
                vx7 = tmp
            if vx8 < vx2:
                tmp = vx2
                vx2 = vx8
                vx8 = tmp
            if vx4 < vx3:
                tmp = vx3
                vx3 = vx4
                vx4 = tmp
            if vx5 < vx3:
                tmp = vx3
                vx3 = vx5
                vx5 = tmp
            if vx6 < vx3:
                tmp = vx3
                vx3 = vx6
                vx6 = tmp
            if vx7 < vx3:
                tmp = vx3
                vx3 = vx7
                vx7 = tmp
            if vx8 < vx3:
                tmp = vx3
                vx3 = vx8
                vx8 = tmp
            if vx5 < vx4:
                tmp = vx4
                vx4 = vx5
                vx5 = tmp
            if vx6 < vx4:
                tmp = vx4
                vx4 = vx6
                vx6 = tmp
            if vx7 < vx4:
                tmp = vx4
                vx4 = vx7
                vx7 = tmp
            if vx8 < vx4:
                tmp = vx4
                vx4 = vx8
                vx8 = tmp
            if vx6 < vx5:
                tmp = vx5
                vx5 = vx6
                vx6 = tmp
            if vx7 < vx5:
                tmp = vx5
                vx5 = vx7
                vx7 = tmp
            if vx8 < vx5:
                tmp = vx5
                vx5 = vx8
                vx8 = tmp
            if vx7 < vx6:
                tmp = vx6
                vx6 = vx7
                vx7 = tmp
            if vx8 < vx6:
                tmp = vx6
                vx6 = vx8
                vx8 = tmp
            if vx8 < vx7:
                tmp = vx7
                vx7 = vx8
                vx8 = tmp
            vy0 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            vy1 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            vy2 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            vy3 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            vy4 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            vy5 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            vy6 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            vy7 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            vy8 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            if vy1 < vy0:
                tmp = vy0
                vy0 = vy1
                vy1 = tmp
            if vy2 < vy0:
                tmp = vy0
                vy0 = vy2
                vy2 = tmp
            if vy3 < vy0:
                tmp = vy0
                vy0 = vy3
                vy3 = tmp
            if vy4 < vy0:
                tmp = vy0
                vy0 = vy4
                vy4 = tmp
            if vy5 < vy0:
                tmp = vy0
                vy0 = vy5
                vy5 = tmp
            if vy6 < vy0:
                tmp = vy0
                vy0 = vy6
                vy6 = tmp
            if vy7 < vy0:
                tmp = vy0
                vy0 = vy7
                vy7 = tmp
            if vy8 < vy0:
                tmp = vy0
                vy0 = vy8
                vy8 = tmp
            if vy2 < vy1:
                tmp = vy1
                vy1 = vy2
                vy2 = tmp
            if vy3 < vy1:
                tmp = vy1
                vy1 = vy3
                vy3 = tmp
            if vy4 < vy1:
                tmp = vy1
                vy1 = vy4
                vy4 = tmp
            if vy5 < vy1:
                tmp = vy1
                vy1 = vy5
                vy5 = tmp
            if vy6 < vy1:
                tmp = vy1
                vy1 = vy6
                vy6 = tmp
            if vy7 < vy1:
                tmp = vy1
                vy1 = vy7
                vy7 = tmp
            if vy8 < vy1:
                tmp = vy1
                vy1 = vy8
                vy8 = tmp
            if vy3 < vy2:
                tmp = vy2
                vy2 = vy3
                vy3 = tmp
            if vy4 < vy2:
                tmp = vy2
                vy2 = vy4
                vy4 = tmp
            if vy5 < vy2:
                tmp = vy2
                vy2 = vy5
                vy5 = tmp
            if vy6 < vy2:
                tmp = vy2
                vy2 = vy6
                vy6 = tmp
            if vy7 < vy2:
                tmp = vy2
                vy2 = vy7
                vy7 = tmp
            if vy8 < vy2:
                tmp = vy2
                vy2 = vy8
                vy8 = tmp
            if vy4 < vy3:
                tmp = vy3
                vy3 = vy4
                vy4 = tmp
            if vy5 < vy3:
                tmp = vy3
                vy3 = vy5
                vy5 = tmp
            if vy6 < vy3:
                tmp = vy3
                vy3 = vy6
                vy6 = tmp
            if vy7 < vy3:
                tmp = vy3
                vy3 = vy7
                vy7 = tmp
            if vy8 < vy3:
                tmp = vy3
                vy3 = vy8
                vy8 = tmp
            if vy5 < vy4:
                tmp = vy4
                vy4 = vy5
                vy5 = tmp
            if vy6 < vy4:
                tmp = vy4
                vy4 = vy6
                vy6 = tmp
            if vy7 < vy4:
                tmp = vy4
                vy4 = vy7
                vy7 = tmp
            if vy8 < vy4:
                tmp = vy4
                vy4 = vy8
                vy8 = tmp
            if vy6 < vy5:
                tmp = vy5
                vy5 = vy6
                vy6 = tmp
            if vy7 < vy5:
                tmp = vy5
                vy5 = vy7
                vy7 = tmp
            if vy8 < vy5:
                tmp = vy5
                vy5 = vy8
                vy8 = tmp
            if vy7 < vy6:
                tmp = vy6
                vy6 = vy7
                vy7 = tmp
            if vy8 < vy6:
                tmp = vy6
                vy6 = vy8
                vy8 = tmp
            if vy8 < vy7:
                tmp = vy7
                vy7 = vy8
                vy8 = tmp
            dst[y, x, 0] = vx4
            dst[y, x, 1] = vy4

    @ti.kernel
    def _median_filter_rgb_3x3_kernel(
        src: ti.types.ndarray(), dst: ti.types.ndarray(), h: int, w: int
    ):
        for y, x in ti.ndrange(h, w):
            for c in ti.static(range(3)):
                v0 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), c]
                v1 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), c]
                v2 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), c]
                v3 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -1, 0, w - 1), c]
                v4 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 0, 0, w - 1), c]
                v5 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 1, 0, w - 1), c]
                v6 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), c]
                v7 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), c]
                v8 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), c]
                if v1 < v0:
                    tmp = v0
                    v0 = v1
                    v1 = tmp
                if v2 < v0:
                    tmp = v0
                    v0 = v2
                    v2 = tmp
                if v3 < v0:
                    tmp = v0
                    v0 = v3
                    v3 = tmp
                if v4 < v0:
                    tmp = v0
                    v0 = v4
                    v4 = tmp
                if v5 < v0:
                    tmp = v0
                    v0 = v5
                    v5 = tmp
                if v6 < v0:
                    tmp = v0
                    v0 = v6
                    v6 = tmp
                if v7 < v0:
                    tmp = v0
                    v0 = v7
                    v7 = tmp
                if v8 < v0:
                    tmp = v0
                    v0 = v8
                    v8 = tmp
                if v2 < v1:
                    tmp = v1
                    v1 = v2
                    v2 = tmp
                if v3 < v1:
                    tmp = v1
                    v1 = v3
                    v3 = tmp
                if v4 < v1:
                    tmp = v1
                    v1 = v4
                    v4 = tmp
                if v5 < v1:
                    tmp = v1
                    v1 = v5
                    v5 = tmp
                if v6 < v1:
                    tmp = v1
                    v1 = v6
                    v6 = tmp
                if v7 < v1:
                    tmp = v1
                    v1 = v7
                    v7 = tmp
                if v8 < v1:
                    tmp = v1
                    v1 = v8
                    v8 = tmp
                if v3 < v2:
                    tmp = v2
                    v2 = v3
                    v3 = tmp
                if v4 < v2:
                    tmp = v2
                    v2 = v4
                    v4 = tmp
                if v5 < v2:
                    tmp = v2
                    v2 = v5
                    v5 = tmp
                if v6 < v2:
                    tmp = v2
                    v2 = v6
                    v6 = tmp
                if v7 < v2:
                    tmp = v2
                    v2 = v7
                    v7 = tmp
                if v8 < v2:
                    tmp = v2
                    v2 = v8
                    v8 = tmp
                if v4 < v3:
                    tmp = v3
                    v3 = v4
                    v4 = tmp
                if v5 < v3:
                    tmp = v3
                    v3 = v5
                    v5 = tmp
                if v6 < v3:
                    tmp = v3
                    v3 = v6
                    v6 = tmp
                if v7 < v3:
                    tmp = v3
                    v3 = v7
                    v7 = tmp
                if v8 < v3:
                    tmp = v3
                    v3 = v8
                    v8 = tmp
                if v5 < v4:
                    tmp = v4
                    v4 = v5
                    v5 = tmp
                if v6 < v4:
                    tmp = v4
                    v4 = v6
                    v6 = tmp
                if v7 < v4:
                    tmp = v4
                    v4 = v7
                    v7 = tmp
                if v8 < v4:
                    tmp = v4
                    v4 = v8
                    v8 = tmp
                if v6 < v5:
                    tmp = v5
                    v5 = v6
                    v6 = tmp
                if v7 < v5:
                    tmp = v5
                    v5 = v7
                    v7 = tmp
                if v8 < v5:
                    tmp = v5
                    v5 = v8
                    v8 = tmp
                if v7 < v6:
                    tmp = v6
                    v6 = v7
                    v7 = tmp
                if v8 < v6:
                    tmp = v6
                    v6 = v8
                    v8 = tmp
                if v8 < v7:
                    tmp = v7
                    v7 = v8
                    v8 = tmp
                dst[y, x, c] = v4

    @ti.kernel
    def _confidence_weighted_median_flow_kernel(
        src: ti.types.ndarray(),
        conf: ti.types.ndarray(),
        dst: ti.types.ndarray(),
        h: int,
        w: int,
    ):
        for y, x in ti.ndrange(h, w):
            vx0 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 0]
            vy0 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 1]
            w0 = conf[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + -2, 0, w - 1)]
            vx1 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vy1 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            w1 = conf[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            vx2 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vy2 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            w2 = conf[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            vx3 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            vy3 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            w3 = conf[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            vx4 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 0]
            vy4 = src[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 1]
            w4 = conf[tm.clamp(y + -2, 0, h - 1), tm.clamp(x + 2, 0, w - 1)]
            vx5 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 0]
            vy5 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 1]
            w5 = conf[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -2, 0, w - 1)]
            vx6 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vy6 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            w6 = conf[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            vx7 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vy7 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            w7 = conf[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            vx8 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            vy8 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            w8 = conf[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            vx9 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 0]
            vy9 = src[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 1]
            w9 = conf[tm.clamp(y + -1, 0, h - 1), tm.clamp(x + 2, 0, w - 1)]
            vx10 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 0]
            vy10 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 1]
            w10 = conf[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -2, 0, w - 1)]
            vx11 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vy11 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            w11 = conf[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            vx12 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vy12 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            w12 = conf[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            vx13 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            vy13 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            w13 = conf[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            vx14 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 0]
            vy14 = src[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 1]
            w14 = conf[tm.clamp(y + 0, 0, h - 1), tm.clamp(x + 2, 0, w - 1)]
            vx15 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 0]
            vy15 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 1]
            w15 = conf[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -2, 0, w - 1)]
            vx16 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vy16 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            w16 = conf[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            vx17 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vy17 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            w17 = conf[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            vx18 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            vy18 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            w18 = conf[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            vx19 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 0]
            vy19 = src[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 1]
            w19 = conf[tm.clamp(y + 1, 0, h - 1), tm.clamp(x + 2, 0, w - 1)]
            vx20 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 0]
            vy20 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + -2, 0, w - 1), 1]
            w20 = conf[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + -2, 0, w - 1)]
            vx21 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 0]
            vy21 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + -1, 0, w - 1), 1]
            w21 = conf[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + -1, 0, w - 1)]
            vx22 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 0]
            vy22 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 0, 0, w - 1), 1]
            w22 = conf[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 0, 0, w - 1)]
            vx23 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 0]
            vy23 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 1, 0, w - 1), 1]
            w23 = conf[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 1, 0, w - 1)]
            vx24 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 0]
            vy24 = src[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 2, 0, w - 1), 1]
            w24 = conf[tm.clamp(y + 2, 0, h - 1), tm.clamp(x + 2, 0, w - 1)]
            if w1 > w0:
                tmpw = w0; w0 = w1; w1 = tmpw
                tmpx = vx0; vx0 = vx1; vx1 = tmpx
                tmpy = vy0; vy0 = vy1; vy1 = tmpy
            if w2 > w0:
                tmpw = w0; w0 = w2; w2 = tmpw
                tmpx = vx0; vx0 = vx2; vx2 = tmpx
                tmpy = vy0; vy0 = vy2; vy2 = tmpy
            if w3 > w0:
                tmpw = w0; w0 = w3; w3 = tmpw
                tmpx = vx0; vx0 = vx3; vx3 = tmpx
                tmpy = vy0; vy0 = vy3; vy3 = tmpy
            if w4 > w0:
                tmpw = w0; w0 = w4; w4 = tmpw
                tmpx = vx0; vx0 = vx4; vx4 = tmpx
                tmpy = vy0; vy0 = vy4; vy4 = tmpy
            if w5 > w0:
                tmpw = w0; w0 = w5; w5 = tmpw
                tmpx = vx0; vx0 = vx5; vx5 = tmpx
                tmpy = vy0; vy0 = vy5; vy5 = tmpy
            if w6 > w0:
                tmpw = w0; w0 = w6; w6 = tmpw
                tmpx = vx0; vx0 = vx6; vx6 = tmpx
                tmpy = vy0; vy0 = vy6; vy6 = tmpy
            if w7 > w0:
                tmpw = w0; w0 = w7; w7 = tmpw
                tmpx = vx0; vx0 = vx7; vx7 = tmpx
                tmpy = vy0; vy0 = vy7; vy7 = tmpy
            if w8 > w0:
                tmpw = w0; w0 = w8; w8 = tmpw
                tmpx = vx0; vx0 = vx8; vx8 = tmpx
                tmpy = vy0; vy0 = vy8; vy8 = tmpy
            if w9 > w0:
                tmpw = w0; w0 = w9; w9 = tmpw
                tmpx = vx0; vx0 = vx9; vx9 = tmpx
                tmpy = vy0; vy0 = vy9; vy9 = tmpy
            if w10 > w0:
                tmpw = w0; w0 = w10; w10 = tmpw
                tmpx = vx0; vx0 = vx10; vx10 = tmpx
                tmpy = vy0; vy0 = vy10; vy10 = tmpy
            if w11 > w0:
                tmpw = w0; w0 = w11; w11 = tmpw
                tmpx = vx0; vx0 = vx11; vx11 = tmpx
                tmpy = vy0; vy0 = vy11; vy11 = tmpy
            if w12 > w0:
                tmpw = w0; w0 = w12; w12 = tmpw
                tmpx = vx0; vx0 = vx12; vx12 = tmpx
                tmpy = vy0; vy0 = vy12; vy12 = tmpy
            if w13 > w0:
                tmpw = w0; w0 = w13; w13 = tmpw
                tmpx = vx0; vx0 = vx13; vx13 = tmpx
                tmpy = vy0; vy0 = vy13; vy13 = tmpy
            if w14 > w0:
                tmpw = w0; w0 = w14; w14 = tmpw
                tmpx = vx0; vx0 = vx14; vx14 = tmpx
                tmpy = vy0; vy0 = vy14; vy14 = tmpy
            if w15 > w0:
                tmpw = w0; w0 = w15; w15 = tmpw
                tmpx = vx0; vx0 = vx15; vx15 = tmpx
                tmpy = vy0; vy0 = vy15; vy15 = tmpy
            if w16 > w0:
                tmpw = w0; w0 = w16; w16 = tmpw
                tmpx = vx0; vx0 = vx16; vx16 = tmpx
                tmpy = vy0; vy0 = vy16; vy16 = tmpy
            if w17 > w0:
                tmpw = w0; w0 = w17; w17 = tmpw
                tmpx = vx0; vx0 = vx17; vx17 = tmpx
                tmpy = vy0; vy0 = vy17; vy17 = tmpy
            if w18 > w0:
                tmpw = w0; w0 = w18; w18 = tmpw
                tmpx = vx0; vx0 = vx18; vx18 = tmpx
                tmpy = vy0; vy0 = vy18; vy18 = tmpy
            if w19 > w0:
                tmpw = w0; w0 = w19; w19 = tmpw
                tmpx = vx0; vx0 = vx19; vx19 = tmpx
                tmpy = vy0; vy0 = vy19; vy19 = tmpy
            if w20 > w0:
                tmpw = w0; w0 = w20; w20 = tmpw
                tmpx = vx0; vx0 = vx20; vx20 = tmpx
                tmpy = vy0; vy0 = vy20; vy20 = tmpy
            if w21 > w0:
                tmpw = w0; w0 = w21; w21 = tmpw
                tmpx = vx0; vx0 = vx21; vx21 = tmpx
                tmpy = vy0; vy0 = vy21; vy21 = tmpy
            if w22 > w0:
                tmpw = w0; w0 = w22; w22 = tmpw
                tmpx = vx0; vx0 = vx22; vx22 = tmpx
                tmpy = vy0; vy0 = vy22; vy22 = tmpy
            if w23 > w0:
                tmpw = w0; w0 = w23; w23 = tmpw
                tmpx = vx0; vx0 = vx23; vx23 = tmpx
                tmpy = vy0; vy0 = vy23; vy23 = tmpy
            if w24 > w0:
                tmpw = w0; w0 = w24; w24 = tmpw
                tmpx = vx0; vx0 = vx24; vx24 = tmpx
                tmpy = vy0; vy0 = vy24; vy24 = tmpy
            if w2 > w1:
                tmpw = w1; w1 = w2; w2 = tmpw
                tmpx = vx1; vx1 = vx2; vx2 = tmpx
                tmpy = vy1; vy1 = vy2; vy2 = tmpy
            if w3 > w1:
                tmpw = w1; w1 = w3; w3 = tmpw
                tmpx = vx1; vx1 = vx3; vx3 = tmpx
                tmpy = vy1; vy1 = vy3; vy3 = tmpy
            if w4 > w1:
                tmpw = w1; w1 = w4; w4 = tmpw
                tmpx = vx1; vx1 = vx4; vx4 = tmpx
                tmpy = vy1; vy1 = vy4; vy4 = tmpy
            if w5 > w1:
                tmpw = w1; w1 = w5; w5 = tmpw
                tmpx = vx1; vx1 = vx5; vx5 = tmpx
                tmpy = vy1; vy1 = vy5; vy5 = tmpy
            if w6 > w1:
                tmpw = w1; w1 = w6; w6 = tmpw
                tmpx = vx1; vx1 = vx6; vx6 = tmpx
                tmpy = vy1; vy1 = vy6; vy6 = tmpy
            if w7 > w1:
                tmpw = w1; w1 = w7; w7 = tmpw
                tmpx = vx1; vx1 = vx7; vx7 = tmpx
                tmpy = vy1; vy1 = vy7; vy7 = tmpy
            if w8 > w1:
                tmpw = w1; w1 = w8; w8 = tmpw
                tmpx = vx1; vx1 = vx8; vx8 = tmpx
                tmpy = vy1; vy1 = vy8; vy8 = tmpy
            if w9 > w1:
                tmpw = w1; w1 = w9; w9 = tmpw
                tmpx = vx1; vx1 = vx9; vx9 = tmpx
                tmpy = vy1; vy1 = vy9; vy9 = tmpy
            if w10 > w1:
                tmpw = w1; w1 = w10; w10 = tmpw
                tmpx = vx1; vx1 = vx10; vx10 = tmpx
                tmpy = vy1; vy1 = vy10; vy10 = tmpy
            if w11 > w1:
                tmpw = w1; w1 = w11; w11 = tmpw
                tmpx = vx1; vx1 = vx11; vx11 = tmpx
                tmpy = vy1; vy1 = vy11; vy11 = tmpy
            if w12 > w1:
                tmpw = w1; w1 = w12; w12 = tmpw
                tmpx = vx1; vx1 = vx12; vx12 = tmpx
                tmpy = vy1; vy1 = vy12; vy12 = tmpy
            if w13 > w1:
                tmpw = w1; w1 = w13; w13 = tmpw
                tmpx = vx1; vx1 = vx13; vx13 = tmpx
                tmpy = vy1; vy1 = vy13; vy13 = tmpy
            if w14 > w1:
                tmpw = w1; w1 = w14; w14 = tmpw
                tmpx = vx1; vx1 = vx14; vx14 = tmpx
                tmpy = vy1; vy1 = vy14; vy14 = tmpy
            if w15 > w1:
                tmpw = w1; w1 = w15; w15 = tmpw
                tmpx = vx1; vx1 = vx15; vx15 = tmpx
                tmpy = vy1; vy1 = vy15; vy15 = tmpy
            if w16 > w1:
                tmpw = w1; w1 = w16; w16 = tmpw
                tmpx = vx1; vx1 = vx16; vx16 = tmpx
                tmpy = vy1; vy1 = vy16; vy16 = tmpy
            if w17 > w1:
                tmpw = w1; w1 = w17; w17 = tmpw
                tmpx = vx1; vx1 = vx17; vx17 = tmpx
                tmpy = vy1; vy1 = vy17; vy17 = tmpy
            if w18 > w1:
                tmpw = w1; w1 = w18; w18 = tmpw
                tmpx = vx1; vx1 = vx18; vx18 = tmpx
                tmpy = vy1; vy1 = vy18; vy18 = tmpy
            if w19 > w1:
                tmpw = w1; w1 = w19; w19 = tmpw
                tmpx = vx1; vx1 = vx19; vx19 = tmpx
                tmpy = vy1; vy1 = vy19; vy19 = tmpy
            if w20 > w1:
                tmpw = w1; w1 = w20; w20 = tmpw
                tmpx = vx1; vx1 = vx20; vx20 = tmpx
                tmpy = vy1; vy1 = vy20; vy20 = tmpy
            if w21 > w1:
                tmpw = w1; w1 = w21; w21 = tmpw
                tmpx = vx1; vx1 = vx21; vx21 = tmpx
                tmpy = vy1; vy1 = vy21; vy21 = tmpy
            if w22 > w1:
                tmpw = w1; w1 = w22; w22 = tmpw
                tmpx = vx1; vx1 = vx22; vx22 = tmpx
                tmpy = vy1; vy1 = vy22; vy22 = tmpy
            if w23 > w1:
                tmpw = w1; w1 = w23; w23 = tmpw
                tmpx = vx1; vx1 = vx23; vx23 = tmpx
                tmpy = vy1; vy1 = vy23; vy23 = tmpy
            if w24 > w1:
                tmpw = w1; w1 = w24; w24 = tmpw
                tmpx = vx1; vx1 = vx24; vx24 = tmpx
                tmpy = vy1; vy1 = vy24; vy24 = tmpy
            if w3 > w2:
                tmpw = w2; w2 = w3; w3 = tmpw
                tmpx = vx2; vx2 = vx3; vx3 = tmpx
                tmpy = vy2; vy2 = vy3; vy3 = tmpy
            if w4 > w2:
                tmpw = w2; w2 = w4; w4 = tmpw
                tmpx = vx2; vx2 = vx4; vx4 = tmpx
                tmpy = vy2; vy2 = vy4; vy4 = tmpy
            if w5 > w2:
                tmpw = w2; w2 = w5; w5 = tmpw
                tmpx = vx2; vx2 = vx5; vx5 = tmpx
                tmpy = vy2; vy2 = vy5; vy5 = tmpy
            if w6 > w2:
                tmpw = w2; w2 = w6; w6 = tmpw
                tmpx = vx2; vx2 = vx6; vx6 = tmpx
                tmpy = vy2; vy2 = vy6; vy6 = tmpy
            if w7 > w2:
                tmpw = w2; w2 = w7; w7 = tmpw
                tmpx = vx2; vx2 = vx7; vx7 = tmpx
                tmpy = vy2; vy2 = vy7; vy7 = tmpy
            if w8 > w2:
                tmpw = w2; w2 = w8; w8 = tmpw
                tmpx = vx2; vx2 = vx8; vx8 = tmpx
                tmpy = vy2; vy2 = vy8; vy8 = tmpy
            if w9 > w2:
                tmpw = w2; w2 = w9; w9 = tmpw
                tmpx = vx2; vx2 = vx9; vx9 = tmpx
                tmpy = vy2; vy2 = vy9; vy9 = tmpy
            if w10 > w2:
                tmpw = w2; w2 = w10; w10 = tmpw
                tmpx = vx2; vx2 = vx10; vx10 = tmpx
                tmpy = vy2; vy2 = vy10; vy10 = tmpy
            if w11 > w2:
                tmpw = w2; w2 = w11; w11 = tmpw
                tmpx = vx2; vx2 = vx11; vx11 = tmpx
                tmpy = vy2; vy2 = vy11; vy11 = tmpy
            if w12 > w2:
                tmpw = w2; w2 = w12; w12 = tmpw
                tmpx = vx2; vx2 = vx12; vx12 = tmpx
                tmpy = vy2; vy2 = vy12; vy12 = tmpy
            if w13 > w2:
                tmpw = w2; w2 = w13; w13 = tmpw
                tmpx = vx2; vx2 = vx13; vx13 = tmpx
                tmpy = vy2; vy2 = vy13; vy13 = tmpy
            if w14 > w2:
                tmpw = w2; w2 = w14; w14 = tmpw
                tmpx = vx2; vx2 = vx14; vx14 = tmpx
                tmpy = vy2; vy2 = vy14; vy14 = tmpy
            if w15 > w2:
                tmpw = w2; w2 = w15; w15 = tmpw
                tmpx = vx2; vx2 = vx15; vx15 = tmpx
                tmpy = vy2; vy2 = vy15; vy15 = tmpy
            if w16 > w2:
                tmpw = w2; w2 = w16; w16 = tmpw
                tmpx = vx2; vx2 = vx16; vx16 = tmpx
                tmpy = vy2; vy2 = vy16; vy16 = tmpy
            if w17 > w2:
                tmpw = w2; w2 = w17; w17 = tmpw
                tmpx = vx2; vx2 = vx17; vx17 = tmpx
                tmpy = vy2; vy2 = vy17; vy17 = tmpy
            if w18 > w2:
                tmpw = w2; w2 = w18; w18 = tmpw
                tmpx = vx2; vx2 = vx18; vx18 = tmpx
                tmpy = vy2; vy2 = vy18; vy18 = tmpy
            if w19 > w2:
                tmpw = w2; w2 = w19; w19 = tmpw
                tmpx = vx2; vx2 = vx19; vx19 = tmpx
                tmpy = vy2; vy2 = vy19; vy19 = tmpy
            if w20 > w2:
                tmpw = w2; w2 = w20; w20 = tmpw
                tmpx = vx2; vx2 = vx20; vx20 = tmpx
                tmpy = vy2; vy2 = vy20; vy20 = tmpy
            if w21 > w2:
                tmpw = w2; w2 = w21; w21 = tmpw
                tmpx = vx2; vx2 = vx21; vx21 = tmpx
                tmpy = vy2; vy2 = vy21; vy21 = tmpy
            if w22 > w2:
                tmpw = w2; w2 = w22; w22 = tmpw
                tmpx = vx2; vx2 = vx22; vx22 = tmpx
                tmpy = vy2; vy2 = vy22; vy22 = tmpy
            if w23 > w2:
                tmpw = w2; w2 = w23; w23 = tmpw
                tmpx = vx2; vx2 = vx23; vx23 = tmpx
                tmpy = vy2; vy2 = vy23; vy23 = tmpy
            if w24 > w2:
                tmpw = w2; w2 = w24; w24 = tmpw
                tmpx = vx2; vx2 = vx24; vx24 = tmpx
                tmpy = vy2; vy2 = vy24; vy24 = tmpy
            if w4 > w3:
                tmpw = w3; w3 = w4; w4 = tmpw
                tmpx = vx3; vx3 = vx4; vx4 = tmpx
                tmpy = vy3; vy3 = vy4; vy4 = tmpy
            if w5 > w3:
                tmpw = w3; w3 = w5; w5 = tmpw
                tmpx = vx3; vx3 = vx5; vx5 = tmpx
                tmpy = vy3; vy3 = vy5; vy5 = tmpy
            if w6 > w3:
                tmpw = w3; w3 = w6; w6 = tmpw
                tmpx = vx3; vx3 = vx6; vx6 = tmpx
                tmpy = vy3; vy3 = vy6; vy6 = tmpy
            if w7 > w3:
                tmpw = w3; w3 = w7; w7 = tmpw
                tmpx = vx3; vx3 = vx7; vx7 = tmpx
                tmpy = vy3; vy3 = vy7; vy7 = tmpy
            if w8 > w3:
                tmpw = w3; w3 = w8; w8 = tmpw
                tmpx = vx3; vx3 = vx8; vx8 = tmpx
                tmpy = vy3; vy3 = vy8; vy8 = tmpy
            if w9 > w3:
                tmpw = w3; w3 = w9; w9 = tmpw
                tmpx = vx3; vx3 = vx9; vx9 = tmpx
                tmpy = vy3; vy3 = vy9; vy9 = tmpy
            if w10 > w3:
                tmpw = w3; w3 = w10; w10 = tmpw
                tmpx = vx3; vx3 = vx10; vx10 = tmpx
                tmpy = vy3; vy3 = vy10; vy10 = tmpy
            if w11 > w3:
                tmpw = w3; w3 = w11; w11 = tmpw
                tmpx = vx3; vx3 = vx11; vx11 = tmpx
                tmpy = vy3; vy3 = vy11; vy11 = tmpy
            if w12 > w3:
                tmpw = w3; w3 = w12; w12 = tmpw
                tmpx = vx3; vx3 = vx12; vx12 = tmpx
                tmpy = vy3; vy3 = vy12; vy12 = tmpy
            if w13 > w3:
                tmpw = w3; w3 = w13; w13 = tmpw
                tmpx = vx3; vx3 = vx13; vx13 = tmpx
                tmpy = vy3; vy3 = vy13; vy13 = tmpy
            if w14 > w3:
                tmpw = w3; w3 = w14; w14 = tmpw
                tmpx = vx3; vx3 = vx14; vx14 = tmpx
                tmpy = vy3; vy3 = vy14; vy14 = tmpy
            if w15 > w3:
                tmpw = w3; w3 = w15; w15 = tmpw
                tmpx = vx3; vx3 = vx15; vx15 = tmpx
                tmpy = vy3; vy3 = vy15; vy15 = tmpy
            if w16 > w3:
                tmpw = w3; w3 = w16; w16 = tmpw
                tmpx = vx3; vx3 = vx16; vx16 = tmpx
                tmpy = vy3; vy3 = vy16; vy16 = tmpy
            if w17 > w3:
                tmpw = w3; w3 = w17; w17 = tmpw
                tmpx = vx3; vx3 = vx17; vx17 = tmpx
                tmpy = vy3; vy3 = vy17; vy17 = tmpy
            if w18 > w3:
                tmpw = w3; w3 = w18; w18 = tmpw
                tmpx = vx3; vx3 = vx18; vx18 = tmpx
                tmpy = vy3; vy3 = vy18; vy18 = tmpy
            if w19 > w3:
                tmpw = w3; w3 = w19; w19 = tmpw
                tmpx = vx3; vx3 = vx19; vx19 = tmpx
                tmpy = vy3; vy3 = vy19; vy19 = tmpy
            if w20 > w3:
                tmpw = w3; w3 = w20; w20 = tmpw
                tmpx = vx3; vx3 = vx20; vx20 = tmpx
                tmpy = vy3; vy3 = vy20; vy20 = tmpy
            if w21 > w3:
                tmpw = w3; w3 = w21; w21 = tmpw
                tmpx = vx3; vx3 = vx21; vx21 = tmpx
                tmpy = vy3; vy3 = vy21; vy21 = tmpy
            if w22 > w3:
                tmpw = w3; w3 = w22; w22 = tmpw
                tmpx = vx3; vx3 = vx22; vx22 = tmpx
                tmpy = vy3; vy3 = vy22; vy22 = tmpy
            if w23 > w3:
                tmpw = w3; w3 = w23; w23 = tmpw
                tmpx = vx3; vx3 = vx23; vx23 = tmpx
                tmpy = vy3; vy3 = vy23; vy23 = tmpy
            if w24 > w3:
                tmpw = w3; w3 = w24; w24 = tmpw
                tmpx = vx3; vx3 = vx24; vx24 = tmpx
                tmpy = vy3; vy3 = vy24; vy24 = tmpy
            if w5 > w4:
                tmpw = w4; w4 = w5; w5 = tmpw
                tmpx = vx4; vx4 = vx5; vx5 = tmpx
                tmpy = vy4; vy4 = vy5; vy5 = tmpy
            if w6 > w4:
                tmpw = w4; w4 = w6; w6 = tmpw
                tmpx = vx4; vx4 = vx6; vx6 = tmpx
                tmpy = vy4; vy4 = vy6; vy6 = tmpy
            if w7 > w4:
                tmpw = w4; w4 = w7; w7 = tmpw
                tmpx = vx4; vx4 = vx7; vx7 = tmpx
                tmpy = vy4; vy4 = vy7; vy7 = tmpy
            if w8 > w4:
                tmpw = w4; w4 = w8; w8 = tmpw
                tmpx = vx4; vx4 = vx8; vx8 = tmpx
                tmpy = vy4; vy4 = vy8; vy8 = tmpy
            if w9 > w4:
                tmpw = w4; w4 = w9; w9 = tmpw
                tmpx = vx4; vx4 = vx9; vx9 = tmpx
                tmpy = vy4; vy4 = vy9; vy9 = tmpy
            if w10 > w4:
                tmpw = w4; w4 = w10; w10 = tmpw
                tmpx = vx4; vx4 = vx10; vx10 = tmpx
                tmpy = vy4; vy4 = vy10; vy10 = tmpy
            if w11 > w4:
                tmpw = w4; w4 = w11; w11 = tmpw
                tmpx = vx4; vx4 = vx11; vx11 = tmpx
                tmpy = vy4; vy4 = vy11; vy11 = tmpy
            if w12 > w4:
                tmpw = w4; w4 = w12; w12 = tmpw
                tmpx = vx4; vx4 = vx12; vx12 = tmpx
                tmpy = vy4; vy4 = vy12; vy12 = tmpy
            if w13 > w4:
                tmpw = w4; w4 = w13; w13 = tmpw
                tmpx = vx4; vx4 = vx13; vx13 = tmpx
                tmpy = vy4; vy4 = vy13; vy13 = tmpy
            if w14 > w4:
                tmpw = w4; w4 = w14; w14 = tmpw
                tmpx = vx4; vx4 = vx14; vx14 = tmpx
                tmpy = vy4; vy4 = vy14; vy14 = tmpy
            if w15 > w4:
                tmpw = w4; w4 = w15; w15 = tmpw
                tmpx = vx4; vx4 = vx15; vx15 = tmpx
                tmpy = vy4; vy4 = vy15; vy15 = tmpy
            if w16 > w4:
                tmpw = w4; w4 = w16; w16 = tmpw
                tmpx = vx4; vx4 = vx16; vx16 = tmpx
                tmpy = vy4; vy4 = vy16; vy16 = tmpy
            if w17 > w4:
                tmpw = w4; w4 = w17; w17 = tmpw
                tmpx = vx4; vx4 = vx17; vx17 = tmpx
                tmpy = vy4; vy4 = vy17; vy17 = tmpy
            if w18 > w4:
                tmpw = w4; w4 = w18; w18 = tmpw
                tmpx = vx4; vx4 = vx18; vx18 = tmpx
                tmpy = vy4; vy4 = vy18; vy18 = tmpy
            if w19 > w4:
                tmpw = w4; w4 = w19; w19 = tmpw
                tmpx = vx4; vx4 = vx19; vx19 = tmpx
                tmpy = vy4; vy4 = vy19; vy19 = tmpy
            if w20 > w4:
                tmpw = w4; w4 = w20; w20 = tmpw
                tmpx = vx4; vx4 = vx20; vx20 = tmpx
                tmpy = vy4; vy4 = vy20; vy20 = tmpy
            if w21 > w4:
                tmpw = w4; w4 = w21; w21 = tmpw
                tmpx = vx4; vx4 = vx21; vx21 = tmpx
                tmpy = vy4; vy4 = vy21; vy21 = tmpy
            if w22 > w4:
                tmpw = w4; w4 = w22; w22 = tmpw
                tmpx = vx4; vx4 = vx22; vx22 = tmpx
                tmpy = vy4; vy4 = vy22; vy22 = tmpy
            if w23 > w4:
                tmpw = w4; w4 = w23; w23 = tmpw
                tmpx = vx4; vx4 = vx23; vx23 = tmpx
                tmpy = vy4; vy4 = vy23; vy23 = tmpy
            if w24 > w4:
                tmpw = w4; w4 = w24; w24 = tmpw
                tmpx = vx4; vx4 = vx24; vx24 = tmpx
                tmpy = vy4; vy4 = vy24; vy24 = tmpy
            if w6 > w5:
                tmpw = w5; w5 = w6; w6 = tmpw
                tmpx = vx5; vx5 = vx6; vx6 = tmpx
                tmpy = vy5; vy5 = vy6; vy6 = tmpy
            if w7 > w5:
                tmpw = w5; w5 = w7; w7 = tmpw
                tmpx = vx5; vx5 = vx7; vx7 = tmpx
                tmpy = vy5; vy5 = vy7; vy7 = tmpy
            if w8 > w5:
                tmpw = w5; w5 = w8; w8 = tmpw
                tmpx = vx5; vx5 = vx8; vx8 = tmpx
                tmpy = vy5; vy5 = vy8; vy8 = tmpy
            if w9 > w5:
                tmpw = w5; w5 = w9; w9 = tmpw
                tmpx = vx5; vx5 = vx9; vx9 = tmpx
                tmpy = vy5; vy5 = vy9; vy9 = tmpy
            if w10 > w5:
                tmpw = w5; w5 = w10; w10 = tmpw
                tmpx = vx5; vx5 = vx10; vx10 = tmpx
                tmpy = vy5; vy5 = vy10; vy10 = tmpy
            if w11 > w5:
                tmpw = w5; w5 = w11; w11 = tmpw
                tmpx = vx5; vx5 = vx11; vx11 = tmpx
                tmpy = vy5; vy5 = vy11; vy11 = tmpy
            if w12 > w5:
                tmpw = w5; w5 = w12; w12 = tmpw
                tmpx = vx5; vx5 = vx12; vx12 = tmpx
                tmpy = vy5; vy5 = vy12; vy12 = tmpy
            if w13 > w5:
                tmpw = w5; w5 = w13; w13 = tmpw
                tmpx = vx5; vx5 = vx13; vx13 = tmpx
                tmpy = vy5; vy5 = vy13; vy13 = tmpy
            if w14 > w5:
                tmpw = w5; w5 = w14; w14 = tmpw
                tmpx = vx5; vx5 = vx14; vx14 = tmpx
                tmpy = vy5; vy5 = vy14; vy14 = tmpy
            if w15 > w5:
                tmpw = w5; w5 = w15; w15 = tmpw
                tmpx = vx5; vx5 = vx15; vx15 = tmpx
                tmpy = vy5; vy5 = vy15; vy15 = tmpy
            if w16 > w5:
                tmpw = w5; w5 = w16; w16 = tmpw
                tmpx = vx5; vx5 = vx16; vx16 = tmpx
                tmpy = vy5; vy5 = vy16; vy16 = tmpy
            if w17 > w5:
                tmpw = w5; w5 = w17; w17 = tmpw
                tmpx = vx5; vx5 = vx17; vx17 = tmpx
                tmpy = vy5; vy5 = vy17; vy17 = tmpy
            if w18 > w5:
                tmpw = w5; w5 = w18; w18 = tmpw
                tmpx = vx5; vx5 = vx18; vx18 = tmpx
                tmpy = vy5; vy5 = vy18; vy18 = tmpy
            if w19 > w5:
                tmpw = w5; w5 = w19; w19 = tmpw
                tmpx = vx5; vx5 = vx19; vx19 = tmpx
                tmpy = vy5; vy5 = vy19; vy19 = tmpy
            if w20 > w5:
                tmpw = w5; w5 = w20; w20 = tmpw
                tmpx = vx5; vx5 = vx20; vx20 = tmpx
                tmpy = vy5; vy5 = vy20; vy20 = tmpy
            if w21 > w5:
                tmpw = w5; w5 = w21; w21 = tmpw
                tmpx = vx5; vx5 = vx21; vx21 = tmpx
                tmpy = vy5; vy5 = vy21; vy21 = tmpy
            if w22 > w5:
                tmpw = w5; w5 = w22; w22 = tmpw
                tmpx = vx5; vx5 = vx22; vx22 = tmpx
                tmpy = vy5; vy5 = vy22; vy22 = tmpy
            if w23 > w5:
                tmpw = w5; w5 = w23; w23 = tmpw
                tmpx = vx5; vx5 = vx23; vx23 = tmpx
                tmpy = vy5; vy5 = vy23; vy23 = tmpy
            if w24 > w5:
                tmpw = w5; w5 = w24; w24 = tmpw
                tmpx = vx5; vx5 = vx24; vx24 = tmpx
                tmpy = vy5; vy5 = vy24; vy24 = tmpy
            if w7 > w6:
                tmpw = w6; w6 = w7; w7 = tmpw
                tmpx = vx6; vx6 = vx7; vx7 = tmpx
                tmpy = vy6; vy6 = vy7; vy7 = tmpy
            if w8 > w6:
                tmpw = w6; w6 = w8; w8 = tmpw
                tmpx = vx6; vx6 = vx8; vx8 = tmpx
                tmpy = vy6; vy6 = vy8; vy8 = tmpy
            if w9 > w6:
                tmpw = w6; w6 = w9; w9 = tmpw
                tmpx = vx6; vx6 = vx9; vx9 = tmpx
                tmpy = vy6; vy6 = vy9; vy9 = tmpy
            if w10 > w6:
                tmpw = w6; w6 = w10; w10 = tmpw
                tmpx = vx6; vx6 = vx10; vx10 = tmpx
                tmpy = vy6; vy6 = vy10; vy10 = tmpy
            if w11 > w6:
                tmpw = w6; w6 = w11; w11 = tmpw
                tmpx = vx6; vx6 = vx11; vx11 = tmpx
                tmpy = vy6; vy6 = vy11; vy11 = tmpy
            if w12 > w6:
                tmpw = w6; w6 = w12; w12 = tmpw
                tmpx = vx6; vx6 = vx12; vx12 = tmpx
                tmpy = vy6; vy6 = vy12; vy12 = tmpy
            if w13 > w6:
                tmpw = w6; w6 = w13; w13 = tmpw
                tmpx = vx6; vx6 = vx13; vx13 = tmpx
                tmpy = vy6; vy6 = vy13; vy13 = tmpy
            if w14 > w6:
                tmpw = w6; w6 = w14; w14 = tmpw
                tmpx = vx6; vx6 = vx14; vx14 = tmpx
                tmpy = vy6; vy6 = vy14; vy14 = tmpy
            if w15 > w6:
                tmpw = w6; w6 = w15; w15 = tmpw
                tmpx = vx6; vx6 = vx15; vx15 = tmpx
                tmpy = vy6; vy6 = vy15; vy15 = tmpy
            if w16 > w6:
                tmpw = w6; w6 = w16; w16 = tmpw
                tmpx = vx6; vx6 = vx16; vx16 = tmpx
                tmpy = vy6; vy6 = vy16; vy16 = tmpy
            if w17 > w6:
                tmpw = w6; w6 = w17; w17 = tmpw
                tmpx = vx6; vx6 = vx17; vx17 = tmpx
                tmpy = vy6; vy6 = vy17; vy17 = tmpy
            if w18 > w6:
                tmpw = w6; w6 = w18; w18 = tmpw
                tmpx = vx6; vx6 = vx18; vx18 = tmpx
                tmpy = vy6; vy6 = vy18; vy18 = tmpy
            if w19 > w6:
                tmpw = w6; w6 = w19; w19 = tmpw
                tmpx = vx6; vx6 = vx19; vx19 = tmpx
                tmpy = vy6; vy6 = vy19; vy19 = tmpy
            if w20 > w6:
                tmpw = w6; w6 = w20; w20 = tmpw
                tmpx = vx6; vx6 = vx20; vx20 = tmpx
                tmpy = vy6; vy6 = vy20; vy20 = tmpy
            if w21 > w6:
                tmpw = w6; w6 = w21; w21 = tmpw
                tmpx = vx6; vx6 = vx21; vx21 = tmpx
                tmpy = vy6; vy6 = vy21; vy21 = tmpy
            if w22 > w6:
                tmpw = w6; w6 = w22; w22 = tmpw
                tmpx = vx6; vx6 = vx22; vx22 = tmpx
                tmpy = vy6; vy6 = vy22; vy22 = tmpy
            if w23 > w6:
                tmpw = w6; w6 = w23; w23 = tmpw
                tmpx = vx6; vx6 = vx23; vx23 = tmpx
                tmpy = vy6; vy6 = vy23; vy23 = tmpy
            if w24 > w6:
                tmpw = w6; w6 = w24; w24 = tmpw
                tmpx = vx6; vx6 = vx24; vx24 = tmpx
                tmpy = vy6; vy6 = vy24; vy24 = tmpy
            if w8 > w7:
                tmpw = w7; w7 = w8; w8 = tmpw
                tmpx = vx7; vx7 = vx8; vx8 = tmpx
                tmpy = vy7; vy7 = vy8; vy8 = tmpy
            if w9 > w7:
                tmpw = w7; w7 = w9; w9 = tmpw
                tmpx = vx7; vx7 = vx9; vx9 = tmpx
                tmpy = vy7; vy7 = vy9; vy9 = tmpy
            if w10 > w7:
                tmpw = w7; w7 = w10; w10 = tmpw
                tmpx = vx7; vx7 = vx10; vx10 = tmpx
                tmpy = vy7; vy7 = vy10; vy10 = tmpy
            if w11 > w7:
                tmpw = w7; w7 = w11; w11 = tmpw
                tmpx = vx7; vx7 = vx11; vx11 = tmpx
                tmpy = vy7; vy7 = vy11; vy11 = tmpy
            if w12 > w7:
                tmpw = w7; w7 = w12; w12 = tmpw
                tmpx = vx7; vx7 = vx12; vx12 = tmpx
                tmpy = vy7; vy7 = vy12; vy12 = tmpy
            if w13 > w7:
                tmpw = w7; w7 = w13; w13 = tmpw
                tmpx = vx7; vx7 = vx13; vx13 = tmpx
                tmpy = vy7; vy7 = vy13; vy13 = tmpy
            if w14 > w7:
                tmpw = w7; w7 = w14; w14 = tmpw
                tmpx = vx7; vx7 = vx14; vx14 = tmpx
                tmpy = vy7; vy7 = vy14; vy14 = tmpy
            if w15 > w7:
                tmpw = w7; w7 = w15; w15 = tmpw
                tmpx = vx7; vx7 = vx15; vx15 = tmpx
                tmpy = vy7; vy7 = vy15; vy15 = tmpy
            if w16 > w7:
                tmpw = w7; w7 = w16; w16 = tmpw
                tmpx = vx7; vx7 = vx16; vx16 = tmpx
                tmpy = vy7; vy7 = vy16; vy16 = tmpy
            if w17 > w7:
                tmpw = w7; w7 = w17; w17 = tmpw
                tmpx = vx7; vx7 = vx17; vx17 = tmpx
                tmpy = vy7; vy7 = vy17; vy17 = tmpy
            if w18 > w7:
                tmpw = w7; w7 = w18; w18 = tmpw
                tmpx = vx7; vx7 = vx18; vx18 = tmpx
                tmpy = vy7; vy7 = vy18; vy18 = tmpy
            if w19 > w7:
                tmpw = w7; w7 = w19; w19 = tmpw
                tmpx = vx7; vx7 = vx19; vx19 = tmpx
                tmpy = vy7; vy7 = vy19; vy19 = tmpy
            if w20 > w7:
                tmpw = w7; w7 = w20; w20 = tmpw
                tmpx = vx7; vx7 = vx20; vx20 = tmpx
                tmpy = vy7; vy7 = vy20; vy20 = tmpy
            if w21 > w7:
                tmpw = w7; w7 = w21; w21 = tmpw
                tmpx = vx7; vx7 = vx21; vx21 = tmpx
                tmpy = vy7; vy7 = vy21; vy21 = tmpy
            if w22 > w7:
                tmpw = w7; w7 = w22; w22 = tmpw
                tmpx = vx7; vx7 = vx22; vx22 = tmpx
                tmpy = vy7; vy7 = vy22; vy22 = tmpy
            if w23 > w7:
                tmpw = w7; w7 = w23; w23 = tmpw
                tmpx = vx7; vx7 = vx23; vx23 = tmpx
                tmpy = vy7; vy7 = vy23; vy23 = tmpy
            if w24 > w7:
                tmpw = w7; w7 = w24; w24 = tmpw
                tmpx = vx7; vx7 = vx24; vx24 = tmpx
                tmpy = vy7; vy7 = vy24; vy24 = tmpy
            if w9 > w8:
                tmpw = w8; w8 = w9; w9 = tmpw
                tmpx = vx8; vx8 = vx9; vx9 = tmpx
                tmpy = vy8; vy8 = vy9; vy9 = tmpy
            if w10 > w8:
                tmpw = w8; w8 = w10; w10 = tmpw
                tmpx = vx8; vx8 = vx10; vx10 = tmpx
                tmpy = vy8; vy8 = vy10; vy10 = tmpy
            if w11 > w8:
                tmpw = w8; w8 = w11; w11 = tmpw
                tmpx = vx8; vx8 = vx11; vx11 = tmpx
                tmpy = vy8; vy8 = vy11; vy11 = tmpy
            if w12 > w8:
                tmpw = w8; w8 = w12; w12 = tmpw
                tmpx = vx8; vx8 = vx12; vx12 = tmpx
                tmpy = vy8; vy8 = vy12; vy12 = tmpy
            if w13 > w8:
                tmpw = w8; w8 = w13; w13 = tmpw
                tmpx = vx8; vx8 = vx13; vx13 = tmpx
                tmpy = vy8; vy8 = vy13; vy13 = tmpy
            if w14 > w8:
                tmpw = w8; w8 = w14; w14 = tmpw
                tmpx = vx8; vx8 = vx14; vx14 = tmpx
                tmpy = vy8; vy8 = vy14; vy14 = tmpy
            if w15 > w8:
                tmpw = w8; w8 = w15; w15 = tmpw
                tmpx = vx8; vx8 = vx15; vx15 = tmpx
                tmpy = vy8; vy8 = vy15; vy15 = tmpy
            if w16 > w8:
                tmpw = w8; w8 = w16; w16 = tmpw
                tmpx = vx8; vx8 = vx16; vx16 = tmpx
                tmpy = vy8; vy8 = vy16; vy16 = tmpy
            if w17 > w8:
                tmpw = w8; w8 = w17; w17 = tmpw
                tmpx = vx8; vx8 = vx17; vx17 = tmpx
                tmpy = vy8; vy8 = vy17; vy17 = tmpy
            if w18 > w8:
                tmpw = w8; w8 = w18; w18 = tmpw
                tmpx = vx8; vx8 = vx18; vx18 = tmpx
                tmpy = vy8; vy8 = vy18; vy18 = tmpy
            if w19 > w8:
                tmpw = w8; w8 = w19; w19 = tmpw
                tmpx = vx8; vx8 = vx19; vx19 = tmpx
                tmpy = vy8; vy8 = vy19; vy19 = tmpy
            if w20 > w8:
                tmpw = w8; w8 = w20; w20 = tmpw
                tmpx = vx8; vx8 = vx20; vx20 = tmpx
                tmpy = vy8; vy8 = vy20; vy20 = tmpy
            if w21 > w8:
                tmpw = w8; w8 = w21; w21 = tmpw
                tmpx = vx8; vx8 = vx21; vx21 = tmpx
                tmpy = vy8; vy8 = vy21; vy21 = tmpy
            if w22 > w8:
                tmpw = w8; w8 = w22; w22 = tmpw
                tmpx = vx8; vx8 = vx22; vx22 = tmpx
                tmpy = vy8; vy8 = vy22; vy22 = tmpy
            if w23 > w8:
                tmpw = w8; w8 = w23; w23 = tmpw
                tmpx = vx8; vx8 = vx23; vx23 = tmpx
                tmpy = vy8; vy8 = vy23; vy23 = tmpy
            if w24 > w8:
                tmpw = w8; w8 = w24; w24 = tmpw
                tmpx = vx8; vx8 = vx24; vx24 = tmpx
                tmpy = vy8; vy8 = vy24; vy24 = tmpy
            if w10 > w9:
                tmpw = w9; w9 = w10; w10 = tmpw
                tmpx = vx9; vx9 = vx10; vx10 = tmpx
                tmpy = vy9; vy9 = vy10; vy10 = tmpy
            if w11 > w9:
                tmpw = w9; w9 = w11; w11 = tmpw
                tmpx = vx9; vx9 = vx11; vx11 = tmpx
                tmpy = vy9; vy9 = vy11; vy11 = tmpy
            if w12 > w9:
                tmpw = w9; w9 = w12; w12 = tmpw
                tmpx = vx9; vx9 = vx12; vx12 = tmpx
                tmpy = vy9; vy9 = vy12; vy12 = tmpy
            if w13 > w9:
                tmpw = w9; w9 = w13; w13 = tmpw
                tmpx = vx9; vx9 = vx13; vx13 = tmpx
                tmpy = vy9; vy9 = vy13; vy13 = tmpy
            if w14 > w9:
                tmpw = w9; w9 = w14; w14 = tmpw
                tmpx = vx9; vx9 = vx14; vx14 = tmpx
                tmpy = vy9; vy9 = vy14; vy14 = tmpy
            if w15 > w9:
                tmpw = w9; w9 = w15; w15 = tmpw
                tmpx = vx9; vx9 = vx15; vx15 = tmpx
                tmpy = vy9; vy9 = vy15; vy15 = tmpy
            if w16 > w9:
                tmpw = w9; w9 = w16; w16 = tmpw
                tmpx = vx9; vx9 = vx16; vx16 = tmpx
                tmpy = vy9; vy9 = vy16; vy16 = tmpy
            if w17 > w9:
                tmpw = w9; w9 = w17; w17 = tmpw
                tmpx = vx9; vx9 = vx17; vx17 = tmpx
                tmpy = vy9; vy9 = vy17; vy17 = tmpy
            if w18 > w9:
                tmpw = w9; w9 = w18; w18 = tmpw
                tmpx = vx9; vx9 = vx18; vx18 = tmpx
                tmpy = vy9; vy9 = vy18; vy18 = tmpy
            if w19 > w9:
                tmpw = w9; w9 = w19; w19 = tmpw
                tmpx = vx9; vx9 = vx19; vx19 = tmpx
                tmpy = vy9; vy9 = vy19; vy19 = tmpy
            if w20 > w9:
                tmpw = w9; w9 = w20; w20 = tmpw
                tmpx = vx9; vx9 = vx20; vx20 = tmpx
                tmpy = vy9; vy9 = vy20; vy20 = tmpy
            if w21 > w9:
                tmpw = w9; w9 = w21; w21 = tmpw
                tmpx = vx9; vx9 = vx21; vx21 = tmpx
                tmpy = vy9; vy9 = vy21; vy21 = tmpy
            if w22 > w9:
                tmpw = w9; w9 = w22; w22 = tmpw
                tmpx = vx9; vx9 = vx22; vx22 = tmpx
                tmpy = vy9; vy9 = vy22; vy22 = tmpy
            if w23 > w9:
                tmpw = w9; w9 = w23; w23 = tmpw
                tmpx = vx9; vx9 = vx23; vx23 = tmpx
                tmpy = vy9; vy9 = vy23; vy23 = tmpy
            if w24 > w9:
                tmpw = w9; w9 = w24; w24 = tmpw
                tmpx = vx9; vx9 = vx24; vx24 = tmpx
                tmpy = vy9; vy9 = vy24; vy24 = tmpy
            if w11 > w10:
                tmpw = w10; w10 = w11; w11 = tmpw
                tmpx = vx10; vx10 = vx11; vx11 = tmpx
                tmpy = vy10; vy10 = vy11; vy11 = tmpy
            if w12 > w10:
                tmpw = w10; w10 = w12; w12 = tmpw
                tmpx = vx10; vx10 = vx12; vx12 = tmpx
                tmpy = vy10; vy10 = vy12; vy12 = tmpy
            if w13 > w10:
                tmpw = w10; w10 = w13; w13 = tmpw
                tmpx = vx10; vx10 = vx13; vx13 = tmpx
                tmpy = vy10; vy10 = vy13; vy13 = tmpy
            if w14 > w10:
                tmpw = w10; w10 = w14; w14 = tmpw
                tmpx = vx10; vx10 = vx14; vx14 = tmpx
                tmpy = vy10; vy10 = vy14; vy14 = tmpy
            if w15 > w10:
                tmpw = w10; w10 = w15; w15 = tmpw
                tmpx = vx10; vx10 = vx15; vx15 = tmpx
                tmpy = vy10; vy10 = vy15; vy15 = tmpy
            if w16 > w10:
                tmpw = w10; w10 = w16; w16 = tmpw
                tmpx = vx10; vx10 = vx16; vx16 = tmpx
                tmpy = vy10; vy10 = vy16; vy16 = tmpy
            if w17 > w10:
                tmpw = w10; w10 = w17; w17 = tmpw
                tmpx = vx10; vx10 = vx17; vx17 = tmpx
                tmpy = vy10; vy10 = vy17; vy17 = tmpy
            if w18 > w10:
                tmpw = w10; w10 = w18; w18 = tmpw
                tmpx = vx10; vx10 = vx18; vx18 = tmpx
                tmpy = vy10; vy10 = vy18; vy18 = tmpy
            if w19 > w10:
                tmpw = w10; w10 = w19; w19 = tmpw
                tmpx = vx10; vx10 = vx19; vx19 = tmpx
                tmpy = vy10; vy10 = vy19; vy19 = tmpy
            if w20 > w10:
                tmpw = w10; w10 = w20; w20 = tmpw
                tmpx = vx10; vx10 = vx20; vx20 = tmpx
                tmpy = vy10; vy10 = vy20; vy20 = tmpy
            if w21 > w10:
                tmpw = w10; w10 = w21; w21 = tmpw
                tmpx = vx10; vx10 = vx21; vx21 = tmpx
                tmpy = vy10; vy10 = vy21; vy21 = tmpy
            if w22 > w10:
                tmpw = w10; w10 = w22; w22 = tmpw
                tmpx = vx10; vx10 = vx22; vx22 = tmpx
                tmpy = vy10; vy10 = vy22; vy22 = tmpy
            if w23 > w10:
                tmpw = w10; w10 = w23; w23 = tmpw
                tmpx = vx10; vx10 = vx23; vx23 = tmpx
                tmpy = vy10; vy10 = vy23; vy23 = tmpy
            if w24 > w10:
                tmpw = w10; w10 = w24; w24 = tmpw
                tmpx = vx10; vx10 = vx24; vx24 = tmpx
                tmpy = vy10; vy10 = vy24; vy24 = tmpy
            if w12 > w11:
                tmpw = w11; w11 = w12; w12 = tmpw
                tmpx = vx11; vx11 = vx12; vx12 = tmpx
                tmpy = vy11; vy11 = vy12; vy12 = tmpy
            if w13 > w11:
                tmpw = w11; w11 = w13; w13 = tmpw
                tmpx = vx11; vx11 = vx13; vx13 = tmpx
                tmpy = vy11; vy11 = vy13; vy13 = tmpy
            if w14 > w11:
                tmpw = w11; w11 = w14; w14 = tmpw
                tmpx = vx11; vx11 = vx14; vx14 = tmpx
                tmpy = vy11; vy11 = vy14; vy14 = tmpy
            if w15 > w11:
                tmpw = w11; w11 = w15; w15 = tmpw
                tmpx = vx11; vx11 = vx15; vx15 = tmpx
                tmpy = vy11; vy11 = vy15; vy15 = tmpy
            if w16 > w11:
                tmpw = w11; w11 = w16; w16 = tmpw
                tmpx = vx11; vx11 = vx16; vx16 = tmpx
                tmpy = vy11; vy11 = vy16; vy16 = tmpy
            if w17 > w11:
                tmpw = w11; w11 = w17; w17 = tmpw
                tmpx = vx11; vx11 = vx17; vx17 = tmpx
                tmpy = vy11; vy11 = vy17; vy17 = tmpy
            if w18 > w11:
                tmpw = w11; w11 = w18; w18 = tmpw
                tmpx = vx11; vx11 = vx18; vx18 = tmpx
                tmpy = vy11; vy11 = vy18; vy18 = tmpy
            if w19 > w11:
                tmpw = w11; w11 = w19; w19 = tmpw
                tmpx = vx11; vx11 = vx19; vx19 = tmpx
                tmpy = vy11; vy11 = vy19; vy19 = tmpy
            if w20 > w11:
                tmpw = w11; w11 = w20; w20 = tmpw
                tmpx = vx11; vx11 = vx20; vx20 = tmpx
                tmpy = vy11; vy11 = vy20; vy20 = tmpy
            if w21 > w11:
                tmpw = w11; w11 = w21; w21 = tmpw
                tmpx = vx11; vx11 = vx21; vx21 = tmpx
                tmpy = vy11; vy11 = vy21; vy21 = tmpy
            if w22 > w11:
                tmpw = w11; w11 = w22; w22 = tmpw
                tmpx = vx11; vx11 = vx22; vx22 = tmpx
                tmpy = vy11; vy11 = vy22; vy22 = tmpy
            if w23 > w11:
                tmpw = w11; w11 = w23; w23 = tmpw
                tmpx = vx11; vx11 = vx23; vx23 = tmpx
                tmpy = vy11; vy11 = vy23; vy23 = tmpy
            if w24 > w11:
                tmpw = w11; w11 = w24; w24 = tmpw
                tmpx = vx11; vx11 = vx24; vx24 = tmpx
                tmpy = vy11; vy11 = vy24; vy24 = tmpy
            if w13 > w12:
                tmpw = w12; w12 = w13; w13 = tmpw
                tmpx = vx12; vx12 = vx13; vx13 = tmpx
                tmpy = vy12; vy12 = vy13; vy13 = tmpy
            if w14 > w12:
                tmpw = w12; w12 = w14; w14 = tmpw
                tmpx = vx12; vx12 = vx14; vx14 = tmpx
                tmpy = vy12; vy12 = vy14; vy14 = tmpy
            if w15 > w12:
                tmpw = w12; w12 = w15; w15 = tmpw
                tmpx = vx12; vx12 = vx15; vx15 = tmpx
                tmpy = vy12; vy12 = vy15; vy15 = tmpy
            if w16 > w12:
                tmpw = w12; w12 = w16; w16 = tmpw
                tmpx = vx12; vx12 = vx16; vx16 = tmpx
                tmpy = vy12; vy12 = vy16; vy16 = tmpy
            if w17 > w12:
                tmpw = w12; w12 = w17; w17 = tmpw
                tmpx = vx12; vx12 = vx17; vx17 = tmpx
                tmpy = vy12; vy12 = vy17; vy17 = tmpy
            if w18 > w12:
                tmpw = w12; w12 = w18; w18 = tmpw
                tmpx = vx12; vx12 = vx18; vx18 = tmpx
                tmpy = vy12; vy12 = vy18; vy18 = tmpy
            if w19 > w12:
                tmpw = w12; w12 = w19; w19 = tmpw
                tmpx = vx12; vx12 = vx19; vx19 = tmpx
                tmpy = vy12; vy12 = vy19; vy19 = tmpy
            if w20 > w12:
                tmpw = w12; w12 = w20; w20 = tmpw
                tmpx = vx12; vx12 = vx20; vx20 = tmpx
                tmpy = vy12; vy12 = vy20; vy20 = tmpy
            if w21 > w12:
                tmpw = w12; w12 = w21; w21 = tmpw
                tmpx = vx12; vx12 = vx21; vx21 = tmpx
                tmpy = vy12; vy12 = vy21; vy21 = tmpy
            if w22 > w12:
                tmpw = w12; w12 = w22; w22 = tmpw
                tmpx = vx12; vx12 = vx22; vx22 = tmpx
                tmpy = vy12; vy12 = vy22; vy22 = tmpy
            if w23 > w12:
                tmpw = w12; w12 = w23; w23 = tmpw
                tmpx = vx12; vx12 = vx23; vx23 = tmpx
                tmpy = vy12; vy12 = vy23; vy23 = tmpy
            if w24 > w12:
                tmpw = w12; w12 = w24; w24 = tmpw
                tmpx = vx12; vx12 = vx24; vx24 = tmpx
                tmpy = vy12; vy12 = vy24; vy24 = tmpy
            if w14 > w13:
                tmpw = w13; w13 = w14; w14 = tmpw
                tmpx = vx13; vx13 = vx14; vx14 = tmpx
                tmpy = vy13; vy13 = vy14; vy14 = tmpy
            if w15 > w13:
                tmpw = w13; w13 = w15; w15 = tmpw
                tmpx = vx13; vx13 = vx15; vx15 = tmpx
                tmpy = vy13; vy13 = vy15; vy15 = tmpy
            if w16 > w13:
                tmpw = w13; w13 = w16; w16 = tmpw
                tmpx = vx13; vx13 = vx16; vx16 = tmpx
                tmpy = vy13; vy13 = vy16; vy16 = tmpy
            if w17 > w13:
                tmpw = w13; w13 = w17; w17 = tmpw
                tmpx = vx13; vx13 = vx17; vx17 = tmpx
                tmpy = vy13; vy13 = vy17; vy17 = tmpy
            if w18 > w13:
                tmpw = w13; w13 = w18; w18 = tmpw
                tmpx = vx13; vx13 = vx18; vx18 = tmpx
                tmpy = vy13; vy13 = vy18; vy18 = tmpy
            if w19 > w13:
                tmpw = w13; w13 = w19; w19 = tmpw
                tmpx = vx13; vx13 = vx19; vx19 = tmpx
                tmpy = vy13; vy13 = vy19; vy19 = tmpy
            if w20 > w13:
                tmpw = w13; w13 = w20; w20 = tmpw
                tmpx = vx13; vx13 = vx20; vx20 = tmpx
                tmpy = vy13; vy13 = vy20; vy20 = tmpy
            if w21 > w13:
                tmpw = w13; w13 = w21; w21 = tmpw
                tmpx = vx13; vx13 = vx21; vx21 = tmpx
                tmpy = vy13; vy13 = vy21; vy21 = tmpy
            if w22 > w13:
                tmpw = w13; w13 = w22; w22 = tmpw
                tmpx = vx13; vx13 = vx22; vx22 = tmpx
                tmpy = vy13; vy13 = vy22; vy22 = tmpy
            if w23 > w13:
                tmpw = w13; w13 = w23; w23 = tmpw
                tmpx = vx13; vx13 = vx23; vx23 = tmpx
                tmpy = vy13; vy13 = vy23; vy23 = tmpy
            if w24 > w13:
                tmpw = w13; w13 = w24; w24 = tmpw
                tmpx = vx13; vx13 = vx24; vx24 = tmpx
                tmpy = vy13; vy13 = vy24; vy24 = tmpy
            if w15 > w14:
                tmpw = w14; w14 = w15; w15 = tmpw
                tmpx = vx14; vx14 = vx15; vx15 = tmpx
                tmpy = vy14; vy14 = vy15; vy15 = tmpy
            if w16 > w14:
                tmpw = w14; w14 = w16; w16 = tmpw
                tmpx = vx14; vx14 = vx16; vx16 = tmpx
                tmpy = vy14; vy14 = vy16; vy16 = tmpy
            if w17 > w14:
                tmpw = w14; w14 = w17; w17 = tmpw
                tmpx = vx14; vx14 = vx17; vx17 = tmpx
                tmpy = vy14; vy14 = vy17; vy17 = tmpy
            if w18 > w14:
                tmpw = w14; w14 = w18; w18 = tmpw
                tmpx = vx14; vx14 = vx18; vx18 = tmpx
                tmpy = vy14; vy14 = vy18; vy18 = tmpy
            if w19 > w14:
                tmpw = w14; w14 = w19; w19 = tmpw
                tmpx = vx14; vx14 = vx19; vx19 = tmpx
                tmpy = vy14; vy14 = vy19; vy19 = tmpy
            if w20 > w14:
                tmpw = w14; w14 = w20; w20 = tmpw
                tmpx = vx14; vx14 = vx20; vx20 = tmpx
                tmpy = vy14; vy14 = vy20; vy20 = tmpy
            if w21 > w14:
                tmpw = w14; w14 = w21; w21 = tmpw
                tmpx = vx14; vx14 = vx21; vx21 = tmpx
                tmpy = vy14; vy14 = vy21; vy21 = tmpy
            if w22 > w14:
                tmpw = w14; w14 = w22; w22 = tmpw
                tmpx = vx14; vx14 = vx22; vx22 = tmpx
                tmpy = vy14; vy14 = vy22; vy22 = tmpy
            if w23 > w14:
                tmpw = w14; w14 = w23; w23 = tmpw
                tmpx = vx14; vx14 = vx23; vx23 = tmpx
                tmpy = vy14; vy14 = vy23; vy23 = tmpy
            if w24 > w14:
                tmpw = w14; w14 = w24; w24 = tmpw
                tmpx = vx14; vx14 = vx24; vx24 = tmpx
                tmpy = vy14; vy14 = vy24; vy24 = tmpy
            if w16 > w15:
                tmpw = w15; w15 = w16; w16 = tmpw
                tmpx = vx15; vx15 = vx16; vx16 = tmpx
                tmpy = vy15; vy15 = vy16; vy16 = tmpy
            if w17 > w15:
                tmpw = w15; w15 = w17; w17 = tmpw
                tmpx = vx15; vx15 = vx17; vx17 = tmpx
                tmpy = vy15; vy15 = vy17; vy17 = tmpy
            if w18 > w15:
                tmpw = w15; w15 = w18; w18 = tmpw
                tmpx = vx15; vx15 = vx18; vx18 = tmpx
                tmpy = vy15; vy15 = vy18; vy18 = tmpy
            if w19 > w15:
                tmpw = w15; w15 = w19; w19 = tmpw
                tmpx = vx15; vx15 = vx19; vx19 = tmpx
                tmpy = vy15; vy15 = vy19; vy19 = tmpy
            if w20 > w15:
                tmpw = w15; w15 = w20; w20 = tmpw
                tmpx = vx15; vx15 = vx20; vx20 = tmpx
                tmpy = vy15; vy15 = vy20; vy20 = tmpy
            if w21 > w15:
                tmpw = w15; w15 = w21; w21 = tmpw
                tmpx = vx15; vx15 = vx21; vx21 = tmpx
                tmpy = vy15; vy15 = vy21; vy21 = tmpy
            if w22 > w15:
                tmpw = w15; w15 = w22; w22 = tmpw
                tmpx = vx15; vx15 = vx22; vx22 = tmpx
                tmpy = vy15; vy15 = vy22; vy22 = tmpy
            if w23 > w15:
                tmpw = w15; w15 = w23; w23 = tmpw
                tmpx = vx15; vx15 = vx23; vx23 = tmpx
                tmpy = vy15; vy15 = vy23; vy23 = tmpy
            if w24 > w15:
                tmpw = w15; w15 = w24; w24 = tmpw
                tmpx = vx15; vx15 = vx24; vx24 = tmpx
                tmpy = vy15; vy15 = vy24; vy24 = tmpy
            if w17 > w16:
                tmpw = w16; w16 = w17; w17 = tmpw
                tmpx = vx16; vx16 = vx17; vx17 = tmpx
                tmpy = vy16; vy16 = vy17; vy17 = tmpy
            if w18 > w16:
                tmpw = w16; w16 = w18; w18 = tmpw
                tmpx = vx16; vx16 = vx18; vx18 = tmpx
                tmpy = vy16; vy16 = vy18; vy18 = tmpy
            if w19 > w16:
                tmpw = w16; w16 = w19; w19 = tmpw
                tmpx = vx16; vx16 = vx19; vx19 = tmpx
                tmpy = vy16; vy16 = vy19; vy19 = tmpy
            if w20 > w16:
                tmpw = w16; w16 = w20; w20 = tmpw
                tmpx = vx16; vx16 = vx20; vx20 = tmpx
                tmpy = vy16; vy16 = vy20; vy20 = tmpy
            if w21 > w16:
                tmpw = w16; w16 = w21; w21 = tmpw
                tmpx = vx16; vx16 = vx21; vx21 = tmpx
                tmpy = vy16; vy16 = vy21; vy21 = tmpy
            if w22 > w16:
                tmpw = w16; w16 = w22; w22 = tmpw
                tmpx = vx16; vx16 = vx22; vx22 = tmpx
                tmpy = vy16; vy16 = vy22; vy22 = tmpy
            if w23 > w16:
                tmpw = w16; w16 = w23; w23 = tmpw
                tmpx = vx16; vx16 = vx23; vx23 = tmpx
                tmpy = vy16; vy16 = vy23; vy23 = tmpy
            if w24 > w16:
                tmpw = w16; w16 = w24; w24 = tmpw
                tmpx = vx16; vx16 = vx24; vx24 = tmpx
                tmpy = vy16; vy16 = vy24; vy24 = tmpy
            if w18 > w17:
                tmpw = w17; w17 = w18; w18 = tmpw
                tmpx = vx17; vx17 = vx18; vx18 = tmpx
                tmpy = vy17; vy17 = vy18; vy18 = tmpy
            if w19 > w17:
                tmpw = w17; w17 = w19; w19 = tmpw
                tmpx = vx17; vx17 = vx19; vx19 = tmpx
                tmpy = vy17; vy17 = vy19; vy19 = tmpy
            if w20 > w17:
                tmpw = w17; w17 = w20; w20 = tmpw
                tmpx = vx17; vx17 = vx20; vx20 = tmpx
                tmpy = vy17; vy17 = vy20; vy20 = tmpy
            if w21 > w17:
                tmpw = w17; w17 = w21; w21 = tmpw
                tmpx = vx17; vx17 = vx21; vx21 = tmpx
                tmpy = vy17; vy17 = vy21; vy21 = tmpy
            if w22 > w17:
                tmpw = w17; w17 = w22; w22 = tmpw
                tmpx = vx17; vx17 = vx22; vx22 = tmpx
                tmpy = vy17; vy17 = vy22; vy22 = tmpy
            if w23 > w17:
                tmpw = w17; w17 = w23; w23 = tmpw
                tmpx = vx17; vx17 = vx23; vx23 = tmpx
                tmpy = vy17; vy17 = vy23; vy23 = tmpy
            if w24 > w17:
                tmpw = w17; w17 = w24; w24 = tmpw
                tmpx = vx17; vx17 = vx24; vx24 = tmpx
                tmpy = vy17; vy17 = vy24; vy24 = tmpy
            if w19 > w18:
                tmpw = w18; w18 = w19; w19 = tmpw
                tmpx = vx18; vx18 = vx19; vx19 = tmpx
                tmpy = vy18; vy18 = vy19; vy19 = tmpy
            if w20 > w18:
                tmpw = w18; w18 = w20; w20 = tmpw
                tmpx = vx18; vx18 = vx20; vx20 = tmpx
                tmpy = vy18; vy18 = vy20; vy20 = tmpy
            if w21 > w18:
                tmpw = w18; w18 = w21; w21 = tmpw
                tmpx = vx18; vx18 = vx21; vx21 = tmpx
                tmpy = vy18; vy18 = vy21; vy21 = tmpy
            if w22 > w18:
                tmpw = w18; w18 = w22; w22 = tmpw
                tmpx = vx18; vx18 = vx22; vx22 = tmpx
                tmpy = vy18; vy18 = vy22; vy22 = tmpy
            if w23 > w18:
                tmpw = w18; w18 = w23; w23 = tmpw
                tmpx = vx18; vx18 = vx23; vx23 = tmpx
                tmpy = vy18; vy18 = vy23; vy23 = tmpy
            if w24 > w18:
                tmpw = w18; w18 = w24; w24 = tmpw
                tmpx = vx18; vx18 = vx24; vx24 = tmpx
                tmpy = vy18; vy18 = vy24; vy24 = tmpy
            if w20 > w19:
                tmpw = w19; w19 = w20; w20 = tmpw
                tmpx = vx19; vx19 = vx20; vx20 = tmpx
                tmpy = vy19; vy19 = vy20; vy20 = tmpy
            if w21 > w19:
                tmpw = w19; w19 = w21; w21 = tmpw
                tmpx = vx19; vx19 = vx21; vx21 = tmpx
                tmpy = vy19; vy19 = vy21; vy21 = tmpy
            if w22 > w19:
                tmpw = w19; w19 = w22; w22 = tmpw
                tmpx = vx19; vx19 = vx22; vx22 = tmpx
                tmpy = vy19; vy19 = vy22; vy22 = tmpy
            if w23 > w19:
                tmpw = w19; w19 = w23; w23 = tmpw
                tmpx = vx19; vx19 = vx23; vx23 = tmpx
                tmpy = vy19; vy19 = vy23; vy23 = tmpy
            if w24 > w19:
                tmpw = w19; w19 = w24; w24 = tmpw
                tmpx = vx19; vx19 = vx24; vx24 = tmpx
                tmpy = vy19; vy19 = vy24; vy24 = tmpy
            if w21 > w20:
                tmpw = w20; w20 = w21; w21 = tmpw
                tmpx = vx20; vx20 = vx21; vx21 = tmpx
                tmpy = vy20; vy20 = vy21; vy21 = tmpy
            if w22 > w20:
                tmpw = w20; w20 = w22; w22 = tmpw
                tmpx = vx20; vx20 = vx22; vx22 = tmpx
                tmpy = vy20; vy20 = vy22; vy22 = tmpy
            if w23 > w20:
                tmpw = w20; w20 = w23; w23 = tmpw
                tmpx = vx20; vx20 = vx23; vx23 = tmpx
                tmpy = vy20; vy20 = vy23; vy23 = tmpy
            if w24 > w20:
                tmpw = w20; w20 = w24; w24 = tmpw
                tmpx = vx20; vx20 = vx24; vx24 = tmpx
                tmpy = vy20; vy20 = vy24; vy24 = tmpy
            if w22 > w21:
                tmpw = w21; w21 = w22; w22 = tmpw
                tmpx = vx21; vx21 = vx22; vx22 = tmpx
                tmpy = vy21; vy21 = vy22; vy22 = tmpy
            if w23 > w21:
                tmpw = w21; w21 = w23; w23 = tmpw
                tmpx = vx21; vx21 = vx23; vx23 = tmpx
                tmpy = vy21; vy21 = vy23; vy23 = tmpy
            if w24 > w21:
                tmpw = w21; w21 = w24; w24 = tmpw
                tmpx = vx21; vx21 = vx24; vx24 = tmpx
                tmpy = vy21; vy21 = vy24; vy24 = tmpy
            if w23 > w22:
                tmpw = w22; w22 = w23; w23 = tmpw
                tmpx = vx22; vx22 = vx23; vx23 = tmpx
                tmpy = vy22; vy22 = vy23; vy23 = tmpy
            if w24 > w22:
                tmpw = w22; w22 = w24; w24 = tmpw
                tmpx = vx22; vx22 = vx24; vx24 = tmpx
                tmpy = vy22; vy22 = vy24; vy24 = tmpy
            if w24 > w23:
                tmpw = w23; w23 = w24; w24 = tmpw
                tmpx = vx23; vx23 = vx24; vx24 = tmpx
                tmpy = vy23; vy23 = vy24; vy24 = tmpy
            sum_x = 0.0
            sum_y = 0.0
            sum_x += vx0
            sum_y += vy0
            sum_x += vx1
            sum_y += vy1
            sum_x += vx2
            sum_y += vy2
            sum_x += vx3
            sum_y += vy3
            sum_x += vx4
            sum_y += vy4
            sum_x += vx5
            sum_y += vy5
            sum_x += vx6
            sum_y += vy6
            sum_x += vx7
            sum_y += vy7
            sum_x += vx8
            sum_y += vy8
            sum_x += vx9
            sum_y += vy9
            sum_x += vx10
            sum_y += vy10
            sum_x += vx11
            sum_y += vy11
            sum_x += vx12
            sum_y += vy12
            dst[y, x, 0] = sum_x / 13.0
            dst[y, x, 1] = sum_y / 13.0
