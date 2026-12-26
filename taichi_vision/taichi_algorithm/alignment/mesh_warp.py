"""Sparse Mesh Grid Warping Kernel & AOT Runtime for Taichi Vision.

Accelerates APAP and non-rigid field image warping by evaluating coordinate
transformations on a coarse sparse grid mesh (e.g. 33x33), followed by single-pass
bilinear interpolation directly on the GPU without intermediate full-resolution
coordinate buffer allocations (saving tens of megabytes of VRAM and memory bandwidth).
"""

import os
import numpy as np
import taichi as ti

def _resolve_output(source, dst=None):
    """True when the result should stay resident (device-owned)."""
    from taichi.aot_engine import is_resident

    if dst is not None and is_resident(dst):
        return True
    if isinstance(source, dict):
        return any(is_resident(value) for value in source.values())
    if isinstance(source, (list, tuple)):
        return any(is_resident(value) for value in source)
    return is_resident(source)



@ti.func
def _cr1(A: ti.f32, B: ti.f32, C: ti.f32, D: ti.f32, t: ti.f32) -> ti.f32:
    """Interpolasi Catmull-Rom 1D untuk satu komponen skalar."""
    ca = -A * 0.5 + B * 1.5 - C * 1.5 + D * 0.5
    cb = A - B * 2.5 + C * 2.0 - D * 0.5
    cc = -A * 0.5 + C * 0.5
    cd = B
    return ((ca * t + cb) * t + cc) * t + cd


@ti.func
def _mesh_comp(mesh: ti.types.ndarray(), u: ti.f32, v: ti.f32, w_mesh_max: ti.i32, h_mesh_max: ti.i32, comp: ti.i32) -> ti.f32:
    """Satu komponen koordinat hasil spline Catmull-Rom dari mesh (h, w, 2)."""
    u0 = ti.cast(ti.floor(u), ti.i32)
    v0 = ti.cast(ti.floor(v), ti.i32)
    wu = u - ti.cast(u0, ti.f32)
    wv = v - ti.cast(v0, ti.f32)
    c0 = ti.max(0, u0 - 1)
    c1 = ti.min(w_mesh_max, ti.max(0, u0))
    c2 = ti.min(w_mesh_max, ti.max(0, u0 + 1))
    c3 = ti.min(w_mesh_max, ti.max(0, u0 + 2))
    r0 = ti.max(0, v0 - 1)
    r1 = ti.min(h_mesh_max, ti.max(0, v0))
    r2 = ti.min(h_mesh_max, ti.max(0, v0 + 1))
    r3 = ti.min(h_mesh_max, ti.max(0, v0 + 2))
    row0 = _cr1(mesh[r0, c0, comp], mesh[r0, c1, comp], mesh[r0, c2, comp], mesh[r0, c3, comp], wu)
    row1 = _cr1(mesh[r1, c0, comp], mesh[r1, c1, comp], mesh[r1, c2, comp], mesh[r1, c3, comp], wu)
    row2 = _cr1(mesh[r2, c0, comp], mesh[r2, c1, comp], mesh[r2, c2, comp], mesh[r2, c3, comp], wu)
    row3 = _cr1(mesh[r3, c0, comp], mesh[r3, c1, comp], mesh[r3, c2, comp], mesh[r3, c3, comp], wu)
    return _cr1(row0, row1, row2, row3, wv)


@ti.func
def _bl_scalar(img: ti.types.ndarray(), x: ti.f32, y: ti.f32, w_f: ti.f32, h_f: ti.f32, w_max: ti.i32, h_max: ti.i32) -> ti.f32:
    """Bilinear sampling 2D dengan mask di luar batas."""
    inside = 1.0
    if x < 0.0:
        inside = 0.0
    if x > w_f:
        inside = 0.0
    if y < 0.0:
        inside = 0.0
    if y > h_f:
        inside = 0.0
    x0 = ti.cast(ti.floor(x), ti.i32)
    y0 = ti.cast(ti.floor(y), ti.i32)
    x1 = ti.min(x0 + 1, w_max)
    y1 = ti.min(y0 + 1, h_max)
    xc = ti.max(0, ti.min(x0, w_max))
    yc = ti.max(0, ti.min(y0, h_max))
    fx = x - ti.cast(x0, ti.f32)
    fy = y - ti.cast(y0, ti.f32)
    top = (1.0 - fx) * img[yc, xc] + fx * img[yc, x1]
    bottom = (1.0 - fx) * img[y1, xc] + fx * img[y1, x1]
    return inside * ((1.0 - fy) * top + fy * bottom)


@ti.func
def _bl_rgb(img: ti.types.ndarray(), x: ti.f32, y: ti.f32, w_f: ti.f32, h_f: ti.f32, w_max: ti.i32, h_max: ti.i32, comp: ti.i32) -> ti.f32:
    """Bilinear sampling satu komponen citra RGB (h, w, 3)."""
    inside = 1.0
    if x < 0.0:
        inside = 0.0
    if x > w_f:
        inside = 0.0
    if y < 0.0:
        inside = 0.0
    if y > h_f:
        inside = 0.0
    x0 = ti.cast(ti.floor(x), ti.i32)
    y0 = ti.cast(ti.floor(y), ti.i32)
    x1 = ti.min(x0 + 1, w_max)
    y1 = ti.min(y0 + 1, h_max)
    xc = ti.max(0, ti.min(x0, w_max))
    yc = ti.max(0, ti.min(y0, h_max))
    fx = x - ti.cast(x0, ti.f32)
    fy = y - ti.cast(y0, ti.f32)
    top = (1.0 - fx) * img[yc, xc, comp] + fx * img[yc, x1, comp]
    bottom = (1.0 - fx) * img[y1, xc, comp] + fx * img[y1, x1, comp]
    return inside * ((1.0 - fy) * top + fy * bottom)


@ti.func
def _luma(r: ti.f32, g: ti.f32, b: ti.f32) -> ti.f32:
    return r * 0.2126 + g * 0.7152 + b * 0.0722


@ti.func
def _bl_luma_rgb(img: ti.types.ndarray(), x: ti.f32, y: ti.f32, w_f: ti.f32, h_f: ti.f32, w_max: ti.i32, h_max: ti.i32) -> ti.f32:
    r = _bl_rgb(img, x, y, w_f, h_f, w_max, h_max, 0)
    g = _bl_rgb(img, x, y, w_f, h_f, w_max, h_max, 1)
    b = _bl_rgb(img, x, y, w_f, h_f, w_max, h_max, 2)
    return _luma(r, g, b)


@ti.func
def _cost_2d(img: ti.types.ndarray(), ref: ti.types.ndarray(), sx: ti.f32, sy: ti.f32, rx: ti.f32, ry: ti.f32, w_f: ti.f32, h_f: ti.f32, w_max: ti.i32, h_max: ti.i32) -> ti.f32:
    """Stensil silang 5 titik pada citra skalar."""
    rx_i = ti.cast(rx, ti.i32)
    ry_i = ti.cast(ry, ti.i32)
    cost = ti.abs(_bl_scalar(img, sx, sy, w_f, h_f, w_max, h_max) - ref[ry_i, rx_i]) * 2.0
    cost += ti.abs(_bl_scalar(img, sx - 1.0, sy, w_f, h_f, w_max, h_max) - ref[ry_i, ti.max(0, rx_i - 1)])
    cost += ti.abs(_bl_scalar(img, sx + 1.0, sy, w_f, h_f, w_max, h_max) - ref[ry_i, ti.min(w_max, rx_i + 1)])
    cost += ti.abs(_bl_scalar(img, sx, sy - 1.0, w_f, h_f, w_max, h_max) - ref[ti.max(0, ry_i - 1), rx_i])
    cost += ti.abs(_bl_scalar(img, sx, sy + 1.0, w_f, h_f, w_max, h_max) - ref[ti.min(h_max, ry_i + 1), rx_i])
    return cost * (1.0 / 6.0)


@ti.func
def _cost_rgb(img: ti.types.ndarray(), ref: ti.types.ndarray(), sx: ti.f32, sy: ti.f32, rx: ti.f32, ry: ti.f32, w_f: ti.f32, h_f: ti.f32, w_max: ti.i32, h_max: ti.i32) -> ti.f32:
    """Stensil silang 5 titik pada luma citra RGB."""
    rx_i = ti.cast(rx, ti.i32)
    ry_i = ti.cast(ry, ti.i32)
    ref_c = _luma(ref[ry_i, rx_i, 0], ref[ry_i, rx_i, 1], ref[ry_i, rx_i, 2])
    ref_l = _luma(ref[ry_i, ti.max(0, rx_i - 1), 0], ref[ry_i, ti.max(0, rx_i - 1), 1], ref[ry_i, ti.max(0, rx_i - 1), 2])
    ref_r = _luma(ref[ry_i, ti.min(w_max, rx_i + 1), 0], ref[ry_i, ti.min(w_max, rx_i + 1), 1], ref[ry_i, ti.min(w_max, rx_i + 1), 2])
    ref_u = _luma(ref[ti.max(0, ry_i - 1), rx_i, 0], ref[ti.max(0, ry_i - 1), rx_i, 1], ref[ti.max(0, ry_i - 1), rx_i, 2])
    ref_d = _luma(ref[ti.min(h_max, ry_i + 1), rx_i, 0], ref[ti.min(h_max, ry_i + 1), rx_i, 1], ref[ti.min(h_max, ry_i + 1), rx_i, 2])
    cost = ti.abs(_bl_luma_rgb(img, sx, sy, w_f, h_f, w_max, h_max) - ref_c) * 2.0
    cost += ti.abs(_bl_luma_rgb(img, sx - 1.0, sy, w_f, h_f, w_max, h_max) - ref_l)
    cost += ti.abs(_bl_luma_rgb(img, sx + 1.0, sy, w_f, h_f, w_max, h_max) - ref_r)
    cost += ti.abs(_bl_luma_rgb(img, sx, sy - 1.0, w_f, h_f, w_max, h_max) - ref_u)
    cost += ti.abs(_bl_luma_rgb(img, sx, sy + 1.0, w_f, h_f, w_max, h_max) - ref_d)
    return cost * (1.0 / 6.0)


@ti.func
def _search_2d(mov: ti.types.ndarray(), ref: ti.types.ndarray(), mesh: ti.types.ndarray(), u: ti.f32, v: ti.f32, xf: ti.f32, yf: ti.f32, cand_motions: ti.types.ndarray(), num_cands: ti.i32, base_cost: ti.f32, err_threshold: ti.f32, max_iters: ti.i32, w_src_f: ti.f32, h_src_f: ti.f32, w_src_max: ti.i32, h_src_max: ti.i32, w_mesh_max: ti.i32, h_mesh_max: ti.i32) -> ti.math.vec2:
    """Pencarian hipotesis gerak + diamond refine; mengembalikan koordinat terbaik."""
    best_sx = _mesh_comp(mesh, u, v, w_mesh_max, h_mesh_max, 0)
    best_sy = _mesh_comp(mesh, u, v, w_mesh_max, h_mesh_max, 1)
    best_cost = base_cost
    for k in range(num_cands):
        hyp_sx = xf + cand_motions[k, 0]
        hyp_sy = yf + cand_motions[k, 1]
        hyp = 1
        if best_cost <= err_threshold:
            hyp = 0
        if hyp_sx < 0.0:
            hyp = 0
        if hyp_sx > w_src_f:
            hyp = 0
        if hyp_sy < 0.0:
            hyp = 0
        if hyp_sy > h_src_f:
            hyp = 0
        if hyp == 1:
            cost = ti.abs(_bl_scalar(mov, hyp_sx, hyp_sy, w_src_f, h_src_f, w_src_max, h_src_max) - ref[ti.cast(yf, ti.i32), ti.cast(xf, ti.i32)])
            if cost < best_cost:
                best_cost = cost
                best_sx = hyp_sx
                best_sy = hyp_sy
    step = 2.0
    iters = 0
    best_patch = _cost_2d(mov, ref, best_sx, best_sy, xf, yf, w_src_f, h_src_f, w_src_max, h_src_max)
    while iters < max_iters:
        active = 1
        if best_patch <= err_threshold:
            active = 0
        if step < 0.25:
            active = 0
        if active == 0:
            iters = max_iters
        else:
            iters += 1
            found = 0
            next_sx = best_sx
            next_sy = best_sy
            for d_idx in range(4):
                dx = step * (ti.cast(d_idx == 1, ti.f32) - ti.cast(d_idx == 0, ti.f32))
                dy = step * (ti.cast(d_idx == 3, ti.f32) - ti.cast(d_idx == 2, ti.f32))
                test_sx = best_sx + dx
                test_sy = best_sy + dy
                tst = 1
                if best_patch <= err_threshold:
                    tst = 0
                if test_sx < 0.0:
                    tst = 0
                if test_sx > w_src_f:
                    tst = 0
                if test_sy < 0.0:
                    tst = 0
                if test_sy > h_src_f:
                    tst = 0
                if tst == 1:
                    cost_p = _cost_2d(mov, ref, test_sx, test_sy, xf, yf, w_src_f, h_src_f, w_src_max, h_src_max)
                    if cost_p < best_patch:
                        best_patch = cost_p
                        next_sx = test_sx
                        next_sy = test_sy
                        found = 1
            if found == 1:
                best_sx = next_sx
                best_sy = next_sy
            else:
                step = step * 0.5
    return ti.math.vec2(best_sx, best_sy)


@ti.func
def _search_rgb(mov: ti.types.ndarray(), ref: ti.types.ndarray(), mesh: ti.types.ndarray(), u: ti.f32, v: ti.f32, xf: ti.f32, yf: ti.f32, cand_motions: ti.types.ndarray(), num_cands: ti.i32, base_cost: ti.f32, err_threshold: ti.f32, max_iters: ti.i32, w_src_f: ti.f32, h_src_f: ti.f32, w_src_max: ti.i32, h_src_max: ti.i32, w_mesh_max: ti.i32, h_mesh_max: ti.i32) -> ti.math.vec2:
    """Pencarian hipotesis gerak + diamond refine pada luma; koordinat terbaik."""
    best_sx = _mesh_comp(mesh, u, v, w_mesh_max, h_mesh_max, 0)
    best_sy = _mesh_comp(mesh, u, v, w_mesh_max, h_mesh_max, 1)
    best_cost = base_cost
    orig_luma = _luma(ref[ti.cast(yf, ti.i32), ti.cast(xf, ti.i32), 0], ref[ti.cast(yf, ti.i32), ti.cast(xf, ti.i32), 1], ref[ti.cast(yf, ti.i32), ti.cast(xf, ti.i32), 2])
    for k in range(num_cands):
        hyp_sx = xf + cand_motions[k, 0]
        hyp_sy = yf + cand_motions[k, 1]
        hyp = 1
        if best_cost <= err_threshold:
            hyp = 0
        if hyp_sx < 0.0:
            hyp = 0
        if hyp_sx > w_src_f:
            hyp = 0
        if hyp_sy < 0.0:
            hyp = 0
        if hyp_sy > h_src_f:
            hyp = 0
        if hyp == 1:
            cost = ti.abs(_bl_luma_rgb(mov, hyp_sx, hyp_sy, w_src_f, h_src_f, w_src_max, h_src_max) - orig_luma)
            if cost < best_cost:
                best_cost = cost
                best_sx = hyp_sx
                best_sy = hyp_sy
    step = 2.0
    iters = 0
    best_patch = _cost_rgb(mov, ref, best_sx, best_sy, xf, yf, w_src_f, h_src_f, w_src_max, h_src_max)
    while iters < max_iters:
        active = 1
        if best_patch <= err_threshold:
            active = 0
        if step < 0.25:
            active = 0
        if active == 0:
            iters = max_iters
        else:
            iters += 1
            found = 0
            next_sx = best_sx
            next_sy = best_sy
            for d_idx in range(4):
                dx = step * (ti.cast(d_idx == 1, ti.f32) - ti.cast(d_idx == 0, ti.f32))
                dy = step * (ti.cast(d_idx == 3, ti.f32) - ti.cast(d_idx == 2, ti.f32))
                test_sx = best_sx + dx
                test_sy = best_sy + dy
                tst = 1
                if best_patch <= err_threshold:
                    tst = 0
                if test_sx < 0.0:
                    tst = 0
                if test_sx > w_src_f:
                    tst = 0
                if test_sy < 0.0:
                    tst = 0
                if test_sy > h_src_f:
                    tst = 0
                if tst == 1:
                    cost_p = _cost_rgb(mov, ref, test_sx, test_sy, xf, yf, w_src_f, h_src_f, w_src_max, h_src_max)
                    if cost_p < best_patch:
                        best_patch = cost_p
                        next_sx = test_sx
                        next_sy = test_sy
                        found = 1
            if found == 1:
                best_sx = next_sx
                best_sy = next_sy
            else:
                step = step * 0.5
    return ti.math.vec2(best_sx, best_sy)


@ti.kernel
def _sparse_mesh_warp_2d_kernel(
    src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    mesh: ti.types.ndarray(dtype=ti.f32, ndim=3),
    u_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    v_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    w_src_f: ti.f32,
    h_src_f: ti.f32,
    w_mesh_max: ti.i32,
    h_mesh_max: ti.i32,
    w_src_max: ti.i32,
    h_src_max: ti.i32,
):
    """Warp spline Catmull-Rom satu lintasan untuk citra 2D."""
    dh = dst.shape[0]
    dw = dst.shape[1]
    for r, c in ti.ndrange(dh, dw):
        src_x = _mesh_comp(mesh, u_grid[c], v_grid[r], w_mesh_max, h_mesh_max, 0)
        src_y = _mesh_comp(mesh, u_grid[c], v_grid[r], w_mesh_max, h_mesh_max, 1)
        dst[r, c] = _bl_scalar(src, src_x, src_y, w_src_f, h_src_f, w_src_max, h_src_max)


@ti.kernel
def _sparse_mesh_warp_3d_kernel(
    src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    mesh: ti.types.ndarray(dtype=ti.f32, ndim=3),
    u_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    v_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    w_src_f: ti.f32,
    h_src_f: ti.f32,
    w_mesh_max: ti.i32,
    h_mesh_max: ti.i32,
    w_src_max: ti.i32,
    h_src_max: ti.i32,
):
    """Warp spline Catmull-Rom satu lintasan untuk citra RGB (h, w, 3)."""
    dh = dst.shape[0]
    dw = dst.shape[1]
    for r, c in ti.ndrange(dh, dw):
        src_x = _mesh_comp(mesh, u_grid[c], v_grid[r], w_mesh_max, h_mesh_max, 0)
        src_y = _mesh_comp(mesh, u_grid[c], v_grid[r], w_mesh_max, h_mesh_max, 1)
        dst[r, c, 0] = _bl_rgb(src, src_x, src_y, w_src_f, h_src_f, w_src_max, h_src_max, 0)
        dst[r, c, 1] = _bl_rgb(src, src_x, src_y, w_src_f, h_src_f, w_src_max, h_src_max, 1)
        dst[r, c, 2] = _bl_rgb(src, src_x, src_y, w_src_f, h_src_f, w_src_max, h_src_max, 2)


@ti.kernel
def _adaptive_refine_2d_kernel(
    ref: ti.types.ndarray(dtype=ti.f32, ndim=2),
    warped: ti.types.ndarray(dtype=ti.f32, ndim=2),
    mov: ti.types.ndarray(dtype=ti.f32, ndim=2),
    mesh: ti.types.ndarray(dtype=ti.f32, ndim=3),
    u_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    v_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    x_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    y_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    cand_motions: ti.types.ndarray(dtype=ti.f32, ndim=2),
    num_cands: ti.i32,
    dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    err_threshold: ti.f32,
    max_iters: ti.i32,
    w_src_f: ti.f32,
    h_src_f: ti.f32,
    w_mesh_max: ti.i32,
    h_mesh_max: ti.i32,
    w_src_max: ti.i32,
    h_src_max: ti.i32,
):
    """Pencarian adaptif + refine bertahap untuk area sulit (2D)."""
    dh = dst.shape[0]
    dw = dst.shape[1]
    for r, c in ti.ndrange(dh, dw):
        val_w = warped[r, c]
        val_ref = ref[r, c]
        initial_err = ti.abs(val_w - val_ref)
        if initial_err <= err_threshold:
            dst[r, c] = val_w
        else:
            best = _search_2d(mov, ref, mesh, u_grid[c], v_grid[r], x_grid[c], y_grid[r], cand_motions, num_cands, initial_err, err_threshold, max_iters, w_src_f, h_src_f, w_src_max, h_src_max, w_mesh_max, h_mesh_max)
            dst[r, c] = _bl_scalar(mov, best[0], best[1], w_src_f, h_src_f, w_src_max, h_src_max)


@ti.kernel
def _adaptive_refine_3d_kernel(
    ref: ti.types.ndarray(dtype=ti.f32, ndim=3),
    warped: ti.types.ndarray(dtype=ti.f32, ndim=3),
    mov: ti.types.ndarray(dtype=ti.f32, ndim=3),
    mesh: ti.types.ndarray(dtype=ti.f32, ndim=3),
    u_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    v_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    cand_motions: ti.types.ndarray(dtype=ti.f32, ndim=2),
    num_cands: ti.i32,
    dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    err_threshold: ti.f32,
    max_iters: ti.i32,
    w_src_f: ti.f32,
    h_src_f: ti.f32,
    w_mesh_max: ti.i32,
    h_mesh_max: ti.i32,
    w_src_max: ti.i32,
    h_src_max: ti.i32,
):
    """Refine citra RGB yang sudah di-warp memakai luma terbatas."""
    dh = dst.shape[0]
    dw = dst.shape[1]
    for r, c in ti.ndrange(dh, dw):
        val_ref = _luma(ref[r, c, 0], ref[r, c, 1], ref[r, c, 2])
        warped_luma = _luma(warped[r, c, 0], warped[r, c, 1], warped[r, c, 2])
        initial_err = ti.abs(warped_luma - val_ref)
        if initial_err <= err_threshold:
            dst[r, c, 0] = warped[r, c, 0]
            dst[r, c, 1] = warped[r, c, 1]
            dst[r, c, 2] = warped[r, c, 2]
        else:
            xf = ti.cast(c, ti.f32)
            yf = ti.cast(r, ti.f32)
            best = _search_rgb(mov, ref, mesh, u_grid[c], v_grid[r], xf, yf, cand_motions, num_cands, initial_err, err_threshold, max_iters, w_src_f, h_src_f, w_src_max, h_src_max, w_mesh_max, h_mesh_max)
            dst[r, c, 0] = _bl_rgb(mov, best[0], best[1], w_src_f, h_src_f, w_src_max, h_src_max, 0)
            dst[r, c, 1] = _bl_rgb(mov, best[0], best[1], w_src_f, h_src_f, w_src_max, h_src_max, 1)
            dst[r, c, 2] = _bl_rgb(mov, best[0], best[1], w_src_f, h_src_f, w_src_max, h_src_max, 2)


@ti.kernel
def _sparse_mesh_warp_3d_refine_kernel(
    ref: ti.types.ndarray(dtype=ti.f32, ndim=3),
    src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    mesh: ti.types.ndarray(dtype=ti.f32, ndim=3),
    u_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    v_grid: ti.types.ndarray(dtype=ti.f32, ndim=1),
    cand_motions: ti.types.ndarray(dtype=ti.f32, ndim=2),
    num_cands: ti.i32,
    dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    err_threshold: ti.f32,
    max_iters: ti.i32,
    w_src_f: ti.f32,
    h_src_f: ti.f32,
    w_mesh_max: ti.i32,
    h_mesh_max: ti.i32,
    w_src_max: ti.i32,
    h_src_max: ti.i32,
):
    """Warp + refine RGB dalam satu lintasan untuk menghindari citra antara."""
    dh = dst.shape[0]
    dw = dst.shape[1]
    for r, c in ti.ndrange(dh, dw):
        src_x = _mesh_comp(mesh, u_grid[c], v_grid[r], w_mesh_max, h_mesh_max, 0)
        src_y = _mesh_comp(mesh, u_grid[c], v_grid[r], w_mesh_max, h_mesh_max, 1)
        w0 = _bl_rgb(src, src_x, src_y, w_src_f, h_src_f, w_src_max, h_src_max, 0)
        w1 = _bl_rgb(src, src_x, src_y, w_src_f, h_src_f, w_src_max, h_src_max, 1)
        w2 = _bl_rgb(src, src_x, src_y, w_src_f, h_src_f, w_src_max, h_src_max, 2)
        val_ref = _luma(ref[r, c, 0], ref[r, c, 1], ref[r, c, 2])
        initial_err = ti.abs(_luma(w0, w1, w2) - val_ref)
        if initial_err <= err_threshold:
            dst[r, c, 0] = w0
            dst[r, c, 1] = w1
            dst[r, c, 2] = w2
        else:
            xf = ti.cast(c, ti.f32)
            yf = ti.cast(r, ti.f32)
            best = _search_rgb(src, ref, mesh, u_grid[c], v_grid[r], xf, yf, cand_motions, num_cands, initial_err, err_threshold, max_iters, w_src_f, h_src_f, w_src_max, h_src_max, w_mesh_max, h_mesh_max)
            dst[r, c, 0] = _bl_rgb(src, best[0], best[1], w_src_f, h_src_f, w_src_max, h_src_max, 0)
            dst[r, c, 1] = _bl_rgb(src, best[0], best[1], w_src_f, h_src_f, w_src_max, h_src_max, 1)
            dst[r, c, 2] = _bl_rgb(src, best[0], best[1], w_src_f, h_src_f, w_src_max, h_src_max, 2)

def compute_sparse_mesh(
    warp_func: object,
    dsize: tuple[int, int],
    mesh_shape: tuple[int, int] = (33, 33),
) -> np.ndarray:
    """Evaluate coordinate warp function on a sparse 2D grid mesh.

    Returns array of shape (mesh_h, mesh_w, 2) dtype float32.
    """
    out_w, out_h = int(dsize[0]), int(dsize[1])
    mesh_h, mesh_w = int(mesh_shape[0]), int(mesh_shape[1])

    gy, gx = np.mgrid[0 : out_h - 1 : complex(0, mesh_h), 0 : out_w - 1 : complex(0, mesh_w)]
    mesh_pts = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)

    if hasattr(warp_func, "map_points"):
        src_coords = warp_func.map_points(mesh_pts)
    elif callable(warp_func):
        src_coords = warp_func(mesh_pts)
    else:
        raise TypeError(f"warp_func must be callable or provide map_points, got {type(warp_func)}")

    mesh_2d = src_coords.reshape(mesh_h, mesh_w, 2).astype(np.float32)
    return np.ascontiguousarray(mesh_2d)


_AOT_MESH_MODULE = None


def _get_aot_mesh_module():
    """Load the APAP module through exact active-target resolution."""
    global _AOT_MESH_MODULE
    if _AOT_MESH_MODULE is not None:
        return _AOT_MESH_MODULE
    try:
        from taichi_vision.taichi_algorithm import aot_api
        from taichi.aot_engine import engine

        module = aot_api.load_tcm("apap_native")
        _AOT_MESH_MODULE = (engine, module)
        return _AOT_MESH_MODULE
    except Exception as exc:
        try:
            target, _ = aot_api._module_loader.resolve_target()
            target_id = target.target_id
        except Exception:
            target_id = "unknown active target"
        raise RuntimeError(
            "Native APAP/mesh warp is unavailable for "
            f"{target_id}: target-qualified 'apap_native' TCM is required. "
            "No alternate backend, JIT, NumPy, or OpenCV fallback is allowed."
        ) from exc


def warp_image_sparse_mesh(
    image: np.ndarray,
    warp_func: object,
    dsize: tuple[int, int] | None = None,
    mesh_shape: tuple[int, int] = (33, 33),
    border_value: float = 0.0,
    ref_image: np.ndarray | None = None,
    cand_motions: np.ndarray | None = None,
    enable_adaptive_refine: bool = False,
    err_threshold: float = 0.04,
    max_refine_iters: int = 5,
    
):
    """Warp image using sparse mesh acceleration on Taichi GPU or CPU.

    Supports optional single-pass Adaptive Search & Refine to eliminate motion
    boundary / occlusion parallax ghosting with early-exit convergence.

    Args:
        image: HxW (2D) or HxWx3 (3D) image array or TaichiGPUBuffer.
        warp_func: APAPWarp, AANAPWarp, or any coordinate mapping function.
        dsize: Output canvas (width, height). Defaults to input image dimensions.
        mesh_shape: Sparse grid resolution (mesh_h, mesh_w).
        border_value: Intensity for out-of-bounds pixels.
        ref_image: Optional reference frame for Adaptive Search & Refine.
        cand_motions: Dominant layer motion vectors (e.g. background and foreground).
        enable_adaptive_refine: Whether to execute the adaptive refine pass on hard regions.
        err_threshold: Photometric error below which early exit is triggered.
        max_refine_iters: Maximum local diamond search iterations for hard regions (default 5).
        _resident_output: Return the completed native output buffer without a host readback.

    Returns:
        A native output buffer when ``_resident_output`` is true; otherwise
        ``(warped_image, valid_mask)`` as NumPy arrays.
    """
    _resident_output = _resolve_output(image)
    is_gpu_buf = hasattr(image, "to_numpy") and hasattr(image, "engine")
    img = None if is_gpu_buf else np.asarray(image)
    image_shape = tuple(image.shape) if is_gpu_buf else img.shape
    image_ndim = len(image_shape)
    image_dtype = np.dtype(image.dtype if is_gpu_buf else img.dtype)

    src_h, src_w = image_shape[:2]
    out_w, out_h = (src_w, src_h) if dsize is None else (int(dsize[0]), int(dsize[1]))
    adaptive_enabled = (
        enable_adaptive_refine
        and ref_image is not None
        and image_ndim in (2, 3)
    )
    if adaptive_enabled:
        ref_is_gpu = hasattr(ref_image, "to_numpy") and hasattr(ref_image, "engine")
        ref_shape = tuple(ref_image.shape) if ref_is_gpu else np.asarray(ref_image).shape
        expected_ref_shape = (out_h, out_w) if image_ndim == 2 else (out_h, out_w, 3)
        if ref_shape != expected_ref_shape:
            raise ValueError(
                "Adaptive APAP reference must match the output grid and image channels: "
                f"expected {expected_ref_shape}, got {ref_shape}"
            )

    # Native pure APAP can generate the vector mesh into a GPU buffer directly,
    # avoiding a GPU -> NumPy readback followed by an identical re-upload.
    mesh_h, mesh_w = (int(value) for value in mesh_shape)
    mesh_gpu = None
    mesh_builder = getattr(warp_func, "_map_mesh_buffer", None)
    if callable(mesh_builder):
        mesh_gpu = mesh_builder(
            (out_w, out_h),
            (mesh_h, mesh_w),
            allow_unsupported=adaptive_enabled,
        )
        mesh = None
    else:
        mesh = compute_sparse_mesh(warp_func, (out_w, out_h), mesh_shape=(mesh_h, mesh_w))

    # Precompute 1D coordinate sampling grids for zero-cast kernel execution
    u_grid = np.linspace(0.0, float(mesh_w - 1), out_w, dtype=np.float32)
    v_grid = np.linspace(0.0, float(mesh_h - 1), out_h, dtype=np.float32)

    w_src_f = float(src_w - 1)
    h_src_f = float(src_h - 1)
    w_mesh_max = int(mesh_w - 1)
    h_mesh_max = int(mesh_h - 1)
    w_src_max = int(src_w - 1)
    h_src_max = int(src_h - 1)

    # 1. Primary path: Precompiled Taichi AOT Module (Vulkan/CUDA/CPU/OpenGL)
    aot_bundle = _get_aot_mesh_module()
    if aot_bundle is not None:
        try:
            engine, mod = aot_bundle
            src_gpu = image if is_gpu_buf else engine.upload(np.ascontiguousarray(img, dtype=np.float32))
            if mesh_gpu is None:
                mesh_gpu = engine.upload(mesh)
            u_gpu = engine.upload(u_grid)
            v_gpu = engine.upload(v_grid)
            ref_gpu = x_gpu = y_gpu = cands_gpu = None
            cands_arr = None
            if adaptive_enabled:
                ref_is_gpu = hasattr(ref_image, "to_numpy") and hasattr(ref_image, "engine")
                if ref_is_gpu:
                    ref_gpu = ref_image
                else:
                    ref_f32 = np.ascontiguousarray(ref_image, dtype=np.float32)
                    ref_gpu = engine.upload(
                        ref_f32,
                        is_vector=image_ndim == 3,
                        vector_dim=3 if image_ndim == 3 else None,
                    )
                if image_ndim == 2:
                    x_gpu = engine.upload(np.arange(out_w, dtype=np.float32))
                    y_gpu = engine.upload(np.arange(out_h, dtype=np.float32))
                cands_arr = (
                    np.zeros((1, 2), dtype=np.float32)
                    if cand_motions is None
                    else np.ascontiguousarray(cand_motions, dtype=np.float32)
                )
                cands_gpu = engine.upload(cands_arr, is_vector=True, vector_dim=2)

            if image_ndim == 2:
                dst_gpu = engine.allocate((out_h, out_w), dtype=np.float32)
                mod.run(
                    "sparse_mesh_warp_2d_f32",
                    src=src_gpu,
                    mesh=mesh_gpu,
                    u_grid=u_gpu,
                    v_grid=v_gpu,
                    dst=dst_gpu,
                    w_src_f=w_src_f,
                    h_src_f=h_src_f,
                    w_mesh_max=w_mesh_max,
                    h_mesh_max=h_mesh_max,
                    w_src_max=w_src_max,
                    h_src_max=h_src_max,
                )
            elif image_ndim == 3 and image_shape[2] == 3:
                dst_gpu = engine.allocate(
                    (out_h, out_w, 3),
                    dtype=np.float32,
                    is_vector=True,
                    vector_dim=3,
                )
                if adaptive_enabled:
                    mod.run(
                        "sparse_mesh_warp_refine_3d_f32",
                        ref=ref_gpu,
                        src=src_gpu,
                        mesh=mesh_gpu,
                        u_grid=u_gpu,
                        v_grid=v_gpu,
                        cand_motions=cands_gpu,
                        num_cands=int(len(cands_arr)),
                        dst=dst_gpu,
                        err_threshold=float(err_threshold),
                        max_iters=int(max_refine_iters),
                        w_src_f=w_src_f,
                        h_src_f=h_src_f,
                        w_mesh_max=w_mesh_max,
                        h_mesh_max=h_mesh_max,
                        w_src_max=w_src_max,
                        h_src_max=h_src_max,
                    )
                else:
                    mod.run(
                        "sparse_mesh_warp_3d_f32",
                        src=src_gpu,
                        mesh=mesh_gpu,
                        u_grid=u_gpu,
                        v_grid=v_gpu,
                        dst=dst_gpu,
                        w_src_f=w_src_f,
                        h_src_f=h_src_f,
                        w_mesh_max=w_mesh_max,
                        h_mesh_max=h_mesh_max,
                        w_src_max=w_src_max,
                        h_src_max=h_src_max,
                    )
            else:
                raise ValueError(f"Unsupported image shape for Taichi mesh warp: {image_shape}")

            if adaptive_enabled and image_ndim == 2:
                # Each work item reads only the current warped pixel before
                # writing it, so the frame-sized output can be reused in place.
                mod.run(
                    "adaptive_refine_2d_f32",
                    ref=ref_gpu,
                    warped=dst_gpu,
                    mov=src_gpu,
                    mesh=mesh_gpu,
                    u_grid=u_gpu,
                    v_grid=v_gpu,
                    x_grid=x_gpu,
                    y_grid=y_gpu,
                    cand_motions=cands_gpu,
                    num_cands=int(len(cands_arr)),
                    dst=dst_gpu,
                    err_threshold=float(err_threshold),
                    max_iters=int(max_refine_iters),
                    w_src_f=w_src_f,
                    h_src_f=h_src_f,
                    w_mesh_max=w_mesh_max,
                    h_mesh_max=h_mesh_max,
                    w_src_max=w_src_max,
                    h_src_max=h_src_max,
                )

            if _resident_output:
                # Complete queued work before local source/mesh buffers leave
                # scope; the returned output then owns an independent result.
                engine.sync()
                return dst_gpu

            warped = dst_gpu.to_numpy()

            valid = np.isfinite(warped)
            valid &= warped != border_value
            if border_value != 0.0:
                warped[~valid] = border_value
            return warped.astype(image_dtype, copy=False), valid
        except Exception as exc:
            raise RuntimeError(
                "Native sparse APAP/mesh warp failed on the selected "
                "backend/device; no JIT, CPU, NumPy, or OpenCV fallback was used."
            ) from exc
    raise RuntimeError("Native APAP module loader returned no module unexpectedly")


def warp_apap(
    image,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    dsize: tuple[int, int] | None = None,
    ref_image: np.ndarray | None = None,
    enable_adaptive_refine: bool = True,
    err_threshold: float = 0.04,
    max_refine_iters: int = 5,
    mesh_shape: tuple[int, int] = (33, 33),
    fit_grid_shape: tuple[int, int] | None = None,
    
    global_homography: np.ndarray | None = None,
    sigma: float | tuple[float, float] | None = None,
):
    """High-level one-line API for APAP image warping with GPU Catmull-Rom & Adaptive Refine.

    Args:
        image: Source image to warp (2D grayscale or 3D RGB, uint8 or float32).
        src_points: Source keypoint coordinates (N, 2).
        dst_points: Corresponding destination keypoint coordinates (N, 2).
        dsize: Output image dimensions (width, height). Defaults to image shape.
        ref_image: Optional reference image for Adaptive Search & Refine in parallax zones.
        enable_adaptive_refine: Enables diamond-stencil search and refinement when ref_image is provided.
        err_threshold: Discrepancy threshold for early-exit on easy regions.
        max_refine_iters: Maximum refinement iterations on hard/occlusion regions (1 to 5).
        mesh_shape: Sparse grid resolution for mesh warping. Defaults to (33, 33).
        fit_grid_shape: Optional moving-homography grid. ``mesh_shape`` continues
            to control only the image-warp interpolation density.
        _resident_output: Return the native output buffer without copying it to host memory.
        global_homography: Optional source-to-destination control already
            estimated by the caller, reused for local-model quality checks.
        sigma: Optional APAP locality bandwidth, forwarded to the native fit.

    Returns:
        A GPU output buffer when ``_resident_output`` is true; otherwise
        ``(warped_image, valid_mask)`` as NumPy arrays.
    """
    _resident_output = _resolve_output(image)
    from .apap import fit_apap

    apap_warp = fit_apap(
        src_points,
        dst_points,
        global_homography=global_homography,
        grid_shape=fit_grid_shape or (4, 4),
        sigma=sigma,
        enable_residual_spline=False,
    )
    return warp_image_sparse_mesh(
        image=image,
        warp_func=apap_warp,
        dsize=dsize,
        mesh_shape=mesh_shape,
        ref_image=ref_image,
        enable_adaptive_refine=enable_adaptive_refine,
        err_threshold=err_threshold,
        max_refine_iters=max_refine_iters,
        _resident_output=_resident_output,
    )
