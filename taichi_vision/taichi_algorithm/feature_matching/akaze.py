import taichi as ti
# `taichi.math.popcnt` tidak ada di Taichi 1.7.4; `popcount32` di bawah menghitungnya sendiri.
try:  # pragma: no cover - tergantung versi taichi terpasang
    from taichi.math import popcnt  # noqa: F401
except ImportError:
    popcnt = None
import math
import numpy as np

# M-LDB uses 486 meaningful comparisons packed into 16 words.  OFB accepts
# at most 80/256 (31.25%) differing bits; keep AKAZE at the same normalized
# distance budget instead of the older looser 160-bit cutoff.
AKAZE_MAX_HAMMING_DISTANCE = 152

@ti.func
def get_pixel_clamp(src: ti.template(), y: int, x: int, h: int, w: int) -> ti.f32:
    ny = ti.max(0, ti.min(h - 1, y))
    nx = ti.max(0, ti.min(w - 1, x))
    res = 0.0
    if ti.static(list(src.element_shape()) == [3]):
        v = src[ny, nx]
        res = 0.2126 * ti.max(0.0, v[0]) + 0.7152 * ti.max(0.0, v[1]) + 0.0722 * ti.max(0.0, v[2])
    else:
        res = src[ny, nx]
    return res

@ti.func
def compute_scharr_gx(src: ti.template(), y: int, x: int, h: int, w: int) -> ti.f32:
    """Scharr x gradient (scalar return: CUDA codegen for the 2-component
    `ti.Vector` return produced an invalid launch on this build)."""
    gx = (
        -3.0 * get_pixel_clamp(src, y - 1, x - 1, h, w) + 3.0 * get_pixel_clamp(src, y - 1, x + 1, h, w) +
        -10.0 * get_pixel_clamp(src, y, x - 1, h, w)   + 10.0 * get_pixel_clamp(src, y, x + 1, h, w) +
        -3.0 * get_pixel_clamp(src, y + 1, x - 1, h, w) + 3.0 * get_pixel_clamp(src, y + 1, x + 1, h, w)
    ) / 32.0
    return gx


@ti.func
def compute_scharr_gy(src: ti.template(), y: int, x: int, h: int, w: int) -> ti.f32:
    """Scharr y gradient (scalar return, pasangan compute_scharr_gx)."""
    gy = (
        -3.0 * get_pixel_clamp(src, y - 1, x - 1, h, w) - 10.0 * get_pixel_clamp(src, y - 1, x, h, w) - 3.0 * get_pixel_clamp(src, y - 1, x + 1, h, w) +
        3.0 * get_pixel_clamp(src, y + 1, x - 1, h, w)  + 10.0 * get_pixel_clamp(src, y + 1, x, h, w)   + 3.0 * get_pixel_clamp(src, y + 1, x + 1, h, w)
    ) / 32.0
    return gy

@ti.kernel
def compute_conductivity_map(
    src: ti.types.ndarray(ti.f32, ndim=2),
    conductivity: ti.types.ndarray(ti.f32, ndim=2),
    h: int, w: int,
    k: ti.f32
):
    """Pass 1: Menghitung koefisien konduktivitas difusi Perona-Malik II."""
    ti.loop_config(block_dim=256)
    for y, x in ti.ndrange(h, w):
        gx = compute_scharr_gx(src, y, x, h, w)
        gy = compute_scharr_gy(src, y, x, h, w)
        grad_sq = gx * gx + gy * gy
        conductivity[y, x] = 1.0 / (1.0 + grad_sq / (k * k))

@ti.kernel
def fed_diffusion_step(
    src: ti.types.ndarray(ti.f32, ndim=2),
    dst: ti.types.ndarray(ti.f32, ndim=2),
    conductivity: ti.types.ndarray(ti.f32, ndim=2),
    h: int, w: int,
    tau: ti.f32
):
    """Pass 2: Melakukan satu iterasi skema Fast Explicit Diffusion (FED)."""
    ti.loop_config(block_dim=256)
    for y, x in ti.ndrange(h, w):
        if y > 0 and y < h - 1 and x > 0 and x < w - 1:
            c_center = conductivity[y, x]
            c_left   = conductivity[y, x - 1]
            c_right  = conductivity[y, x + 1]
            c_up     = conductivity[y - 1, x]
            c_down   = conductivity[y + 1, x]
            
            # Arus difusi spasial (flow)
            flow_x = (c_right + c_center) * (src[y, x + 1] - src[y, x]) - (c_center + c_left) * (src[y, x] - src[y, x - 1])
            flow_y = (c_down + c_center) * (src[y + 1, x] - src[y, x]) - (c_center + c_up) * (src[y, x] - src[y - 1, x])
            
            dst[y, x] = src[y, x] + 0.5 * tau * (flow_x + flow_y)
        else:
            dst[y, x] = src[y, x]

@ti.kernel
def compute_hessian_determinant(
    src: ti.types.ndarray(ti.f32, ndim=2),
    hessian_map: ti.types.ndarray(ti.f32, ndim=2),
    h: int, w: int
):
    """Pass 3: Menghitung respon determinan Hessian untuk deteksi keypoint.

    Mengikuti konvensi derivatif multi-skala OpenCV AKAZE: turunan dihitung
    pada `Lsmooth` (gaussian 5x5 sigma=1) dengan kernel derivatif
    `ksize = 3 + 2*(scale - 1)`; pada scale=1 kernelnya Scharr 3x3.
    """
    ti.loop_config(block_dim=256)
    for y, x in ti.ndrange(h, w):
        # Lsmooth: gaussian separable 5x5 (binomial [1,4,6,4,1]/16), clamp border.
        # Sm[ky][kx] disimpan di register lokal (5 nilai per baris cukup untuk
        # stencil Scharr 3x3: baris y-2..y+2).
        sm00 = get_pixel_clamp(src, y - 2, x - 2, h, w)
        sm01 = get_pixel_clamp(src, y - 2, x - 1, h, w)
        sm02 = get_pixel_clamp(src, y - 2, x, h, w)
        sm03 = get_pixel_clamp(src, y - 2, x + 1, h, w)
        sm04 = get_pixel_clamp(src, y - 2, x + 2, h, w)
        sm10 = get_pixel_clamp(src, y - 1, x - 2, h, w)
        sm11 = get_pixel_clamp(src, y - 1, x - 1, h, w)
        sm12 = get_pixel_clamp(src, y - 1, x, h, w)
        sm13 = get_pixel_clamp(src, y - 1, x + 1, h, w)
        sm14 = get_pixel_clamp(src, y - 1, x + 2, h, w)
        sm20 = get_pixel_clamp(src, y, x - 2, h, w)
        sm21 = get_pixel_clamp(src, y, x - 1, h, w)
        sm22 = get_pixel_clamp(src, y, x, h, w)
        sm23 = get_pixel_clamp(src, y, x + 1, h, w)
        sm24 = get_pixel_clamp(src, y, x + 2, h, w)
        sm30 = get_pixel_clamp(src, y + 1, x - 2, h, w)
        sm31 = get_pixel_clamp(src, y + 1, x - 1, h, w)
        sm32 = get_pixel_clamp(src, y + 1, x, h, w)
        sm33 = get_pixel_clamp(src, y + 1, x + 1, h, w)
        sm34 = get_pixel_clamp(src, y + 1, x + 2, h, w)
        sm40 = get_pixel_clamp(src, y + 2, x - 2, h, w)
        sm41 = get_pixel_clamp(src, y + 2, x - 1, h, w)
        sm42 = get_pixel_clamp(src, y + 2, x, h, w)
        sm43 = get_pixel_clamp(src, y + 2, x + 1, h, w)
        sm44 = get_pixel_clamp(src, y + 2, x + 2, h, w)
        w2 = 0.0625
        w1 = 0.25
        w0 = 0.375
        # gaussian 5x5 di 25 tap
        g00 = w2 * (w2 * sm00 + w1 * sm01 + w0 * sm02 + w1 * sm03 + w2 * sm04)
        g01 = w1 * (w2 * sm00 + w1 * sm01 + w0 * sm02 + w1 * sm03 + w2 * sm04)
        g02 = w0 * (w2 * sm00 + w1 * sm01 + w0 * sm02 + w1 * sm03 + w2 * sm04)
        g03 = w1 * (w2 * sm00 + w1 * sm01 + w0 * sm02 + w1 * sm03 + w2 * sm04)
        g04 = w2 * (w2 * sm00 + w1 * sm01 + w0 * sm02 + w1 * sm03 + w2 * sm04)
        g10 = w2 * (w2 * sm10 + w1 * sm11 + w0 * sm12 + w1 * sm13 + w2 * sm14)
        g11 = w1 * (w2 * sm10 + w1 * sm11 + w0 * sm12 + w1 * sm13 + w2 * sm14)
        g12 = w0 * (w2 * sm10 + w1 * sm11 + w0 * sm12 + w1 * sm13 + w2 * sm14)
        g13 = w1 * (w2 * sm10 + w1 * sm11 + w0 * sm12 + w1 * sm13 + w2 * sm14)
        g14 = w2 * (w2 * sm10 + w1 * sm11 + w0 * sm12 + w1 * sm13 + w2 * sm14)
        g20 = w2 * (w2 * sm20 + w1 * sm21 + w0 * sm22 + w1 * sm23 + w2 * sm24)
        g21 = w1 * (w2 * sm20 + w1 * sm21 + w0 * sm22 + w1 * sm23 + w2 * sm24)
        g22 = w0 * (w2 * sm20 + w1 * sm21 + w0 * sm22 + w1 * sm23 + w2 * sm24)
        g23 = w1 * (w2 * sm20 + w1 * sm21 + w0 * sm22 + w1 * sm23 + w2 * sm24)
        g24 = w2 * (w2 * sm20 + w1 * sm21 + w0 * sm22 + w1 * sm23 + w2 * sm24)
        g30 = w2 * (w2 * sm30 + w1 * sm31 + w0 * sm32 + w1 * sm33 + w2 * sm34)
        g31 = w1 * (w2 * sm30 + w1 * sm31 + w0 * sm32 + w1 * sm33 + w2 * sm34)
        g32 = w0 * (w2 * sm30 + w1 * sm31 + w0 * sm32 + w1 * sm33 + w2 * sm34)
        g33 = w1 * (w2 * sm30 + w1 * sm31 + w0 * sm32 + w1 * sm33 + w2 * sm34)
        g34 = w2 * (w2 * sm30 + w1 * sm31 + w0 * sm32 + w1 * sm33 + w2 * sm34)
        g40 = w2 * (w2 * sm40 + w1 * sm41 + w0 * sm42 + w1 * sm43 + w2 * sm44)
        g41 = w1 * (w2 * sm40 + w1 * sm41 + w0 * sm42 + w1 * sm43 + w2 * sm44)
        g42 = w0 * (w2 * sm40 + w1 * sm41 + w0 * sm42 + w1 * sm43 + w2 * sm44)
        g43 = w1 * (w2 * sm40 + w1 * sm41 + w0 * sm42 + w1 * sm43 + w2 * sm44)
        g44 = w2 * (w2 * sm40 + w1 * sm41 + w0 * sm42 + w1 * sm43 + w2 * sm44)

        # Derivatif kedua Scharr 3x3 pada field ter-smoothing.
        lxx = (
            -3.0 * (g13 - g11) - 10.0 * (g23 - g21) - 3.0 * (g33 - g31)
        ) / 32.0
        lyy = (
            -3.0 * (g31 - g11) - 10.0 * (g32 - g12) - 3.0 * (g33 - g13)
        ) / 32.0
        # lxy: d/dy (d/dx sm) — Scharr-x lalu selisih-y (setara Scharr-y lalu selisih-x)
        lxy = (
            3.0 * (g03 - g01) + 10.0 * (g13 - g11) + 3.0 * (g23 - g21)
            - 3.0 * (g43 - g41) - 10.0 * (g33 - g31) - 3.0 * (g23 - g21)
        ) / 32.0
        det = lxx * lyy - lxy * lxy
        trace = lxx + lyy
        val = 0.0
        # Edge response rejection (kriteria rasio kelengkungan utama r = 10.0 -> (r+1)^2/r = 12.1)
        if det > 0.0 and trace * trace <= 12.1 * det:
            val = det
        hessian_map[y, x] = val


@ti.func
def _akaze_d0_x(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-0 sumbu-x OpenCV: [norm, ..., w*norm, ..., norm]."""
    ww = 10.0 / 3.0
    norm = 1.0 / (2.0 * ti.cast(scale, ti.f32) * (ww + 2.0))
    acc = ww * norm * get_pixel_clamp(src, y, x, h, w)
    for k in range(scale):
        acc = acc + norm * (get_pixel_clamp(src, y, x - k - 1, h, w) + get_pixel_clamp(src, y, x + k + 1, h, w))
    return acc

@ti.func
def _akaze_d1_x(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-1 sumbu-x OpenCV: [-1, 0, ..., 0, +1]."""
    return get_pixel_clamp(src, y, x + scale, h, w) - get_pixel_clamp(src, y, x - scale, h, w)

@ti.func
def _akaze_d0_y(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-0 sumbu-y OpenCV."""
    ww = 10.0 / 3.0
    norm = 1.0 / (2.0 * ti.cast(scale, ti.f32) * (ww + 2.0))
    acc = ww * norm * get_pixel_clamp(src, y, x, h, w)
    for k in range(scale):
        acc = acc + norm * (get_pixel_clamp(src, y - k - 1, x, h, w) + get_pixel_clamp(src, y + k + 1, x, h, w))
    return acc

@ti.func
def _akaze_d1_y(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-1 sumbu-y OpenCV."""
    return get_pixel_clamp(src, y + scale, x, h, w) - get_pixel_clamp(src, y - scale, x, h, w)

@ti.func
def _akaze_d0_x(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-0 sumbu-x OpenCV: [norm, ..., w*norm, ..., norm]."""
    ww = 10.0 / 3.0
    norm = 1.0 / (2.0 * ti.cast(scale, ti.f32) * (ww + 2.0))
    acc = ww * norm * get_pixel_clamp(src, y, x, h, w)
    for k in range(scale):
        acc = acc + norm * (get_pixel_clamp(src, y, x - k - 1, h, w) + get_pixel_clamp(src, y, x + k + 1, h, w))
    return acc

@ti.func
def _akaze_d1_x(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-1 sumbu-x OpenCV: [-1, 0, ..., 0, +1]."""
    return get_pixel_clamp(src, y, x + scale, h, w) - get_pixel_clamp(src, y, x - scale, h, w)

@ti.func
def _akaze_d0_y(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-0 sumbu-y OpenCV."""
    ww = 10.0 / 3.0
    norm = 1.0 / (2.0 * ti.cast(scale, ti.f32) * (ww + 2.0))
    acc = ww * norm * get_pixel_clamp(src, y, x, h, w)
    for k in range(scale):
        acc = acc + norm * (get_pixel_clamp(src, y - k - 1, x, h, w) + get_pixel_clamp(src, y + k + 1, x, h, w))
    return acc

@ti.func
def _akaze_d1_y(src: ti.template(), y: int, x: int, h: int, w: int, scale: int) -> ti.f32:
    """Kernel order-1 sumbu-y OpenCV."""
    return get_pixel_clamp(src, y + scale, x, h, w) - get_pixel_clamp(src, y - scale, x, h, w)

@ti.kernel
def compute_scale_normalized_hessian(
    src: ti.types.ndarray(ti.f32, ndim=2),
    hessian_map: ti.types.ndarray(ti.f32, ndim=2),
    h: int, w: int,
    sigma_norm: ti.f32,
):
    """Determinan Hessian dengan kernel derivatif multi-skala OpenCV AKAZE.

    Meniru `nldiffusion_functions.cpp` + `AKAZEFeatures.cpp` OpenCV:
    - esigma (sigma_norm) menentukan scale = round(esigma*1.5),
      ksize = 3 + 2*(scale-1); kernel order-0 [norm, ..., w*norm, ..., norm]
      dengan w = 10/3, order-1 [-1, 0, ..., 0, +1]; tanpa gaussian
      tambahan (turunan langsung pada level nonlinier, sesuai sim pemenang
      `sim_akaze_noblur_topk.py`).
    - Determinan dinormalisasi skala: det * scale^4.
    """
    ti.loop_config(block_dim=256)
    for y, x in ti.ndrange(h, w):
        scale = ti.cast(ti.round(sigma_norm * 1.5), ti.i32)
        if scale < 1:
            scale = 1
        lxx = _akaze_d1_x(src, y, x, h, w, scale)
        lxy = _akaze_d0_y(src, y, x, h, w, scale)
        lyy = _akaze_d1_y(src, y, x, h, w, scale)
        det = (lxx * lyy - lxy * lxy) * ti.cast(scale, ti.f32) ** 4
        trace = lxx + lyy
        val = 0.0
        if det > 0.0 and trace * trace <= 12.1 * det:
            val = det
        hessian_map[y, x] = val
@ti.kernel
def extract_scale_space_keypoints(
    hessian_prev: ti.types.ndarray(ti.f32, ndim=2),
    hessian_curr: ti.types.ndarray(ti.f32, ndim=2),
    hessian_next: ti.types.ndarray(ti.f32, ndim=2),
    keypoints: ti.types.ndarray(ti.f32, ndim=2),
    counter: ti.types.ndarray(ti.i32, ndim=1),
    h: int, w: int,
    margin: int,
    max_kps: int,
    threshold: ti.f32,
):
    """Ekstremum 3x3x3 penuh; kandidat ditulis ke buffer (n = counter).

    Seleksi top-k berbasis skor dilakukan di tingkat pemanggil
    (`canonicalize_keypoints_kernel` menerima skor, lihat `_match`),
    kernel ini hanya menyaring kandidat lolos threshold 3x3x3.
    """
    ti.loop_config(block_dim=128)
    for y, x in ti.ndrange(h, w):
        score = hessian_curr[y, x]
        ok = 0
        if margin <= y < h - margin and margin <= x < w - margin and score > threshold:
            ok = 1
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    is_center = 0
                    if dy == 0:
                        if dx == 0:
                            is_center = 1
                    if is_center == 0:
                        if score <= hessian_curr[y + dy, x + dx]:
                            ok = 0
                        if score <= hessian_prev[y + dy, x + dx]:
                            ok = 0
                        if score <= hessian_next[y + dy, x + dx]:
                            ok = 0
        if ok == 1:
            idx = ti.atomic_add(counter[0], 1)
            if idx < keypoints.shape[0]:
                keypoints[idx, 0] = ti.cast(y, ti.f32)
                keypoints[idx, 1] = ti.cast(x, ti.f32)


@ti.kernel
def extract_grid_keypoints(
    hessian_map: ti.types.ndarray(ti.f32, ndim=2),
    keypoints: ti.types.ndarray(ti.f32, ndim=2), 
    counter: ti.types.ndarray(ti.i32, ndim=1),
    h: int, w: int,
    grid_size: int,
    threshold: ti.f32
):
    """Pass 4: ANMS berbasis grid dengan sub-pixel paraboloid fitting."""
    grid_h = h // grid_size
    grid_w = w // grid_size

    ti.loop_config(block_dim=128)
    for gy, gx in ti.ndrange(grid_h, grid_w):
        best_score = 0.0
        best_x = -1
        best_y = -1
        
        start_y = gy * grid_size
        start_x = gx * grid_size
        end_y = ti.min(start_y + grid_size, h - 3)
        end_x = ti.min(start_x + grid_size, w - 3)
        
        for y in range(ti.max(3, start_y), end_y):
            for x in range(ti.max(3, start_x), end_x):
                s = hessian_map[y, x]
                if s > best_score:
                    best_score = s
                    best_x = x
                    best_y = y
                    
        if best_score > threshold:
            idx = ti.atomic_add(counter[0], 1)
            if idx < keypoints.shape[0]:
                dy = 0.0
                dx = 0.0
                
                # Sub-pixel interpolation (paraboloid fitting)
                if 1 <= best_y < h - 1 and 1 <= best_x < w - 1:
                    s_center = hessian_map[best_y, best_x]
                    s_left   = hessian_map[best_y, best_x - 1]
                    s_right  = hessian_map[best_y, best_x + 1]
                    s_up     = hessian_map[best_y - 1, best_x]
                    s_down   = hessian_map[best_y + 1, best_x]
                    
                    denom_x = 2.0 * s_center - s_left - s_right
                    if denom_x > 1e-5:
                        dx = 0.5 * (s_right - s_left) / denom_x
                        
                    denom_y = 2.0 * s_center - s_up - s_down
                    if denom_y > 1e-5:
                        dy = 0.5 * (s_down - s_up) / denom_y
                        
                    dx = ti.max(-0.5, ti.min(0.5, dx))
                    dy = ti.max(-0.5, ti.min(0.5, dy))

                keypoints[idx, 0] = ti.cast(best_y, ti.f32) + dy
                keypoints[idx, 1] = ti.cast(best_x, ti.f32) + dx


@ti.kernel
def canonicalize_keypoints_kernel(
    source_keypoints: ti.types.ndarray(ti.f32, ndim=2),
    destination_keypoints: ti.types.ndarray(ti.f32, ndim=2),
    counter: ti.types.ndarray(ti.i32, ndim=1),
    keep_limit: ti.i32,
):
    """Canonicalize compacted keypoints without a host round-trip."""
    source_capacity = source_keypoints.shape[0]
    destination_capacity = destination_keypoints.shape[0]
    requested = ti.max(0, keep_limit)
    count = ti.max(0, counter[0])
    count = ti.min(count, source_capacity)
    keep_count = ti.min(count, ti.min(requested, destination_capacity))

    # Match the legacy NumPy lexsort order, including duplicate coordinates.
    for source_index in range(count):
        y_value = source_keypoints[source_index, 0]
        x_value = source_keypoints[source_index, 1]
        rank = 0
        for other_index in range(count):
            other_y = source_keypoints[other_index, 0]
            other_x = source_keypoints[other_index, 1]
            # Bentuk flag, setara dengan rantai `or` bersarang: frontend AOT tidak
            # punya `or` pada kondisi bersarang berkurung (terukur pada kernel ini).
            rank_add = 0
            if other_y < y_value:
                rank_add = 1
            if other_y == y_value:
                if other_x < x_value:
                    rank_add = 1
                if other_x == x_value:
                    if other_index < source_index:
                        rank_add = 1
            if rank_add == 1:
                rank += 1
        if rank < keep_count:
            destination_keypoints[rank, 0] = y_value
            destination_keypoints[rank, 1] = x_value

    for destination_index in range(destination_capacity):
        if destination_index >= keep_count:
            destination_keypoints[destination_index, 0] = 0.0
            destination_keypoints[destination_index, 1] = 0.0

    counter[0] = keep_count


@ti.kernel
def compact_matches_to_points_kernel(
    results: ti.types.ndarray(ti.f32, ndim=2),
    result_offset: ti.i32,
    segment_length: ti.i32,
    coordinate_scale: ti.f32,
    output_offset: ti.i32,
    segment_index: ti.i32,
    segment_counts: ti.types.ndarray(ti.i32, ndim=1),
    points_ref: ti.types.ndarray(ti.f32, ndim=2),
    points_supp: ti.types.ndarray(ti.f32, ndim=2),
    counter: ti.types.ndarray(ti.i32, ndim=1),
):
    """Compact one packed-match segment into a resident point segment."""
    first = ti.max(0, result_offset)
    available = ti.max(0, results.shape[0] - first)
    length = ti.min(ti.max(0, segment_length), available)
    valid_count = 0
    # Keep the bounded prefix scan deterministic while avoiding O(N^2) work.
    ti.loop_config(serialize=True)
    for index in range(length):
        row = first + index
        if results[row, 5] > 0.5:
            destination = output_offset + valid_count
            if destination < points_ref.shape[0]:
                points_ref[destination, 0] = results[row, 0] * coordinate_scale
                points_ref[destination, 1] = results[row, 1] * coordinate_scale
                points_supp[destination, 0] = results[row, 2] * coordinate_scale
                points_supp[destination, 1] = results[row, 3] * coordinate_scale
            valid_count += 1
    counter[0] = valid_count
    if segment_index >= 0 and segment_index < segment_counts.shape[0]:
        segment_counts[segment_index] = valid_count


@ti.kernel
def pack_compacted_points_kernel(
    segmented_ref: ti.types.ndarray(ti.f32, ndim=2),
    segmented_supp: ti.types.ndarray(ti.f32, ndim=2),
    segment_offsets: ti.types.ndarray(ti.i32, ndim=1),
    segment_counts: ti.types.ndarray(ti.i32, ndim=1),
    segment_count: ti.i32,
    points_ref: ti.types.ndarray(ti.f32, ndim=2),
    points_supp: ti.types.ndarray(ti.f32, ndim=2),
    counter: ti.types.ndarray(ti.i32, ndim=1),
):
    """Pack all resident pyramid point segments into one contiguous view."""
    level_count = ti.min(
        ti.max(0, segment_count),
        ti.min(segment_offsets.shape[0], segment_counts.shape[0]),
    )
    destination_offset = 0
    total = 0
    ti.loop_config(serialize=True)
    for segment in range(level_count):
        count = ti.max(0, segment_counts[segment])
        source_offset = ti.max(0, segment_offsets[segment])

        for local_index in range(count):
            source_index = source_offset + local_index
            destination_index = destination_offset + local_index
            if (
                source_index < segmented_ref.shape[0]
                and destination_index < points_ref.shape[0]
            ):
                points_ref[destination_index, 0] = segmented_ref[source_index, 0]
                points_ref[destination_index, 1] = segmented_ref[source_index, 1]
                points_supp[destination_index, 0] = segmented_supp[source_index, 0]
                points_supp[destination_index, 1] = segmented_supp[source_index, 1]
        destination_offset += count
        total += count
    counter[0] = ti.min(total, points_ref.shape[0])

@ti.func
def centroid_cos(src: ti.template(), cy: int, cx: int, h: int, w: int) -> ti.f32:
    """cos(atan2(m01, m10)) = m10/r, tanpa panggilan sudut.

    Frontend AOT tidak punya `atan2` (subset: min/max/abs/sqrt/floor/ceil/round/dot/norm),
    dan pemakainya hanya butuh cos/sin — identitas sudut-vektor memberi hasil yang sama
    untuk kedua frontend. Kasus momen nol: sudut asli 0.0 → cos 1.0, sin 0.0.
    """
    m10 = 0.0
    m01 = 0.0
    for u in range(-15, 16):
        for v in range(-15, 16):
            if u*u + v*v <= 225:
                ny = cy + u
                nx = cx + v
                if ny >= 0 and ny < h and nx >= 0 and nx < w:
                    val = src[ny, nx]
                    m10 += float(v) * val
                    m01 += float(u) * val
    r = ti.sqrt(m10 * m10 + m01 * m01)
    result = 1.0
    if r > 1e-12:
        result = m10 / r
    return result


@ti.func
def centroid_sin(src: ti.template(), cy: int, cx: int, h: int, w: int) -> ti.f32:
    """sin(atan2(m01, m10)) = m01/r (pasangan `centroid_cos`)."""
    m10 = 0.0
    m01 = 0.0
    for u in range(-15, 16):
        for v in range(-15, 16):
            if u*u + v*v <= 225:
                ny = cy + u
                nx = cx + v
                if ny >= 0 and ny < h and nx >= 0 and nx < w:
                    val = src[ny, nx]
                    m10 += float(v) * val
                    m01 += float(u) * val
    r = ti.sqrt(m10 * m10 + m01 * m01)
    result = 0.0
    if r > 1e-12:
        result = m01 / r
    return result

@ti.func
def mlbd_cell_sums(
    src: ti.types.ndarray(),
    cy: int, cx: int, h: int, w: int,
    cos_a: float, sin_a: float,
    cell: int, grid: int, extent: float,
) -> ti.types.vector(3, ti.f32):
    """(sum I, sum Gu, sum Gv) for one M-LDB cell, sampled on a 4x4 grid.

    The 2x2/3x3/4x4 accumulators were `ti.Vector` of 4/9/16 components with runtime
    indexing; the native subset has 2, 3 or 4 components only, so the sums are computed
    per cell on demand instead. Same samples, same arithmetic, more work (each cell is
    summed once per comparison that reads it).
    """
    cell_size = extent / float(grid)
    row = cell // grid
    col = cell % grid
    u_min = -extent * 0.5 + float(col) * cell_size
    v_min = -extent * 0.5 + float(row) * cell_size
    step = cell_size * 0.25
    acc_i = 0.0
    acc_u = 0.0
    acc_v = 0.0
    for sy in ti.static(range(4)):
        for sx in ti.static(range(4)):
            u = u_min + (float(sx) + 0.5) * step
            v = v_min + (float(sy) + 0.5) * step
            rx = u * cos_a - v * sin_a
            ry = u * sin_a + v * cos_a
            px = cx + int(rx)
            py = cy + int(ry)
            val = get_pixel_clamp(src, py, px, h, w)
            gx = 0.5 * (get_pixel_clamp(src, py, px + 1, h, w) - get_pixel_clamp(src, py, px - 1, h, w))
            gy = 0.5 * (get_pixel_clamp(src, py + 1, px, h, w) - get_pixel_clamp(src, py - 1, px, h, w))
            acc_i += val
            acc_u += gx * cos_a + gy * sin_a
            acc_v += -gx * sin_a + gy * cos_a
    return ti.Vector([acc_i, acc_u, acc_v])


@ti.kernel
def compute_descriptors_kernel(
    src: ti.types.ndarray(ti.f32, ndim=2),
    kps: ti.types.ndarray(ti.f32, ndim=2),
    pattern: ti.types.ndarray(ti.f32, ndim=2),
    desc: ti.types.ndarray(ti.i32, ndim=2),
    counter: ti.types.ndarray(ti.i32, ndim=1),
    h: int, w: int
):
    """Mengekstrak deskriptor M-LDB (486-bit binary) di GPU sesuai paper asli AKAZE."""
    num_kps = counter[0]
    ti.loop_config(block_dim=64)
    for i in range(kps.shape[0]):
        if i < num_kps:
            cy = int(kps[i, 0])
            cx = int(kps[i, 1])

            cos_a = centroid_cos(src, cy, cx, h, w)
            sin_a = centroid_sin(src, cy, cx, h, w)

            for d in ti.static(range(16)):
                desc[i, d] = 0

            bit_idx = 0

            # --- Level 1: Grid 2x2 (6 perbandingan, 18 bit) ---
            for a in range(4):
                sums_a = mlbd_cell_sums(src, cy, cx, h, w, cos_a, sin_a, a, 2, 20.0)
                for b in range(a + 1, 4):
                    sums_b = mlbd_cell_sums(src, cy, cx, h, w, cos_a, sin_a, b, 2, 20.0)
                    if sums_a[0] > sums_b[0]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1
                    if sums_a[1] > sums_b[1]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1
                    if sums_a[2] > sums_b[2]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1

            # --- Level 2: Grid 3x3 (36 perbandingan, 108 bit) ---
            for a in range(9):
                sums_a = mlbd_cell_sums(src, cy, cx, h, w, cos_a, sin_a, a, 3, 20.0)
                for b in range(a + 1, 9):
                    sums_b = mlbd_cell_sums(src, cy, cx, h, w, cos_a, sin_a, b, 3, 20.0)
                    if sums_a[0] > sums_b[0]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1
                    if sums_a[1] > sums_b[1]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1
                    if sums_a[2] > sums_b[2]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1

            # --- Level 3: Grid 4x4 (120 perbandingan, 360 bit) ---
            for a in range(16):
                sums_a = mlbd_cell_sums(src, cy, cx, h, w, cos_a, sin_a, a, 4, 20.0)
                for b in range(a + 1, 16):
                    sums_b = mlbd_cell_sums(src, cy, cx, h, w, cos_a, sin_a, b, 4, 20.0)
                    if sums_a[0] > sums_b[0]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1
                    if sums_a[1] > sums_b[1]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1
                    if sums_a[2] > sums_b[2]:
                        desc[i, bit_idx // 32] = desc[i, bit_idx // 32] | (1 << (bit_idx % 32))
                    bit_idx += 1

@ti.func
def popcount32(x: ti.u32) -> int:
    """Popcount 32-bit.

    `taichi.math.popcnt` tidak tersedia di Taichi 1.7.4 (ImportError saat import modul), dan
    frontend AOT `.tcm` tidak memiliki builtin-nya; paralel bit-add ini identik secara hasil
    untuk u32 dan berjalan di kedua frontend.
    Bit-31 diisolasi dulu: shift aritmetika pada i32 dengan bit-31 aktif menyebar
    sign bit dan menghasilkan hitungan salah (pola yang sama dengan pitfall
    i32 popcount di knowledge/06_pitfalls_and_fixes.md).
    """
    sign_bit = (x >> 31) & 1
    c = x & 0x7FFFFFFF
    c = c - ((c >> 1) & 0x55555555)
    c = (c & 0x33333333) + ((c >> 2) & 0x33333333)
    c = (c + (c >> 4)) & 0x0F0F0F0F
    return ti.cast(((c * 0x01010101) >> 24) + sign_bit, ti.i32)

@ti.kernel
def hamming_matcher_kernel(
    desc1: ti.types.ndarray(ti.i32, ndim=2),
    desc2: ti.types.ndarray(ti.i32, ndim=2),
    matches: ti.types.ndarray(ti.i32, ndim=2),
    counter1: ti.types.ndarray(ti.i32, ndim=1),
    counter2: ti.types.ndarray(ti.i32, ndim=1),
    ratio_threshold: ti.f32
):
    """Pencocokan deskriptor Hamming dengan Lowe's Ratio Test, Register Caching, dan Early Pruning di GPU (untuk 486-bit M-LDB)."""
    num_kps1 = counter1[0]
    num_kps2 = counter2[0]
    ti.loop_config(block_dim=64)
    for i in range(desc1.shape[0]):
        if i < num_kps1:
            best_j = -1
            best_dist = 512
            second_best_dist = 512
            
            # L0 Register Cache: Cache 16 kata (512-bit) deskriptor query ke register thread lokal
            d1_0 = desc1[i, 0]
            d1_1 = desc1[i, 1]
            d1_2 = desc1[i, 2]
            d1_3 = desc1[i, 3]
            d1_4 = desc1[i, 4]
            d1_5 = desc1[i, 5]
            d1_6 = desc1[i, 6]
            d1_7 = desc1[i, 7]
            d1_8 = desc1[i, 8]
            d1_9 = desc1[i, 9]
            d1_10 = desc1[i, 10]
            d1_11 = desc1[i, 11]
            d1_12 = desc1[i, 12]
            d1_13 = desc1[i, 13]
            d1_14 = desc1[i, 14]
            d1_15 = desc1[i, 15]
            
            for j in range(desc2.shape[0]):
                if j < num_kps2:
                    # Tahap 1: Evaluasi 8 kata pertama (256-bit)
                    dist1 = (
                        popcount32(ti.cast(d1_0 ^ desc2[j, 0], ti.u32)) +
                        popcount32(ti.cast(d1_1 ^ desc2[j, 1], ti.u32)) +
                        popcount32(ti.cast(d1_2 ^ desc2[j, 2], ti.u32)) +
                        popcount32(ti.cast(d1_3 ^ desc2[j, 3], ti.u32)) +
                        popcount32(ti.cast(d1_4 ^ desc2[j, 4], ti.u32)) +
                        popcount32(ti.cast(d1_5 ^ desc2[j, 5], ti.u32)) +
                        popcount32(ti.cast(d1_6 ^ desc2[j, 6], ti.u32)) +
                        popcount32(ti.cast(d1_7 ^ desc2[j, 7], ti.u32))
                    )
                    
                    # Early Pruning: Evaluasi tahap 2 hanya jika jarak parsial berpotensi < second_best_dist dan <= 152
                    if dist1 < second_best_dist and dist1 <= AKAZE_MAX_HAMMING_DISTANCE:
                        dist2 = (
                            popcount32(ti.cast(d1_8 ^ desc2[j, 8], ti.u32)) +
                            popcount32(ti.cast(d1_9 ^ desc2[j, 9], ti.u32)) +
                            popcount32(ti.cast(d1_10 ^ desc2[j, 10], ti.u32)) +
                            popcount32(ti.cast(d1_11 ^ desc2[j, 11], ti.u32)) +
                            popcount32(ti.cast(d1_12 ^ desc2[j, 12], ti.u32)) +
                            popcount32(ti.cast(d1_13 ^ desc2[j, 13], ti.u32)) +
                            popcount32(ti.cast(d1_14 ^ desc2[j, 14], ti.u32)) +
                            popcount32(ti.cast(d1_15 ^ desc2[j, 15], ti.u32))
                        )
                        dist = dist1 + dist2
                        if dist < best_dist:
                            second_best_dist = best_dist
                            best_dist = dist
                            best_j = j
                        elif dist < second_best_dist:
                            second_best_dist = dist
                            
            if (
                float(best_dist) <= float(second_best_dist) * ratio_threshold
                and best_dist <= AKAZE_MAX_HAMMING_DISTANCE
            ):
                matches[i, 0] = best_j
                matches[i, 1] = best_dist
            else:
                matches[i, 0] = -1
                matches[i, 1] = -1

@ti.kernel
def pack_matches_kernel(
    kps1: ti.types.ndarray(ti.f32, ndim=2),
    kps2: ti.types.ndarray(ti.f32, ndim=2),
    matches: ti.types.ndarray(ti.i32, ndim=2),
    counter1: ti.types.ndarray(ti.i32, ndim=1),
    counter2: ti.types.ndarray(ti.i32, ndim=1),
    results: ti.types.ndarray(ti.f32, ndim=2)
):
    """Mengemas keypoint koordinat x, y dan kecocokan ke satu buffer hasil float32 di GPU."""
    num_kps1 = counter1[0]
    num_kps2 = counter2[0]
    ti.loop_config(block_dim=256)
    for i in range(kps1.shape[0]):
        if i < num_kps1:
            idx2 = matches[i, 0]
            dist = matches[i, 1]
            if idx2 >= 0 and idx2 < num_kps2:
                results[i, 0] = kps1[i, 1]  # x1
                results[i, 1] = kps1[i, 0]  # y1
                results[i, 2] = kps2[idx2, 1] # x2
                results[i, 3] = kps2[idx2, 0] # y2
                results[i, 4] = ti.cast(dist, ti.f32)
                results[i, 5] = 1.0
            else:
                results[i, 5] = 0.0
        else:
            results[i, 5] = 0.0


@ti.kernel
def pack_matches_offset_kernel(
    kps1: ti.types.ndarray(ti.f32, ndim=2),
    kps2: ti.types.ndarray(ti.f32, ndim=2),
    matches: ti.types.ndarray(ti.i32, ndim=2),
    counter1: ti.types.ndarray(ti.i32, ndim=1),
    counter2: ti.types.ndarray(ti.i32, ndim=1),
    results: ti.types.ndarray(ti.f32, ndim=2),
    result_offset: ti.i32,
):
    """Pack one level into a shared result buffer for a single readback."""
    num_kps1 = counter1[0]
    num_kps2 = counter2[0]
    ti.loop_config(block_dim=256)
    for i in range(kps1.shape[0]):
        out_i = result_offset + i
        if i < num_kps1:
            idx2 = matches[i, 0]
            dist = matches[i, 1]
            if idx2 >= 0 and idx2 < num_kps2:
                results[out_i, 0] = kps1[i, 1]
                results[out_i, 1] = kps1[i, 0]
                results[out_i, 2] = kps2[idx2, 1]
                results[out_i, 3] = kps2[idx2, 0]
                results[out_i, 4] = ti.cast(dist, ti.f32)
                results[out_i, 5] = 1.0
            else:
                results[out_i, 5] = 0.0
        else:
            results[out_i, 5] = 0.0
# Selesai Modul Detektor AKAZE
