"""Host-side NumPy reference fallbacks for AOT API (cv2-free).

These helpers replace the legacy OpenCV host fallbacks in
``taichi_vision.taichi_algorithm.aot_api``. They are only invoked by explicit
host fallback branches (quarantined graph, missing backend artifact, or
non-float32 GPU buffers where the AOT float32 graph must be fed via a host
cast). Parity against the previous OpenCV behavior is recorded per function in
the migration evidence.
"""
from __future__ import annotations

import numpy as np

SOBEL_X_3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y_3 = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
LAPLACIAN_3 = np.array([[2, 0, 2], [0, -8, 0], [2, 0, 2]], dtype=np.float32)


def resize_linear(src, dsize):
    """Bilinear resize matching cv2.INTER_LINEAR pixel-area mapping.

    ``dsize`` follows the cv2 convention ``(width, height)`` and the returned
    array has shape ``(height, width)``.
    """
    dh, dw = int(dsize[1]), int(dsize[0])
    sh, sw = src.shape[:2]
    sx = np.clip((np.arange(dw, dtype=np.float64) + 0.5) * (sw / dw) - 0.5, 0.0, sw - 1.0)
    sy = np.clip((np.arange(dh, dtype=np.float64) + 0.5) * (sh / dh) - 0.5, 0.0, sh - 1.0)
    x0 = np.floor(sx).astype(np.int64)
    x1 = np.minimum(x0 + 1, sw - 1)
    y0 = np.floor(sy).astype(np.int64)
    y1 = np.minimum(y0 + 1, sh - 1)
    fx = (sx - x0).astype(np.float32)
    fy = (sy - y0).astype(np.float32)
    src32 = src.astype(np.float32, copy=False)
    if src32.ndim == 2:
        Ia = src32[np.ix_(y0, x0)]
        Ib = src32[np.ix_(y0, x1)]
        Ic = src32[np.ix_(y1, x0)]
        Id = src32[np.ix_(y1, x1)]
        fxr = fx[np.newaxis, :]
        fyr = fy[:, np.newaxis]
    else:
        Ia = src32[y0][:, x0]
        Ib = src32[y0][:, x1]
        Ic = src32[y1][:, x0]
        Id = src32[y1][:, x1]
        fxr = fx[np.newaxis, :, np.newaxis]
        fyr = fy[:, np.newaxis, np.newaxis]
    return (
        Ia * (1.0 - fxr) * (1.0 - fyr)
        + Ib * fxr * (1.0 - fyr)
        + Ic * (1.0 - fxr) * fyr
        + Id * fxr * fyr
    )


def resize_nearest(src, dsize):
    """Nearest-neighbor resize (cv2.INTER_NEAREST parity, dsize=(w, h))."""
    dh, dw = int(dsize[1]), int(dsize[0])
    sh, sw = src.shape[:2]
    sx = np.clip((np.arange(dw, dtype=np.float64) + 0.5) * (sw / dw) - 0.5, 0.0, sw - 1.0)
    sy = np.clip((np.arange(dh, dtype=np.float64) + 0.5) * (sh / dh) - 0.5, 0.0, sh - 1.0)
    x0 = np.floor(sx + 0.5).astype(np.int64)
    y0 = np.floor(sy + 0.5).astype(np.int64)
    np.clip(x0, 0, sw - 1, out=x0)
    np.clip(y0, 0, sh - 1, out=y0)
    src32 = src.astype(np.float32, copy=False)
    if src32.ndim == 2:
        return src32[np.ix_(y0, x0)]
    return src32[y0][:, x0]


def box_filter(src, kernel_size):
    """Normalized box filter with BORDER_REPLICATE (cv2.boxFilter parity)."""
    work = np.asarray(src)
    k = int(kernel_size)
    r = k // 2
    pad = ((r, r), (r, r)) + (((0, 0),) if work.ndim == 3 else ())
    p = np.pad(work.astype(np.float64), pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    cc = np.zeros((c.shape[0] + 1, c.shape[1] + 1) + c.shape[2:], dtype=np.float64)
    cc[1:, 1:] = c
    s = cc[k:, k:] - cc[:-k, k:] - cc[k:, :-k] + cc[:-k, :-k]
    out = s / float(k * k)
    if np.issubdtype(work.dtype, np.integer):
        return np.clip(np.rint(out), 0, 255).astype(work.dtype) if work.dtype == np.uint8 else np.rint(out).astype(work.dtype)
    return out.astype(work.dtype, copy=False)


def median_filter(src, kernel_size=3):
    """Median filter with BORDER_REPLICATE (cv2.medianBlur parity)."""
    work = np.asarray(src)
    r = int(kernel_size) // 2
    pad = ((r, r), (r, r)) + (((0, 0),) if work.ndim == 3 else ())
    p = np.pad(work, pad, mode="edge")
    h, w = work.shape[:2]
    stack = np.stack(
        [p[r + dy:r + dy + h, r + dx:r + dx + w]
         for dy in range(-r, r + 1) for dx in range(-r, r + 1)],
        axis=0,
    )
    return np.median(stack, axis=0).astype(work.dtype, copy=False)


def filter2d_3x3(src, kernel):
    """3x3 correlation with BORDER_REFLECT_101 (cv2.Sobel/Laplacian parity)."""
    work = np.asarray(src)
    p = np.pad(work.astype(np.float32), 1, mode="reflect")
    h, w = work.shape[:2]
    out_shape = (h, w) if work.ndim == 2 else (h, w, work.shape[2])
    out = np.zeros(out_shape, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


def sobel(src):
    return filter2d_3x3(src, SOBEL_X_3), filter2d_3x3(src, SOBEL_Y_3)


def laplacian(src):
    return filter2d_3x3(src, LAPLACIAN_3)


def phase_correlation(ref, comp, use_hanning):
    """Phase correlation with FFT, optional Hanning, parabolic subpixel."""
    r = np.ascontiguousarray(ref, dtype=np.float32)
    c = np.ascontiguousarray(comp, dtype=np.float32)
    h, w = r.shape[:2]
    if use_hanning:
        hann = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        r = r * hann
        c = c * hann
    R = np.fft.rfft2(r)
    C = np.fft.rfft2(c)
    cs = C * np.conj(R)
    cs /= np.abs(cs) + 1e-12
    corr = np.fft.irfft2(cs, s=r.shape)
    cy, cx = np.unravel_index(np.argmax(corr), corr.shape)

    def _parabolic(cm, c0, cp):
        denom = cm - 2.0 * c0 + cp
        if denom == 0:
            return 0.0
        return float(0.5 * (cm - cp) / denom)

    dy_s = _parabolic(corr[(cy - 1) % h, cx], corr[cy, cx], corr[(cy + 1) % h, cx])
    dx_s = _parabolic(corr[cy, (cx - 1) % w], corr[cy, cx], corr[cy, (cx + 1) % w])
    dy, dx = int(cy), int(cx)
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return float(dx + dx_s), float(dy + dy_s), float(corr[cy, cx])


def bilateral_filter(src, sigma_color, sigma_space):
    """Brute-force bilateral filter with edge padding (cv2.bilateralFilter parity)."""
    work = np.ascontiguousarray(src, dtype=np.float32)
    h, w = work.shape[:2]
    r = max(1, int(np.ceil(sigma_space * 3.0))) if sigma_space > 0 else 1
    pad = ((r, r), (r, r)) + (((0, 0),) if work.ndim == 3 else ())
    p = np.pad(work, pad, mode="edge")
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    gs = np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma_space ** 2)).astype(np.float32)
    acc = np.zeros_like(work)
    wsum = np.zeros_like(work)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            diff = p[r + dy:r + dy + h, r + dx:r + dx + w] - work
            wgt = gs[dy + r, dx + r] * np.exp(-(diff ** 2) / (2.0 * sigma_color ** 2))
            acc += p[r + dy:r + dy + h, r + dx:r + dx + w] * wgt
            wsum += wgt
    return acc / np.maximum(wsum, 1e-12)


def diffusion_inpaint(src, mask, inpaint_radius, iterations=256):
    """Iterative diffusion inpaint (host reference for cv2.INPAINT_TELEA)."""
    work = np.asarray(src, dtype=np.float32)
    m = np.asarray(mask) > 0
    region = m.copy()
    for _ in range(max(1, int(inpaint_radius))):
        grow = region.copy()
        grow[1:, :] |= region[:-1, :]
        grow[:-1, :] |= region[1:, :]
        grow[:, 1:] |= region[:, :-1]
        grow[:, :-1] |= region[:, 1:]
        region = grow
    filled = work.copy()
    pad3 = ((1, 1), (1, 1)) + (((0, 0),) if filled.ndim == 3 else ())
    for _ in range(iterations):
        p = np.pad(filled, pad3, mode="edge")
        avg = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
        filled[region] = avg[region]
    return filled


def canny(src, low_threshold, high_threshold):
    """Host Canny: Gaussian 5x5 sigma 1.4, Sobel, NMS, hysteresis."""
    img = np.asarray(src).astype(np.float32)
    h, w = img.shape[:2]
    r = 2
    ax = np.arange(-r, r + 1, dtype=np.float32)
    g1 = np.exp(-(ax ** 2) / (2.0 * 1.4 ** 2))
    g1 /= g1.sum()
    p = np.pad(img, ((r, r), (r, r)), mode="edge")
    blurred = np.zeros((h, w), dtype=np.float32)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            blurred += g1[dy] * g1[dx] * p[dy:dy + h, dx:dx + w]
    gx = filter2d_3x3(blurred, SOBEL_X_3)
    gy = filter2d_3x3(blurred, SOBEL_Y_3)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    q = np.round((ang + np.pi) / (np.pi / 4.0)).astype(np.int32) % 4
    nms = mag.copy()
    for d, (sy, sx) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1)]):
        sel = q == d
        a = np.roll(np.roll(mag, -sy, axis=0), -sx, axis=1)
        b = np.roll(np.roll(mag, sy, axis=0), sx, axis=1)
        nms[sel & ((mag < a) | (mag < b))] = 0.0
    nms[0, :] = 0.0
    nms[-1, :] = 0.0
    nms[:, 0] = 0.0
    nms[:, -1] = 0.0
    strong = nms >= high_threshold
    weak = (nms >= low_threshold) & ~strong
    edges = strong.copy()
    for _ in range(max(h, w)):
        grow = edges.copy()
        grow[1:, :] |= edges[:-1, :]
        grow[:-1, :] |= edges[1:, :]
        grow[:, 1:] |= edges[:, :-1]
        grow[:, :-1] |= edges[:, 1:]
        new = grow & (edges | weak)
        if np.array_equal(new, edges):
            break
        edges = new
    return edges.astype(np.float32) * 255.0


def guided_filter(guide, src, radius, epsilon):
    """Guided filter using NumPy integral box (cv2.boxFilter REPLICATE parity)."""
    I = np.ascontiguousarray(guide, dtype=np.float32)
    p = np.ascontiguousarray(src, dtype=np.float32)

    def _box(a):
        k = 2 * int(radius) + 1
        r = int(radius)
        ap = np.pad(a.astype(np.float64), ((r, r), (r, r)), mode="edge")
        c = np.cumsum(np.cumsum(ap, axis=0), axis=1)
        cc = np.zeros((c.shape[0] + 1, c.shape[1] + 1), dtype=np.float64)
        cc[1:, 1:] = c
        s = cc[k:, k:] - cc[:-k, k:] - cc[k:, :-k] + cc[:-k, :-k]
        return (s / float(k * k)).astype(np.float32)

    mean_I = _box(I)
    mean_p = _box(p)
    corr_I = _box(I * I)
    corr_Ip = _box(I * p)
    a = (corr_Ip - mean_I * mean_p) / (corr_I - mean_I * mean_I + float(epsilon))
    b = mean_p - a * mean_I
    mean_a = _box(a)
    mean_b = _box(b)
    return mean_a * I + mean_b


def seamless_clone(src, dst, mask, flags, mono_flag, max_iterations=512):
    """Host Poisson image editing (Jacobi) for cv2.seamlessClone parity."""
    src_a = np.asarray(src)
    dst_a = np.asarray(dst)
    m = np.asarray(mask) > 0
    h, w = dst_a.shape[:2]
    ys, xs = np.where(m)
    if len(ys) == 0:
        return dst_a.copy()
    y0, y1 = max(0, int(ys.min()) - 1), min(h, int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(w, int(xs.max()) + 2)
    region_m = m[y0:y1, x0:x1]
    src_r = src_a[y0:y1, x0:x1].astype(np.float32)
    dst_r = dst_a[y0:y1, x0:x1].astype(np.float32)
    if flags == mono_flag:
        gray = 0.299 * src_r[..., 0] + 0.587 * src_r[..., 1] + 0.114 * src_r[..., 2]
        src_r = np.stack([gray] * 3, axis=-1)
    lap = np.zeros_like(src_r)
    for c in range(3):
        s = src_r[..., c]
        l = -4.0 * s
        l[1:, :] += s[:-1, :]
        l[:-1, :] += s[1:, :]
        l[:, 1:] += s[:, :-1]
        l[:, :-1] += s[:, 1:]
        lap[..., c] = l
    f = dst_r.copy()
    for _ in range(max_iterations):
        p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
        nb = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        new = (nb + lap) * 0.25
        f = np.where(region_m[..., np.newaxis], new, dst_r)
    result = np.clip(np.rint(f), 0, 255).astype(dst_a.dtype)
    out = dst_a.copy()
    out[y0:y1, x0:x1] = result
    return out
