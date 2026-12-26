"""Splash SR Taichi AOT Engine — Anisotropic Progressive Block-Splash Kernel SR.

Original Pixel-Refine Super-Resolution algorithm combining:
  1. Anisotropic edge-guided steering kernels from local Structure Tensor.
  2. Progressive Splash Tightening: HR micro-block sample density shrinks the
     splash kernel dynamically as reliable sub-pixel data arrives.
  3. Color-Difference Bayer splatting (G luma + R-G / B-G chroma) for
     joint RAW demosaicing + 2x super-resolution with minimal zipper artifact.
  4. Zero duplicate motion rejection: consumes Spatial Fusion weight maps
     (compute_spatial_weights) and physical noise_sigma (estimate_noise).

All kernels are gather-based (100% deterministic on CUDA/Vulkan/CPU/OpenGL/DX11).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import taichi as ti

_TCM_MODULE_NAME = "splash_sr"


def _resolve_splash_sr_tcm(engine) -> str:
    tcm_root = Path(__file__).resolve().parents[1] / "aot_tcm"
    arch = str(getattr(engine, "arch", getattr(engine, "backend", "cpu"))).strip().lower()
    if "." in arch:
        arch = arch.split(".")[-1]
    if arch in ("dx11", "dx12", "d3d11", "d3d12"):
        arch = "directx"
    defaults = {
        "cuda": "cuda_x86_64_windows_nvidia" if os.name == "nt" else "cuda_arm64_linux_nvidia",
        "vulkan": "vulkan_x86_64_windows" if os.name == "nt" else "vulkan_x86_64_linux",
        "cpu": "cpu_x86_64_windows" if os.name == "nt" else "cpu_x86_64_linux",
        # [DISABLED non-stable backend] "opengl": "opengl_x86_64_windows" if os.name == "nt" else "opengl_x86_64_linux",
        # [DISABLED non-stable backend] "directx": "directx_x86_64_windows",
    }
    target_id = defaults.get(arch, f"{arch}_x86_64_windows")
    for candidate in (
        tcm_root / target_id / f"{_TCM_MODULE_NAME}_{target_id}.tcm",
        tcm_root / f"{_TCM_MODULE_NAME}_{target_id}.tcm",
        tcm_root / f"{_TCM_MODULE_NAME}_{arch}.tcm",
    ):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"Splash SR TCM not found for backend={arch} (target={target_id}) under {tcm_root}"
    )


# ---------------------------------------------------------------------------
# AOT-Compilable Taichi Kernels (Gather-Based, Deterministic)
# ---------------------------------------------------------------------------

@ti.kernel
def splash_sr_structure_tensor_kernel(
    luma: ti.types.ndarray(dtype=ti.f32, ndim=2),
    st_out: ti.types.ndarray(dtype=ti.f32, ndim=3),
    h: ti.i32,
    w: ti.i32,
    k_detail: ti.f32,
    k_flat: ti.f32,
    k_stretch: ti.f32,
    k_shrink: ti.f32,
    noise_sigma: ti.f32,
):
    """Compute local edge normal (e1x, e1y) and anisotropic scales (k_perp, k_par)."""
    grad_thresh = (noise_sigma * 2.5) * (noise_sigma * 2.5) + 1e-6

    for y, x in ti.ndrange(h, w):
        jxx = 0.0
        jxy = 0.0
        jyy = 0.0
        for dy in ti.static(range(-1, 2)):
            for dx in ti.static(range(-1, 2)):
                yy = ti.max(1, ti.min(h - 2, y + dy))
                xx = ti.max(1, ti.min(w - 2, x + dx))
                gx = 0.5 * (luma[yy, xx + 1] - luma[yy, xx - 1])
                gy = 0.5 * (luma[yy + 1, xx] - luma[yy - 1, xx])
                gw = 1.0
                if dy == 0 and dx == 0:
                    gw = 4.0
                elif dy == 0 or dx == 0:
                    gw = 2.0
                jxx += gw * gx * gx
                jxy += gw * gx * gy
                jyy += gw * gy * gy

        jxx *= 0.0625
        jxy *= 0.0625
        jyy *= 0.0625

        trace = jxx + jyy
        diff = jxx - jyy
        disc = ti.sqrt(ti.max(0.0, diff * diff + 4.0 * jxy * jxy))
        l1 = 0.5 * (trace + disc)
        l2 = 0.5 * (trace - disc)

        e1x = 1.0
        e1y = 0.0
        vx = l1 - jyy
        vy = jxy
        norm = ti.sqrt(vx * vx + vy * vy)
        if norm > 1e-9:
            e1x = vx / norm
            e1y = vy / norm

        coherence = ti.sqrt(ti.max(0.0, (l1 - l2) / (l1 + l2 + 1e-7)))
        strength = ti.min(1.0, ti.sqrt(ti.max(0.0, l1 / (l1 + grad_thresh))))

        base_k = k_flat * (1.0 - strength) + k_detail * strength
        aniso = coherence * strength
        k_perp = ti.max(0.32, base_k * (1.0 - k_shrink * aniso))
        k_par = ti.min(1.85, base_k * (1.0 + k_stretch * aniso))

        st_out[y, x, 0] = e1x
        st_out[y, x, 1] = e1y
        st_out[y, x, 2] = k_perp
        st_out[y, x, 3] = k_par


@ti.func
def _cfa_channel(sy: ti.i32, sx: ti.i32, c00: ti.i32, c01: ti.i32, c10: ti.i32, c11: ti.i32) -> ti.i32:
    py = sy & 1
    px = sx & 1
    ch = c00
    if py == 0 and px == 1:
        ch = c01
    elif py == 1 and px == 0:
        ch = c10
    elif py == 1 and px == 1:
        ch = c11
    return ch


@ti.kernel
def splash_sr_density_kernel(
    flow_x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flow_y: ti.types.ndarray(dtype=ti.f32, ndim=2),
    weight_map: ti.types.ndarray(dtype=ti.f32, ndim=2),
    density_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    lr_h: ti.i32,
    lr_w: ti.i32,
    hr_h: ti.i32,
    hr_w: ti.i32,
    scale: ti.i32,
    cfa00: ti.i32,
    cfa01: ti.i32,
    cfa10: ti.i32,
    cfa11: ti.i32,
):
    """Accumulate reliable sub-pixel sample density per HR micro-block.

    For RGB mode, pass cfa00=cfa01=cfa10=cfa11=1 so density accumulates in channel 1.
    """
    inv_scale = 1.0 / ti.cast(scale, ti.f32)
    for yh, xh in ti.ndrange(hr_h, hr_w):
        yc = (ti.cast(yh, ti.f32) + 0.5) * inv_scale - 0.5
        xc = (ti.cast(xh, ti.f32) + 0.5) * inv_scale - 0.5
        yi = ti.cast(ti.floor(yc + 0.5), ti.i32)
        xi = ti.cast(ti.floor(xc + 0.5), ti.i32)

        d0 = 0.0
        d1 = 0.0
        d2 = 0.0
        for dy in ti.static(range(-1, 2)):
            for dx in ti.static(range(-1, 2)):
                sy = yi + dy
                sx = xi + dx
                if 0 <= sy < lr_h and 0 <= sx < lr_w:
                    ry = ti.cast(sy, ti.f32) - flow_y[sy, sx]
                    rx = ti.cast(sx, ti.f32) - flow_x[sy, sx]
                    dist2 = (ry - yc) * (ry - yc) + (rx - xc) * (rx - xc)
                    if dist2 <= 1.25:
                        prox = ti.exp(-1.5 * dist2) * weight_map[sy, sx]
                        ch = _cfa_channel(sy, sx, cfa00, cfa01, cfa10, cfa11)
                        if ch == 0:
                            d0 += prox
                        elif ch == 1:
                            d1 += prox
                        else:
                            d2 += prox
        density_acc[yh, xh, 0] += d0
        density_acc[yh, xh, 1] += d1
        density_acc[yh, xh, 2] += d2


@ti.kernel
def splash_sr_bayer_accum_kernel(
    raw_frame: ti.types.ndarray(dtype=ti.f32, ndim=2),
    g_local: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flow_x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flow_y: ti.types.ndarray(dtype=ti.f32, ndim=2),
    weight_map: ti.types.ndarray(dtype=ti.f32, ndim=2),
    st_ref: ti.types.ndarray(dtype=ti.f32, ndim=3),
    density_map: ti.types.ndarray(dtype=ti.f32, ndim=3),
    color_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    weight_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    lr_h: ti.i32,
    lr_w: ti.i32,
    hr_h: ti.i32,
    hr_w: ti.i32,
    scale: ti.i32,
    cfa00: ti.i32,
    cfa01: ti.i32,
    cfa10: ti.i32,
    cfa11: ti.i32,
    tighten_gamma: ti.f32,
    tighten_min: ti.f32,
    kp_min: ti.f32,
):
    """Joint RAW Bayer demosaic + SR gather kernel (Color-Difference + Progressive Tightening)."""
    inv_scale = 1.0 / ti.cast(scale, ti.f32)
    kl_min = kp_min + 0.06
    kp_c_min = kp_min + 0.11
    kl_c_min = kp_min + 0.21

    for yh, xh in ti.ndrange(hr_h, hr_w):
        yc = (ti.cast(yh, ti.f32) + 0.5) * inv_scale - 0.5
        xc = (ti.cast(xh, ti.f32) + 0.5) * inv_scale - 0.5
        yi = ti.max(0, ti.min(lr_h - 1, ti.cast(ti.floor(yc + 0.5), ti.i32)))
        xi = ti.max(0, ti.min(lr_w - 1, ti.cast(ti.floor(xc + 0.5), ti.i32)))

        e1x = st_ref[yi, xi, 0]
        e1y = st_ref[yi, xi, 1]
        k_perp = st_ref[yi, xi, 2]
        k_par = st_ref[yi, xi, 3]
        e2x = -e1y
        e2y = e1x

        d0 = density_map[yh, xh, 0]
        d1 = density_map[yh, xh, 1]
        d2 = density_map[yh, xh, 2]
        tau_g = ti.max(tighten_min, 1.0 / (1.0 + tighten_gamma * ti.max(0.0, d1 - 0.85)))
        tau_r = ti.max(0.85, 1.0 / (1.0 + 0.15 * ti.max(0.0, d0 - 0.5)))
        tau_b = ti.max(0.85, 1.0 / (1.0 + 0.15 * ti.max(0.0, d2 - 0.5)))

        kp_g = ti.max(kp_min, k_perp * tau_g)
        kl_g = ti.max(kl_min, k_par * tau_g)
        inv_kp_g2 = 1.0 / (kp_g * kp_g)
        inv_kl_g2 = 1.0 / (kl_g * kl_g)

        kp_r = ti.max(kp_c_min, k_perp * 1.25 * tau_r)
        kl_r = ti.max(kl_c_min, k_par * 1.25 * tau_r)
        inv_kp_r2 = 1.0 / (kp_r * kp_r)
        inv_kl_r2 = 1.0 / (kl_r * kl_r)

        kp_b = ti.max(kp_c_min, k_perp * 1.25 * tau_b)
        kl_b = ti.max(kl_c_min, k_par * 1.25 * tau_b)
        inv_kp_b2 = 1.0 / (kp_b * kp_b)
        inv_kl_b2 = 1.0 / (kl_b * kl_b)

        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        w0 = 0.0
        w1 = 0.0
        w2 = 0.0

        for dy in ti.static(range(-2, 3)):
            for dx in ti.static(range(-2, 3)):
                sy = yi + dy
                sx = xi + dx
                if 0 <= sy < lr_h and 0 <= sx < lr_w:
                    w_m = weight_map[sy, sx]
                    if w_m > 1e-4:
                        ry = ti.cast(sy, ti.f32) - flow_y[sy, sx]
                        rx = ti.cast(sx, ti.f32) - flow_x[sy, sx]
                        oy = ry - yc
                        ox = rx - xc
                        u = ox * e1x + oy * e1y
                        v = ox * e2x + oy * e2y
                        u2 = u * u
                        v2 = v * v

                        ch = _cfa_channel(sy, sx, cfa00, cfa01, cfa10, cfa11)
                        val = raw_frame[sy, sx]
                        if ch == 1:
                            wg = w_m * ti.exp(-0.5 * (u2 * inv_kp_g2 + v2 * inv_kl_g2))
                            c1 += wg * val
                            w1 += wg
                        elif ch == 0:
                            wr = w_m * ti.exp(-0.5 * (u2 * inv_kp_r2 + v2 * inv_kl_r2))
                            c0 += wr * (val - g_local[sy, sx])
                            w0 += wr
                        else:
                            wb = w_m * ti.exp(-0.5 * (u2 * inv_kp_b2 + v2 * inv_kl_b2))
                            c2 += wb * (val - g_local[sy, sx])
                            w2 += wb

        color_acc[yh, xh, 0] += c0
        color_acc[yh, xh, 1] += c1
        color_acc[yh, xh, 2] += c2
        weight_acc[yh, xh, 0] += w0
        weight_acc[yh, xh, 1] += w1
        weight_acc[yh, xh, 2] += w2


@ti.kernel
def splash_sr_bayer_finalize_kernel(
    color_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    weight_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ref_rgb: ti.types.ndarray(dtype=ti.f32, ndim=3),
    hr_out: ti.types.ndarray(dtype=ti.f32, ndim=3),
    lr_h: ti.i32,
    lr_w: ti.i32,
    hr_h: ti.i32,
    hr_w: ti.i32,
    scale: ti.i32,
):
    """Normalize accumulated (R-G, G, B-G) into final HR RGB with reference fallback."""
    inv_scale = 1.0 / ti.cast(scale, ti.f32)
    for yh, xh in ti.ndrange(hr_h, hr_w):
        yc = (ti.cast(yh, ti.f32) + 0.5) * inv_scale - 0.5
        xc = (ti.cast(xh, ti.f32) + 0.5) * inv_scale - 0.5
        yi = ti.max(0, ti.min(lr_h - 1, ti.cast(ti.floor(yc + 0.5), ti.i32)))
        xi = ti.max(0, ti.min(lr_w - 1, ti.cast(ti.floor(xc + 0.5), ti.i32)))

        ref_r = ref_rgb[yi, xi, 0]
        ref_g = ref_rgb[yi, xi, 1]
        ref_b = ref_rgb[yi, xi, 2]

        wg = weight_acc[yh, xh, 1]
        g_hr = color_acc[yh, xh, 1] / wg if wg > 1e-5 else ref_g
        wr = weight_acc[yh, xh, 0]
        rg_hr = color_acc[yh, xh, 0] / wr if wr > 1e-5 else (ref_r - ref_g)
        wb = weight_acc[yh, xh, 2]
        bg_hr = color_acc[yh, xh, 2] / wb if wb > 1e-5 else (ref_b - ref_g)

        hr_out[yh, xh, 0] = ti.max(0.0, ti.min(1.0, g_hr + rg_hr))
        hr_out[yh, xh, 1] = ti.max(0.0, ti.min(1.0, g_hr))
        hr_out[yh, xh, 2] = ti.max(0.0, ti.min(1.0, g_hr + bg_hr))


@ti.kernel
def splash_sr_rgb_accum_kernel(
    rgb_frame: ti.types.ndarray(dtype=ti.f32, ndim=3),
    flow_x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flow_y: ti.types.ndarray(dtype=ti.f32, ndim=2),
    weight_map: ti.types.ndarray(dtype=ti.f32, ndim=2),
    st_ref: ti.types.ndarray(dtype=ti.f32, ndim=3),
    density_map: ti.types.ndarray(dtype=ti.f32, ndim=3),
    color_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    weight_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    lr_h: ti.i32,
    lr_w: ti.i32,
    hr_h: ti.i32,
    hr_w: ti.i32,
    scale: ti.i32,
    tighten_gamma: ti.f32,
    tighten_min: ti.f32,
    kp_min: ti.f32,
):
    """RGB Anisotropic + Progressive Splash Tightening gather kernel."""
    inv_scale = 1.0 / ti.cast(scale, ti.f32)
    kl_min = kp_min + 0.06

    for yh, xh in ti.ndrange(hr_h, hr_w):
        yc = (ti.cast(yh, ti.f32) + 0.5) * inv_scale - 0.5
        xc = (ti.cast(xh, ti.f32) + 0.5) * inv_scale - 0.5
        yi = ti.max(0, ti.min(lr_h - 1, ti.cast(ti.floor(yc + 0.5), ti.i32)))
        xi = ti.max(0, ti.min(lr_w - 1, ti.cast(ti.floor(xc + 0.5), ti.i32)))

        e1x = st_ref[yi, xi, 0]
        e1y = st_ref[yi, xi, 1]
        k_perp = st_ref[yi, xi, 2]
        k_par = st_ref[yi, xi, 3]
        e2x = -e1y
        e2y = e1x

        d1 = density_map[yh, xh, 1]
        tau = ti.max(tighten_min, 1.0 / (1.0 + tighten_gamma * ti.max(0.0, d1 - 1.1)))
        kp = ti.max(kp_min, k_perp * tau)
        kl = ti.max(kl_min, k_par * tau)
        inv_kp2 = 1.0 / (kp * kp)
        inv_kl2 = 1.0 / (kl * kl)

        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        wt = 0.0

        for dy in ti.static(range(-2, 3)):
            for dx in ti.static(range(-2, 3)):
                sy = yi + dy
                sx = xi + dx
                if 0 <= sy < lr_h and 0 <= sx < lr_w:
                    w_m = weight_map[sy, sx]
                    if w_m > 1e-4:
                        ry = ti.cast(sy, ti.f32) - flow_y[sy, sx]
                        rx = ti.cast(sx, ti.f32) - flow_x[sy, sx]
                        oy = ry - yc
                        ox = rx - xc
                        u = ox * e1x + oy * e1y
                        v = ox * e2x + oy * e2y
                        w = w_m * ti.exp(-0.5 * (u * u * inv_kp2 + v * v * inv_kl2))
                        c0 += w * rgb_frame[sy, sx, 0]
                        c1 += w * rgb_frame[sy, sx, 1]
                        c2 += w * rgb_frame[sy, sx, 2]
                        wt += w

        color_acc[yh, xh, 0] += c0
        color_acc[yh, xh, 1] += c1
        color_acc[yh, xh, 2] += c2
        weight_acc[yh, xh, 1] += wt


@ti.kernel
def splash_sr_rgb_finalize_kernel(
    color_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    weight_acc: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ref_rgb: ti.types.ndarray(dtype=ti.f32, ndim=3),
    hr_out: ti.types.ndarray(dtype=ti.f32, ndim=3),
    lr_h: ti.i32,
    lr_w: ti.i32,
    hr_h: ti.i32,
    hr_w: ti.i32,
    scale: ti.i32,
):
    """Normalize accumulated RGB into final HR RGB with reference fallback."""
    inv_scale = 1.0 / ti.cast(scale, ti.f32)
    for yh, xh in ti.ndrange(hr_h, hr_w):
        yc = (ti.cast(yh, ti.f32) + 0.5) * inv_scale - 0.5
        xc = (ti.cast(xh, ti.f32) + 0.5) * inv_scale - 0.5
        yi = ti.max(0, ti.min(lr_h - 1, ti.cast(ti.floor(yc + 0.5), ti.i32)))
        xi = ti.max(0, ti.min(lr_w - 1, ti.cast(ti.floor(xc + 0.5), ti.i32)))

        wt = weight_acc[yh, xh, 1]
        if wt > 1e-5:
            inv_w = 1.0 / wt
            hr_out[yh, xh, 0] = ti.max(0.0, ti.min(1.0, color_acc[yh, xh, 0] * inv_w))
            hr_out[yh, xh, 1] = ti.max(0.0, ti.min(1.0, color_acc[yh, xh, 1] * inv_w))
            hr_out[yh, xh, 2] = ti.max(0.0, ti.min(1.0, color_acc[yh, xh, 2] * inv_w))
        else:
            hr_out[yh, xh, 0] = ref_rgb[yi, xi, 0]
            hr_out[yh, xh, 1] = ref_rgb[yi, xi, 1]
            hr_out[yh, xh, 2] = ref_rgb[yi, xi, 2]


# ---------------------------------------------------------------------------
# AOT Runtime Wrapper (Zero Silent GPU->CPU Fallback)
# ---------------------------------------------------------------------------

def _noise_adapted_tightening(raw_sigma: float, splash_strength: float = 1.0) -> tuple[float, float, float]:
    """Derive (tighten_gamma, tighten_min, kp_min) adapting gently to physical noise_sigma."""
    strength = float(np.clip(splash_strength, 0.2, 2.0))
    # Higher noise -> slightly more conservative minimum kernel width so noise is not amplified
    noise_relax = float(np.clip((raw_sigma - 0.008) * 3.5, 0.0, 0.08))
    tighten_gamma = 0.28 * strength
    tighten_min = float(np.clip(0.72 + noise_relax - 0.08 * (strength - 1.0), 0.58, 0.90))
    kp_min = float(np.clip(0.34 + noise_relax - 0.03 * (strength - 1.0), 0.30, 0.44))
    return tighten_gamma, tighten_min, kp_min


class SplashSRAOTEngine:
    """Loads and dispatches splash_sr_<target_id>.tcm via taichi_aot.engine."""

    def __init__(self, engine=None):
        from taichi.aot_engine import get_engine

        self._engine = engine or get_engine()
        self._module = self._engine.load(_resolve_splash_sr_tcm(self._engine))

    @property
    def backend(self) -> str:
        val = getattr(self._engine, "arch", None) or getattr(self._engine, "backend", "unknown")
        return str(val).split(".")[-1].lower()

    def _upload(self, arr: np.ndarray):
        return self._engine.upload(np.ascontiguousarray(arr, dtype=np.float32))

    @staticmethod
    def _release(buf):
        if buf is not None:
            try:
                buf.destroy()
            except Exception:
                pass

    def compute_structure_tensor(
        self,
        luma_lr: np.ndarray,
        *,
        noise_sigma: float = 0.01,
        k_detail: float = 0.68,
        k_flat: float = 1.05,
        k_stretch: float = 0.65,
        k_shrink: float = 0.45,
    ):
        luma_arr = np.ascontiguousarray(luma_lr, dtype=np.float32)
        h, w = luma_arr.shape
        luma_buf = self._upload(luma_arr)
        st_buf = self._engine.allocate((h, w, 4), dtype=np.float32)
        try:
            self._module.run(
                "splash_sr_structure_tensor",
                luma=luma_buf,
                st_out=st_buf,
                h=int(h),
                w=int(w),
                k_detail=float(k_detail),
                k_flat=float(k_flat),
                k_stretch=float(k_stretch),
                k_shrink=float(k_shrink),
                noise_sigma=float(max(noise_sigma, 1e-5)),
            )
            return st_buf
        finally:
            self._release(luma_buf)

    def reconstruct_bayer(
        self,
        raw_frames: Sequence[np.ndarray],
        ref_rgb_guide: np.ndarray,
        flows: Sequence[tuple[np.ndarray, np.ndarray]],
        weights: Sequence[np.ndarray],
        cfa_pattern: np.ndarray,
        *,
        scale: int = 2,
        noise_sigma: float = 0.01,
        splash_strength: float = 1.0,
        edge_sharpness: float = 1.0,
    ) -> np.ndarray:
        """Joint Bayer RAW demosaic + super-resolution on the active AOT backend."""
        n = len(raw_frames)
        if n == 0:
            raise ValueError("raw_frames must be non-empty")
        lr_h, lr_w = raw_frames[0].shape
        hr_h, hr_w = lr_h * int(scale), lr_w * int(scale)

        pat = np.where(np.asarray(cfa_pattern, dtype=np.int32) == 3, 1, np.asarray(cfa_pattern, dtype=np.int32))
        c00, c01, c10, c11 = int(pat[0, 0]), int(pat[0, 1]), int(pat[1, 0]), int(pat[1, 1])

        ref_rgb_arr = np.ascontiguousarray(ref_rgb_guide, dtype=np.float32)
        ref_luma = np.ascontiguousarray(
            0.299 * ref_rgb_arr[..., 0] + 0.587 * ref_rgb_arr[..., 1] + 0.114 * ref_rgb_arr[..., 2],
            dtype=np.float32,
        )
        tighten_gamma, tighten_min, kp_min = _noise_adapted_tightening(noise_sigma, splash_strength)
        k_detail = float(0.68 / np.clip(float(edge_sharpness), 0.5, 1.5))

        st_buf = self.compute_structure_tensor(ref_luma, noise_sigma=noise_sigma, k_detail=k_detail)
        density_buf = self._upload(np.zeros((hr_h, hr_w, 3), dtype=np.float32))
        color_buf = self._upload(np.zeros((hr_h, hr_w, 3), dtype=np.float32))
        weight_buf = self._upload(np.zeros((hr_h, hr_w, 3), dtype=np.float32))
        ref_rgb_buf = self._upload(ref_rgb_arr)
        hr_out_buf = self._engine.allocate((hr_h, hr_w, 3), dtype=np.float32)

        # Precompute green mask for fast local-G estimate per frame
        yy = np.arange(lr_h, dtype=np.int32)[:, None] & 1
        xx = np.arange(lr_w, dtype=np.int32)[None, :] & 1
        g_mask = (pat[yy, xx] == 1).astype(np.float32)
        g_den = np.maximum(
            cv2.boxFilter(g_mask, -1, (3, 3), borderType=cv2.BORDER_REPLICATE), 1e-6
        ).astype(np.float32)

        try:
            # Pass 1: Accumulate HR micro-block sample density across burst
            for k in range(n):
                fx_buf = self._upload(flows[k][0])
                fy_buf = self._upload(flows[k][1])
                wm_buf = self._upload(weights[k])
                try:
                    self._module.run(
                        "splash_sr_density",
                        flow_x=fx_buf,
                        flow_y=fy_buf,
                        weight_map=wm_buf,
                        density_acc=density_buf,
                        lr_h=int(lr_h),
                        lr_w=int(lr_w),
                        hr_h=int(hr_h),
                        hr_w=int(hr_w),
                        scale=int(scale),
                        cfa00=c00,
                        cfa01=c01,
                        cfa10=c10,
                        cfa11=c11,
                    )
                finally:
                    self._release(fx_buf)
                    self._release(fy_buf)
                    self._release(wm_buf)

            # Pass 2: Accumulate Color-Difference + Progressive-Tightened Green
            for k in range(n):
                raw_k = np.ascontiguousarray(raw_frames[k], dtype=np.float32)
                g_local = np.ascontiguousarray(
                    cv2.boxFilter(raw_k * g_mask, -1, (3, 3), borderType=cv2.BORDER_REPLICATE) / g_den,
                    dtype=np.float32,
                )
                raw_buf = self._upload(raw_k)
                gl_buf = self._upload(g_local)
                fx_buf = self._upload(flows[k][0])
                fy_buf = self._upload(flows[k][1])
                wm_buf = self._upload(weights[k])
                try:
                    self._module.run(
                        "splash_sr_bayer_accum",
                        raw_frame=raw_buf,
                        g_local=gl_buf,
                        flow_x=fx_buf,
                        flow_y=fy_buf,
                        weight_map=wm_buf,
                        st_ref=st_buf,
                        density_map=density_buf,
                        color_acc=color_buf,
                        weight_acc=weight_buf,
                        lr_h=int(lr_h),
                        lr_w=int(lr_w),
                        hr_h=int(hr_h),
                        hr_w=int(hr_w),
                        scale=int(scale),
                        cfa00=c00,
                        cfa01=c01,
                        cfa10=c10,
                        cfa11=c11,
                        tighten_gamma=float(tighten_gamma),
                        tighten_min=float(tighten_min),
                        kp_min=float(kp_min),
                    )
                finally:
                    self._release(raw_buf)
                    self._release(gl_buf)
                    self._release(fx_buf)
                    self._release(fy_buf)
                    self._release(wm_buf)

            # Pass 3: Finalize HR RGB
            self._module.run(
                "splash_sr_bayer_finalize",
                color_acc=color_buf,
                weight_acc=weight_buf,
                ref_rgb=ref_rgb_buf,
                hr_out=hr_out_buf,
                lr_h=int(lr_h),
                lr_w=int(lr_w),
                hr_h=int(hr_h),
                hr_w=int(hr_w),
                scale=int(scale),
            )
            self._engine.sync()
            return hr_out_buf.to_numpy()
        finally:
            for buf in (st_buf, density_buf, color_buf, weight_buf, ref_rgb_buf, hr_out_buf):
                self._release(buf)

    def reconstruct_rgb(
        self,
        rgb_frames: Sequence[np.ndarray],
        flows: Sequence[tuple[np.ndarray, np.ndarray]],
        weights: Sequence[np.ndarray],
        *,
        scale: int = 2,
        noise_sigma: float = 0.01,
        splash_strength: float = 1.0,
        edge_sharpness: float = 1.0,
    ) -> np.ndarray:
        """RGB Anisotropic + Progressive Block-Splash SR on the active AOT backend."""
        n = len(rgb_frames)
        if n == 0:
            raise ValueError("rgb_frames must be non-empty")
        lr_h, lr_w = rgb_frames[0].shape[:2]
        hr_h, hr_w = lr_h * int(scale), lr_w * int(scale)

        ref_rgb_arr = np.ascontiguousarray(rgb_frames[0], dtype=np.float32)
        ref_luma = np.ascontiguousarray(
            0.299 * ref_rgb_arr[..., 0] + 0.587 * ref_rgb_arr[..., 1] + 0.114 * ref_rgb_arr[..., 2],
            dtype=np.float32,
        )
        tighten_gamma, tighten_min, kp_min = _noise_adapted_tightening(noise_sigma, splash_strength)
        k_detail = float(0.68 / np.clip(float(edge_sharpness), 0.5, 1.5))

        st_buf = self.compute_structure_tensor(ref_luma, noise_sigma=noise_sigma, k_detail=k_detail)
        density_buf = self._upload(np.zeros((hr_h, hr_w, 3), dtype=np.float32))
        color_buf = self._upload(np.zeros((hr_h, hr_w, 3), dtype=np.float32))
        weight_buf = self._upload(np.zeros((hr_h, hr_w, 3), dtype=np.float32))
        ref_rgb_buf = self._upload(ref_rgb_arr)
        hr_out_buf = self._engine.allocate((hr_h, hr_w, 3), dtype=np.float32)

        try:
            for k in range(n):
                fx_buf = self._upload(flows[k][0])
                fy_buf = self._upload(flows[k][1])
                wm_buf = self._upload(weights[k])
                try:
                    self._module.run(
                        "splash_sr_density",
                        flow_x=fx_buf,
                        flow_y=fy_buf,
                        weight_map=wm_buf,
                        density_acc=density_buf,
                        lr_h=int(lr_h),
                        lr_w=int(lr_w),
                        hr_h=int(hr_h),
                        hr_w=int(hr_w),
                        scale=int(scale),
                        cfa00=1,
                        cfa01=1,
                        cfa10=1,
                        cfa11=1,
                    )
                finally:
                    self._release(fx_buf)
                    self._release(fy_buf)
                    self._release(wm_buf)

            for k in range(n):
                rgb_buf = self._upload(rgb_frames[k])
                fx_buf = self._upload(flows[k][0])
                fy_buf = self._upload(flows[k][1])
                wm_buf = self._upload(weights[k])
                try:
                    self._module.run(
                        "splash_sr_rgb_accum",
                        rgb_frame=rgb_buf,
                        flow_x=fx_buf,
                        flow_y=fy_buf,
                        weight_map=wm_buf,
                        st_ref=st_buf,
                        density_map=density_buf,
                        color_acc=color_buf,
                        weight_acc=weight_buf,
                        lr_h=int(lr_h),
                        lr_w=int(lr_w),
                        hr_h=int(hr_h),
                        hr_w=int(hr_w),
                        scale=int(scale),
                        tighten_gamma=float(tighten_gamma),
                        tighten_min=float(tighten_min),
                        kp_min=float(kp_min),
                    )
                finally:
                    self._release(rgb_buf)
                    self._release(fx_buf)
                    self._release(fy_buf)
                    self._release(wm_buf)

            self._module.run(
                "splash_sr_rgb_finalize",
                color_acc=color_buf,
                weight_acc=weight_buf,
                ref_rgb=ref_rgb_buf,
                hr_out=hr_out_buf,
                lr_h=int(lr_h),
                lr_w=int(lr_w),
                hr_h=int(hr_h),
                hr_w=int(hr_w),
                scale=int(scale),
            )
            self._engine.sync()
            return hr_out_buf.to_numpy()
        finally:
            for buf in (st_buf, density_buf, color_buf, weight_buf, ref_rgb_buf, hr_out_buf):
                self._release(buf)


_SINGLETON_ENGINE: Optional[SplashSRAOTEngine] = None


def get_splash_sr_engine(engine=None) -> SplashSRAOTEngine:
    global _SINGLETON_ENGINE
    if engine is not None:
        return SplashSRAOTEngine(engine=engine)
    from taichi.aot_engine import get_engine

    active = get_engine()
    if _SINGLETON_ENGINE is None or _SINGLETON_ENGINE._engine is not active:
        _SINGLETON_ENGINE = SplashSRAOTEngine(engine=active)
    return _SINGLETON_ENGINE


def reconstruct_splash_sr_bayer(
    raw_frames: Sequence[np.ndarray],
    ref_rgb_guide: np.ndarray,
    flows: Sequence[tuple[np.ndarray, np.ndarray]],
    weights: Sequence[np.ndarray],
    cfa_pattern: np.ndarray,
    *,
    scale: int = 2,
    noise_sigma: float = 0.01,
    splash_strength: float = 1.0,
    edge_sharpness: float = 1.0,
    engine=None,
) -> np.ndarray:
    return get_splash_sr_engine(engine=engine).reconstruct_bayer(
        raw_frames,
        ref_rgb_guide,
        flows,
        weights,
        cfa_pattern,
        scale=scale,
        noise_sigma=noise_sigma,
        splash_strength=splash_strength,
        edge_sharpness=edge_sharpness,
    )


def reconstruct_splash_sr_rgb(
    rgb_frames: Sequence[np.ndarray],
    flows: Sequence[tuple[np.ndarray, np.ndarray]],
    weights: Sequence[np.ndarray],
    *,
    scale: int = 2,
    noise_sigma: float = 0.01,
    splash_strength: float = 1.0,
    edge_sharpness: float = 1.0,
    engine=None,
) -> np.ndarray:
    return get_splash_sr_engine(engine=engine).reconstruct_rgb(
        rgb_frames,
        flows,
        weights,
        scale=scale,
        noise_sigma=noise_sigma,
        splash_strength=splash_strength,
        edge_sharpness=edge_sharpness,
    )
