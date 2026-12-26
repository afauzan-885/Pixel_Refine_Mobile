"""
Spatial Fusion Weight Map Engine.
=================================

Computes a per-pixel robustness weight map ``weight_out`` in ``[0.0, 1.0]``
from an aligned support grayscale proxy and a reference grayscale proxy,
guided by the physical noise standard deviation from ``estimate_noise``.

Design (2-pass Taichi AOT, zero atomic contention, zero tile-boundary seams):
  1. ``deno_spatial_weight_raw``:
     - Computes local patch statistics over a ``(2r+1)x(2r+1)`` window.
     - Applies a shot+read noise model anchored on ``raw_sigma`` from
       ``estimate_noise`` (or an explicit UI ``noise_sigma`` override).
     - Normalizes patch mean shift, patch L1 MAD, and pixel residual by their
       theoretical noise expectations under independent noise.
     - Maps the excess motion distance through a rational shrinkage curve with
       hard ``ghost_cutoff``.
  2. ``deno_spatial_weight_refine``:
     - Applies a 3x3 min-smooth filter (``rs * w_min + (1 - rs) * w_avg``) to
       suppress 1-pixel motion halos around moving edges while keeping static
       regions smooth.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

TAICHI_AVAILABLE = False
ti = None

if os.environ.get("AOT_MODE", "1") == "0":
    try:
        ti = importlib.import_module("taichi")
        TAICHI_AVAILABLE = True
    except ImportError:
        pass


if TAICHI_AVAILABLE:

    @ti.kernel
    def spatial_weight_raw_kernel(
        ref_img: ti.types.ndarray(dtype=ti.f32, ndim=2),
        curr_img: ti.types.ndarray(dtype=ti.f32, ndim=2),
        weight_raw: ti.types.ndarray(dtype=ti.f32, ndim=2),
        h: ti.i32,
        w: ti.i32,
        patch_radius: ti.i32,
        noise_sigma: ti.f32,
        noise_deadzone: ti.f32,
        motion_scale: ti.f32,
        ghost_cutoff: ti.f32,
    ):
        for y, x in ti.ndrange(h, w):
            r = ti.max(1, ti.min(4, patch_radius))
            sum_ref = 0.0
            sum_curr = 0.0
            sum_abs = 0.0
            count = 0.0

            for dy in range(-r, r + 1):
                yy = ti.max(0, ti.min(h - 1, y + dy))
                for dx in range(-r, r + 1):
                    xx = ti.max(0, ti.min(w - 1, x + dx))
                    rv = ref_img[yy, xx]
                    cv = curr_img[yy, xx]
                    sum_ref += rv
                    sum_curr += cv
                    sum_abs += ti.abs(cv - rv)
                    count += 1.0

            inv_n = 1.0 / ti.max(1.0, count)
            mean_ref = sum_ref * inv_n
            mean_curr = sum_curr * inv_n
            patch_mad = sum_abs * inv_n
            mean_diff = ti.abs(mean_curr - mean_ref)
            pix_diff = ti.abs(curr_img[y, x] - ref_img[y, x])

            # Shot + read noise model anchored at the measured global raw_sigma.
            luma_factor = ti.sqrt(ti.max(mean_ref, 0.04) * 4.0 + 0.35)
            sigma_pix = ti.max(1e-4, noise_sigma * luma_factor)

            # Expected |curr - ref| under independent noise ~ 1.12838 * sigma.
            expected_abs = sigma_pix * 1.12838
            expected_mean_diff = expected_abs / ti.sqrt(ti.max(1.0, count))

            norm_mean = mean_diff / (expected_mean_diff + 1e-5)
            norm_patch = ti.max(0.0, patch_mad - expected_abs) / (expected_abs + 1e-5)
            norm_pix = ti.max(0.0, pix_diff - sigma_pix * 1.8) / (sigma_pix * 1.8 + 1e-5)

            dist = 0.65 * norm_mean + 0.25 * norm_patch + 0.10 * norm_pix
            excess = ti.max(0.0, dist - noise_deadzone)
            scaled = motion_scale * excess
            weight = 1.0 / (1.0 + scaled * scaled)

            if weight < ghost_cutoff:
                weight = 0.0
            weight_raw[y, x] = ti.max(0.0, ti.min(1.0, weight))

    @ti.kernel
    def spatial_weight_refine_kernel(
        weight_raw: ti.types.ndarray(dtype=ti.f32, ndim=2),
        weight_out: ti.types.ndarray(dtype=ti.f32, ndim=2),
        h: ti.i32,
        w: ti.i32,
        ghost_cutoff: ti.f32,
        refine_strength: ti.f32,
    ):
        rs = ti.max(0.0, ti.min(1.0, refine_strength))
        for y, x in ti.ndrange(h, w):
            w_min = 1.0
            w_sum = 0.0
            for dy in range(-1, 2):
                yy = ti.max(0, ti.min(h - 1, y + dy))
                for dx in range(-1, 2):
                    xx = ti.max(0, ti.min(w - 1, x + dx))
                    val = weight_raw[yy, xx]
                    if val < w_min:
                        w_min = val
                    w_sum += val
            w_avg = w_sum / 9.0
            refined = rs * w_min + (1.0 - rs) * w_avg
            if refined < ghost_cutoff:
                refined = 0.0
            weight_out[y, x] = ti.max(0.0, ti.min(1.0, refined))


_TCM_MODULE_NAME = "spatial_weight"


def _resolve_spatial_weight_tcm(engine) -> str:
    """Resolve the target-qualified TCM path for ``spatial_weight``."""
    tcm_root = Path(__file__).resolve().parents[1] / "aot_tcm"
    target = getattr(engine, "target", None)
    if target is not None:
        target_id = getattr(target, "target_id", "")
        if target_id:
            candidate = tcm_root / target_id / f"{_TCM_MODULE_NAME}_{target_id}.tcm"
            if candidate.is_file():
                return str(candidate)
            flat = tcm_root / f"{_TCM_MODULE_NAME}_{target_id}.tcm"
            if flat.is_file():
                return str(flat)
    arch = str(getattr(engine, "arch", "cpu")).lower()
    defaults = {
        "cuda": "cuda_x86_64_windows_nvidia",
        "vulkan": "vulkan_x86_64_windows",
        "cpu": "cpu_x86_64_windows",
        # [DISABLED non-stable backend] "opengl": "opengl_x86_64_windows",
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
        f"Spatial Fusion weight TCM not found for backend={arch} (target={target_id}) under {tcm_root}"
    )


def _resolve_physical_noise_sigma(reference_image: Any, engine: Any) -> float:
    """Measure physical ``raw_sigma`` automatically via ``estimate_noise`` (cached per burst)."""
    ref_shape = tuple(int(v) for v in getattr(reference_image, "shape", ()))
    cache_key = (id(reference_image), ref_shape)
    cached = getattr(engine, "_spatial_ref_noise_cache", None)
    if cached is not None and cached[0] == cache_key:
        return float(cached[1])

    from taichi_vision.taichi_algorithm.enhancement.estimate_noise import estimate_noise

    _score, raw_sigma = estimate_noise(reference_image)
    measured = float(np.clip(raw_sigma, 1e-4, 0.25))
    setattr(engine, "_spatial_ref_noise_cache", (cache_key, measured))
    return measured


def compute_spatial_weights(
    current_image,
    reference_image,
    weight_map_out,
    *,
    tile_h: int = 16,
    patch_radius: Optional[int] = None,
    noise_sigma: Optional[float] = None,
    motion_sensitivity: float = 1.0,
    noise_offset_factor: float = 0.15,
    ghost_penalty: float = 1.0,
    ghost_cutoff: float = 0.05,
    refine_strength: float = 0.50,
    scratch_cache: Any = None,
):
    """Compute Spatial Fusion robustness weight map into ``weight_map_out``."""
    from taichi.aot_engine import get_engine

    engine = get_engine()
    tcm_path = _resolve_spatial_weight_tcm(engine)
    mod = engine.load(tcm_path)

    h = int(current_image.shape[0])
    w = int(current_image.shape[1])

    phys_sigma = _resolve_physical_noise_sigma(reference_image, engine)

    resolved_radius = 2 if int(tile_h) <= 16 else 3
    ms = float(motion_sensitivity)
    sens_ratio = float(np.clip(ms / 150.0 if ms > 10.0 else ms, 0.2, 5.0))
    # Raising Motion Sensitivity tightens both the noise deadzone and the
    # effective noise floor, while keeping sens_ratio=1.00 identical to baseline.
    effective_sigma = float(np.clip(phys_sigma / (sens_ratio ** 0.5), 1e-4, 0.25))
    noise_deadzone = float(np.clip(1.35 / sens_ratio, 0.15, 3.0))
    penalty = float(np.clip(float(ghost_penalty), 0.25, 4.0))
    motion_scale = float(sens_ratio * penalty * 0.85)
    cutoff = 0.05
    refine = 0.50

    if scratch_cache is not None:
        weight_raw = scratch_cache.acquire(engine, "spatial_weight_raw", (h, w), dtype=np.float32)
        owned_raw = False
    else:
        weight_raw = engine.allocate((h, w), dtype=np.float32)
        owned_raw = True

    try:
        mod.run(
            "deno_spatial_weight_raw",
            ref_img=reference_image,
            curr_img=current_image,
            weight_raw=weight_raw,
            h=h,
            w=w,
            patch_radius=int(resolved_radius),
            noise_sigma=effective_sigma,
            noise_deadzone=noise_deadzone,
            motion_scale=motion_scale,
            ghost_cutoff=cutoff,
        )
        mod.run(
            "deno_spatial_weight_refine",
            weight_raw=weight_raw,
            weight_out=weight_map_out,
            h=h,
            w=w,
            ghost_cutoff=cutoff,
            refine_strength=refine,
        )
    finally:
        if owned_raw and weight_raw is not None:
            try:
                weight_raw.destroy()
            except Exception:
                pass

    return weight_map_out
