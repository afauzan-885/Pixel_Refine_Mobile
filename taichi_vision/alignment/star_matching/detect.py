"""Star detection backed purely by Taichi AOT kernels.

No OpenCV, no SciPy, and no NumPy compute in the detection pipeline.
Coordinates follow the public convention (x = column, y = row).
"""

from __future__ import annotations

import numpy as np

from .config import StarMatchConfig
from .result import StarKey


def to_luminance(image: np.ndarray) -> np.ndarray:
    """Validate and convert a frame to a contiguous float32 luminance plane."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        lum = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        lum = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        # Equal-weight luminance; channels are treated as intensity, not colour.
        c0 = arr[:, :, 0].astype(np.float32, copy=False)
        c1 = arr[:, :, 1].astype(np.float32, copy=False)
        c2 = arr[:, :, 2].astype(np.float32, copy=False)
        lum = (c0 + c1 + c2) * np.float32(1.0 / 3.0)
    else:
        raise ValueError(f"image must be 2-D or (H, W, 1|3|4), got shape {arr.shape}")

    if lum.ndim != 2 or lum.shape[0] < 8 or lum.shape[1] < 8:
        raise ValueError(f"image is too small: shape {lum.shape}")
    if lum.dtype != np.float32 or not lum.flags.c_contiguous:
        return np.ascontiguousarray(lum, dtype=np.float32)
    return lum


def _integer_saturation_level(original: np.ndarray) -> float | None:
    if np.issubdtype(original.dtype, np.integer):
        return float(np.iinfo(original.dtype).max)
    return None


def detect_stars(image: np.ndarray, config: StarMatchConfig) -> list[StarKey]:
    """Detect bright, round, unsaturated point sources using Taichi AOT.

    Returns stars sorted by descending flux, at most ``config.max_stars``.
    """
    from ...taichi_algorithm.alignment.star_matching_aot import detect_stars_taichi

    original = np.asarray(image)
    lum = to_luminance(original)
    sat_override = _integer_saturation_level(original)
    return detect_stars_taichi(lum, config, saturation_level_override=sat_override)


def detect_stars_fast(image: np.ndarray, config: StarMatchConfig) -> list[StarKey]:
    """Alias for :func:`detect_stars` (both run the pure Taichi AOT detector)."""
    return detect_stars(image, config)
