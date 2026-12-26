"""Pre-demosaic RAW bracket fusion (HDRMerge-style, no level handling)."""

from __future__ import annotations

import time
from typing import Optional, Sequence

import numpy as np

from .types import (
    HdrMergeRawConfig,
    HdrMergeRawReport,
    HdrMergeRawResult,
    RawFusionConfig,
    RawFusionReport,
    RawFusionResult,
)


def hdr_merge_raw(
    frames: Sequence,
    saturation_masks: Optional[Sequence[np.ndarray]] = None,
    config: Optional[RawFusionConfig] = None,
    backend: str = "numpy",
) -> RawFusionResult:
    """Fuse bracketed RAW mosaics in raw DN space.

    ``backend="numpy"`` uses the deterministic oracle.  ``backend="taichi"``
    runs the per-pixel stages through Taichi kernels; response estimation and
    box-blur feathering remain in NumPy.  No black/white-level handling, white
    balance, alignment, or demosaic is performed.
    """

    if backend not in ("numpy", "taichi"):
        raise ValueError(f"unknown backend {backend!r}; expected 'numpy' or 'taichi'")
    if backend == "taichi":
        from .taichi_backend import hdr_merge_raw_taichi

        return hdr_merge_raw_taichi(frames, saturation_masks, config)
    from .compose import hdr_merge_raw_numpy

    return hdr_merge_raw_numpy(frames, saturation_masks, config)


def estimate_response_function(
    dark: np.ndarray,
    bright: np.ndarray,
    dark_saturated: Optional[np.ndarray] = None,
    bright_saturated: Optional[np.ndarray] = None,
    config=None,
):
    """Estimate one local response map from a frame pair (NumPy helper)."""

    from .response import estimate_local_curve, ResponseCurve
    from .types import ResponseConfig

    cfg = config or ResponseConfig()
    if dark_saturated is None:
        dark_saturated = np.zeros(dark.shape, dtype=bool)
    if bright_saturated is None:
        bright_saturated = np.zeros(bright.shape, dtype=bool)
    dark_domain = float(np.max(dark))
    bright_domain = float(np.max(bright))
    fallbacks: list[str] = []
    return estimate_local_curve(
        dark,
        bright,
        dark_saturated,
        bright_saturated,
        dark_domain,
        bright_domain,
        cfg,
        0,
        0,
        fallbacks,
    )


__all__ = [
    "hdr_merge_raw",
    "HdrMergeRawConfig",
    "HdrMergeRawReport",
    "HdrMergeRawResult",
    "estimate_response_function",
    "RawFusionConfig",
    "RawFusionReport",
    "RawFusionResult",
]
