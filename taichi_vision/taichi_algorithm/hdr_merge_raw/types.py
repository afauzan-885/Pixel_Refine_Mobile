"""Public contracts for the pre-demosaic RAW bracket fusion package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ResponseConfig:
    """Knobs for the per-pair RAW response estimator.

    ``smoothing_lambda`` controls the Whittaker second-difference penalty
    applied to the top (non-linear) part of the response curve.
    ``top_scale`` bounds the linear region as a fraction of the per-frame
    saturation value, mirroring HDRMerge's 0.9 * saturation split.
    ``min_samples`` is the minimum number of usable paired samples before the
    estimator falls back to a plain linear gain.
    """

    smoothing_lambda: float = 200.0
    top_scale: float = 0.9
    min_samples: int = 64
    max_bins: int = 256


@dataclass(frozen=True)
class RawFusionConfig:
    """Configuration for :func:`fuse_raw_brackets`."""

    feather_radius: int = 2
    assume_ordered: bool = False
    response: ResponseConfig = field(default_factory=ResponseConfig)

    def __post_init__(self) -> None:
        if int(self.feather_radius) < 0:
            raise ValueError("feather_radius must be non-negative")
        if float(self.response.smoothing_lambda) < 0:
            raise ValueError("response.smoothing_lambda must be non-negative")
        if not 0.0 < float(self.response.top_scale) < 1.0:
            raise ValueError("response.top_scale must lie in (0, 1)")
        if int(self.response.min_samples) < 1:
            raise ValueError("response.min_samples must be positive")
        if int(self.response.max_bins) < 8:
            raise ValueError("response.max_bins must be at least 8")


@dataclass
class RawFusionReport:
    """Observability record for one fusion run."""

    frame_count: int = 0
    order: list[int] = field(default_factory=list)
    backend: str = "numpy"
    source_counts: list[int] = field(default_factory=list)
    unresolved_pixels: int = 0
    response_models: list[dict[str, Any]] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0


@dataclass
class RawFusionResult:
    """Fused pre-demosaic mosaic plus observability artifacts.

    ``mosaic`` is float32 in the DN scale of the darkest input frame.  No
    demosaic, white balance, or black/white-level handling is applied.
    """

    mosaic: np.ndarray
    saturation_mask: np.ndarray
    source_map: np.ndarray
    report: RawFusionReport


HdrMergeRawConfig = RawFusionConfig
HdrMergeRawReport = RawFusionReport
HdrMergeRawResult = RawFusionResult


__all__ = [
    "HdrMergeRawConfig",
    "HdrMergeRawReport",
    "HdrMergeRawResult",
    "ResponseConfig",
    "RawFusionConfig",
    "RawFusionReport",
    "RawFusionResult",
]
