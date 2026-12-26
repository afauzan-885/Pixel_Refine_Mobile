"""Input preparation for RAW bracket fusion.

Keeps sensor samples in their native DN scale: no black-level subtraction,
no white-level normalization, no white balance, no demosaic.  The only
normalization is a float32 cast for arithmetic, which is exact for the
supported integer containers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np


_ALLOWED_DTYPES = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.uint32),
    np.dtype(np.float16),
    np.dtype(np.float32),
    np.dtype(np.float64),
)
_DEFAULT_CFA = (1, 0, 0, 1)
_AUTO_SATURATING_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.uint32))


@dataclass(frozen=True)
class PreparedFrame:
    """A validated frame in raw DN space plus derived masks."""

    raw: np.ndarray
    saturated: np.ndarray
    domain_max: float
    cfa_pattern: tuple[int, int, int, int]
    phase_origin: tuple[int, int]
    brightness: float


def _is_saturated_default(raw: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype in _AUTO_SATURATING_DTYPES:
        return raw >= float(np.iinfo(dtype).max)
    return np.zeros(raw.shape, dtype=bool)


def _brightness(raw: np.ndarray, saturated: np.ndarray) -> float:
    valid = raw[~saturated]
    if valid.size == 0:
        return float(np.max(raw)) if raw.size else 0.0
    # Strided subsample for the 95th percentile: ordering only needs to
    # separate bracket exposures, and a flat random sample is representative.
    flat = valid.ravel()
    if flat.size > 65_536:
        step = max(1, flat.size // 65_536)
        flat = flat[::step]
    return float(np.percentile(flat, 95))


def prepare_frames(
    frames: Sequence[Any],
    saturation_masks: Optional[Sequence[np.ndarray]] = None,
) -> list[PreparedFrame]:
    """Validate frames and build raw-DN float32 views plus saturation masks."""

    if frames is None:
        raise ValueError("frames must be a non-empty sequence")
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("at least one RAW frame is required")
    if saturation_masks is not None and len(saturation_masks) != len(frame_list):
        raise ValueError("saturation_masks must contain one mask per frame")

    prepared: list[PreparedFrame] = []
    first_shape = None
    first_cfa = None
    first_phase = None
    first_orientation = None
    for index, frame in enumerate(frame_list):
        if hasattr(frame, "samples"):
            samples = np.asarray(frame.samples)
            cfa = tuple(int(v) for v in getattr(frame, "cfa_pattern", _DEFAULT_CFA))
            phase = tuple(int(v) for v in getattr(frame, "phase_origin", (0, 0)))
            orientation = int(getattr(frame, "orientation", 1))
        else:
            samples = np.asarray(frame)
            cfa = _DEFAULT_CFA
            phase = (0, 0)
            orientation = 1
        if samples.ndim != 2:
            raise ValueError(f"frame {index} must be a 2D mosaic, got shape {samples.shape}")
        if samples.size == 0:
            raise ValueError(f"frame {index} is empty")
        if samples.dtype not in _ALLOWED_DTYPES:
            raise TypeError(
                f"frame {index} has unsupported dtype {samples.dtype}; "
                "expected uint8/uint16/uint32/float16/float32/float64"
            )
        if samples.dtype.kind == "f":
            if not np.all(np.isfinite(samples)):
                raise ValueError(f"frame {index} contains non-finite samples")
            if np.any(samples < 0):
                raise ValueError(f"frame {index} contains negative samples")
        if len(cfa) != 4 or any(v not in (0, 1, 2, 3) for v in cfa):
            raise ValueError(f"frame {index} has invalid cfa_pattern {cfa}")
        if len(phase) != 2 or any(v not in (0, 1) for v in phase):
            raise ValueError(f"frame {index} has invalid phase_origin {phase}")
        if first_shape is None:
            first_shape, first_cfa, first_phase, first_orientation = samples.shape, cfa, phase, orientation
        else:
            if samples.shape != first_shape:
                raise ValueError(
                    f"frame {index} shape {samples.shape} does not match frame 0 shape {first_shape}"
                )
            if cfa != first_cfa:
                raise ValueError(f"frame {index} cfa_pattern {cfa} does not match frame 0 {first_cfa}")
            if phase != first_phase:
                raise ValueError(f"frame {index} phase_origin {phase} does not match frame 0 {first_phase}")
            if orientation != first_orientation:
                raise ValueError(
                    f"frame {index} orientation {orientation} does not match frame 0 {first_orientation}"
                )

        auto_sat = _is_saturated_default(samples, samples.dtype)
        if saturation_masks is not None:
            explicit = np.asarray(saturation_masks[index])
            if explicit.shape != samples.shape:
                raise ValueError(
                    f"saturation_masks[{index}] shape {explicit.shape} does not match frame shape {samples.shape}"
                )
            saturated = auto_sat | explicit.astype(bool)
        else:
            saturated = auto_sat
        # One conversion; samples already share memory when possible.
        raw32 = np.ascontiguousarray(samples, dtype=np.float32)
        if samples.dtype in _AUTO_SATURATING_DTYPES:
            domain = float(np.iinfo(samples.dtype).max)
        else:
            domain = float(np.max(raw32))
        prepared.append(
            PreparedFrame(
                raw=np.ascontiguousarray(raw32),
                saturated=np.ascontiguousarray(saturated),
                domain_max=domain,
                cfa_pattern=cfa,
                phase_origin=phase,
                brightness=_brightness(raw32, saturated),
            )
        )
    return prepared


def order_frames(prepared: list[PreparedFrame], assume_ordered: bool) -> list[int]:
    """Return indices sorted dark-to-bright unless the caller fixed the order."""

    count = len(prepared)
    if assume_ordered or count < 2:
        return list(range(count))
    return sorted(range(count), key=lambda i: (prepared[i].brightness, i))


def plane_map(height: int, width: int, cfa_pattern: Sequence[int], phase_origin: Sequence[int]) -> np.ndarray:
    """Per-pixel CFA plane index in the 0..3 row-major pattern layout."""

    phase_y, phase_x = int(phase_origin[0]), int(phase_origin[1])
    ys = (np.arange(height, dtype=np.int32) + phase_y) & 1
    xs = (np.arange(width, dtype=np.int32) + phase_x) & 1
    return ((ys[:, None] << 1) | xs[None, :]).astype(np.int32)


__all__ = ["PreparedFrame", "prepare_frames", "order_frames", "plane_map"]
