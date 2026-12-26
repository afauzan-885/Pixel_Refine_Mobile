"""Canonical Taichi Vision runtime package."""

from __future__ import annotations

__all__ = []

# Public algorithm namespace
# Usage:
#   from taichi_vision import algorithm as alg
#   alg.akaze(...) / alg.AKAZE(...)
from . import taichi_algorithm as algorithm

# Public neural inference entry point (ONNX plug and play).
# Usage:
#   import taichi_vision.neural as neural
#   session = neural.InferenceSession("model.onnx")
from . import neural

# Star-field keypoint matching and homography estimation.
# Usage:
#   result = taichi_vision.find_and_match_star(frame, reference)
#   warped = cv2.warpPerspective(frame, result.transform, (w, h))
from .alignment.star_matching import (
    StarKey,
    StarMatchConfig,
    StarMatchResult,
    StarMatchStatus,
    findAndMatchStar,
    find_and_match_star,
)

__all__ = [
    "algorithm",
    "neural",
    "StarKey",
    "StarMatchConfig",
    "StarMatchResult",
    "StarMatchStatus",
    "findAndMatchStar",
    "find_and_match_star",
]
