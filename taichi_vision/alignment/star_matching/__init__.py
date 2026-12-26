"""Star keypoint matching and homography estimation.

Public entry point: :func:`find_and_match_star` (alias :func:`findAndMatchStar`).
"""

from .api import findAndMatchStar, find_and_match_star
from .config import StarMatchConfig
from .result import StarKey, StarMatchResult, StarMatchStatus

__all__ = [
    "StarKey",
    "StarMatchConfig",
    "StarMatchResult",
    "StarMatchStatus",
    "findAndMatchStar",
    "find_and_match_star",
]
