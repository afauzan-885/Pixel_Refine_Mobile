"""Backward-compatible alignment namespace."""

from .star_matching import (
    StarKey,
    StarMatchConfig,
    StarMatchResult,
    StarMatchStatus,
    findAndMatchStar,
    find_and_match_star,
)

__all__ = [
    "StarKey",
    "StarMatchConfig",
    "StarMatchResult",
    "StarMatchStatus",
    "findAndMatchStar",
    "find_and_match_star",
]
