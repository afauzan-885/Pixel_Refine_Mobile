"""Ratio-space lookup and star-pair voting backed purely by Taichi AOT.

No SciPy cKDTree and no NumPy compute in the matching or voting path.
"""

from __future__ import annotations

import numpy as np

from .config import StarMatchConfig
from .triangles import TriangleSignature


def match_by_voting(
    src_tris: list[TriangleSignature],
    dst_tris: list[TriangleSignature],
    config: StarMatchConfig,
) -> np.ndarray:
    """Match two triangle lists and return voted star-pair correspondences via Taichi AOT."""
    from ...taichi_algorithm.alignment.star_matching_aot import match_and_vote_taichi

    return match_and_vote_taichi(src_tris, dst_tris, config)


def match_by_voting_fast(
    src_tris: list[TriangleSignature],
    dst_tris: list[TriangleSignature],
    config: StarMatchConfig,
) -> np.ndarray:
    """Alias for :func:`match_by_voting` (both run the pure Taichi AOT matcher)."""
    return match_by_voting(src_tris, dst_tris, config)
