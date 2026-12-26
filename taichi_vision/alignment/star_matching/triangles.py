"""Triangle descriptors for star field matching backed purely by Taichi AOT.

A triplet of stars yields a scale/rotation-invariant signature: the two side
ratios of the sorted triangle plus its canonical chirality.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import StarMatchConfig
from .result import StarKey


@dataclass(frozen=True)
class TriangleSignature:
    """Normalized triangle descriptor.

    ``vertices`` uses canonical geometry order: vertex opposite the longest
    side first, then the vertex opposite the second-longest, then the shortest.
    ``ratio_b`` and ``ratio_c`` are ``s2/s1`` and ``s3/s1`` where
    ``s1 >= s2 >= s3`` are the side lengths.  ``longest_angle`` is the angle of
    the longest side in ``[-pi, pi)``.
    """

    ratio_b: float
    ratio_c: float
    longest_angle: float
    chirality: int
    vertices: tuple[int, int, int]
    longest_side: float


def build_triangles(
    stars: list[StarKey] | tuple[StarKey, ...],
    config: StarMatchConfig,
) -> list[TriangleSignature]:
    """Build pruned, bounded triangle signatures from detected stars via Taichi AOT."""
    from ...taichi_algorithm.alignment.star_matching_aot import build_triangles_taichi

    return build_triangles_taichi(stars, config)
