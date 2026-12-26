"""Public API for the pure Taichi AOT star keypoint matcher."""

from __future__ import annotations

import numpy as np

from .config import StarMatchConfig
from .detect import detect_stars, to_luminance
from .estimate import estimate_star_homography
from .result import StarMatchResult, StarMatchStatus


def find_and_match_star(
    frame: np.ndarray,
    reference: np.ndarray,
    config: StarMatchConfig | None = None,
) -> StarMatchResult:
    """Detect stars in two frames and compute the star-keypoint alignment.

    All compute stages (Gaussian smoothing + finiteness scan, subsampling,
    local-max detection, sub-pixel centroid/quality measurement, canonical
    triangle signatures, ratio-space matching/voting, and Hartley-normalized
    fp32 RANSAC homography) run on Taichi AOT without OpenCV, SciPy, or NumPy
    compute kernels.
    """
    cfg = config if config is not None else StarMatchConfig()
    if not isinstance(cfg, StarMatchConfig):
        raise TypeError(f"config must be StarMatchConfig, got {type(cfg)!r}")

    src_lum = to_luminance(frame)
    dst_lum = to_luminance(reference)

    src_stars = detect_stars(src_lum, cfg)
    dst_stars = detect_stars(dst_lum, cfg)

    src_pts = np.array([[star.x, star.y] for star in src_stars], dtype=np.float64).reshape(-1, 2)
    dst_pts = np.array([[star.x, star.y] for star in dst_stars], dtype=np.float64).reshape(-1, 2)

    def result(
        status: StarMatchStatus,
        matches: np.ndarray,
        inlier_mask: np.ndarray,
        transform: np.ndarray | None,
        rms: float,
        reason: str,
    ) -> StarMatchResult:
        return StarMatchResult(
            status=status,
            num_src_stars=int(len(src_stars)),
            num_dst_stars=int(len(dst_stars)),
            num_matches=int(len(matches)),
            num_inliers=int(sum(1 for flag in inlier_mask.tolist() if flag)),
            src_pts=src_pts,
            dst_pts=dst_pts,
            matches=matches,
            inlier_mask=inlier_mask,
            transform=transform,
            rms_px=rms,
            reason=reason,
            _src_stars=tuple(src_stars),
            _dst_stars=tuple(dst_stars),
        )

    if len(src_stars) < int(cfg.min_stars) or len(dst_stars) < int(cfg.min_stars):
        empty = np.zeros((0, 2), dtype=np.int64)
        return result(
            StarMatchStatus.NOT_ENOUGH_STARS,
            empty,
            np.zeros(0, dtype=bool),
            None,
            float("inf"),
            f"detected {len(src_stars)} source stars and {len(dst_stars)} reference stars; need {int(cfg.min_stars)} each",
        )

    from ...taichi_algorithm.alignment.star_matching_aot import (
        build_triangles_raw_taichi,
        match_and_vote_raw_taichi,
    )

    src_tris_raw = build_triangles_raw_taichi(src_stars, cfg, slot_tag="src")
    dst_tris_raw = build_triangles_raw_taichi(dst_stars, cfg, slot_tag="dst")
    matches = match_and_vote_raw_taichi(src_tris_raw, dst_tris_raw, cfg)
    if len(matches) == 0:
        empty = np.zeros((0, 2), dtype=np.int64)
        return result(
            StarMatchStatus.NO_MATCH,
            empty,
            np.zeros(0, dtype=bool),
            None,
            float("inf"),
            "triangle voting produced no confident star pairs",
        )

    status, transform, inlier_mask, rms, reason = estimate_star_homography(src_pts, dst_pts, matches, cfg)
    return result(status, matches, inlier_mask, transform, rms, reason)


def findAndMatchStar(
    src: np.ndarray,
    dst: np.ndarray,
    config: StarMatchConfig | None = None,
) -> StarMatchResult:
    """CamelCase alias for :func:`find_and_match_star`."""
    return find_and_match_star(src, dst, config)


__all__ = [
    "findAndMatchStar",
    "find_and_match_star",
]
