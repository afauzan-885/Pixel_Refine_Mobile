"""Configuration for the star keypoint matcher.

All thresholds are owned by this project and were chosen by synthetic-image
experiments (see ``taichi_vision/tests/test_star_matching.py``).  They are not
copied from any third-party implementation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StarMatchConfig:
    """Tuning parameters for :func:`taichi_vision.find_and_match_star`.

    Coordinate convention: ``x = column``, ``y = row``, pixel centers at
    integer coordinates.  Lengths are pixels, angles radians.
    """

    # Star detection.
    smoothing_sigma: float = 1.0
    peak_min_separation: float = 3.0
    detection_sigma: float = 5.0
    border_margin: int = 4
    centroid_radius: int = 2
    min_fwhm_px: float = 0.8
    max_fwhm_px: float = 12.0
    min_roundness: float = 0.6
    max_saturated_fraction: float = 0.25

    # Star selection.
    max_stars: int = 30
    min_stars: int = 6

    # Triangle descriptors.
    max_triangles: int = 3000
    min_side_px: float = 4.0
    min_side_ratio: float = 0.12

    # Triangle matching.
    triangle_ratio_tolerance: float = 0.01
    max_candidates_per_triangle: int = 5
    scale_min: float = 0.25
    scale_max: float = 4.0
    min_votes: int = 2
    vote_ratio: float = 0.5
    allow_mirror: bool = False
    max_matches: int = 256

    # Homography estimation and quality gates.
    ransac_threshold_px: float = 2.0
    ransac_iterations: int = 1000
    seed: int = 0
    min_inliers: int = 6
    min_inlier_ratio: float = 0.2
    min_spatial_coverage: float = 0.05
    max_condition_number: float = 1.0e12

    def __post_init__(self) -> None:
        if self.min_stars < 4:
            raise ValueError("min_stars must be at least 4 (homography minimum)")
        if self.max_stars < self.min_stars:
            raise ValueError("max_stars must be >= min_stars")
        if self.smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be nonnegative")
        if self.peak_min_separation < 1:
            raise ValueError("peak_min_separation must be at least 1 pixel")
        if self.detection_sigma <= 0:
            raise ValueError("detection_sigma must be positive")
        if self.border_margin < 0:
            raise ValueError("border_margin must be nonnegative")
        if self.centroid_radius < 1:
            raise ValueError("centroid_radius must be at least 1 pixel")
        if self.min_fwhm_px <= 0 or self.max_fwhm_px <= self.min_fwhm_px:
            raise ValueError("require 0 < min_fwhm_px < max_fwhm_px")
        if not 0 < self.min_roundness <= 1:
            raise ValueError("min_roundness must be in (0, 1]")
        if not 0 < self.max_saturated_fraction <= 1:
            raise ValueError("max_saturated_fraction must be in (0, 1]")
        if self.max_triangles < 1:
            raise ValueError("max_triangles must be positive")
        if self.min_side_px <= 0:
            raise ValueError("min_side_px must be positive")
        if not 0 < self.min_side_ratio < 1:
            raise ValueError("min_side_ratio must be in (0, 1)")
        if self.triangle_ratio_tolerance <= 0:
            raise ValueError("triangle_ratio_tolerance must be positive")
        if self.max_candidates_per_triangle < 1:
            raise ValueError("max_candidates_per_triangle must be positive")
        if self.scale_min <= 0 or self.scale_max <= self.scale_min:
            raise ValueError("require 0 < scale_min < scale_max")
        if self.min_votes < 1:
            raise ValueError("min_votes must be at least 1")
        if not 0 < self.vote_ratio <= 1:
            raise ValueError("vote_ratio must be in (0, 1]")
        if self.max_matches < 4:
            raise ValueError("max_matches must be at least 4")
        if self.ransac_threshold_px <= 0:
            raise ValueError("ransac_threshold_px must be positive")
        if self.ransac_iterations < 1:
            raise ValueError("ransac_iterations must be positive")
        if self.min_inliers < 4:
            raise ValueError("min_inliers must be at least 4")
        if not 0 < self.min_inlier_ratio <= 1:
            raise ValueError("min_inlier_ratio must be in (0, 1]")
        if self.min_spatial_coverage < 0 or self.min_spatial_coverage > 1:
            raise ValueError("min_spatial_coverage must be in [0, 1]")
        if self.max_condition_number <= 1:
            raise ValueError("max_condition_number must be > 1")
