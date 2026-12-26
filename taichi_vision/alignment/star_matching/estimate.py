"""Homography estimation and status classification for star matching."""

from __future__ import annotations

import math

import numpy as np

from ...taichi_algorithm.alignment.quality import (
    evaluate_transform,
    project_points,
)
from .config import StarMatchConfig
from .result import StarMatchStatus


def _fail(status: StarMatchStatus, reason: str) -> tuple[StarMatchStatus, np.ndarray | None, np.ndarray, float, str]:
    return status, None, np.zeros(0, dtype=bool), math.inf, reason


def estimate_star_homography(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    matches: np.ndarray,
    config: StarMatchConfig,
) -> tuple[StarMatchStatus, np.ndarray | None, np.ndarray, float, str]:
    """Estimate ``dst = H @ src`` from voted star pairs and apply quality gates.

    Returns ``(status, transform, inlier_mask, rms_px, reason)``.
    """

    count = int(len(matches))
    if count < max(4, int(config.min_inliers)):
        return _fail(
            StarMatchStatus.NO_MATCH,
            f"too few voted matches ({count} < {max(4, int(config.min_inliers))})",
        )

    src = src_points[matches[:, 0]]
    dst = dst_points[matches[:, 1]]
    threshold = float(config.ransac_threshold_px)

    from ...taichi_algorithm.alignment.homography_aot import find_homography  # noqa: PLC0415

    candidate, candidate_mask = find_homography(
        src,
        dst,
        threshold,
        int(config.ransac_iterations),
        1,
        seed=int(config.seed),
    )
    if candidate is None or candidate_mask is None:
        return _fail(StarMatchStatus.NO_MATCH, "Taichi find_homography returned no valid homography")

    matrix = np.asarray(candidate, dtype=np.float64)
    inlier_mask = np.asarray(candidate_mask, dtype=bool).reshape(-1)

    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) <= 1.0e-12:
        return _fail(StarMatchStatus.DEGENERATE, "homography is non-finite or has zero bottom-right term")
    matrix = matrix / matrix[2, 2]

    try:
        quality = evaluate_transform(
            src,
            dst,
            matrix,
            model="homography",
            inlier_mask=inlier_mask,
            reprojection_threshold=threshold,
            min_inliers=int(config.min_inliers),
            min_inlier_ratio=float(config.min_inlier_ratio),
            min_spatial_coverage=float(config.min_spatial_coverage),
            max_condition_number=float(config.max_condition_number),
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        return _fail(StarMatchStatus.DEGENERATE, f"transform evaluation failed: {exc}")

    if not quality.valid:
        reason = quality.reason or "transform failed quality gate"
        rms = float("nan")
        try:
            projected = project_points(src, matrix, model="homography")
            residual = np.linalg.norm(projected - dst, axis=1)
            if np.isfinite(residual[inlier_mask]).any() and inlier_mask.any():
                rms = float(np.sqrt(np.mean(residual[inlier_mask] ** 2)))
        except (ValueError, np.linalg.LinAlgError):
            pass
        residual_gate = (
            "inlier" in reason
            or "error" in reason
            or "model" in reason
        )
        status = StarMatchStatus.NO_MATCH if residual_gate else StarMatchStatus.DEGENERATE
        return status, None, inlier_mask, rms, reason

    projected = project_points(src, matrix, model="homography")
    residual = np.linalg.norm(projected - dst, axis=1)
    # Inlier definition follows the RANSAC threshold and is independent of the
    # fraction of voted pairs: many weakly-voted wrong pairs are expected noise.
    inlier_mask = np.asarray(inlier_mask, dtype=bool) & np.isfinite(residual) & (residual <= threshold)
    inliers = int(inlier_mask.sum())
    min_required = max(int(config.min_inliers), int(math.ceil(0.25 * count)))
    if inliers < min_required:
        return StarMatchStatus.NO_MATCH, None, inlier_mask, math.inf, (
            f"too few inliers after threshold ({inliers} < {min_required})"
        )

    determinant = float(np.linalg.det(matrix[:2, :2]))
    if determinant < 0 and not bool(config.allow_mirror):
        return StarMatchStatus.DEGENERATE, None, inlier_mask, float(
            np.sqrt(np.mean(residual[inlier_mask] ** 2))
        ), "homography reflects the frame (mirror not allowed)"

    rms = float(np.sqrt(np.mean(residual[inlier_mask] ** 2)))
    return StarMatchStatus.OK, matrix, inlier_mask, rms, ""
