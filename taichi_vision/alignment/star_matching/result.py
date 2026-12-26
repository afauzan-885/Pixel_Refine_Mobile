"""Public result records for the star keypoint matcher."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np


class StarMatchStatus(str, Enum):
    """Outcome of a star matching request."""

    OK = "OK"
    NOT_ENOUGH_STARS = "NOT_ENOUGH_STARS"
    NO_MATCH = "NO_MATCH"
    DEGENERATE = "DEGENERATE"


@dataclass(frozen=True)
class StarKey:
    """One detected star.

    ``x``/``y`` are sub-pixel coordinates in the source image convention
    (x = column, y = row).  ``flux`` is background-subtracted integrated
    intensity; ``fwhm`` is the mean full width at half maximum in pixels;
    ``roundness`` is ``min_axis / max_axis`` in (0, 1].
    """

    x: float
    y: float
    flux: float
    fwhm: float
    roundness: float


@dataclass(frozen=True)
class StarMatchResult:
    """Full output of :func:`taichi_vision.find_and_match_star`.

    ``transform`` maps source coordinates to reference coordinates:
    ``dst_h = H @ src_h`` with ``H[2, 2]`` normalized to 1, so it feeds
    ``cv2.warpPerspective(frame, H, (ref_w, ref_h))`` directly.
    """

    status: StarMatchStatus
    num_src_stars: int
    num_dst_stars: int
    num_matches: int
    num_inliers: int
    src_pts: np.ndarray
    dst_pts: np.ndarray
    matches: np.ndarray
    inlier_mask: np.ndarray
    transform: np.ndarray | None = None
    rms_px: float = math.inf
    reason: str = ""
    _src_stars: tuple[StarKey, ...] = field(default=(), repr=False, compare=False)
    _dst_stars: tuple[StarKey, ...] = field(default=(), repr=False, compare=False)

    def to_cv_keypoints(self):
        """Convert to OpenCV-compatible keypoint and match records.

        Returns ``(src_keypoints, dst_keypoints, dmatches)`` covering every
        match (inliers and outliers alike).  ``KeyPoint.size`` carries the star
        FWHM, ``KeyPoint.response`` the flux, and ``DMatch.distance`` the
        match's reprojection residual in pixels (``inf`` when unavailable).
        Requires ``cv2``; raises a clear ``ImportError`` when OpenCV is absent.
        """

        try:
            import cv2  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "to_cv_keypoints() requires OpenCV (pip install opencv-python)",
            ) from exc

        def kp(star: StarKey) -> "cv2.KeyPoint":  # type: ignore[name-defined]
            return cv2.KeyPoint(
                x=float(star.x),
                y=float(star.y),
                size=max(float(star.fwhm), 1.0),
                angle=-1.0,
                response=float(star.flux),
            )

        src_kps = [kp(star) for star in self._src_stars]
        dst_kps = [kp(star) for star in self._dst_stars]
        residuals = self.match_residuals_px
        dmatches = []
        for row, residual in zip(self.matches, residuals):
            dmatches.append(
                cv2.DMatch(
                    _queryIdx=int(row[0]),
                    _trainIdx=int(row[1]),
                    _imgIdx=0,
                    _distance=float(residual),
                ),
            )
        return src_kps, dst_kps, dmatches

    @property
    def match_residuals_px(self) -> np.ndarray:
        """Per-match Euclidean residual in reference pixels (length K)."""

        if self.transform is None or self.num_matches == 0:
            return np.full(self.num_matches, math.inf, dtype=np.float64)
        source = self.src_pts[self.matches[:, 0]]
        target = self.dst_pts[self.matches[:, 1]]
        w = self.transform[2, 0] * source[:, 0] + self.transform[2, 1] * source[:, 1] + self.transform[2, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = (self.transform[0, 0] * source[:, 0] + self.transform[0, 1] * source[:, 1] + self.transform[0, 2]) / w
            py = (self.transform[1, 0] * source[:, 0] + self.transform[1, 1] * source[:, 1] + self.transform[1, 2]) / w
        residual = np.hypot(px - target[:, 0], py - target[:, 1])
        return np.where(np.isfinite(residual), residual, math.inf)
