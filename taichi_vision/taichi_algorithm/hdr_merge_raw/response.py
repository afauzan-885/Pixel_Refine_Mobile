"""Per-plane response estimation for bracketed RAW frames.

Model
-----
Each frame ``k`` gets a monotone curve ``T_k`` mapping its raw DN samples to
the linear DN scale of the darkest frame (index 0).  ``T_0`` is identity.

For each adjacent pair ``(k-1, k)`` the local map ``L_k`` is estimated from
pixels unsaturated in both frames:

* a linear region (below ``top_scale`` of the frame saturation) yields a
  single gain ``g`` so ``L_k(x) = x / g``;
* the upper region is a per-bin mean of the darker-frame value as a function
  of the brighter-frame raw value, smoothed with a Whittaker second-difference
  penalty and forced monotone non-decreasing.

When paired data is too sparse or the fit fails, the estimator falls back to
the linear gain (or identity) and records the fallback in the report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .types import ResponseConfig

_CURVE_POINTS = 1025
_CURVE_POINTS_SMALL = 257


@dataclass
class ResponseCurve:
    """Monotone piecewise-linear lookup table for one frame and CFA plane."""

    x_grid: np.ndarray
    y_grid: np.ndarray

    def apply(self, values: np.ndarray) -> np.ndarray:
        return np.interp(values, self.x_grid, self.y_grid).astype(np.float32)


def _whittaker(z: np.ndarray, lam: float) -> np.ndarray:
    n = int(z.size)
    if n < 3 or lam <= 0.0:
        return z.copy()
    diff = np.diff(np.eye(n), n=2, axis=0)
    matrix = np.eye(n) + lam * (diff.T @ diff)
    try:
        return np.linalg.solve(matrix, z)
    except np.linalg.LinAlgError:
        return z.copy()


def _linear_gain(x: np.ndarray, z: np.ndarray, mask: np.ndarray) -> float:
    xs = x[mask]
    zs = z[mask]
    denom = float(np.sum(xs * xs))
    if denom <= 0.0:
        positive = (x > 0) & (z > 0)
        if not np.any(positive):
            return 1.0
        gains = z[positive] / x[positive]
        gain = float(np.median(gains))
    else:
        gain = float(np.sum(xs * zs) / denom)
    if not np.isfinite(gain) or gain <= 0.0:
        return 1.0
    return gain


def _monotone(values: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(values)


def estimate_local_curve(
    dark: np.ndarray,
    bright: np.ndarray,
    dark_saturated: np.ndarray,
    bright_saturated: np.ndarray,
    dark_domain: float,
    bright_domain: float,
    config: ResponseConfig,
    pair_index: int,
    plane: int,
    fallbacks: list[str],
) -> ResponseCurve:
    """Estimate the map from one frame's DN to the darker frame's DN."""

    x_grid = np.linspace(0.0, float(bright_domain), _CURVE_POINTS)
    paired = (~dark_saturated) & (~bright_saturated) & (dark > 0) & (bright > 0)
    count = int(np.count_nonzero(paired))
    total = int(dark.size)
    if count < int(config.min_samples) or count < total // 1000:
        gain = _linear_gain(dark, bright, paired)
        fallbacks.append(
            f"pair {pair_index} plane {plane}: insufficient samples ({count}); linear gain {gain:.6g}"
        )
        return ResponseCurve(x_grid, _monotone(x_grid / gain).astype(np.float32))

    x_lo = float(config.top_scale) * float(bright_domain)
    z_hi = float(config.top_scale) * float(dark_domain)
    linear_mask = paired & (bright <= x_lo) & (dark <= z_hi)
    if not np.any(linear_mask):
        linear_mask = paired
    gain = _linear_gain(dark, bright, linear_mask)
    anchor_x = x_lo
    anchor_y = x_lo / gain

    top_mask = paired & (bright > anchor_x)
    top_x = bright[top_mask]
    top_z = dark[top_mask]
    if top_x.size < int(config.min_samples):
        fallbacks.append(
            f"pair {pair_index} plane {plane}: sparse upper region ({top_x.size}); linear response"
        )
        return ResponseCurve(x_grid, _monotone(x_grid / gain).astype(np.float32))

    edges = np.linspace(anchor_x, float(bright_domain), int(config.max_bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    indices = np.clip(np.searchsorted(edges, top_x, side="right") - 1, 0, len(centers) - 1)
    sums = np.bincount(indices, weights=top_z, minlength=len(centers))
    counts = np.bincount(indices, minlength=len(centers))
    populated = counts > 0
    if int(np.count_nonzero(populated)) < 3:
        fallbacks.append(
            f"pair {pair_index} plane {plane}: fewer than 3 populated bins; linear response"
        )
        return ResponseCurve(x_grid, _monotone(x_grid / gain).astype(np.float32))

    means = np.zeros(len(centers), dtype=np.float64)
    means[populated] = sums[populated] / counts[populated]
    last = int(np.max(np.nonzero(populated)[0]))
    filled = means[:last + 1].copy()
    filled[~populated[:last + 1]] = np.interp(
        centers[:last + 1][~populated[:last + 1]],
        centers[:last + 1][populated[:last + 1]],
        means[:last + 1][populated[:last + 1]],
    )
    # Pinning the top region to a minimum of the linear prediction prevents the
    # learned curve from dipping below the physical linear response.
    linear_pred = centers[:last + 1] / gain
    filled = np.maximum(filled, linear_pred * 0.999)
    smoothed = _whittaker(filled, float(config.smoothing_lambda))
    smoothed = _monotone(smoothed)

    nodes_x = np.concatenate(([0.0, anchor_x], centers[:last + 1]))
    nodes_y = np.concatenate(([0.0, anchor_y], smoothed))
    # The first populated bin may start above the anchor; keep the anchor x as
    # the linear/upper boundary and blend the first node linearly.
    if nodes_x[2] > anchor_x:
        nodes_x = np.concatenate(([0.0, anchor_x], nodes_x[2:]))
        nodes_y = np.concatenate(([0.0, anchor_y], nodes_y[2:]))
    slope_tail = max((smoothed[-1] - (anchor_y if len(smoothed) == 1 else smoothed[-2])) /
                     max(centers[last] - centers[last - 1], 1e-9), 0.0)
    y_grid = np.interp(x_grid, nodes_x, nodes_y)
    beyond = x_grid > nodes_x[-1]
    if np.any(beyond):
        y_grid[beyond] = nodes_y[-1] + slope_tail * (x_grid[beyond] - nodes_x[-1])
    y_grid = _monotone(y_grid)
    return ResponseCurve(x_grid.astype(np.float32), y_grid.astype(np.float32))


def estimate_response_curves(
    prepared: list[Any],
    order: list[int],
    config: ResponseConfig,
) -> tuple[list[list[ResponseCurve]], list[dict[str, Any]], list[str]]:
    """Return ``curves[rank][plane]`` chained from the darkest frame."""

    height, width = prepared[0].raw.shape
    from .frames import plane_map

    planes = plane_map(height, width, prepared[0].cfa_pattern, prepared[0].phase_origin)
    frame_count = len(order)
    curves: list[list[ResponseCurve]] = []
    models: list[dict[str, Any]] = []
    fallbacks: list[str] = []

    first = prepared[order[0]]
    identity = []
    for plane in range(4):
        grid = np.linspace(0.0, float(first.domain_max), _CURVE_POINTS).astype(np.float32)
        identity.append(ResponseCurve(grid, grid.copy()))
    curves.append(identity)
    models.append({"frame": order[0], "reference": True})

    # Subsample pixels per plane for the histogram fit; the estimation only
    # needs statistically stable bins, not every sample.
    # ~250k samples per plane is far beyond what the 256-bin histogram can
    # distinguish, and the gather dominates at 4K.
    sample_count = min(height * width // 4, 250_000)
    sample_stride = max(1, (height * width // 4) // sample_count)
    plane_indices = [
        np.flatnonzero((planes == plane).ravel()).astype(np.int64)
        for plane in range(4)
    ]

    for rank in range(1, frame_count):
        prev = prepared[order[rank - 1]]
        cur = prepared[order[rank]]
        row: list[ResponseCurve] = []
        plane_models: list[dict[str, Any]] = []
        prev_flat_all = prev.raw.ravel()
        cur_flat_all = cur.raw.ravel()
        prev_sat_all = prev.saturated.ravel()
        cur_sat_all = cur.saturated.ravel()
        for plane in range(4):
            idx = plane_indices[plane]
            if sample_stride > 1:
                idx = idx[::sample_stride]
            local = estimate_local_curve(
                prev_flat_all[idx],
                cur_flat_all[idx],
                prev_sat_all[idx],
                cur_sat_all[idx],
                prev.domain_max,
                cur.domain_max,
                config,
                rank,
                plane,
                fallbacks,
            )
            # Compose with the previous frame's curve: T_k(x) = T_{k-1}(L_k(x)).
            prev_curve = curves[rank - 1][plane]
            local_y = local.y_grid.astype(np.float64)
            composed_y = np.interp(
                local_y, prev_curve.x_grid.astype(np.float64), prev_curve.y_grid.astype(np.float64)
            )
            grid = np.linspace(0.0, float(cur.domain_max), _CURVE_POINTS).astype(np.float32)
            row.append(ResponseCurve(grid, _monotone(composed_y).astype(np.float32)))
            plane_models.append(
                {
                    "plane": plane,
                    "gain": float(local.y_grid[-1] / local.x_grid[-1])
                    if local.x_grid[-1] > 0
                    else 1.0,
                }
            )
        curves.append(row)
        models.append({"frame": order[rank], "planes": plane_models})
    return curves, models, fallbacks


__all__ = [
    "ResponseCurve",
    "estimate_local_curve",
    "estimate_response_curves",
]
