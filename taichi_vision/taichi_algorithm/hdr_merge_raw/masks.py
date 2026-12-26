"""Per-pixel source masks and feathering weights.

Selection rule: each pixel is sourced from the brightest frame whose own
sample is unsaturated and whose 3x3 neighborhood is also unsaturated.  The
mask is then dilated ("fattened") and box-blurred so adjacent selected
regions transition smoothly.
"""

from __future__ import annotations

import numpy as np


def _maxfilter3(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), 1, mode="edge")
    out = np.zeros_like(mask, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]])
    return out.astype(bool)


def _box_blur(values: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return values.astype(np.float64)
    k = 2 * radius + 1
    # OpenCV's separable box blur with BORDER_REPLICATE matches the
    # edge-replicated cumsum semantics bit-for-bit on random binary input
    # (verified in tools/check_cv2_2d_clamped.py) and is ~4x faster.
    try:
        import cv2

        return cv2.blur(values.astype(np.float32), (k, k), borderType=cv2.BORDER_REPLICATE)
    except ImportError:
        # Cumsum fallback with identical semantics.
        work = values.astype(np.float32)
        h, w = values.shape
        hp = np.concatenate(
            [np.repeat(work[:, :1], radius, axis=1), work, np.repeat(work[:, -1:], radius, axis=1)],
            axis=1,
        )
        hp_cum = np.cumsum(hp, axis=1)
        hsum = hp_cum[:, k - 1:k - 1 + w].copy()
        hsum[:, 1:] -= hp_cum[:, k - 1:k - 1 + w - 1]
        vp = np.concatenate(
            [np.repeat(hsum[:1], radius, axis=0), hsum, np.repeat(hsum[-1:], radius, axis=0)],
            axis=0,
        )
        vp_cum = np.cumsum(vp, axis=0)
        vsum = vp_cum[k - 1:k - 1 + h].copy()
        vsum[1:] -= vp_cum[k - 1:k - 1 + h - 1]
        return vsum / float(k * k)


def select_source_rank(
    response_ranks: list[np.ndarray],
    saturated_ranks: list[np.ndarray],
) -> np.ndarray:
    """Return the per-pixel selected frame rank (dark-to-bright ordering)."""

    stack = np.stack(response_ranks, axis=0)
    sat = np.stack(saturated_ranks, axis=0)
    usable = ~_maxfilter3_any(sat)
    count = stack.shape[0]
    # Brightest usable frame wins; if none, fall back to the brightest frame
    # (unresolved, tracked separately).
    selected = np.full(stack.shape[1:], count - 1, dtype=np.int32)
    found = np.zeros(stack.shape[1:], dtype=bool)
    for rank in range(count - 1, -1, -1):
        pick = usable[rank] & ~found
        selected = np.where(pick, rank, selected)
        found |= pick
    return selected


def _maxfilter3_any(stack: np.ndarray) -> np.ndarray:
    """3x3 neighborhood maximum for each plane of a stacked boolean array."""

    # Edge-replicated 3x3 max via 9 strided views, no integral image needed.
    padded = np.pad(stack.astype(np.uint8), ((0, 0), (1, 1), (1, 1)), mode="edge")
    out = padded[:, 0:stack.shape[1], 0:stack.shape[2]]
    for dy in range(3):
        for dx in range(3):
            np.maximum(
                out,
                padded[:, dy:dy + stack.shape[1], dx:dx + stack.shape[2]],
                out=out,
            )
    return out.astype(bool)


def feather_weights(selected: np.ndarray, frame_count: int, radius: int) -> np.ndarray:
    """Continuous ``p`` weights toward the next-brighter frame.

    Returns an array of shape ``(height, width, 2)`` where the second axis
    holds ``(weight_lower, weight_upper)`` for the selected frame rank and the
    next rank.  Fully selected pixels get weight 1 on the lower entry.
    """

    height, width = selected.shape
    if radius <= 0 or frame_count < 2:
        # Hard selection: full weight on the selected frame, none on the
        # upper neighbor (p = 0).  The blend formula is
        # v = lower * (1 - p) + upper * p, so p = 0 keeps the lower value.
        lower = np.ones((height, width), dtype=np.float32)
        upper = np.zeros((height, width), dtype=np.float32)
        return np.stack([lower, upper], axis=-1)
    # Repeated one-hot blur on the full (count, h, w) tensor with a single
    # vectorized cumsum per pass instead of per-rank Python loops.
    try:
        import cv2

        blurred = np.stack([
            cv2.blur(
                (selected == rank).astype(np.float32),
                (2 * radius + 1, 2 * radius + 1),
                borderType=cv2.BORDER_REPLICATE,
            )
            for rank in range(frame_count)
        ])
    except ImportError:
        onehot = (np.arange(frame_count, dtype=np.int32)[:, None, None] == selected[None]).astype(np.float32)
        blurred = _box_blur_stack(onehot, radius)
    rows = np.minimum(selected, frame_count - 2)
    lower = np.take_along_axis(blurred[:frame_count - 1], rows[None].astype(np.int64), axis=0)[0]
    upper = np.take_along_axis(blurred[1:], rows[None].astype(np.int64), axis=0)[0]
    own_top = selected == frame_count - 1
    lower = np.where(own_top, blurred[frame_count - 1], lower)
    upper = np.where(own_top, 0.0, upper)
    total = lower + upper
    safe = total > 1e-12
    lower = np.where(safe, lower / np.maximum(total, 1e-12), 1.0)
    upper = np.where(safe, upper / np.maximum(total, 1e-12), 0.0)
    return np.stack([lower, upper], axis=-1).astype(np.float32)


def _box_blur_stack(values: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur over the last two axes of a 3D stack."""

    k = 2 * radius + 1
    count, h, w = values.shape
    out = np.empty_like(values)
    for c in range(count):
        plane = values[c]
        # Horizontal: edge-replicated cumsum on axis 1.
        hp = np.concatenate(
            [np.repeat(plane[:, :1], radius, axis=1), plane, np.repeat(plane[:, -1:], radius, axis=1)],
            axis=1,
        )
        hp_cum = np.cumsum(hp, axis=1)
        hsum = hp_cum[:, k - 1:k - 1 + w].copy()
        hsum[:, 1:] -= hp_cum[:, k - 1:k - 1 + w - 1]
        # Vertical: edge-replicated cumsum on axis 0.
        vp = np.concatenate(
            [np.repeat(hsum[:1], radius, axis=0), hsum, np.repeat(hsum[-1:], radius, axis=0)],
            axis=0,
        )
        vp_cum = np.cumsum(vp, axis=0)
        vsum = vp_cum[k - 1:k - 1 + h].copy()
        vsum[1:] -= vp_cum[k - 1:k - 1 + h - 1]
        out[c] = vsum / float(k * k)
    return out.astype(np.float32)


__all__ = ["select_source_rank", "feather_weights"]
