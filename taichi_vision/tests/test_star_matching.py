"""Tests for the star keypoint matcher (synthetic star fields, no real data)."""

from __future__ import annotations

import math
import sys
import unittest

import numpy as np

# Allow running as a plain script from the repo root.
try:
    import taichi_vision  # noqa: F401
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"cannot import taichi_vision: {exc}") from exc

from taichi_vision import (
    StarMatchConfig,
    StarMatchStatus,
    findAndMatchStar,
    find_and_match_star,
)
from taichi_vision.alignment.star_matching.detect import detect_stars


def _make_stars(rng, height, width, count, margin=20.0):
    xs = rng.uniform(margin, width - margin, size=count)
    ys = rng.uniform(margin, height - margin, size=count)
    flux = rng.uniform(1500.0, 6000.0, size=count)
    sigma = rng.uniform(1.6, 2.6, size=count)
    return np.column_stack((xs, ys, flux, sigma))


def _render(stars, height, width, noise=5.0, background=20.0, seed=None):
    image = np.full((height, width), background, dtype=np.float64)
    grid_y = np.arange(height, dtype=np.float64)[:, None]
    grid_x = np.arange(width, dtype=np.float64)[None, :]
    for x, y, flux, sigma in stars:
        # Render locally when possible for speed.
        x0, x1 = max(int(x - 5 * sigma), 0), min(int(x + 5 * sigma) + 1, width)
        y0, y1 = max(int(y - 5 * sigma), 0), min(int(y + 5 * sigma) + 1, height)
        if x0 >= x1 or y0 >= y1:
            continue
        patch = flux / (2.0 * np.pi * sigma * sigma) * np.exp(
            -((grid_x[:, x0:x1] - x) ** 2 + (grid_y[y0:y1] - y) ** 2) / (2.0 * sigma * sigma)
        )
        image[y0:y1, x0:x1] += patch
    if noise > 0:
        rng = np.random.default_rng(seed)
        image += rng.normal(0.0, noise, size=image.shape)
    return image


def _homography_rotate_scale(width, height, angle_deg, scale, dx, dy):
    center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    a = scale * np.array([[c, -s], [s, c]])
    # dst = a @ (src - center) + center + (dx, dy)
    return np.array(
        [
            [a[0, 0], a[0, 1], center[0] + dx - a[0, 0] * center[0] - a[0, 1] * center[1]],
            [a[1, 0], a[1, 1], center[1] + dy - a[1, 0] * center[0] - a[1, 1] * center[1]],
            [0.0, 0.0, 1.0],
        ]
    )


class TestStarMatching(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1234)
        self.width = 512
        self.height = 384
        self.stars = _make_stars(self.rng, self.height, self.width, 60)
        self.src = _render(self.stars, self.height, self.width, noise=4.0, seed=7)
        # Reference = same stars re-rendered under known homography.
        self.H = _homography_rotate_scale(self.width, self.height, 8.0, 1.05, 6.0, -4.0)
        moved = self.stars.copy()
        pts = self.stars[:, :2] @ self.H[:2, :2].T + self.H[:2, 2]
        moved[:, :2] = pts
        # Clip out-of-frame stars by leaving them (renderer clips).
        self.dst = _render(moved, self.height, self.width, noise=4.0, seed=9)

    def test_detect_stars_accuracy(self):
        cfg = StarMatchConfig()
        detected = detect_stars(self.src, cfg)
        self.assertGreaterEqual(len(detected), 20)
        used = np.array([[s.x, s.y] for s in detected])
        # Match each detected star to nearest true star.
        d = np.linalg.norm(used[:, None, :] - self.stars[None, :, :2], axis=2)
        nearest = d.min(axis=1)
        self.assertLess(float(np.median(nearest)), 0.5)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            find_and_match_star(np.zeros((4, 4)), self.dst)
        bad = self.src.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            find_and_match_star(bad, self.dst)
        with self.assertRaises(ValueError):
            StarMatchConfig(min_stars=3)
        with self.assertRaises(TypeError):
            find_and_match_star(self.src, self.dst, config={"x": 1})

    def test_end_to_end_ok(self):
        res = find_and_match_star(self.src, self.dst)
        print("status", res.status, "stars", res.num_src_stars, res.num_dst_stars,
              "matches", res.num_matches, "inliers", res.num_inliers,
              "rms", res.rms_px, "reason", res.reason)
        self.assertEqual(res.status, StarMatchStatus.OK, res.reason)
        self.assertEqual(res.num_src_stars, len(res.src_pts))
        self.assertEqual(res.num_dst_stars, len(res.dst_pts))
        self.assertEqual(res.src_pts.shape[1], 2)
        self.assertEqual(res.matches.shape[1], 2)
        self.assertEqual(res.matches.shape[0], res.num_matches)
        self.assertEqual(res.inlier_mask.shape, (res.num_matches,))
        self.assertIsNotNone(res.transform)
        self.assertEqual(res.transform.shape, (3, 3))
        self.assertTrue(np.isfinite(res.transform).all())
        self.assertTrue(math.isfinite(res.rms_px))
        self.assertLessEqual(res.rms_px, 1.0)
        # Compare against ground truth by projecting a grid of points.
        probe = np.array([[100.0, 100.0, 1.0], [400.0, 300.0, 1.0], [256.0, 192.0, 1.0]]).T
        exp = self.H @ probe
        got = res.transform @ probe
        exp = exp[:2] / exp[2]
        got = got[:2] / got[2]
        err = float(np.max(np.linalg.norm(exp - got, axis=0)))
        print("ground-truth grid error px:", err)
        self.assertLess(err, 1.0)

    def test_failures(self):
        empty = np.full((128, 128), 20.0, dtype=np.float64) + self.rng.normal(0, 2.0, size=(128, 128))
        res = find_and_match_star(empty, empty)
        self.assertEqual(res.status, StarMatchStatus.NOT_ENOUGH_STARS)
        self.assertIsNone(res.transform)
        self.assertTrue(math.isinf(res.rms_px))
        self.assertEqual(res.inlier_mask.shape, (res.num_matches,))
        # Different star field -> no match or degenerate, never OK.
        other = _render(_make_stars(np.random.default_rng(99), 384, 512, 60), 384, 512, noise=4.0, seed=1)
        res2 = find_and_match_star(self.src, other)
        print("different field:", res2.status, res2.num_matches, res2.reason)
        self.assertNotEqual(res2.status, StarMatchStatus.OK)

    def test_deterministic_and_alias(self):
        a = find_and_match_star(self.src, self.dst)
        b = findAndMatchStar(self.src, self.dst)
        self.assertEqual(a.status, b.status)
        self.assertTrue(np.array_equal(a.matches, b.matches))
        self.assertTrue(np.array_equal(a.transform, b.transform))

    def test_grayscale_vs_rgb(self):
        rgb = np.repeat(self.src[:, :, None], 3, axis=2)
        a = find_and_match_star(self.src, self.dst)
        b = find_and_match_star(rgb, self.dst)
        self.assertEqual(a.status, b.status)
        self.assertEqual(a.num_src_stars, b.num_src_stars)


if __name__ == "__main__":
    unittest.main(verbosity=2)
