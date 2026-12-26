"""Regression parity test for the optimized AOT resize paths.

Compares aot_api.resize against cv2.resize for the three interpolation
families across upscale, downscale, square, and non-integer ratios, on CPU.
"""
import os
import sys

import numpy as np
import cv2
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.environ.setdefault("AOT_ARCH", "cpu")

from taichi_vision.taichi_algorithm import aot_api  # noqa: E402

FAMILIES = [
    ("linear", aot_api.INTER_LINEAR, cv2.INTER_LINEAR),
    ("cubic", aot_api.INTER_CUBIC, cv2.INTER_CUBIC),
    ("lanczos4", aot_api.INTER_LANCZOS4, cv2.INTER_LANCZOS4),
]

SCENARIOS = [
    ((256, 256, 3), (512, 512)),
    ((257, 193, 3), (613, 389)),
    ((512, 512, 3), (256, 256)),
    ((513, 385, 3), (257, 193)),
    ((1024, 1024, 3), (2048, 2048)),
    ((2048, 2048, 3), (1024, 1024)),
]


@pytest.mark.parametrize("name,ai,ci", FAMILIES)
@pytest.mark.parametrize("src_shape,dsize", SCENARIOS)
def test_resize_parity_cpu(name, ai, ci, src_shape, dsize):
    rng = np.random.default_rng(11 + src_shape[0] + dsize[0])
    src = rng.random(src_shape, dtype=np.float32)
    out = np.asarray(aot_api.resize(src, dsize, interpolation=ai))
    ref = cv2.resize(src, dsize, interpolation=ci)
    assert out.shape == (dsize[1], dsize[0], src_shape[2])
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    # Tolerance per family: linear is float rounding only (1 ULP), cubic and
    # lanczos differ slightly more on non-integer ratios due to tap rounding
    # (see baseline report).
    tol = 1e-7 if name == "linear" else 6e-5
    assert np.abs(out - ref).max() <= tol


@pytest.mark.parametrize("name,ai,ci", FAMILIES)
def test_resize_device_parity_cuda(name, ai, ci):
    if not _torch_cuda_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(5)
    src = rng.random((256, 256, 3), dtype=np.float32)
    buf = aot_api.upload(src)
    out = aot_api.resize(buf, (512, 512), interpolation=ai)
    arr = out.to_numpy() if hasattr(out, "to_numpy") else np.asarray(out)
    ref = cv2.resize(src, (512, 512), interpolation=ci)
    tol = 0.0 if name == "linear" else 6e-5
    assert np.abs(arr - ref).max() <= tol


def _torch_cuda_available():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False
