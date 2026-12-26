"""Tests for the pre-demosaic RAW bracket fusion package."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

# The raw_fusion package is self-contained.  Import it directly so unrelated
# packages under taichi_vision/alignment cannot block collection.
_ALGORITHM_ROOT = Path(__file__).resolve().parents[1] / "taichi_algorithm"
if str(_ALGORITHM_ROOT) not in sys.path:
    sys.path.insert(0, str(_ALGORITHM_ROOT))

from hdr_merge_raw import (  # noqa: E402
    RawFusionConfig,
    hdr_merge_raw,
)


def _load_raw_frame_class():
    path = _ALGORITHM_ROOT / "compression" / "raw_frame.py"
    spec = importlib.util.spec_from_file_location("_raw_frame_contract", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_raw_frame_contract"] = module
    spec.loader.exec_module(module)
    return module.RawMosaicFrame


def _linear_stack(gains=(1.0, 2.0, 4.0), shape=(32, 32), seed=0, clip=True):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(200.0, 6000.0, size=shape).astype(np.float32)
    frames = []
    for gain in gains:
        values = truth * gain
        if clip:
            values = np.clip(values, 0.0, 65535.0)
        frames.append(np.round(values).astype(np.uint16))
    return truth, frames


def test_rejects_empty_frames():
    with pytest.raises(ValueError):
        hdr_merge_raw([])


def test_single_frame_passthrough():
    frame = np.arange(64, dtype=np.uint16).reshape(8, 8) * 300
    result = hdr_merge_raw([frame])
    assert result.mosaic.shape == frame.shape
    assert result.mosaic.dtype == np.float32
    np.testing.assert_allclose(result.mosaic, frame.astype(np.float32))
    assert result.report.frame_count == 1


def test_shape_mismatch_raises():
    a = np.zeros((8, 8), dtype=np.uint16)
    b = np.zeros((8, 9), dtype=np.uint16)
    with pytest.raises(ValueError):
        hdr_merge_raw([a, b])


def test_negative_float_raises():
    a = -np.ones((8, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        hdr_merge_raw([a])


def test_linear_stack_recovers_truth():
    truth, frames = _linear_stack()
    result = hdr_merge_raw(frames, config=RawFusionConfig(assume_ordered=True, feather_radius=0))
    assert result.mosaic.dtype == np.float32
    # Pixelwise tolerance: darkest frame values are integers so the error is
    # bounded by rounding of the DN quantization.
    assert np.max(np.abs(result.mosaic - truth)) < 2.0


def test_auto_order_dark_to_bright():
    _, frames = _linear_stack(gains=(1.0, 4.0, 2.0))
    # frames are in [1x, 4x, 2x] brightness order
    result = hdr_merge_raw(frames, config=RawFusionConfig(feather_radius=0))
    assert result.report.order == [0, 2, 1]


def test_fusion_is_brightest_unsaturated():
    # 2x and 4x frames saturate the highlight pixels; only the 1x frame is usable there.
    truth = np.full((16, 16), 1000.0, dtype=np.float32)
    truth[:, 8:] = 20000.0
    f1 = truth.astype(np.uint16)
    f2 = np.clip(truth * 2, 0, 65535).astype(np.uint16)
    f4 = np.clip(truth * 4, 0, 65535).astype(np.uint16)
    result = hdr_merge_raw([f1, f2, f4], config=RawFusionConfig(assume_ordered=True, feather_radius=0))
    np.testing.assert_allclose(result.mosaic[:, :8], truth[:, :8], atol=2.0)
    np.testing.assert_allclose(result.mosaic[:, 8:], truth[:, 8:], atol=2.0)
    assert not np.any(result.saturation_mask)


def test_deterministic():
    _, frames = _linear_stack()
    a = hdr_merge_raw(frames, config=RawFusionConfig(feather_radius=2)).mosaic
    b = hdr_merge_raw(frames, config=RawFusionConfig(feather_radius=2)).mosaic
    np.testing.assert_array_equal(a, b)


def test_level_metadata_ignored():
    RawMosaicFrame = _load_raw_frame_class()

    rng = np.random.default_rng(3)
    truth = rng.uniform(500.0, 5000.0, size=(16, 16)).astype(np.float32)
    base = np.round(truth).astype(np.uint16)
    brighter = np.round(np.clip(truth * 2, 0, 65535)).astype(np.uint16)
    a = hdr_merge_raw([base, brighter], config=RawFusionConfig(assume_ordered=True, feather_radius=0)).mosaic
    fa = RawMosaicFrame.from_samples(base, black_level=(64.0,) * 4, white_level=(60000.0,) * 4)
    fb = RawMosaicFrame.from_samples(brighter, black_level=(128.0,) * 4, white_level=(30000.0,) * 4)
    b = hdr_merge_raw([fa, fb], config=RawFusionConfig(assume_ordered=True, feather_radius=0)).mosaic
    np.testing.assert_allclose(a, b, atol=2.0)


def test_unresolved_all_saturated_marked():
    full = np.full((8, 8), 65535, dtype=np.uint16)
    result = hdr_merge_raw([full, full.copy()], config=RawFusionConfig(assume_ordered=True, feather_radius=0))
    assert result.report.unresolved_pixels == 64
    assert result.saturation_mask.all()
    assert np.all(np.isfinite(result.mosaic))


def test_explicit_saturation_mask():
    _, frames = _linear_stack()
    masks = [np.zeros((32, 32), dtype=bool) for _ in range(3)]
    result = hdr_merge_raw(
        frames,
        saturation_masks=masks,
        config=RawFusionConfig(assume_ordered=True, feather_radius=0),
    )
    assert result.report.frame_count == 3


def test_taichi_backend_or_explicit_error():
    _, frames = _linear_stack(shape=(16, 16))
    try:
        result = hdr_merge_raw(frames, config=RawFusionConfig(assume_ordered=True, feather_radius=0), backend="taichi")
    except RuntimeError as exc:
        assert "Taichi" in str(exc)
        pytest.skip(f"Taichi unavailable: {exc}")
        return
    assert result.report.backend == "taichi"
