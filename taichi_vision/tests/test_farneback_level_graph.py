"""Regression: the fused per-level graph must honour the coarse flow.

The upsample-level graph used to write its result into ``flow_fine`` while
the solver iterated on ``flow``, both bound to the same buffer.  The aliasing
was invisible to the graph scheduler, so a backend could reorder the store and
silently return clear-flow results (Vulkan did).  This test pins the contract:
with a non-zero coarse flow the level output must move away from the
clear-flow result.
"""

import os

import numpy as np
import pytest

pytest.importorskip("taichi")

ARCH_ENV = os.environ.get("PIXEL_REFINE_AOT_ARCH", "cpu")

from taichi_vision.taichi_algorithm import aot_api
from taichi_vision.taichi_algorithm.aot_api import (
    engine,
    InputArray,
    _get_farneback_constant_bundle,
    _run_farneback_level,
)


def _to_np(obj):
    return obj.to_numpy() if hasattr(obj, "to_numpy") else np.asarray(obj)


@pytest.mark.skipif(
    os.environ.get("PIXEL_REFINE_SKIP_AOT_TESTS") == "1",
    reason="AOT runtime disabled",
)
def test_level_graph_reads_coarse_flow():
    size = 256
    rng = np.random.default_rng(4)
    # Structured content: white noise leaves the polynomial system
    # ill-conditioned and the solve legitimately diverges, which is unrelated
    # to what this test pins down.
    cv2 = pytest.importorskip("cv2")
    coarse_img = rng.random((size // 16, size // 16)).astype(np.float32)
    blobs = cv2.resize(coarse_img, (size, size), interpolation=cv2.INTER_CUBIC)
    tex = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 0.6)
    ref = np.ascontiguousarray(((0.6 * blobs + 0.4 * tex) * 255.0), dtype=np.float32)
    comp = np.ascontiguousarray(np.roll(ref, (2, -3), axis=(0, 1)))

    mod = aot_api._mod("farneback_flow")
    if mod is None:
        pytest.skip("farneback_flow artifact not available")

    bundle = _get_farneback_constant_bundle(5, 1.2, 15)
    poly_gpu, smooth_gpu = bundle["gpu"]
    _, _, _, ig11, ig03, ig33, ig55 = bundle["gaussian"]
    smooth_radius = bundle["smooth"][1]

    ref_buf = InputArray(ref)
    comp_buf = InputArray(comp)

    coarse = np.zeros((size // 2, size // 2, 2), dtype=np.float32)
    coarse[..., 0] = -1.5
    coarse[..., 1] = 1.0
    coarse_buf = InputArray(coarse)

    args = (3, poly_gpu, ig11, ig03, ig33, ig55, 5, smooth_gpu, smooth_radius)

    seeded_buf = _run_farneback_level(mod, ref_buf, comp_buf, coarse_buf, *args)
    engine.sync()
    seeded = _to_np(seeded_buf)

    cleared_buf = _run_farneback_level(mod, ref_buf, comp_buf, None, *args)
    engine.sync()
    cleared = _to_np(cleared_buf)

    assert np.isfinite(seeded).all(), f"{ARCH_ENV}: non-finite flow"
    assert np.isfinite(cleared).all(), f"{ARCH_ENV}: non-finite flow"

    diff = float(np.abs(seeded - cleared).max())
    assert diff > 1e-2, (
        f"{ARCH_ENV}: coarse flow ignored by the fused level graph "
        f"(max diff {diff:.3e})"
    )
