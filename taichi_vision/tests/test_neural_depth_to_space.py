"""DepthToSpace parity against the ONNX definition, for both channel orders.

The kernel is executed directly (JIT) so the source is verified without waiting
for the staged pool artifact to be rebuilt. The artifact-backed integration test
is marked xfail until that rebuild lands (blocker B1b).
"""

from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from taichi_vision.taichi_algorithm.neural.universal.kernels.movement import (  # noqa: E402
    nu_depth_to_space,
)


def _program_present() -> bool:
    try:
        from taichi.lang.impl import get_runtime

        return get_runtime().prog is not None
    except Exception:  # noqa: BLE001 - any introspection failure means "not ours"
        return False


@pytest.fixture(scope="module", autouse=True)
def _taichi_runtime():
    if not _program_present():
        try:
            ti.init(arch=ti.cpu, offline_cache=False)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"Taichi runtime unavailable: {type(exc).__name__}: {exc}")
    yield


def _reference(x: np.ndarray, block: int, channel_major: bool) -> np.ndarray:
    """The two ONNX formulas, written independently of the kernel."""
    n, c, h, w = x.shape
    per_cell = block * block
    out_c = c // per_cell
    if channel_major:
        tmp = x.reshape(n, out_c, block, block, h, w).transpose(0, 1, 4, 2, 5, 3)
    else:
        tmp = x.reshape(n, block, block, out_c, h, w).transpose(0, 3, 4, 1, 5, 2)
    return np.ascontiguousarray(tmp.reshape(n, out_c, h * block, w * block))


def _run(x: np.ndarray, block: int, channel_major: bool) -> np.ndarray:
    n, c, h, w = x.shape
    out_c = c // (block * block)
    shape = (n, out_c, h * block, w * block)
    x_field = ti.field(dtype=ti.f32, shape=int(x.size))
    y_field = ti.field(dtype=ti.f32, shape=int(np.prod(shape)))
    x_field.from_numpy(x.ravel())
    nu_depth_to_space(
        x_field, y_field, n, c, h, w, block, 1 if channel_major else 0
    )
    return y_field.to_numpy().reshape(shape)


ONNX_X = np.array(
    [
        [
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
            [[9.0, 10.0, 11.0], [12.0, 13.0, 14.0]],
            [[18.0, 19.0, 20.0], [21.0, 22.0, 23.0]],
            [[27.0, 28.0, 29.0], [30.0, 31.0, 32.0]],
            [[36.0, 37.0, 38.0], [39.0, 40.0, 41.0]],
            [[45.0, 46.0, 47.0], [48.0, 49.0, 50.0]],
            [[54.0, 55.0, 56.0], [57.0, 58.0, 59.0]],
            [[63.0, 64.0, 65.0], [66.0, 67.0, 68.0]],
        ]
    ],
    dtype=np.float32,
)

ONNX_DCR = np.array(
    [
        [
            [
                [0.0, 18.0, 1.0, 19.0, 2.0, 20.0],
                [36.0, 54.0, 37.0, 55.0, 38.0, 56.0],
                [3.0, 21.0, 4.0, 22.0, 5.0, 23.0],
                [39.0, 57.0, 40.0, 58.0, 41.0, 59.0],
            ],
            [
                [9.0, 27.0, 10.0, 28.0, 11.0, 29.0],
                [45.0, 63.0, 46.0, 64.0, 47.0, 65.0],
                [12.0, 30.0, 13.0, 31.0, 14.0, 32.0],
                [48.0, 66.0, 49.0, 67.0, 50.0, 68.0],
            ],
        ]
    ],
    dtype=np.float32,
)

ONNX_CRD = np.array(
    [
        [
            [
                [0.0, 9.0, 1.0, 10.0, 2.0, 11.0],
                [18.0, 27.0, 19.0, 28.0, 20.0, 29.0],
                [3.0, 12.0, 4.0, 13.0, 5.0, 14.0],
                [21.0, 30.0, 22.0, 31.0, 23.0, 32.0],
            ],
            [
                [36.0, 45.0, 37.0, 46.0, 38.0, 47.0],
                [54.0, 63.0, 55.0, 64.0, 56.0, 65.0],
                [39.0, 48.0, 40.0, 49.0, 41.0, 50.0],
                [57.0, 66.0, 58.0, 67.0, 59.0, 68.0],
            ],
        ]
    ],
    dtype=np.float32,
)


def test_onnx_dcr_example():
    np.testing.assert_array_equal(_run(ONNX_X, 2, False), ONNX_DCR)


def test_onnx_crd_example():
    np.testing.assert_array_equal(_run(ONNX_X, 2, True), ONNX_CRD)


@pytest.mark.parametrize(
    "shape,block",
    [
        ((1, 4, 8, 8), 2),    # the RAW denoise contract: one output channel
        ((2, 12, 4, 5), 2),   # three output channels, DCR and CRD differ
        ((1, 9, 3, 3), 3),    # block 3
        ((2, 2, 6, 7), 1),    # block 1 is a pure copy
    ],
)
@pytest.mark.parametrize("channel_major", [False, True])
def test_matches_reference(shape, block, channel_major):
    rng = np.random.default_rng(20261123)
    x = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
    np.testing.assert_array_equal(
        _run(x, block, channel_major), _reference(x, block, channel_major)
    )


def test_modes_are_not_interchangeable():
    """Guard against a regression that silently collapses both modes into one."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(2, 12, 4, 5)).astype(np.float32)
    dcr = _run(x, 2, False)
    crd = _run(x, 2, True)
    assert not np.array_equal(dcr, crd)


def _tiny_model(mode: str) -> bytes:
    import onnx

    node = onnx.helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2, mode=mode)
    graph = onnx.helper.make_graph(
        [node],
        "depth_to_space_probe",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4, 2, 2])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1, 4, 4])],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 18)]
    )
    model.ir_version = 8
    return model.SerializeToString()


@pytest.mark.parametrize("mode", ["DCR", "CRD"])
@pytest.mark.xfail(
    strict=False,
    reason="staged neural pool predates the kernel fix (blocker B1b); "
    "remove after rebuilding neural_cpu.tcm",
)
def test_pool_artifact_matches_onnx(mode):
    from taichi_vision.neural import InferenceSession

    model_bytes = _tiny_model(mode)
    x = np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2) / 16.0
    session = InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    got = np.asarray(session.run(["y"], {"x": x})[0], dtype=np.float32)
    expected = _reference(x, 2, mode == "CRD")
    np.testing.assert_array_equal(got, expected)
