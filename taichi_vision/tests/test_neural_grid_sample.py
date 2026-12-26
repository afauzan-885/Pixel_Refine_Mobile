"""GridSample parity against ONNX Runtime through the real engine.

``GridSample`` appears 106 times across 33 artifacts, including both
``mf_accumulate_raw`` graphs of the shipped multi-frame bundle, so it is the one
operator that still kept a production model out of this runtime. Each case below
builds a one-node ONNX graph, runs it through this engine, and compares against
ONNX Runtime element by element.
"""

from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")
pytest.importorskip("taichi.taichi_python")

from onnx import TensorProto, helper  # noqa: E402

from taichi_vision.neural import load  # noqa: E402

ABSOLUTE_TOLERANCE = 2e-6


def _grid_sample_model(mode: str, padding: str, align_corners: int) -> bytes:
    graph = helper.make_graph(
        nodes=[
            helper.make_node(
                "GridSample", ["x", "grid"], ["y"],
                mode=mode, padding_mode=padding, align_corners=align_corners,
            )
        ],
        name="grid_sample",
        inputs=[
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 8, 9]),
            helper.make_tensor_value_info("grid", TensorProto.FLOAT, [2, 6, 7, 2]),
        ],
        outputs=[
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 6, 7]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("ai.onnx", 18)])
    model.ir_version = 8
    return model.SerializeToString()


CASES = [
    ("bilinear", "zeros", 1),
    ("bilinear", "border", 1),
    ("bilinear", "zeros", 0),
    ("bilinear", "border", 0),
    ("nearest", "zeros", 1),
    ("nearest", "border", 1),
    ("nearest", "zeros", 0),
    ("nearest", "border", 0),
]


@pytest.mark.parametrize("mode,padding,align_corners", CASES)
def test_grid_sample_matches_onnxruntime(mode, padding, align_corners):
    model_bytes = _grid_sample_model(mode, padding, align_corners)
    rng = np.random.default_rng(17)
    feed = {
        "x": rng.standard_normal((2, 3, 8, 9), dtype=np.float32),
        # Coordinates deliberately reach outside [-1, 1] so zeros and border
        # padding actually differ.
        "grid": rng.uniform(-1.8, 1.8, (2, 6, 7, 2)).astype(np.float32),
    }

    reference = onnxruntime.InferenceSession(
        model_bytes, providers=["CPUExecutionProvider"]
    )
    expected = reference.run(None, feed)[0]

    session = load(model_bytes, backend="cpu")
    actual = np.asarray(session.run(None, feed)[0])

    assert actual.shape == expected.shape
    worst = float(np.abs(actual - expected).max())
    assert worst < ABSOLUTE_TOLERANCE, (
        f"mode={mode} padding={padding} align_corners={align_corners}: "
        f"max_abs={worst:.3e}"
    )


def test_grid_sample_output_shape_follows_the_grid_not_the_input():
    """y is [N, C, H_grid, W_grid]: the grid decides the spatial extent."""
    model_bytes = _grid_sample_model("bilinear", "zeros", 1)
    rng = np.random.default_rng(23)
    feed = {
        "x": rng.standard_normal((2, 3, 8, 9), dtype=np.float32),
        "grid": rng.uniform(-1.0, 1.0, (2, 6, 7, 2)).astype(np.float32),
    }
    reference = onnxruntime.InferenceSession(
        model_bytes, providers=["CPUExecutionProvider"]
    )
    expected = reference.run(None, feed)[0]

    session = load(model_bytes, backend="cpu")
    actual = np.asarray(session.run(None, feed)[0])

    assert actual.shape == (2, 3, 6, 7)
    assert actual.shape == expected.shape
