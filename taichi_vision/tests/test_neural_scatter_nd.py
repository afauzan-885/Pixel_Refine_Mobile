"""ScatterND parity against ONNX Runtime.

ScatterND appears 72 times in ``v20_iter2_gatherconv_512.onnx``: it accumulates
per-tap convolution patches into a weight buffer, so it must be exact.
"""

from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")
pytest.importorskip("taichi.taichi_python")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from taichi_vision.neural import load  # noqa: E402


def _model(data_shape, indices_shape, indices, updates, reduction=None):
    attrs = {} if reduction is None else {"reduction": reduction}
    graph = helper.make_graph(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"], **attrs)],
        "scatter",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, list(data_shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(data_shape))],
        [numpy_helper.from_array(np.asarray(indices, dtype=np.int64), "indices"),
         numpy_helper.from_array(np.asarray(updates, dtype=np.float32), "updates")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("ai.onnx", 18)])
    model.ir_version = 8
    return model.SerializeToString()


CASES = [
    # k == rank: one written element per address
    ((4, 5), (3, 2), [[0, 1], [2, 4], [3, 0]]),
    # k < rank: a contiguous inner run per address
    ((3, 4, 5), (2, 2), [[0, 1], [2, 3]]),
    ((3, 4, 5), (2, 1), [[0], [2]]),
    ((2, 3, 4, 5), (4, 2), [[0, 0], [0, 2], [1, 1], [1, 2]]),
    # negative indices count from the end of the axis
    ((4, 5), (2, 2), [[-1, -1], [0, 0]]),
    # k == 1 on a rank-2 tensor: whole rows
    ((5, 6), (3, 1), [[0], [3], [4]]),
]


@pytest.mark.parametrize("data_shape,indices_shape,indices", CASES)
def test_scatter_nd_matches_onnxruntime(data_shape, indices_shape, indices):
    rng = np.random.default_rng(11)
    k = indices_shape[1]
    # ONNX requires updates.shape == indices.shape[:-1] + data.shape[k:].
    updates_shape = tuple(list(indices_shape[:-1]) + list(data_shape[k:]))
    updates = rng.standard_normal(updates_shape, dtype=np.float32)
    model_bytes = _model(data_shape, indices_shape, indices, updates)
    feed = {"data": rng.standard_normal(data_shape, dtype=np.float32)}

    expected = onnxruntime.InferenceSession(
        model_bytes, providers=["CPUExecutionProvider"]
    ).run(None, feed)[0]
    actual = np.asarray(load(model_bytes, backend="cpu").run(None, feed)[0])

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
