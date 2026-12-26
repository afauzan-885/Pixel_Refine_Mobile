"""MultiHeadAttention parity against ONNX Runtime through the real engine.

The attention kernel is the reason LightGlue could not finish, and no test
covered it. This builds a minimal graph (one ``com.microsoft::MultiHeadAttention``
node, 3 inputs, no mask or bias) from the same ``com.microsoft`` opset the
shipped LightGlue graph uses, then compares the engine output against ONNX
Runtime for several head/size combinations.

The assertions are absolute: the kernel sums ``seq`` exp() terms per output, so a
relative-to-peak metric hides small-tensor errors.
"""

from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")
pytest.importorskip("taichi.taichi_python")

from onnx import TensorProto, helper, shape_inference  # noqa: E402

from taichi_vision.neural import load  # noqa: E402

#: Absolute f32 gate: the kernel is a straight f32 accumulation of dot products,
#: exp() and a weighted V sum, so a few ulps per element is expected and enough.
ABSOLUTE_TOLERANCE = 2e-5


def _attention_model(batch: int, seq: int, hidden: int, heads: int) -> bytes:
    graph = helper.make_graph(
        nodes=[
            helper.make_node(
                "MultiHeadAttention",
                ["q", "k", "v"],
                ["y"],
                domain="com.microsoft",
                num_heads=heads,
            )
        ],
        name="mha_parity",
        inputs=[
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [batch, seq, hidden]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [batch, seq, hidden]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, [batch, seq, hidden]),
        ],
        outputs=[
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [batch, seq, hidden]),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model.SerializeToString()


@pytest.mark.parametrize(
    "batch,seq,hidden,heads",
    [
        (1, 8, 8, 2),
        (1, 32, 32, 4),
        (2, 64, 64, 4),
        (2, 128, 256, 4),
    ],
)
def test_multi_head_attention_matches_onnxruntime(batch, seq, hidden, heads):
    model_bytes = _attention_model(batch, seq, hidden, heads)
    rng = np.random.default_rng(11)
    feed = {
        "q": rng.standard_normal((batch, seq, hidden), dtype=np.float32),
        "k": rng.standard_normal((batch, seq, hidden), dtype=np.float32),
        "v": rng.standard_normal((batch, seq, hidden), dtype=np.float32),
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
        f"batch={batch} seq={seq} hidden={hidden} heads={heads}: "
        f"max_abs={worst:.3e} exceeds {ABSOLUTE_TOLERANCE}"
    )


def test_attention_shape_report_is_stable():
    """Shape inference must keep the same output extent the kernel produces."""
    model = onnx.load_from_string(_attention_model(2, 16, 32, 4))
    inferred = shape_inference.infer_shapes(model)
    output = [
        value for value in inferred.graph.output if value.name == "y"
    ][0]
    dims = [d.dim_value for d in output.type.tensor_type.shape.dim]
    assert dims == [2, 16, 32]
