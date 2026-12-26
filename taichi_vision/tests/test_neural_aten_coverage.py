"""Coverage gate: ATEN_TO_ONNX covers >=98% of inference-relevant aten ops.

The denominator is the coordinator-approved set of 572 inference-relevant aten
base ops in torch 2.5.1: all base op names that do not contain ``backward``,
``grad``, ``mkldnn``, ``miopen``, ``cudnn``, ``_backward`` and do not start
with ``fft_`` / ``linalg_`` / ``special_`` / ``quantized_`` / ``_``. Ops whose
mapping is ``None`` count as unsupported, as do ops missing from the table.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from taichi_vision.neural.torch_frontend import (  # noqa: E402
    ATEN_TO_ONNX,
    _strip_overload,
    aten_coverage_report,
)


def _inference_relevant_ops() -> set[str]:
    ops: set[str] = set()
    for name in dir(torch.ops.aten):
        try:
            packet = getattr(torch.ops.aten, name)
            packet.overloads()
        except Exception:
            continue
        ops.add(name)
    excluded_markers = ("backward", "grad", "mkldnn", "miopen", "cudnn", "_backward")
    excluded_prefixes = ("fft_", "linalg_", "special_", "quantized_", "_")
    return {
        op
        for op in ops
        if not any(marker in op for marker in excluded_markers)
        and not any(op.startswith(prefix) for prefix in excluded_prefixes)
    }


INFERENTIAL_OPS = _inference_relevant_ops()


def test_coverage_gate_at_least_98_percent():
    report = aten_coverage_report(sorted(INFERENTIAL_OPS))
    total = report["total"]
    supported = report["supported"]
    coverage = report["coverage_pct"]
    print(
        f"aten coverage: {supported}/{total} = {coverage:.1f}% "
        f"(target >= 98%, missing {len(report['missing'])})"
    )
    assert coverage >= 98.0, (
        f"aten coverage {coverage:.1f}% < 98% "
        f"({supported}/{total}); missing: {report['missing'][:20]}"
    )


def test_core_ops_are_mapped():
    required = {
        "add", "sub", "mul", "div", "pow", "matmul", "conv2d", "batch_norm",
        "relu", "sigmoid", "tanh", "softmax", "avg_pool2d", "reshape", "cat",
        "mean", "upsample_bilinear2d", "group_norm", "gru", "erf", "gelu",
        "layer_norm", "instance_norm", "max_pool2d", "resize", "where",
        "clamp", "slice", "unsqueeze", "squeeze", "transpose", "permute",
    }
    missing = [name for name in required if name not in ATEN_TO_ONNX]
    assert not missing, f"core aten ops missing from mapping: {missing}"


def test_inplace_variants_share_mapping():
    for base in ("add", "mul", "relu", "clamp", "sigmoid"):
        assert base in ATEN_TO_ONNX
    stripped = _strip_overload("aten::add_")
    assert stripped == "add"
    stripped_dunder = _strip_overload("aten::__and__")
    assert stripped_dunder == "__and__"
