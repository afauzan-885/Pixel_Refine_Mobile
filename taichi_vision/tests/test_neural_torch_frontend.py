"""Tests for the PyTorch / TorchScript frontend (torch_frontend.py).

Covers: ONNX-vs-Torch magic detection, aten op mapping coverage, fail-closed
refusal of unmapped aten ops, and a small TorchScript model run end-to-end
through ``InferenceSession`` compared against ``torch.jit`` output.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from taichi_vision.neural.api import InferenceSession  # noqa: E402
from taichi_vision.neural.torch_frontend import (  # noqa: E402
    ATEN_TO_ONNX,
    TorchCheckpointError,
    TorchSession,
    aten_coverage_report,
    collect_aten_ops,
    is_onnx_bytes,
    is_torch_bytes,
    unsupported_aten_ops,
    validate_aten_ops,
)


class _Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)

    def forward(self, x):
        y = self.conv(x)
        y = self.bn(y)
        return torch.relu(y) + 1.0


@pytest.fixture(scope="module")
def small_torchscript_bytes():
    torch.manual_seed(0)
    module = _Small().eval()
    sample = torch.randn(1, 3, 8, 8)
    traced = torch.jit.trace(module, sample)
    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    return buffer.getvalue(), sample


def test_onnx_and_torch_magic_detection():
    assert not is_onnx_bytes(b"PK\x03\x04....")
    assert not is_torch_bytes(b"\x08\x08\x12\x07")
    assert is_torch_bytes(b"PK\x03\x04....")
    assert is_torch_bytes(b"\x80\x02....")


def test_aten_mapping_table_covers_core_operators():
    required = {
        "add", "mul", "conv2d", "batch_norm", "relu", "sigmoid", "tanh",
        "matmul", "softmax", "avg_pool2d", "reshape", "cat", "mean",
        "upsample_bilinear2d", "group_norm", "gru", "erf",
    }
    missing = [name for name in required if name not in ATEN_TO_ONNX]
    assert not missing, f"mapping table missing core aten ops: {missing}"


def test_unsupported_aten_ops_fails_closed():
    graph = torch.jit.script(
        nn.Module
    ) if False else None

    class _Unknown(nn.Module):
        def forward(self, x):
            # torch.special.polygamma is not in the mapping table by design.
            return torch.special.polygamma(1, torch.abs(x) + 0.5)

    module = _Unknown().eval()
    traced = torch.jit.trace(module, torch.randn(2, 2) + 1.0)
    with pytest.raises(Exception) as exc_info:
        validate_aten_ops(traced.graph)
    assert "aten::polygamma" in str(exc_info.value)


def test_state_dict_pth_fails_closed_with_clear_message():
    torch.manual_seed(0)
    checkpoint = {
        "model_state_dict": _Small().state_dict(),
        "epoch": 3,
        "best_psnr": 36.0,
    }
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    data = buffer.getvalue()
    assert is_torch_bytes(data)
    with pytest.raises(TorchCheckpointError) as exc_info:
        TorchSession(data, model_name="checkpoint")
    message = str(exc_info.value)
    assert "state_dict" in message and "TorchScript" in message


def test_inference_session_accepts_torchscript_path(tmp_path, small_torchscript_bytes):
    data, sample = small_torchscript_bytes
    path = tmp_path / "small.pt"
    path.write_bytes(data)
    session = InferenceSession(path)
    assert session.strategy == "torch"
    input_name = session.get_inputs()[0].name
    reference = torch.jit.load(io.BytesIO(data))(sample).detach().numpy()
    produced = session.run(None, {input_name: sample.numpy()})[0]
    assert produced.shape == reference.shape
    maxdiff = float(np.abs(produced - reference).max())
    assert maxdiff <= 1e-4, f"maxdiff {maxdiff} exceeds 1e-4"


def test_inference_session_accepts_torchscript_bytes(small_torchscript_bytes):
    data, sample = small_torchscript_bytes
    session = InferenceSession(data)
    assert session.strategy == "torch"
    input_name = session.get_inputs()[0].name
    reference = torch.jit.load(io.BytesIO(data))(sample).detach().numpy()
    produced = session.run(None, {input_name: sample.numpy()})[0]
    assert float(np.abs(produced - reference).max()) <= 1e-4


def test_aten_coverage_report_counts_against_installed_torch():
    report = aten_coverage_report(
        [
            "aten::add.Tensor", "aten::mul.Tensor", "aten::conv2d",
            "aten::relu", "aten::softmax.int", "aten::bogus_op",
        ]
    )
    assert report["total"] == 6
    assert report["supported"] == 5
    assert report["missing"] == ["aten::bogus_op"]
    assert report["coverage_pct"] == pytest.approx(100.0 * 5 / 6)
