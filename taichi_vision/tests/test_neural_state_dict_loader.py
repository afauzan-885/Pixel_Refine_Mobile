"""Tests for the native ``.pth`` state_dict loader.

A training checkpoint has weights but no graph. The loader rebuilds the module
from a registered model class (``model_version``), traces it to TorchScript, and
hands it to the same TorchSession path as a ``.pt`` archive. Unknown versions
must fail closed and never guess an architecture.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")

import torch.nn as nn  # noqa: E402

from taichi_vision.neural import InferenceSession  # noqa: E402
from taichi_vision.neural.state_dict_loader import (  # noqa: E402
    checkpoint_model_version,
    known_model_versions,
    register_model,
    trace_state_dict,
)
from taichi_vision.neural.torch_frontend import TorchCheckpointError  # noqa: E402

_PROJECT = Path(__file__).resolve().parents[2]
_CONV_DIR = _PROJECT / "test_algorithm" / "model onnx conversion"
_WEIGHTNET_V2 = _CONV_DIR / "weightnet_v2_best_psnr.pth"


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return torch.relu(self.linear(x))


def _tiny_checkpoint(version: str = "tiny_v1") -> bytes:
    checkpoint = {
        "model_state_dict": _Tiny().state_dict(),
        "epoch": 1,
        "model_version": version,
    }
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    return buffer.getvalue()


def test_known_versions_registered():
    versions = known_model_versions()
    assert "raw2raw_weightnet_v4_2_100k" in versions
    assert "raw2raw_pure_weightnet_4level" in versions


def test_unregistered_checkpoint_fails_closed():
    data = _tiny_checkpoint("some_unknown_version")
    with pytest.raises(TorchCheckpointError) as exc_info:
        trace_state_dict(data, model_name="tiny")
    message = str(exc_info.value)
    assert "some_unknown_version" in message
    assert "Known versions" in message


def test_custom_model_defs_roundtrip_traces_and_runs(tmp_path):
    data = _tiny_checkpoint("tiny_v1")
    assert checkpoint_model_version(data) == "tiny_v1"

    def builder(checkpoint, _model_bytes):
        model = _Tiny().eval()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return model, (torch.rand(1, 4),)

    register_model("tiny_v1", builder)
    try:
        traced = trace_state_dict(data, model_name="tiny")
        assert traced.startswith(b"PK")
        path = tmp_path / "tiny.pth"
        path.write_bytes(data)
        session = InferenceSession(path, backend="cpu")
        input_name = session.get_inputs()[0].name
        sample = np.random.default_rng(0).standard_normal((1, 4)).astype(np.float32)
        reference = torch.jit.load(io.BytesIO(traced))(torch.from_numpy(sample)).detach().numpy()
        produced = session.run(None, {input_name: sample})[0]
        assert float(np.abs(produced - reference).max()) <= 1e-5
    finally:
        from taichi_vision.neural import state_dict_loader

        state_dict_loader._REGISTRY.pop("tiny_v1", None)


@pytest.mark.skipif(not _WEIGHTNET_V2.is_file(), reason="weightnet_v2 checkpoint absent")
def test_weightnet_v2_pth_runs_and_matches_torch():
    data = _WEIGHTNET_V2.read_bytes()
    assert checkpoint_model_version(data) == "raw2raw_weightnet_v4_2_100k"
    traced = trace_state_dict(data, model_name="weightnet_v2")
    module = torch.jit.load(io.BytesIO(traced)).eval()

    rng = np.random.default_rng(0)
    inputs = [
        rng.standard_normal((1, 4, 16, 16), dtype=np.float32),
        rng.standard_normal((1, 4, 16, 16), dtype=np.float32),
        rng.standard_normal((1, 4, 16, 16), dtype=np.float32),
        np.ones((1, 1, 16, 16), dtype=np.float32),
    ]
    with torch.no_grad():
        expected = module(*[torch.from_numpy(x) for x in inputs]).numpy()

    session = InferenceSession(_WEIGHTNET_V2, backend="cpu")
    names = [arg.name for arg in session.get_inputs()]
    produced = session.run(None, {n: x for n, x in zip(names, inputs)})[0]
    assert produced.shape == expected.shape
    assert float(np.abs(produced - expected).max()) <= 1e-4


def test_torchscript_archive_is_not_misclassified_as_checkpoint():
    from taichi_vision.neural.torch_frontend import is_torch_bytes

    module = _Tiny().eval()
    traced = torch.jit.trace(module, torch.rand(1, 4))
    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    data = buffer.getvalue()
    assert is_torch_bytes(data)
    assert checkpoint_model_version(data) is None
