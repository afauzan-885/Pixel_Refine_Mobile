"""Parity gates for a real shipped model, measured against ONNX Runtime.

These are the end-to-end gates the whole effort is for. They are marked `slow`
because they run a multi-megabyte model; the parity assertion is the point, and it is
stated in absolute terms because a relative-to-peak metric is misleading when the
reference values are themselves very small.

## Why the artifact is discovered, not named

An earlier version of this file named a 512-pixel member that the shipped bundle does
not contain, so all three tests skipped on every run — a gate that reported nothing
while reading like the most important check in the suite. The file now looks for a CPU
marker in whichever bundle exists, reads the declared input shapes from the model, and
builds its feeds from those. A missing artifact is a skip with the reason in it; a
present artifact is a real parity assertion.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")
pytest.importorskip("taichi.taichi_python")

from taichi_vision.neural.native_session import NativeSession  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

#: Bundles that ship a denoise graph, most specific first.
#:
#: Only the second is a plain directory; the first is the archive the application
#: actually reads. The names are data, not identifiers.
SOURCES = (
    (ROOT / "database" / "Learning_Model" / "weightNet" / "weightnet_master.bundle", "_cpu_1c_fp32.onnx"),
    (ROOT / "database" / "Learning_Model" / "weightNet" / "CPU" / "weightnet_1024_cpu_fp32.onnx", None),
)

#: Absolute agreement required, in the model's own units.
#:
#: `1e-6` absolute is the project's f32 gate. The `erf` primitive is an
#: Abramowitz-Stegun polynomial with a measured 3.4e-7 error (about three f32
#: ulps), so every GELU in the graph carries that floor; requiring more than this
#: would be asking the polynomial to be exact.
ABSOLUTE_TOLERANCE = 1e-6


def _model_bytes() -> bytes:
    """The first shipped denoise artifact that exists, or a skip with the reason."""
    for path, suffix in SOURCES:
        if suffix is None:
            if path.is_file():
                return path.read_bytes()
            continue
        if not path.is_file():
            continue
        with zipfile.ZipFile(path) as archive:
            members = [name for name in sorted(archive.namelist()) if name.endswith(suffix)]
            if members:
                return archive.read(members[0])
    pytest.skip(
        "no shipped denoise artifact is present; looked for "
        + ", ".join(str(path) for path, _ in SOURCES)
    )


def _feeds(model_bytes: bytes) -> dict:
    """Feeds built from the model's own declared input shapes.

    Building them from a hard-coded 512 shape was the second half of the same defect:
    even once the artifact was found, a 512 feed would not match a 1024 graph.
    """
    model = onnx.load_model_from_string(model_bytes)
    generator = np.random.default_rng(7)
    feeds = {}
    for value in model.graph.input:
        tensor = value.type.tensor_type
        dims = [int(d.dim_value) for d in tensor.shape.dim]
        if any(dim <= 0 for dim in dims):
            pytest.skip(f"input {value.name} is dynamic; this gate needs a static graph")
        if dims:
            # Image-like inputs are in [0, 1]; a single-element input is a strength.
            if len(dims) >= 3:
                feeds[value.name] = generator.uniform(0, 1, dims).astype(np.float32)
            else:
                feeds[value.name] = np.asarray([1.0], dtype=np.float32)
        else:
            feeds[value.name] = np.asarray(1.0, dtype=np.float32)
    return feeds


@pytest.mark.slow
def test_the_model_matches_the_reference_runtime():
    model_bytes = _model_bytes()
    feeds = _feeds(model_bytes)

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    reference = onnxruntime.InferenceSession(
        model_bytes, options, providers=["CPUExecutionProvider"]
    ).run(None, feeds)

    session = NativeSession(model_bytes, model_name="parity")
    try:
        produced = session.run(None, feeds)
    finally:
        session.close()

    assert len(produced) == len(reference), (
        f"{len(produced)} outputs produced, {len(reference)} expected"
    )
    for index, name in enumerate(session.plan.output_names):
        got = np.asarray(produced[index]).ravel().astype(np.float64)
        want = np.asarray(reference[index]).ravel().astype(np.float64)
        assert got.shape == want.shape, f"{name}: shape {got.shape} vs {want.shape}"
        worst = float(np.abs(got - want).max())
        assert worst < ABSOLUTE_TOLERANCE, (
            f"{name}: max absolute difference {worst:.3e} exceeds "
            f"{ABSOLUTE_TOLERANCE:.0e}"
        )


@pytest.mark.slow
def test_the_output_is_finite_and_not_degenerate():
    # A graph that runs but produces zeros or NaNs is not "working". This checks the
    # output carries the structure the model is for, independently of the reference.
    model_bytes = _model_bytes()
    feeds = _feeds(model_bytes)
    session = NativeSession(model_bytes, model_name="finite")
    try:
        produced = session.run(None, feeds)
    finally:
        session.close()

    weight_map = np.asarray(produced[0])
    assert np.isfinite(weight_map).all(), "the weight map contains NaN or infinity"
    assert weight_map.max() > 0.0, "the weight map is identically zero"
    # A weight map is a weighting, so it must vary across the image.
    assert weight_map.std() > 0.0, "the weight map is constant"


@pytest.mark.slow
def test_running_twice_gives_identical_bytes():
    # Determinism is a property the executor has to keep, and a graph this large is
    # where a race would show up.
    model_bytes = _model_bytes()
    feeds = _feeds(model_bytes)
    session = NativeSession(model_bytes, model_name="determinism")
    try:
        first = np.asarray(session.run(None, feeds)[0])
        second = np.asarray(session.run(None, feeds)[0])
    finally:
        session.close()
    np.testing.assert_array_equal(
        first.view(np.uint32), second.view(np.uint32), "output changed between runs"
    )
