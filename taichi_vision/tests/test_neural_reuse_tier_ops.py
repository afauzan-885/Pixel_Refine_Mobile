"""Reuse-tier operator coverage for the neural universal runtime.

This suite covers the operators added without new Taichi kernels: they extend
``nu_unary`` / ``nu_binop`` with new opcodes, so the compiled kernel pool keeps
exactly the same graph names. The checks are static (registry, shape inference,
lowering table) plus a JIT device execution of the shared kernels compared
against NumPy. No pool ``.tcm`` artifact is required, and none is claimed.
"""

from __future__ import annotations

import numpy as np
import pytest

from taichi_vision.taichi_algorithm.neural.universal import fusions, plan, shapeinfer
from taichi_vision.taichi_algorithm.neural.universal.registry import OPS

#: Operators admitted in this tier, grouped by the kernel path that serves them.
UNARY_TRIG = ("Acos", "Asin", "Atan", "Asinh", "Acosh", "Atanh", "Sinh", "Cosh", "Tan")
UNARY_ACTIVATION = (
    "Round", "Elu", "Celu", "Selu", "Mish", "HardSigmoid", "HardSwish",
    "Softsign", "ThresholdedRelu", "Swish", "Shrink",
)
UNARY_ALL = UNARY_TRIG + UNARY_ACTIVATION
COMPARISONS = ("LessOrEqual", "GreaterOrEqual")
NEW_OPS = UNARY_ALL + COMPARISONS + ("Size",)


@pytest.fixture(scope="module")
def ti_runtime():
    ti = pytest.importorskip("taichi")
    ti.init(arch=ti.cpu, log_level=ti.WARN)
    return ti


def _reference_unary(op: str, x: np.ndarray, attrs: dict) -> np.ndarray:
    alpha = attrs.get("alpha", 1.0)
    if op == "Acos":
        return np.arccos(x)
    if op == "Asin":
        return np.arcsin(x)
    if op == "Atan":
        return np.arctan(x)
    if op == "Asinh":
        return np.arcsinh(x)
    if op == "Acosh":
        return np.arccosh(x)
    if op == "Atanh":
        return np.arctanh(x)
    if op == "Sinh":
        return np.sinh(x)
    if op == "Cosh":
        return np.cosh(x)
    if op == "Tan":
        return np.tan(x)
    if op == "Round":
        return np.round(x)
    if op == "Elu":
        return np.where(x > 0, x, alpha * (np.exp(x) - 1.0))
    if op == "Celu":
        return np.maximum(x, 0.0) + alpha * (np.exp(np.minimum(x, 0.0) / alpha) - 1.0)
    if op == "Selu":
        a, s = 1.6732632423543772, 1.0507009873554805
        return s * np.where(x > 0, x, a * (np.exp(x) - 1.0))
    if op == "Mish":
        return x * np.tanh(np.log1p(np.exp(x)))
    if op == "HardSigmoid":
        return np.clip(attrs.get("alpha", 0.2) * x + attrs.get("beta", 0.5), 0.0, 1.0)
    if op == "HardSwish":
        return x * np.clip(x + 3.0, 0.0, 6.0) / 6.0
    if op == "Softsign":
        return x / (1.0 + np.abs(x))
    if op == "ThresholdedRelu":
        return np.where(x > alpha, x, 0.0)
    if op == "Swish":
        return x / (1.0 + np.exp(-x))
    if op == "Shrink":
        bias, lambd = attrs.get("bias", 0.0), attrs.get("lambd", 0.5)
        return np.where(np.abs(x) <= lambd, 0.0, x - bias)
    raise AssertionError(f"no reference for {op}")


def _default_attrs(op: str) -> dict:
    if op in ("Elu", "Celu", "ThresholdedRelu"):
        return {"alpha": 1.0}
    if op == "HardSigmoid":
        return {"alpha": 0.2, "beta": 0.5}
    if op == "Shrink":
        return {"bias": 0.0, "lambd": 0.5}
    return {}


def _sample_input(op: str) -> np.ndarray:
    base = np.linspace(-0.9, 0.9, 61, dtype=np.float32)
    if op == "Acosh":
        return np.linspace(1.0 + 1e-3, 3.0, 61, dtype=np.float32)
    if op == "Atanh":
        return np.linspace(-0.9, 0.9, 61, dtype=np.float32)
    if op in ("Acos", "Asin"):
        return base
    if op == "Sinh":
        return np.linspace(-3.0, 3.0, 61, dtype=np.float32)
    if op == "Cosh":
        return np.linspace(-2.0, 2.0, 61, dtype=np.float32)
    return base


@pytest.mark.parametrize("op", UNARY_ALL)
def test_unary_kernel_matches_numpy(ti_runtime, op):
    from taichi_vision.taichi_algorithm.neural.universal.kernels.elementwise import (
        nu_unary_f32,
    )

    ti = ti_runtime
    attrs = _default_attrs(op)
    x = _sample_input(op)
    code = fusions.UNARY_CODES[op]
    low = float(attrs.get("alpha", 0.0) if op != "Shrink" else attrs.get("bias", 0.0))
    high = float(attrs.get("beta", 0.0) if op != "Shrink" else attrs.get("lambd", 0.5))

    out = np.zeros_like(x)
    nu_unary_f32(x, out, int(x.size), int(code), float(low), float(high))
    ti.sync()

    expected = _reference_unary(op, x.astype(np.float64), attrs).astype(np.float32)
    atol = 1e-5 if op in ("Mish", "Elu", "Celu") else 1e-6
    np.testing.assert_allclose(out, expected, rtol=0, atol=atol, err_msg=op)


@pytest.mark.parametrize("op", COMPARISONS)
def test_comparison_kernel_matches_numpy(ti_runtime, op):
    from taichi_vision.taichi_algorithm.neural.universal.kernels.elementwise import (
        nu_binary_cmp_flat,
    )

    a = np.linspace(-1.0, 1.0, 33, dtype=np.float32)
    b = np.linspace(1.0, -1.0, 33, dtype=np.float32)
    out = np.zeros(a.shape, dtype=np.int32)
    nu_binary_cmp_flat(a, b, out, int(a.size), int(fusions.BINARY_CODES[op]))
    ti_runtime.sync()

    expected = (a <= b) if op == "LessOrEqual" else (a >= b)
    np.testing.assert_array_equal(out, expected.astype(np.int32), err_msg=op)


@pytest.mark.parametrize("op", NEW_OPS)
def test_every_new_operator_is_admitted(op):
    spec = OPS[op]
    assert spec.implemented is True
    assert spec.domain == "ai.onnx"


def test_registry_grew_by_the_planned_count():
    # 106 baseline + GridSample, ScatterND, and the two ordered comparisons
    # (GreaterOrEqual/LessOrEqual) that the shipped mf_accumulate graphs need.
    assert len(OPS) == 197


@pytest.mark.parametrize("op", UNARY_ALL)
def test_unary_shape_is_identity(op):
    shape = shapeinfer.infer(op, {}, [(2, 3, 4)], {}, ["f32"])
    assert shape == (2, 3, 4)


@pytest.mark.parametrize("op", COMPARISONS)
def test_comparison_shape_broadcasts(op):
    shape = shapeinfer.infer(op, {}, [(2, 1, 4), (1, 3, 1)], {}, ["f32", "f32"])
    assert shape == (2, 3, 4)


def test_size_shape_is_scalar():
    assert shapeinfer.infer("Size", {}, [(2, 3, 4)], {}, ["f32"]) == ()


@pytest.mark.parametrize("op", UNARY_ALL)
def test_unary_has_a_lowering(op):
    from taichi_vision.taichi_algorithm.neural.universal.runtime import LOWER

    assert LOWER.get(op) is not None


@pytest.mark.parametrize("op", COMPARISONS)
def test_comparison_has_a_lowering(op):
    from taichi_vision.taichi_algorithm.neural.universal.runtime import LOWER

    assert LOWER.get(op) is not None


def test_size_is_a_host_integer_source():
    assert "Size" in plan.HOST_INT_SOURCES
