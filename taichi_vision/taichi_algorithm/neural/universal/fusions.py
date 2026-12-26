"""Planning-level ONNX graph fusion for the universal kernel pool.

Fusion here is a *planning* concern: :func:`build_fusion_plan` inspects a
validated :class:`~taichi_vision.taichi_algorithm.neural.universal.plan.Plan`
once and returns a :class:`FusionPlan` describing every fused dispatch the run
loop may execute. Runtime-only facts (concrete shapes, broadcast strides) are
re-checked at dispatch time by :func:`run_fused_dispatch`, so a candidate whose
shapes do not match falls back to the next alternative or to the ordinary
per-node lowerings — nothing is ever skipped silently.

Execution semantics match the original inline fusion blocks:

* One trigger node may carry several *alternatives* (ordered), e.g. a
  ``Mul→Clip`` edge is planned as ``mul_scalar_clip`` → ``mul_clip`` →
  ``binary_unary`` broadcast; the loop tries them in order and stops at the
  first success.
* Cross-pattern priority emerges from plan order at run time: the first
  dispatch that executes marks its absorbed nodes fused, so a
  ``Sigmoid→Mul→Clip`` chain (triggered earlier in the graph) naturally wins
  over the shorter ``Mul→Clip``.
* Conv activation folding is decided at planning time and always applies (the
  generic conv kernels take an ``act`` parameter), matching the original
  unconditional activation skip.

Every dynamic pattern is guarded by ``pool_graphs``: a fused graph the staged
pool TCM does not contain is planned as ordinary ONNX steps instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .dtypes import F32, broadcast_strides, pad_to, product
from .plan import GraphNode, Plan

# ---------------------------------------------------------------------------
# opcode tables shared with the runtime lowerings
# ---------------------------------------------------------------------------

UNARY_CODES: Dict[str, int] = {
    "Relu": 1, "Sigmoid": 2, "Tanh": 3, "Gelu": 4, "Abs": 7, "Sqrt": 6,
    "Neg": 8, "Erf": 9, "Softplus": 10, "Floor": 11, "Exp": 12, "Log": 13,
    "Sin": 14, "Cos": 15, "Ceil": 18, "Sign": 19, "Reciprocal": 17,
    "Acos": 22, "Asin": 23, "Atan": 24, "Asinh": 25, "Acosh": 26, "Atanh": 27,
    "Sinh": 28, "Cosh": 29, "Tan": 30, "Round": 31, "Elu": 32, "Celu": 33,
    "Selu": 34, "Mish": 35, "HardSigmoid": 36, "HardSwish": 37, "Softsign": 38,
    "ThresholdedRelu": 39, "Swish": 40, "Shrink": 41,
}

BINARY_CODES: Dict[str, int] = {
    "Add": 0, "Sub": 1, "Mul": 2, "Div": 3, "Pow": 4, "Max": 5, "Min": 6,
    "Less": 7, "Greater": 8, "Equal": 9, "Mod": 10, "And": 11,
    "LessOrEqual": 13, "GreaterOrEqual": 14,
}

#: Unary whitelist for the fused binary→unary kernel. Sigmoid, Relu, and Erf
#: are excluded until their NaN edge behavior is reconciled with the ORT
#: oracle for this fused context (LeakyRelu has no entry either, matching the
#: original parameter helper).
UNARY_BINARY_CODES: Dict[str, int] = {
    "Tanh": 3, "Softplus": 10, "Log": 13,
}
UNARY_BINARY_OP_CODES: Dict[str, int] = {"Add": 0, "Sub": 1, "Mul": 2}

CLIP_CODE = 21
SQRT_CODE = 6

_F32_MIN = -3.4028234663852886e38
_F32_MAX = 3.4028234663852886e38


# ---------------------------------------------------------------------------
# plan structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FusedDispatch:
    """One planned fused kernel dispatch, keyed by its trigger node."""

    kind: str
    graph_name: str
    output_name: str
    trigger_index: int
    fused_nodes: Tuple[int, ...]
    params: Mapping[str, object]


@dataclass
class FusionPlan:
    """Every fusion decided for one plan; consumed by the runtime run loop."""

    #: trigger node index -> ordered alternative dispatches (first wins)
    dispatches: Dict[int, Tuple[FusedDispatch, ...]] = field(default_factory=dict)
    #: union of all absorbed node indices (documentation/testing; the run loop
    #: skips a node only after some dispatch actually executed)
    fused_nodes: FrozenSet[int] = frozenset()
    #: conv node index -> (activation node index, output name, activation code)
    conv_activation: Dict[int, Tuple[int, str, int]] = field(default_factory=dict)
    #: activation nodes folded into their Conv producer (always skippable)
    conv_activation_skipped: FrozenSet[int] = frozenset()


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _consumers(plan: Plan) -> Dict[str, List[GraphNode]]:
    consumers: Dict[str, List[GraphNode]] = {}
    for node in plan.nodes:
        for name in node.inputs:
            if name:
                consumers.setdefault(name, []).append(node)
    return consumers


def _clip_bounds(
    node: GraphNode, plan: Plan, *, require_f32: bool = False
) -> Optional[Tuple[float, float]]:
    """Scalar FP32 Clip bounds, or ``None`` when a bound is not usable.

    Attribute bounds fall back to the full f32 range; input bounds must be
    compile-time constants. ``require_f32`` mirrors the stricter checker the
    original code applied to Add→Sqrt→Clip / Sub→Clip→Sqrt chains.
    """
    low = _F32_MIN
    high = _F32_MAX
    for position, bound_name, fallback in ((1, "min", _F32_MIN), (2, "max", _F32_MAX)):
        if position >= len(node.inputs) or not node.inputs[position]:
            value = node.attrs.get(bound_name, fallback)
        else:
            name = node.inputs[position]
            constant = plan.constants.get(name)
            if constant is None or np.asarray(constant).size == 0:
                return None
            if require_f32 and plan.dtypes.get(name) != F32:
                return None
            array = np.asarray(constant)
            if require_f32 and not np.isfinite(array).all():
                return None
            value = float(array.reshape(-1)[0])
        if position == 1:
            low = float(value)
        else:
            high = float(value)
    return low, high


def _scalar_constant(name: Optional[str], plan: Plan) -> Optional[Tuple[float, Tuple[int, ...]]]:
    """The finite scalar value and shape of a compile-time constant."""
    if not name:
        return None
    constant = plan.constants.get(name)
    if constant is None:
        return None
    array = np.asarray(constant)
    if array.size != 1 or not np.isfinite(array).all():
        return None
    return float(array.reshape(-1)[0]), tuple(int(d) for d in array.shape)


# ---------------------------------------------------------------------------
# individual pattern collectors
#
# Each returns (trigger_index, FusedDispatch) candidates. The assembler keeps
# every candidate: dispatches for the same trigger become ordered alternatives.
# ---------------------------------------------------------------------------


def _collect_sub_sub_div(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Private standard-domain FP32 ``Sub -> Sub -> Div`` chains.

    Runtime checks require equal shapes for all four operands and each
    intermediate/output. Fanout, requested intermediates, attributes, mixed
    dtype, duplicate external operands, or shape mismatch all decline.
    """
    candidates: List[Tuple[int, FusedDispatch]] = []
    graph_names = set(plan.dtypes) | set(plan.constants)
    graph_names.update(plan.input_names)
    graph_names.update(plan.output_names)
    for graph_node in plan.nodes:
        graph_names.update(name for name in graph_node.inputs if name)
        graph_names.update(name for name in graph_node.outputs if name)

    for first in plan.nodes:
        if first.domain != "ai.onnx" or first.op != "Sub":
            continue
        if first.attrs or len(first.inputs) != 2 or len(first.outputs) != 1:
            continue
        first_mid = first.output
        if first_mid in requested or plan.dtypes.get(first_mid) != F32:
            continue
        if any(plan.dtypes.get(name) != F32 for name in first.inputs):
            continue
        first_uses = consumers.get(first_mid, ())
        if len(first_uses) != 1:
            continue
        second = first_uses[0]
        if second.index != first.index + 1:
            continue
        if (second.domain != "ai.onnx" or second.op != "Sub" or second.attrs
                or len(second.inputs) != 2 or second.inputs.count(first_mid) != 1
                or len(second.outputs) != 1):
            continue
        second_mid = second.output
        if second_mid in requested or plan.dtypes.get(second_mid) != F32:
            continue
        other_second = second.inputs[1 - second.inputs.index(first_mid)]
        if plan.dtypes.get(other_second) != F32:
            continue
        second_uses = consumers.get(second_mid, ())
        if len(second_uses) != 1:
            continue
        last = second_uses[0]
        if last.index != second.index + 1:
            continue
        if (last.domain != "ai.onnx" or last.op != "Div" or last.attrs
                or len(last.inputs) != 2 or last.inputs.count(second_mid) != 1
                or len(last.outputs) != 1):
            continue
        other_last = last.inputs[1 - last.inputs.index(second_mid)]
        if plan.dtypes.get(other_last) != F32 or plan.dtypes.get(last.output) != F32:
            continue
        external = [first.inputs[0], first.inputs[1], other_second, other_last]
        if len(set(external)) != 4:
            continue
        scratch_first = f"__nu_fused_sub_sub_div_{first.index}_first"
        scratch_second = f"__nu_fused_sub_sub_div_{first.index}_second"
        if {scratch_first, scratch_second} & graph_names:
            continue
        candidates.append((first.index, FusedDispatch(
            kind="sub_sub_div",
            graph_name="nu_fused_sub_sub_div",
            output_name=last.output,
            trigger_index=first.index,
            fused_nodes=(second.index, last.index),
            params={
                "a": external[0], "b": external[1],
                "c": external[2], "d": external[3],
                "first_tmp": scratch_first, "second_tmp": scratch_second,
                "trigger_node": first.index,
            },
        )))
    return candidates


def _collect_unary_binary(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Standard-domain FP32 ``unary -> binary`` edges with unique private inputs.

    A binary node with two eligible unary producers is deliberately left
    unfused; this pass composes exactly one unary producer and one binary node.
    """
    candidates: List[Tuple[int, FusedDispatch]] = []
    per_binary: Dict[int, List[Tuple[GraphNode, str, int, int]]] = {}
    for unary in plan.nodes:
        unary_code = UNARY_BINARY_CODES.get(unary.op)
        if unary.domain != "ai.onnx" or unary_code is None:
            continue
        if unary.attrs or len(unary.inputs) != 1 or len(unary.outputs) != 1:
            continue
        intermediate = unary.output
        if intermediate in requested or plan.dtypes.get(intermediate) != F32:
            continue
        if plan.dtypes.get(unary.inputs[0]) != F32:
            continue
        uses = consumers.get(intermediate, ())
        if len(uses) != 1:
            continue
        binary = uses[0]
        binary_code = UNARY_BINARY_OP_CODES.get(binary.op)
        if binary.domain != "ai.onnx" or binary_code is None:
            continue
        if binary.attrs or len(binary.inputs) != 2 or len(binary.outputs) != 1:
            continue
        if binary.inputs.count(intermediate) != 1:
            continue
        if plan.dtypes.get(binary.output) != F32:
            continue
        other_input = binary.inputs[1 - binary.inputs.index(intermediate)]
        if plan.dtypes.get(other_input) != F32:
            continue
        per_binary.setdefault(binary.index, []).append(
            (unary, other_input, unary_code, binary_code)
        )

    for binary_index, matches in per_binary.items():
        if len(matches) != 1:
            continue
        unary, other_input, unary_code, binary_code = matches[0]
        binary = plan.nodes[binary_index]
        unary_is_left = 1 if binary.inputs[0] == unary.output else 0
        candidates.append((unary.index, FusedDispatch(
            kind="unary_binary",
            graph_name="nu_fused_unary_binary",
            output_name=binary.output,
            trigger_index=unary.index,
            fused_nodes=(binary.index,),
            params={
                "x": unary.inputs[0], "other": other_input,
                "unary_code": unary_code, "binary_code": binary_code,
                "unary_is_left": unary_is_left, "lo": 0.0, "hi": 0.0,
                "trigger_node": unary.index,
            },
        )))
    return candidates


def _collect_add_sqrt_clip(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Standard-domain ``Add -> Sqrt -> Clip`` with scalar FP32 bounds."""
    candidates: List[Tuple[int, FusedDispatch]] = []
    for binary in plan.nodes:
        if binary.domain != "ai.onnx" or binary.op != "Add":
            continue
        if binary.output in requested:
            continue
        if plan.dtypes.get(binary.output) != F32 or any(
            plan.dtypes.get(name) != F32 for name in binary.inputs
        ):
            continue
        first_uses = consumers.get(binary.output, ())
        if len(first_uses) != 1:
            continue
        middle = first_uses[0]
        if (middle.op != "Sqrt" or len(middle.inputs) != 1
                or middle.inputs[0] != binary.output
                or middle.domain != "ai.onnx"
                or middle.output in requested
                or plan.dtypes.get(middle.output) != F32):
            continue
        second_uses = consumers.get(middle.output, ())
        if len(second_uses) != 1:
            continue
        clip = second_uses[0]
        if (clip.op != "Clip" or not 1 <= len(clip.inputs) <= 3
                or clip.inputs[0] != middle.output
                or clip.domain != "ai.onnx"
                or plan.dtypes.get(clip.output) != F32):
            continue
        bounds = _clip_bounds(clip, plan, require_f32=True)
        if bounds is None:
            continue
        clip_lo, clip_hi = bounds
        candidates.append((binary.index, FusedDispatch(
            kind="add_sqrt_clip",
            graph_name="nu_add_sqrt_clip_broadcast",
            output_name=clip.output,
            trigger_index=binary.index,
            fused_nodes=(middle.index, clip.index),
            params={
                "a": binary.inputs[0], "b": binary.inputs[1],
                "clip_lo": clip_lo, "clip_hi": clip_hi,
                "trigger_node": binary.index,
            },
        )))
    return candidates


def _collect_sub_clip_sqrt(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Standard-domain ``Sub -> Clip -> Sqrt`` with scalar FP32 bounds."""
    candidates: List[Tuple[int, FusedDispatch]] = []
    for binary in plan.nodes:
        if binary.domain != "ai.onnx" or binary.op != "Sub":
            continue
        if binary.output in requested:
            continue
        if plan.dtypes.get(binary.output) != F32 or any(
            plan.dtypes.get(name) != F32 for name in binary.inputs
        ):
            continue
        first_uses = consumers.get(binary.output, ())
        if len(first_uses) != 1:
            continue
        clip = first_uses[0]
        if (clip.op != "Clip" or not 1 <= len(clip.inputs) <= 3
                or clip.inputs[0] != binary.output or clip.domain != "ai.onnx"
                or clip.output in requested
                or plan.dtypes.get(clip.output) != F32):
            continue
        bounds = _clip_bounds(clip, plan, require_f32=True)
        if bounds is None:
            continue
        clip_lo, clip_hi = bounds
        second_uses = consumers.get(clip.output, ())
        if len(second_uses) != 1:
            continue
        sqrt = second_uses[0]
        if (sqrt.op != "Sqrt" or len(sqrt.inputs) != 1
                or sqrt.inputs[0] != clip.output or sqrt.domain != "ai.onnx"
                or plan.dtypes.get(sqrt.output) != F32):
            continue
        candidates.append((binary.index, FusedDispatch(
            kind="sub_clip_sqrt",
            graph_name="nu_sub_clip_sqrt_broadcast",
            output_name=sqrt.output,
            trigger_index=binary.index,
            fused_nodes=(clip.index, sqrt.index),
            params={
                "a": binary.inputs[0], "b": binary.inputs[1],
                "clip_lo": clip_lo, "clip_hi": clip_hi,
                "trigger_node": binary.index,
            },
        )))
    return candidates


def _collect_sigmoid_mul_clip(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Private FP32 ``Sigmoid -> Mul -> Clip`` (WeightNet gate head).

    The kernel evaluates ``clip(sigmoid(a) * b)`` element-wise, so the runtime
    requires the sigmoid input, the other Mul operand, and the output to share
    one flat shape.
    """
    producer_index = {n.output: n.index for n in plan.nodes if len(n.outputs) == 1}
    candidates: List[Tuple[int, FusedDispatch]] = []
    for sigmoid in plan.nodes:
        if sigmoid.domain != "ai.onnx" or sigmoid.op != "Sigmoid":
            continue
        if sigmoid.attrs or len(sigmoid.inputs) != 1 or len(sigmoid.outputs) != 1:
            continue
        if sigmoid.output in requested or plan.dtypes.get(sigmoid.output) != F32:
            continue
        if plan.dtypes.get(sigmoid.inputs[0]) != F32:
            continue
        mul_uses = consumers.get(sigmoid.output, ())
        if len(mul_uses) != 1:
            continue
        mul = mul_uses[0]
        if (mul.domain != "ai.onnx" or mul.op != "Mul" or mul.attrs
                or len(mul.inputs) != 2 or mul.inputs.count(sigmoid.output) != 1
                or mul.output in requested
                or plan.dtypes.get(mul.output) != F32):
            continue
        other = mul.inputs[1 - mul.inputs.index(sigmoid.output)]
        if plan.dtypes.get(other) != F32:
            continue
        if producer_index.get(other, -1) > sigmoid.index:
            continue
        clip_uses = consumers.get(mul.output, ())
        if len(clip_uses) != 1:
            continue
        clip = clip_uses[0]
        if (clip.op != "Clip" or not 1 <= len(clip.inputs) <= 3
                or clip.inputs[0] != mul.output or clip.domain != "ai.onnx"
                or plan.dtypes.get(clip.output) != F32):
            continue
        bounds = _clip_bounds(clip, plan, require_f32=True)
        if bounds is None:
            continue
        clip_lo, clip_hi = bounds
        candidates.append((sigmoid.index, FusedDispatch(
            kind="sigmoid_mul_clip",
            graph_name="nu_sigmoid_mul_clip",
            output_name=clip.output,
            trigger_index=sigmoid.index,
            fused_nodes=(mul.index, clip.index),
            params={
                "a": sigmoid.inputs[0], "b": other,
                "clip_lo": clip_lo, "clip_hi": clip_hi,
                "trigger_node": sigmoid.index,
            },
        )))
    return candidates


def _collect_sub_square(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """FP32 ``Sub -> Pow(exponent=2)`` for the generic square kernel."""
    candidates: List[Tuple[int, FusedDispatch]] = []
    for node in plan.nodes:
        if node.op != "Sub" or node.output in requested:
            continue
        if plan.dtypes.get(node.output) != F32:
            continue
        if any(plan.dtypes.get(name) != F32 for name in node.inputs):
            continue
        uses = consumers.get(node.output, ())
        if len(uses) != 1:
            continue
        power = uses[0]
        if power.op != "Pow" or len(power.inputs) != 2 or power.inputs[0] != node.output:
            continue
        if plan.dtypes.get(power.output) != F32:
            continue
        if plan.dtypes.get(power.inputs[1]) != F32:
            continue
        exponent = plan.constants.get(power.inputs[1])
        if exponent is None:
            continue
        exponent = np.asarray(exponent)
        if exponent.size != 1 or not np.isfinite(exponent).all():
            continue
        if float(exponent.reshape(-1)[0]) != 2.0:
            continue
        candidates.append((node.index, FusedDispatch(
            kind="sub_square",
            graph_name="nu_sub_square",
            output_name=power.output,
            trigger_index=node.index,
            fused_nodes=(power.index,),
            params={
                "a": node.inputs[0], "b": node.inputs[1],
                "trigger_node": node.index,
            },
        )))
    return candidates


def _collect_mul_scalar_clip(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """FP32 ``Mul(scalar constant) -> Clip(scalar bounds)``."""
    candidates: List[Tuple[int, FusedDispatch]] = []
    for node in plan.nodes:
        if node.domain != "ai.onnx" or node.op != "Mul":
            continue
        if node.attrs or node.output in requested:
            continue
        if plan.dtypes.get(node.output) != F32:
            continue
        left = _scalar_constant(node.inputs[0], plan)
        right = _scalar_constant(node.inputs[1], plan)
        if left is not None and right is not None:
            continue
        if right is not None:
            a_name, scalar = node.inputs[0], right
        elif left is not None:
            a_name, scalar = node.inputs[1], left
        else:
            continue
        if not a_name or plan.dtypes.get(a_name) != F32:
            continue
        uses = consumers.get(node.output, ())
        if len(uses) != 1:
            continue
        clip = uses[0]
        if (clip.op != "Clip" or not 1 <= len(clip.inputs) <= 3
                or clip.inputs[0] != node.output or clip.domain != "ai.onnx"
                or plan.dtypes.get(clip.output) != F32):
            continue
        bounds = _clip_bounds(clip, plan)
        if bounds is None:
            continue
        clip_lo, clip_hi = bounds
        scalar_value, scalar_shape = scalar
        candidates.append((node.index, FusedDispatch(
            kind="mul_scalar_clip",
            graph_name="nu_mul_scalar_clip",
            output_name=clip.output,
            trigger_index=node.index,
            fused_nodes=(clip.index,),
            params={
                "a": a_name, "b": scalar_value, "scalar_shape": scalar_shape,
                "clip_lo": clip_lo, "clip_hi": clip_hi,
                "trigger_node": node.index,
            },
        )))
    return candidates


def _collect_mul_clip(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """FP32 same-shape ``Mul -> Clip`` with scalar bounds."""
    candidates: List[Tuple[int, FusedDispatch]] = []
    for node in plan.nodes:
        if node.op != "Mul" or node.output in requested:
            continue
        if plan.dtypes.get(node.output) != F32:
            continue
        uses = consumers.get(node.output, ())
        if len(uses) != 1 or uses[0].op != "Clip":
            continue
        clip = uses[0]
        if clip.output in plan.host_int_values or plan.dtypes.get(clip.output) != F32:
            continue
        bounds = _clip_bounds(clip, plan)
        if bounds is None:
            continue
        clip_lo, clip_hi = bounds
        candidates.append((node.index, FusedDispatch(
            kind="mul_clip",
            graph_name="nu_mul_clip",
            output_name=clip.output,
            trigger_index=node.index,
            fused_nodes=(clip.index,),
            params={
                "a": node.inputs[0], "b": node.inputs[1],
                "clip_lo": clip_lo, "clip_hi": clip_hi,
                "trigger_node": node.index,
            },
        )))
    return candidates


def _collect_gelu_exact_chain(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """FP32 exact-GELU chain: ``Div(x, s) -> Erf -> Add(+b) -> Mul(x) -> Mul(*c)``.

    Matches the five-node decomposition exporters emit for
    ``0.5 * x * (1 + erf(x / sqrt(2)))``. The constants are read as scalar FP32
    values from compile-time constants; the chain is fused only when every
    intermediate is private (one consumer, not requested) and every tensor shares
    the output's flat shape (so the fused kernel can loop flat without a
    broadcast odometer). The arithmetic per element is unchanged, so the result
    stays bit-identical to the five separate operators.
    """
    def _scalar(name: Optional[str]):
        if not name or name not in plan.constants:
            return None
        array = np.asarray(plan.constants[name])
        if array.size != 1 or not np.isfinite(array).all():
            return None
        return float(array.reshape(-1)[0])

    candidates: List[Tuple[int, FusedDispatch]] = []
    for div in plan.nodes:
        if div.domain != "ai.onnx" or div.op != "Div" or div.attrs:
            continue
        if len(div.inputs) != 2 or len(div.outputs) != 1:
            continue
        x_name, s_name = div.inputs
        if not x_name or plan.dtypes.get(x_name) != F32 or plan.dtypes.get(div.output) != F32:
            continue
        c_div = _scalar(s_name)
        if c_div is None or div.output in requested:
            continue
        s_use = div.output
        one = lambda mid: (not mid in requested
                           and plan.dtypes.get(mid) == F32
                           and len(consumers.get(mid, ())) == 1)
        if not one(s_use):
            continue
        erf = consumers[s_use][0]
        if (erf.domain != "ai.onnx" or erf.op != "Erf" or erf.attrs
                or len(erf.inputs) != 1 or erf.inputs[0] != s_use
                or len(erf.outputs) != 1):
            continue
        e_out = erf.output
        if not one(e_out):
            continue
        add = consumers[e_out][0]
        if (add.domain != "ai.onnx" or add.op != "Add" or add.attrs
                or len(add.inputs) != 2 or add.inputs.count(e_out) != 1
                or len(add.outputs) != 1):
            continue
        a_other = add.inputs[1 - add.inputs.index(e_out)]
        c_add = _scalar(a_other)
        if c_add is None:
            continue
        a_out = add.output
        if not one(a_out):
            continue
        mul1 = consumers[a_out][0]
        if (mul1.domain != "ai.onnx" or mul1.op != "Mul" or mul1.attrs
                or len(mul1.inputs) != 2 or mul1.inputs.count(a_out) != 1
                or len(mul1.outputs) != 1):
            continue
        m_other = mul1.inputs[1 - mul1.inputs.index(a_out)]
        if m_other != x_name:
            continue
        m1_out = mul1.output
        if not one(m1_out):
            continue
        mul2 = consumers[m1_out][0]
        if (mul2.domain != "ai.onnx" or mul2.op != "Mul" or mul2.attrs
                or len(mul2.inputs) != 2 or mul2.inputs.count(m1_out) != 1
                or len(mul2.outputs) != 1):
            continue
        c_mul = _scalar(mul2.inputs[1 - mul2.inputs.index(m1_out)])
        if c_mul is None:
            continue
        candidates.append((div.index, FusedDispatch(
            kind="gelu_exact_chain",
            graph_name="nu_gelu_exact_chain",
            output_name=mul2.output,
            trigger_index=div.index,
            fused_nodes=(erf.index, add.index, mul1.index, mul2.index),
            params={
                "x": x_name,
                "c_div": c_div, "c_add": c_add, "c_mul": c_mul,
                "trigger_node": div.index,
            },
        )))
    return candidates


def _collect_add_relu(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """FP32 same-shape ``Add -> Relu`` (residual blocks in RAFT/WeightNet).

    Planned ahead of the generic ``binary_unary`` broadcast alternative; the
    broadcast variant stays available for shapes that do not match exactly.
    """
    candidates: List[Tuple[int, FusedDispatch]] = []
    for node in plan.nodes:
        if node.domain != "ai.onnx" or node.op != "Add":
            continue
        if node.attrs or node.output in requested:
            continue
        if plan.dtypes.get(node.output) != F32 or any(
            plan.dtypes.get(name) != F32 for name in node.inputs
        ):
            continue
        uses = consumers.get(node.output, ())
        if len(uses) != 1:
            continue
        relu = uses[0]
        if (relu.op != "Relu" or len(relu.inputs) != 1
                or relu.inputs[0] != node.output or relu.domain != "ai.onnx"
                or len(relu.outputs) != 1
                or plan.dtypes.get(relu.output) != F32):
            continue
        candidates.append((node.index, FusedDispatch(
            kind="add_relu",
            graph_name="nu_add_relu",
            output_name=relu.output,
            trigger_index=node.index,
            fused_nodes=(relu.index,),
            params={
                "a": node.inputs[0], "b": node.inputs[1],
                "trigger_node": node.index,
            },
        )))
    return candidates


def _collect_binary_unary(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """FP32 ``binary -> unary`` edges where the unary is the sole consumer.

    Kept as the broadcast-capable fallback for the ``Add→Sqrt`` / ``Sub→Clip``
    / ``Mul→Clip`` edges the dedicated chain patterns also plan.
    """
    candidates: List[Tuple[int, FusedDispatch]] = []
    for node in plan.nodes:
        binary_code = BINARY_CODES.get(node.op)
        if binary_code is None or node.output in requested:
            continue
        if plan.dtypes.get(node.output) != F32:
            continue
        uses = consumers.get(node.output, ())
        if len(uses) != 1:
            continue
        unary = uses[0]
        if len(unary.inputs) != 1 or unary.inputs[0] != node.output:
            continue
        if plan.dtypes.get(unary.output) != F32:
            continue
        low = 0.0
        high = 0.0
        if unary.op == "Clip":
            code = CLIP_CODE
            bounds = _clip_bounds(unary, plan)
            if bounds is None:
                continue
            low, high = bounds
        else:
            code = UNARY_CODES.get(unary.op)
            if code is None:
                continue
        candidates.append((node.index, FusedDispatch(
            kind="binary_unary",
            graph_name="nu_binary_unary_broadcast",
            output_name=unary.output,
            trigger_index=node.index,
            fused_nodes=(unary.index,),
            params={
                "a": node.inputs[0], "b": node.inputs[1],
                "binary_code": binary_code, "unary_code": code,
                "lo": low, "hi": high,
                "trigger_node": node.index,
            },
        )))
    return candidates


def _collect_decomposed_layernorm_nchw(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Fuse decomposed NCHW channel LayerNorm (9 ops -> 1 ``nu_layer_norm_nchw``).

    Matches the standard ONNX export of PyTorch LayerNorm over axis 1:
      rm1 = ReduceMean(x, axes=[1], keepdims=1)
      sub = Sub(x, rm1)
      pow2 = Pow(sub, 2.0)
      rm2 = ReduceMean(pow2, axes=[1], keepdims=1)
      add_eps = Add(rm2, eps)
      sq = Sqrt(add_eps)
      div = Div(sub, sq)
      mul = Mul(div, scale)       # scale shape (1, C, 1, 1) or (C,)
      add_b = Add(mul, bias)      # optional; bias shape (1, C, 1, 1) or (C,)
    """
    candidates: List[Tuple[int, FusedDispatch]] = []

    def _is_axis1_mean(node: GraphNode) -> bool:
        if node.op != "ReduceMean" or len(node.outputs) != 1:
            return False
        if int(node.attrs.get("keepdims", 1)) != 1:
            return False
        axes = node.attrs.get("axes")
        if axes is None and len(node.inputs) > 1 and node.inputs[1] in plan.constants:
            axes = [int(v) for v in np.asarray(plan.constants[node.inputs[1]]).ravel()]
        if axes is None:
            return False
        return list(axes) == [1]

    def _const_f32_scalar(name: str) -> Optional[float]:
        if name not in plan.constants:
            return None
        arr = np.asarray(plan.constants[name])
        if arr.size != 1:
            return None
        return float(arr.ravel()[0])

    for rm1 in plan.nodes:
        if not _is_axis1_mean(rm1) or not rm1.inputs:
            continue
        x_name = rm1.inputs[0]
        if plan.dtypes.get(x_name) != F32 or rm1.output in requested:
            continue
        rm1_uses = consumers.get(rm1.output, ())
        if len(rm1_uses) != 1:
            continue
        sub = rm1_uses[0]
        if sub.op != "Sub" or len(sub.inputs) != 2 or len(sub.outputs) != 1:
            continue
        if sub.inputs[0] != x_name or sub.inputs[1] != rm1.output:
            continue
        if sub.output in requested or plan.dtypes.get(sub.output) != F32:
            continue
        sub_uses = consumers.get(sub.output, ())
        if len(sub_uses) != 2:
            continue
        pow_node = next((u for u in sub_uses if u.op == "Pow"), None)
        div = next((u for u in sub_uses if u.op == "Div"), None)
        if pow_node is None or div is None:
            continue
        if len(pow_node.inputs) != 2 or pow_node.inputs[0] != sub.output or pow_node.output in requested:
            continue
        exp_val = _const_f32_scalar(pow_node.inputs[1])
        if exp_val != 2.0:
            continue
        pow_uses = consumers.get(pow_node.output, ())
        if len(pow_uses) != 1 or not _is_axis1_mean(pow_uses[0]):
            continue
        rm2 = pow_uses[0]
        if rm2.output in requested:
            continue
        rm2_uses = consumers.get(rm2.output, ())
        if len(rm2_uses) != 1 or rm2_uses[0].op != "Add" or len(rm2_uses[0].inputs) != 2:
            continue
        add_eps = rm2_uses[0]
        if add_eps.output in requested:
            continue
        if add_eps.inputs[0] == rm2.output:
            eps_val = _const_f32_scalar(add_eps.inputs[1])
        elif add_eps.inputs[1] == rm2.output:
            eps_val = _const_f32_scalar(add_eps.inputs[0])
        else:
            continue
        if eps_val is None or eps_val <= 0.0:
            continue
        add_eps_uses = consumers.get(add_eps.output, ())
        if len(add_eps_uses) != 1 or add_eps_uses[0].op != "Sqrt":
            continue
        sq = add_eps_uses[0]
        if sq.output in requested:
            continue
        sq_uses = consumers.get(sq.output, ())
        if len(sq_uses) != 1 or sq_uses[0].index != div.index:
            continue
        if len(div.inputs) != 2 or div.inputs[0] != sub.output or div.inputs[1] != sq.output:
            continue
        if plan.dtypes.get(div.output) != F32:
            continue

        # Optional affine Mul(scale) + Add(bias)
        final_node = div
        scale_name: Optional[str] = None
        bias_name: Optional[str] = None
        fused = [sub.index, pow_node.index, rm2.index, add_eps.index, sq.index, div.index]
        div_uses = consumers.get(div.output, ())
        if div.output not in requested and len(div_uses) == 1 and div_uses[0].op == "Mul":
            mul = div_uses[0]
            if len(mul.inputs) == 2 and mul.output not in requested and plan.dtypes.get(mul.output) == F32:
                other = mul.inputs[1] if mul.inputs[0] == div.output else (
                    mul.inputs[0] if mul.inputs[1] == div.output else None
                )
                if other is not None and other in plan.constants and plan.dtypes.get(other) == F32:
                    s_arr = np.asarray(plan.constants[other])
                    if s_arr.ndim in (1, 4) and s_arr.size == max(s_arr.shape):
                        scale_name = other
                        final_node = mul
                        fused.append(mul.index)
                        mul_uses = consumers.get(mul.output, ())
                        if len(mul_uses) == 1 and mul_uses[0].op == "Add":
                            add_b = mul_uses[0]
                            if len(add_b.inputs) == 2 and plan.dtypes.get(add_b.output) == F32:
                                b_other = add_b.inputs[1] if add_b.inputs[0] == mul.output else (
                                    add_b.inputs[0] if add_b.inputs[1] == mul.output else None
                                )
                                if b_other is not None and b_other in plan.constants and plan.dtypes.get(b_other) == F32:
                                    b_arr = np.asarray(plan.constants[b_other])
                                    if b_arr.ndim in (1, 4) and b_arr.size == s_arr.size:
                                        bias_name = b_other
                                        final_node = add_b
                                        fused.append(add_b.index)
        elif scale_name is None:
            continue

        if scale_name is None:
            continue
        candidates.append((rm1.index, FusedDispatch(
            kind="transpose_layernorm_transpose",
            graph_name="nu_layer_norm_nchw",
            output_name=final_node.output,
            trigger_index=rm1.index,
            fused_nodes=tuple(fused),
            params={
                "x": x_name,
                "scale": scale_name,
                "bias": bias_name,
                "eps": float(eps_val),
                "trigger_node": rm1.index,
                "min_channels": 1,
            },
        )))
    return candidates


def _collect_transpose_layernorm_transpose(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Fuse ``Transpose(0,2,3,1) -> LayerNormalization(axis=-1) -> Transpose(0,3,1,2)``.

    Replaces the 3-op layout round-trip with one ``nu_layer_norm_nchw`` kernel that
    normalizes across the channel axis directly on NCHW layout (bit-identical to
    ``nu_layer_norm_fast`` for ``channels >= 32``).
    """
    candidates: List[Tuple[int, FusedDispatch]] = []
    for t1 in plan.nodes:
        if t1.op != "Transpose" or len(t1.inputs) != 1 or len(t1.outputs) != 1:
            continue
        if list(t1.attrs.get("perm", ())) != [0, 2, 3, 1]:
            continue
        t1_out = t1.output
        if t1_out in requested or plan.dtypes.get(t1.inputs[0]) != F32:
            continue
        t1_uses = consumers.get(t1_out, ())
        if len(t1_uses) != 1:
            continue
        ln = t1_uses[0]
        if ln.op != "LayerNormalization" or len(ln.outputs) != 1 or len(ln.inputs) < 2:
            continue
        axis = int(ln.attrs.get("axis", -1))
        if axis not in (-1, 3):
            continue
        ln_out = ln.output
        if ln_out in requested or plan.dtypes.get(ln_out) != F32:
            continue
        ln_uses = consumers.get(ln_out, ())
        if len(ln_uses) != 1:
            continue
        t2 = ln_uses[0]
        if t2.op != "Transpose" or len(t2.inputs) != 1 or len(t2.outputs) != 1:
            continue
        if list(t2.attrs.get("perm", ())) != [0, 3, 1, 2]:
            continue
        if plan.dtypes.get(t2.output) != F32:
            continue
        scale_name = ln.inputs[1] if len(ln.inputs) > 1 and ln.inputs[1] else None
        bias_name = ln.inputs[2] if len(ln.inputs) > 2 and ln.inputs[2] else None
        if scale_name is None:
            continue
        if plan.dtypes.get(scale_name) != F32:
            continue
        if bias_name is not None and plan.dtypes.get(bias_name) != F32:
            continue
        candidates.append((t1.index, FusedDispatch(
            kind="transpose_layernorm_transpose",
            graph_name="nu_layer_norm_nchw",
            output_name=t2.output,
            trigger_index=t1.index,
            fused_nodes=(ln.index, t2.index),
            params={
                "x": t1.inputs[0],
                "scale": scale_name,
                "bias": bias_name,
                "eps": float(ln.attrs.get("epsilon", 1e-5)),
                "trigger_node": t1.index,
            },
        )))
    return candidates


def _collect_split2_mul(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Fuse two contiguous Slice nodes from the same source followed by Mul.

    Matches the SwiGLU / gated-split pattern ``Mul(Slice(x, a), Slice(x, b))``
    where both slices have compile-time constant starts/ends/axes/steps, single
    consumer (the Mul), and FP32 dtype. Contiguity (outer==1, step==1, equal
    output shapes) is checked at runtime in ``run_fused_dispatch``.
    """
    producer: Dict[str, GraphNode] = {}
    for node in plan.nodes:
        for out_name in node.outputs:
            producer[out_name] = node

    candidates: List[Tuple[int, FusedDispatch]] = []
    used_slices: Set[int] = set()
    for mul in plan.nodes:
        if mul.op != "Mul" or len(mul.inputs) != 2 or len(mul.outputs) != 1:
            continue
        if plan.dtypes.get(mul.output) != F32:
            continue
        sa = producer.get(mul.inputs[0])
        sb = producer.get(mul.inputs[1])
        if sa is None or sb is None or sa.index == sb.index:
            continue
        if sa.op != "Slice" or sb.op != "Slice":
            continue
        if sa.index in used_slices or sb.index in used_slices:
            continue
        if sa.inputs[0] != sb.inputs[0]:
            continue
        if sa.output in requested or sb.output in requested:
            continue
        if plan.dtypes.get(sa.inputs[0]) != F32:
            continue
        if len(consumers.get(sa.output, ())) != 1 or len(consumers.get(sb.output, ())) != 1:
            continue
        # Ensure both slices have at least data, starts, ends; runtime checks
        # resolve host-evaluated slice bounds via ctx.const_arg().
        if len(sa.inputs) < 3 or len(sb.inputs) < 3:
            continue
        first_idx = min(sa.index, sb.index)
        second_idx = max(sa.index, sb.index)
        used_slices.add(sa.index)
        used_slices.add(sb.index)
        candidates.append((second_idx, FusedDispatch(
            kind="split2_mul_contig",
            graph_name="nu_split2_mul_contig",
            output_name=mul.output,
            trigger_index=second_idx,
            fused_nodes=(first_idx, mul.index),
            params={
                "x": sa.inputs[0],
                "slice_a_idx": sa.index,
                "slice_b_idx": sb.index,
                "trigger_node": second_idx,
            },
        )))
    return candidates


def _collect_scale_channel_add(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> List[Tuple[int, FusedDispatch]]:
    """Fuse per-channel ``Mul(x, scale[1,C,1,1]) -> Add(..., res)`` on NCHW FP32."""
    producer_idx: Dict[str, int] = {}
    for node in plan.nodes:
        for out_name in node.outputs:
            producer_idx[out_name] = node.index

    candidates: List[Tuple[int, FusedDispatch]] = []
    for mul in plan.nodes:
        if mul.op != "Mul" or len(mul.inputs) != 2 or len(mul.outputs) != 1:
            continue
        mul_out = mul.output
        if mul_out in requested or plan.dtypes.get(mul_out) != F32:
            continue
        uses = consumers.get(mul_out, ())
        if len(uses) != 1:
            continue
        add = uses[0]
        if add.op != "Add" or len(add.inputs) != 2 or len(add.outputs) != 1:
            continue
        if plan.dtypes.get(add.output) != F32:
            continue
        # Identify which Mul operand is the per-channel constant (1,C,1,1) or (C,1,1).
        scale_name = None
        x_name = None
        for idx_s, idx_x in ((1, 0), (0, 1)):
            cand = mul.inputs[idx_s]
            c_arr = plan.constants.get(cand)
            if c_arr is not None and plan.dtypes.get(cand) == F32:
                shp = tuple(int(d) for d in np.asarray(c_arr).shape)
                if ((len(shp) == 4 and shp[0] == 1 and shp[2] == 1 and shp[3] == 1 and shp[1] > 1)
                        or (len(shp) == 3 and shp[1] == 1 and shp[2] == 1 and shp[0] > 1)):
                    scale_name = cand
                    x_name = mul.inputs[idx_x]
                    break
        if scale_name is None or x_name is None or plan.dtypes.get(x_name) != F32:
            continue
        res_name = add.inputs[1] if add.inputs[0] == mul_out else add.inputs[0]
        if res_name == mul_out or plan.dtypes.get(res_name) != F32:
            continue
        # Topological safety: residual tensor must already be produced before mul runs.
        if producer_idx.get(res_name, -1) >= mul.index:
            continue
        candidates.append((mul.index, FusedDispatch(
            kind="scale_channel_add_nchw",
            graph_name="nu_scale_channel_add_nchw",
            output_name=add.output,
            trigger_index=mul.index,
            fused_nodes=(add.index,),
            params={
                "x": x_name,
                "scale": scale_name,
                "res": res_name,
                "trigger_node": mul.index,
            },
        )))
    return candidates


def _collect_conv_activation(
    plan: Plan, requested: Set[str], consumers: Dict[str, List[GraphNode]]
) -> Tuple[Dict[int, Tuple[int, str, int]], FrozenSet[int]]:
    """Fold a Conv's sole pointwise activation consumer into the ``act`` param.

    Unsupported activations, requested intermediate outputs, multi-consumer
    Conv values, and all other graph shapes retain the ordinary ONNX steps.
    """
    activation_codes = {"Relu": 1, "Sigmoid": 2, "Tanh": 3, "Softplus": 6}
    fusions: Dict[int, Tuple[int, str, int]] = {}
    skipped: Set[int] = set()
    for node in plan.nodes:
        if node.op != "Conv" or node.output in requested:
            continue
        uses = consumers.get(node.output, ())
        if len(uses) != 1:
            continue
        activation = uses[0]
        if len(activation.inputs) != 1 or activation.inputs[0] != node.output:
            continue
        if activation.op == "Gelu":
            approximate = str(activation.attrs.get("approximate", "none")).lower()
            code = 4 if approximate == "tanh" else 5
        else:
            code = activation_codes.get(activation.op, 0)
        if code == 0 or plan.dtypes.get(activation.output) != F32:
            continue
        fusions[node.index] = (activation.index, activation.output, code)
        skipped.add(activation.index)
    return fusions, frozenset(skipped)


#: Pattern collectors in the original run-loop check order. Dispatches for the
#: same trigger accumulate into ordered alternatives; earlier patterns win.
_PATTERN_ORDER = (
    _collect_decomposed_layernorm_nchw,
    _collect_transpose_layernorm_transpose,
    _collect_split2_mul,
    _collect_scale_channel_add,
    _collect_sub_sub_div,
    _collect_unary_binary,
    _collect_add_sqrt_clip,
    _collect_sub_clip_sqrt,
    _collect_sigmoid_mul_clip,
    _collect_sub_square,
    _collect_mul_scalar_clip,
    _collect_mul_clip,
    _collect_add_relu,
    _collect_gelu_exact_chain,
    _collect_binary_unary,
)

#: Pool graph each dynamic dispatch depends on (conv activation is a param).
_PATTERN_GRAPHS = {
    "transpose_layernorm_transpose": "nu_layer_norm_nchw",
    "split2_mul_contig": "nu_split2_mul_contig",
    "scale_channel_add_nchw": "nu_scale_channel_add_nchw",
    "sub_sub_div": "nu_fused_sub_sub_div",
    "add_sqrt_clip": "nu_add_sqrt_clip_broadcast",
    "sub_clip_sqrt": "nu_sub_clip_sqrt_broadcast",
    "sigmoid_mul_clip": "nu_sigmoid_mul_clip",
    "unary_binary": "nu_fused_unary_binary",
    "binary_unary": "nu_binary_unary_broadcast",
    "sub_square": "nu_sub_square",
    "add_relu": "nu_add_relu",
    "mul_scalar_clip": "nu_mul_scalar_clip",
    "mul_clip": "nu_mul_clip",
    "gelu_exact_chain": "nu_gelu_exact_chain",
}


def build_fusion_plan(
    plan: Plan,
    requested_outputs: Set[str],
    pool_graphs: Set[str],
) -> FusionPlan:
    """Decide every safe fusion for ``plan`` against the staged pool graphs."""
    requested = set(requested_outputs)
    consumers = _consumers(plan)

    grouped: Dict[int, List[FusedDispatch]] = {}
    fused: Set[int] = set()
    for collector in _PATTERN_ORDER:
        for trigger, dispatch in collector(plan, requested, consumers):
            if _PATTERN_GRAPHS[dispatch.kind] not in pool_graphs:
                continue
            grouped.setdefault(trigger, []).append(dispatch)
            fused.update(dispatch.fused_nodes)

    conv_activation, conv_skipped = _collect_conv_activation(plan, requested, consumers)
    return FusionPlan(
        dispatches={trigger: tuple(alternatives) for trigger, alternatives in grouped.items()},
        fused_nodes=frozenset(fused),
        conv_activation=conv_activation,
        conv_activation_skipped=conv_skipped,
    )


# ---------------------------------------------------------------------------
# runtime dispatch
# ---------------------------------------------------------------------------


def run_fused_dispatch(dispatch: FusedDispatch, ctx) -> bool:
    """Execute one planned fusion; ``False`` means "try the next alternative".

    Shape/broadcast facts are re-checked here because the plan carries no
    compile-time extents. A declined dispatch leaves every absorbed node to be
    executed through its ordinary lowering.
    """
    plan = ctx.session.plan
    trigger = plan.nodes[dispatch.params["trigger_node"]]

    if dispatch.kind == "sub_sub_div":
        names = (dispatch.params["a"], dispatch.params["b"],
                 dispatch.params["c"], dispatch.params["d"])
        shapes = tuple(ctx.shape_of(name) for name in names)
        if not shapes or any(shape != shapes[0] for shape in shapes):
            return False
        second_node = plan.nodes[dispatch.fused_nodes[0]]
        last_node = plan.nodes[dispatch.fused_nodes[1]]
        try:
            first_shape = ctx.infer_out(trigger, [shapes[0], shapes[1]])
            second_shape = ctx.infer_out(second_node, [first_shape, shapes[2]])
            final_shape = ctx.infer_out(last_node, [second_shape, shapes[3]])
        except (ValueError, TypeError):
            return False
        if first_shape != second_shape or second_shape != final_shape or final_shape != shapes[0]:
            return False
        output = ctx.alloc(dispatch.output_name, final_shape, F32)
        first_tmp = ctx.alloc(dispatch.params["first_tmp"], final_shape, F32)
        second_tmp = ctx.alloc(dispatch.params["second_tmp"], final_shape, F32)
        ctx.module.run(
            "nu_fused_sub_sub_div",
            a=ctx.device(names[0]), b=ctx.device(names[1]),
            c=ctx.device(names[2]), d=ctx.device(names[3]), y=output,
            first_tmp=first_tmp, second_tmp=second_tmp,
            n=product(final_shape),
        )
        return True

    if dispatch.kind == "unary_binary":
        unary_shape = ctx.shape_of(dispatch.params["x"])
        other_shape = ctx.shape_of(dispatch.params["other"])
        if dispatch.params["unary_is_left"]:
            left_shape, right_shape = unary_shape, other_shape
        else:
            left_shape, right_shape = other_shape, unary_shape
        if max(len(left_shape), len(right_shape)) > 8:
            return False
        try:
            binary_node = plan.nodes[dispatch.fused_nodes[0]]
            output_shape = ctx.infer_out(binary_node, [left_shape, right_shape])
        except (ValueError, TypeError):
            return False
        unary_strides = broadcast_strides(unary_shape, output_shape)
        other_strides = broadcast_strides(other_shape, output_shape)
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        kwargs = {
            f"o{i}": value for i, value in enumerate(pad_to(output_shape, 8))
        }
        kwargs.update({
            f"x{i}": value for i, value in enumerate(pad_to(unary_strides, 8, 0))
        })
        kwargs.update({
            f"b{i}": value for i, value in enumerate(pad_to(other_strides, 8, 0))
        })
        ctx.module.run(
            "nu_fused_unary_binary",
            x=ctx.device(dispatch.params["x"]),
            other=ctx.device(dispatch.params["other"]),
            y=output, n=product(output_shape),
            unary_code=dispatch.params["unary_code"],
            binary_code=dispatch.params["binary_code"],
            unary_is_left=dispatch.params["unary_is_left"],
            lo=dispatch.params["lo"], hi=dispatch.params["hi"],
            **kwargs,
        )
        return True

    if dispatch.kind in ("add_sqrt_clip", "sub_clip_sqrt"):
        left_shape = ctx.shape_of(dispatch.params["a"])
        right_shape = ctx.shape_of(dispatch.params["b"])
        if max(len(left_shape), len(right_shape)) > 8:
            return False
        if (plan.dtypes.get(dispatch.params["a"]) != F32
                or plan.dtypes.get(dispatch.params["b"]) != F32):
            return False
        output_shape = ctx.infer_out(trigger, [left_shape, right_shape])
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        kwargs = {
            f"o{i}": value for i, value in enumerate(pad_to(output_shape, 8))
        }
        kwargs.update({
            f"a{i}": value for i, value in enumerate(
                pad_to(broadcast_strides(left_shape, output_shape), 8, 0)
            )
        })
        kwargs.update({
            f"b{i}": value for i, value in enumerate(
                pad_to(broadcast_strides(right_shape, output_shape), 8, 0)
            )
        })
        ctx.module.run(
            dispatch.graph_name,
            a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
            y=output, n=product(output_shape),
            clip_lo=dispatch.params["clip_lo"], clip_hi=dispatch.params["clip_hi"],
            **kwargs,
        )
        return True

    if dispatch.kind == "binary_unary":
        left_shape = ctx.shape_of(dispatch.params["a"])
        right_shape = ctx.shape_of(dispatch.params["b"])
        if max(len(left_shape), len(right_shape)) > 8:
            return False
        if (plan.dtypes.get(dispatch.params["a"]) != F32
                or plan.dtypes.get(dispatch.params["b"]) != F32):
            return False
        output_shape = ctx.infer_out(trigger, [left_shape, right_shape])
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        if (1 <= len(output_shape) <= 8
            and "nu_binary_unary_broadcast4" in ctx.session.pool_graph_names
            and "nu_binary_unary_scalar_rhs" in ctx.session.pool_graph_names):
            # Rank-4 route: four index terms instead of eight. Guarded by the pool
            # manifest, so a pool without this kernel keeps the generic dispatch.
            strides_a = broadcast_strides(left_shape, output_shape)
            strides_b = broadcast_strides(right_shape, output_shape)
            out_n = product(output_shape)
            left_n = product(left_shape)
            right_n = product(right_shape)
            # W1: the rank-4 odometer is pure overhead when the operands are contiguous
            # (a = i, same count as the output) or when one side is a scalar broadcast.
            spec_pair = (int(dispatch.params["binary_code"]), int(dispatch.params["unary_code"]))
            spec_name = {(3, 9): "nu_binary_unary_scalar_rhs_div_erf",
                         (3, 4): "nu_binary_unary_scalar_rhs_div_sigmoid",
                         (2, 4): "nu_binary_unary_scalar_rhs_mul_sigmoid",
                         (0, 9): "nu_binary_unary_scalar_rhs_add_erf"}.get(spec_pair)
            if (left_n == out_n and right_n == 1 and spec_name is not None
                    and spec_name in ctx.session.pool_graph_names):
                # W8: (Div, Erf) fused kernel, the denoise GELU path: no branch chains.
                ctx.module.run(
                    spec_name,
                    a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
                    y=output, n=out_n,
                )
                return True
            if left_n == out_n and right_n == 1 and "nu_binary_unary_scalar_rhs" in ctx.session.pool_graph_names:
                ctx.module.run(
                    "nu_binary_unary_scalar_rhs",
                    a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
                    y=output, n=out_n,
                    binary_code=dispatch.params["binary_code"],
                    unary_code=dispatch.params["unary_code"],
                    lo=dispatch.params["lo"], hi=dispatch.params["hi"],
                )
                return True
            if left_n == out_n and right_n == out_n and "nu_binary_unary_flat" in ctx.session.pool_graph_names:
                ctx.module.run(
                    "nu_binary_unary_flat",
                    a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
                    y=output, n=out_n,
                    binary_code=dispatch.params["binary_code"],
                    unary_code=dispatch.params["unary_code"],
                    lo=dispatch.params["lo"], hi=dispatch.params["hi"],
                )
                return True
            ctx.module.run(
                "nu_binary_unary_broadcast4",
                a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
                y=output, n=product(output_shape),
                binary_code=dispatch.params["binary_code"],
                unary_code=dispatch.params["unary_code"],
                lo=dispatch.params["lo"], hi=dispatch.params["hi"],
                o0=output_shape[0], o1=output_shape[1], o2=output_shape[2], o3=output_shape[3],
                a0=strides_a[0], a1=strides_a[1], a2=strides_a[2], a3=strides_a[3],
                b0=strides_b[0], b1=strides_b[1], b2=strides_b[2], b3=strides_b[3],
            )
            return True
        kwargs = {
            f"o{i}": value for i, value in enumerate(pad_to(output_shape, 8))
        }
        kwargs.update({
            f"a{i}": value for i, value in enumerate(
                pad_to(broadcast_strides(left_shape, output_shape), 8, 0)
            )
        })
        kwargs.update({
            f"b{i}": value for i, value in enumerate(
                pad_to(broadcast_strides(right_shape, output_shape), 8, 0)
            )
        })
        ctx.module.run(
            "nu_binary_unary_broadcast",
            a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
            y=output, n=product(output_shape),
            binary_code=dispatch.params["binary_code"],
            unary_code=dispatch.params["unary_code"],
            lo=dispatch.params["lo"], hi=dispatch.params["hi"],
            **kwargs,
        )
        return True

    if dispatch.kind == "sub_square":
        left_shape = ctx.shape_of(dispatch.params["a"])
        right_shape = ctx.shape_of(dispatch.params["b"])
        output_shape = ctx.infer_out(trigger, [left_shape, right_shape])
        if left_shape != right_shape or right_shape != output_shape:
            return False
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        ctx.module.run(
            "nu_sub_square",
            a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
            y=output, n=product(output_shape),
        )
        return True

    if dispatch.kind == "mul_clip":
        left_shape = ctx.shape_of(dispatch.params["a"])
        right_shape = ctx.shape_of(dispatch.params["b"])
        output_shape = ctx.infer_out(trigger, [left_shape, right_shape])
        if left_shape != right_shape or right_shape != output_shape:
            return False
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        ctx.module.run(
            "nu_mul_clip",
            a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
            y=output, n=product(output_shape),
            lo=dispatch.params["clip_lo"], hi=dispatch.params["clip_hi"],
        )
        return True

    if dispatch.kind == "add_relu":
        left_shape = ctx.shape_of(dispatch.params["a"])
        right_shape = ctx.shape_of(dispatch.params["b"])
        output_shape = ctx.infer_out(trigger, [left_shape, right_shape])
        if left_shape != right_shape or right_shape != output_shape:
            return False
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        ctx.module.run(
            "nu_add_relu",
            a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
            y=output, n=product(output_shape),
        )
        return True

    if dispatch.kind == "mul_scalar_clip":
        a_shape = ctx.shape_of(dispatch.params["a"])
        output_shape = ctx.infer_out(
            trigger, [a_shape, tuple(dispatch.params["scalar_shape"])]
        )
        if a_shape != output_shape:
            return False
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        ctx.module.run(
            "nu_mul_scalar_clip",
            a=ctx.device(dispatch.params["a"]), y=output,
            n=product(output_shape),
            scale=dispatch.params["b"],
            lo=dispatch.params["clip_lo"], hi=dispatch.params["clip_hi"],
        )
        return True

    if dispatch.kind == "sigmoid_mul_clip":
        a_shape = ctx.shape_of(dispatch.params["a"])
        b_shape = ctx.shape_of(dispatch.params["b"])
        mul_node = plan.nodes[dispatch.fused_nodes[0]]
        output_shape = ctx.infer_out(mul_node, [a_shape, b_shape])
        if a_shape != b_shape or b_shape != output_shape:
            return False
        output = ctx.alloc(dispatch.output_name, output_shape, F32)
        ctx.module.run(
            "nu_sigmoid_mul_clip",
            a=ctx.device(dispatch.params["a"]), b=ctx.device(dispatch.params["b"]),
            y=output, n=product(output_shape),
            lo=dispatch.params["clip_lo"], hi=dispatch.params["clip_hi"],
        )
        return True

    if dispatch.kind == "transpose_layernorm_transpose":
        x_name = dispatch.params["x"]
        x_shape = tuple(ctx.shape_of(x_name))
        if len(x_shape) != 4:
            return False
        n_batch, channels, h, w = (int(d) for d in x_shape)
        # Keep the same guard as nu_layer_norm_fast so parity vs ORT stays <= 1.2e-6.
        min_ch = int(dispatch.params.get("min_channels", 32))
        if channels < min_ch or n_batch <= 0 or h <= 0 or w <= 0:
            return False
        scale_name = dispatch.params["scale"]
        bias_name = dispatch.params["bias"]
        scale_buf = ctx.device(scale_name)
        has_bias = 1 if bias_name else 0
        bias_buf = ctx.device(bias_name) if has_bias else scale_buf
        output = ctx.alloc(dispatch.output_name, x_shape, F32)
        if getattr(ctx.session, "backend", None) == "cpu":
            try:
                import numpy as _np
                from taichi import taichi_python as _tp
                from .runtime import _addr, _read_np, _write_np
                x_np = _read_np(ctx, x_name, x_shape)
                s_np = _read_np(ctx, scale_name, (channels,))
                b_np = _read_np(ctx, bias_name, (channels,)) if has_bias else _np.zeros(channels, dtype=_np.float32)
                if x_np.dtype == _np.float32 and s_np.dtype == _np.float32 and b_np.dtype == _np.float32:
                    y_np = _np.empty(x_shape, dtype=_np.float32)
                    _tp.layer_norm_nchw_f32(
                        _addr(y_np), _addr(x_np), n_batch, channels, h * w,
                        float(dispatch.params["eps"]), True, _addr(s_np), _addr(b_np),
                    )
                    _write_np(ctx, dispatch.output_name, y_np, F32)
                    return True
            except Exception:
                pass
        ctx.module.run(
            "nu_layer_norm_nchw",
            x=ctx.device(x_name),
            scale=scale_buf,
            bias=bias_buf,
            y=output,
            n_batch=n_batch,
            channels=channels,
            spatial=h * w,
            eps=float(dispatch.params["eps"]),
            has_scale=1,
            has_bias=has_bias,
            act=0,
        )
        return True

    if dispatch.kind == "split2_mul_contig":
        x_name = dispatch.params["x"]
        si = tuple(ctx.shape_of(x_name))

        def _resolve_contig_slice(sl_node: GraphNode):
            raw_starts = ctx.const_arg(sl_node, 1)
            raw_ends = ctx.const_arg(sl_node, 2)
            if raw_starts is None or raw_ends is None:
                return None
            starts = [int(v) for v in np.asarray(raw_starts).ravel()]
            ends = [int(v) for v in np.asarray(raw_ends).ravel()]
            axes = (
                [int(v) for v in np.asarray(ctx.const_arg(sl_node, 3)).ravel()]
                if ctx.const_arg(sl_node, 3) is not None
                else list(range(len(starts)))
            )
            steps = (
                [int(v) for v in np.asarray(ctx.const_arg(sl_node, 4)).ravel()]
                if ctx.const_arg(sl_node, 4) is not None
                else [1] * len(starts)
            )
            if len(starts) != 1 or steps[0] != 1:
                return None
            axis = axes[0] + len(si) if axes[0] < 0 else axes[0]
            if axis < 0 or axis >= len(si):
                return None
            outer = product(si[:axis]) if axis else 1
            if outer != 1:
                return None
            dim = si[axis]
            st = starts[0] + dim if starts[0] < 0 else starts[0]
            en = ends[0] + dim if ends[0] < 0 else ends[0]
            st = max(0, min(st, dim))
            en = max(0, min(en, dim))
            count = max(0, en - st)
            inner = product(si[axis + 1:]) if axis + 1 < len(si) else 1
            out_shape = tuple(count if i == axis else d for i, d in enumerate(si))
            return out_shape, st * inner, count * inner

        res_a = _resolve_contig_slice(plan.nodes[dispatch.params["slice_a_idx"]])
        res_b = _resolve_contig_slice(plan.nodes[dispatch.params["slice_b_idx"]])
        if res_a is None or res_b is None:
            return False
        shape_a, off_a, n_a = res_a
        shape_b, off_b, n_b = res_b
        if shape_a != shape_b or n_a != n_b or n_a <= 0:
            return False
        output = ctx.alloc(dispatch.output_name, shape_a, F32)
        ctx.module.run(
            "nu_split2_mul_contig",
            x=ctx.device(x_name),
            y=output,
            n=n_a,
            off_a=off_a,
            off_b=off_b,
        )
        return True

    if dispatch.kind == "scale_channel_add_nchw":
        x_name = dispatch.params["x"]
        scale_name = dispatch.params["scale"]
        res_name = dispatch.params["res"]
        x_shape = tuple(ctx.shape_of(x_name))
        res_shape = tuple(ctx.shape_of(res_name))
        scale_shape = tuple(ctx.shape_of(scale_name))
        if len(x_shape) != 4 or res_shape != x_shape:
            return False
        n_batch, channels, h, w = (int(d) for d in x_shape)
        if not ((scale_shape == (1, channels, 1, 1)) or (scale_shape == (channels, 1, 1))):
            return False
        output = ctx.alloc(dispatch.output_name, x_shape, F32)
        ctx.module.run(
            "nu_scale_channel_add_nchw",
            x=ctx.device(x_name),
            scale=ctx.device(scale_name),
            res=ctx.device(res_name),
            y=output,
            n=product(x_shape),
            channels=channels,
            spatial=h * w,
        )
        return True

    if dispatch.kind == "gelu_exact_chain":
        x_name = dispatch.params["x"]
        x_shape = tuple(ctx.shape_of(x_name))
        chain = [trigger] + [plan.nodes[i] for i in dispatch.fused_nodes]
        known = {x_name: x_shape}
        for node in chain:
            operands = []
            for name in node.inputs:
                if name in known:
                    operands.append(known[name])
                    continue
                constant = plan.constants.get(name)
                if constant is None:
                    return False
                operands.append(tuple(np.asarray(constant).shape))
            resolved = tuple(ctx.infer_out(node, operands))
            for name in node.outputs:
                known[name] = resolved
        # The flat kernel indexes every non-scalar operand by i, which is only
        # correct when every value in the chain has x's exact shape.
        if any(tuple(shape) != x_shape for shape in known.values()):
            return False
        output = ctx.alloc(dispatch.output_name, x_shape, F32)
        if getattr(ctx.session, "backend", None) == "cpu":
            try:
                import numpy as _np
                from taichi import taichi_python as _tp
                from .runtime import _addr, _read_np, _write_np
                x_np = _read_np(ctx, x_name, x_shape)
                if x_np.dtype == _np.float32:
                    y_np = _np.empty(x_shape, dtype=_np.float32)
                    _tp.gelu_exact_chain_f32(
                        _addr(y_np), _addr(x_np), product(x_shape),
                        float(dispatch.params["c_div"]),
                        float(dispatch.params["c_add"]),
                        float(dispatch.params["c_mul"]),
                    )
                    _write_np(ctx, dispatch.output_name, y_np, F32)
                    return True
            except Exception:
                pass
        ctx.module.run(
            "nu_gelu_exact_chain",
            x=ctx.device(x_name), y=output, n=product(x_shape),
            c_div=dispatch.params["c_div"],
            c_add=dispatch.params["c_add"],
            c_mul=dispatch.params["c_mul"],
        )
        return True

    raise AssertionError(f"unknown fusion kind {dispatch.kind!r}")


__all__ = [
    "FusedDispatch",
    "FusionPlan",
    "build_fusion_plan",
    "run_fused_dispatch",
    "UNARY_CODES",
    "BINARY_CODES",
    "UNARY_BINARY_CODES",
    "UNARY_BINARY_OP_CODES",
    "CLIP_CODE",
    "SQRT_CODE",
]
