"""ONNX graph validation, dtype analysis, and host/device value classification.

The plan deliberately keeps **no compile-time shape information** for device
tensors. Buffer shapes are computed at ``run()`` time from the concrete input
shapes, so one compiled ``neural_{backend}.tcm`` serves several input sizes.

Shape-metadata subgraphs (``Shape``/``Range``/``ConstantOfShape`` and the
integer arithmetic built on them) are classified as *host integer* values and
evaluated with NumPy during the run. Everything else lives on the device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import registry
from .errors import UnsupportedONNXOperatorError
from .dtypes import F32, I32, I64, I8, U8, ONNX_ELEM_TYPE

#: Ops whose integer output is always shape metadata, regardless of its inputs.
HOST_INT_SOURCES: FrozenSet[str] = frozenset({
    "Shape", "Constant", "Range", "ConstantOfShape", "Size",
})

#: Ops that stay on the host only when every input is already a host integer.
HOST_INT_PROPAGATORS: FrozenSet[str] = frozenset({
    "Gather", "Concat", "Slice", "Split", "Add", "Sub", "Mul", "Div", "Mod",
    "Cast", "Unsqueeze", "Squeeze", "Reshape", "Flatten", "Where", "Equal",
    "Identity", "Neg", "Abs", "Clip", "ReduceSum", "ReduceProd", "Tile",
    "Expand", "Max", "Min", "Not", "And", "Or", "Xor", "Less", "Greater",
    "ReduceMax", "ReduceMin", "Pow", "Sum",
    # ReduceMean/L1/L2/SumSquare are not metadata producers in the models seen so
    # far, but a trimmed `axes` input makes the declared output shape the only
    # record of what was reduced, and the wire encoder needs that record before the
    # device lowering runs. Keeping the set complete for every reduce avoids a
    # class of silent reduce-everything misreads.
    "ReduceMean", "ReduceL1", "ReduceL2", "ReduceSumSquare",
    # Transpose moves metadata without computing anything, so it belongs here. Its
    # absence truncated a real chain at the transpose: `Shape` -> `ConstantOfShape` ->
    # `Concat` -> `Reshape` -> **Transpose** -> `Reshape` -> `Cast` -> `Pad` classified
    # everything past the transpose as a device tensor, and `Pad` then refused its own
    # pads ("Pad requires constant pads") although they were entirely derived from a
    # shape. `plan_wire` resolves the transpose on the host, rank included.
    "Transpose",
    "Pad",
})

#: Ops whose output is just a reinterpretation of the input buffer. The two nchwc
#: `Reorder*` markers are NOT here: their `channels` attribute declares how many of
#: the physically padded channels are real, so they need a real (slicing) lowering.
ALIAS_OPS: FrozenSet[str] = frozenset(
    {"Reshape", "Squeeze", "Unsqueeze", "Flatten", "Identity"}
)

#: Ops producing a boolean mask (stored as i32 in this profile).
MASK_OPS: FrozenSet[str] = frozenset({
    "Less", "Greater", "Equal", "And", "Or", "Xor", "Not",
    "LessOrEqual", "GreaterOrEqual", "IsNaN", "IsInf", "IsInfinity", "IsFinite",
})

#: Ops allowed to produce more than one output in this profile.
MULTI_OUTPUT_OPS: FrozenSet[str] = frozenset({
    "Split", "TopK", "Dropout", "Unique", "SoftmaxCrossEntropyLoss",
    "RNN", "GRU", "LSTM", "DynamicQuantizeLinear",
    "If", "Loop", "Scan", "SequenceMap",
})

#: Ops with a **non-trailing** optional input this profile knows how to lower.
#: The lowering reads the attribute/constant form for these positions, so an
#: omitted input is replaced by a dedicated placeholder slot instead of being
#: silently dropped (which would bind the wrong tensor) or refused outright.
#: Every entry lists the input positions that may be empty with a later one set.
OPTIONAL_INPUT_PLACEHOLDERS: Dict[str, FrozenSet[int]] = {
    "Resize": frozenset({1, 2}),  # roi / scales; `sizes` (input 3) drives the shape
}


@dataclass
class GraphNode:
    index: int
    op: str
    domain: str
    name: str
    inputs: List[str]
    outputs: List[str]
    attrs: Dict[str, Any]
    spec: registry.OpSpec

    @property
    def output(self) -> str:
        return self.outputs[0]

@dataclass
class Plan:
    """Validated static description of a model."""

    input_names: List[str]
    input_ranks: Dict[str, int]
    output_names: List[str]
    nodes: List[GraphNode]
    dtypes: Dict[str, str]
    constants: Dict[str, np.ndarray]
    host_int_values: Set[str]
    alias_nodes: Dict[int, str]
    data_dependent: List[str]
    producer: Dict[str, "GraphNode"] = field(default_factory=dict)

    #: Declared shape of every graph output, from the model's value_info.
    #:
    #: The runtime shape inference works from the *actual* input shapes, but an
    #: exporter may trim an op's shape-driving input (ORT removes the `axes`
    #: input of opset-18 ReduceProd, for instance) and leave only the declared
    #: output shape as evidence of what the node computes. Used as a hint, never
    #: as an override of a shape the runtime can derive on its own.
    output_shapes: Dict[str, Shape] = field(default_factory=dict)

    #: Graph index of the last node that reads each value.
    #:
    #: Enables freeing an intermediate as soon as its final consumer has run. Without
    #: it every tensor between the input and the output stayed allocated for the whole
    #: run: measured peak RSS on LightGlue was 13.5 GB against ONNX Runtime's 1.04 GB
    #: for the same input. A value listed in `output_names` is never freed.
    last_use: Dict[str, int] = field(default_factory=dict)

    #: The serialized model this plan was built from.
    #:
    #: Retained so `onnx.shape_inference` can be asked for the **rank** of a value.
    #: A graph builds shape tensors out of `Shape`/`Slice`/`Transpose`, and a flat
    #: integer vector cannot say whether it is `(8,)` or `(2,4)` — ONNX can, and that
    #: rank is what a downstream `Transpose perm=[1,0]` needs. Empty when the plan was
    #: constructed by hand, in which case callers fall back to the flat shape.
    model_bytes: bytes = b""

    # ------------------------------------------------------------------ build

    @classmethod
    def from_model_bytes(cls, model_bytes: bytes) -> "Plan":
        import onnx

        model = onnx.load_model_from_string(model_bytes)
        return cls.from_graph(model, model_bytes=model_bytes)

    @classmethod
    def from_graph(cls, model, model_bytes: bytes = b"") -> "Plan":
        from onnx import numpy_helper

        graph = model.graph
        if any(node.op_type == "If" for node in graph.node):
            _fold_static_if_nodes(model)
            graph = model.graph
        opsets = {(o.domain or "ai.onnx"): int(o.version) for o in model.opset_import}
        for domain, version in opsets.items():
            if domain in ("ai.onnx", "") and version < 7:
                raise UnsupportedONNXOperatorError(
                    f"opset {version} is too old; minimum admitted is 7"
                )

        dtypes: Dict[str, str] = {}
        constants: Dict[str, np.ndarray] = {}

        for init in graph.initializer:
            array = _demote_float(numpy_helper.to_array(init))
            array = np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
            constants[init.name] = array
            dtypes[init.name] = _numpy_to_dtype(array)

        input_names: List[str] = []
        input_ranks: Dict[str, int] = {}
        for value in graph.input:
            if value.name in constants:
                continue
            if value.type.HasField("sequence_type") or value.type.HasField("optional_type"):
                dtypes[value.name] = F32
                input_ranks[value.name] = 1
                input_names.append(value.name)
                continue
            elem = ONNX_ELEM_TYPE.get(value.type.tensor_type.elem_type)
            if elem is None:
                raise UnsupportedONNXOperatorError(
                    f"input {value.name} has unsupported element type "
                    f"{value.type.tensor_type.elem_type}"
                )
            dims = [d.dim_value for d in value.type.tensor_type.shape.dim]
            dtypes[value.name] = elem
            input_ranks[value.name] = len(dims)
            input_names.append(value.name)

        nodes: List[GraphNode] = []
        defined: Set[str] = set(constants) | set(input_names)
        producer: Dict[str, GraphNode] = {}

        for index, node in enumerate(graph.node):
            spec = registry.require(node.op_type, node.domain)
            if not node.output:
                raise UnsupportedONNXOperatorError(f"{node.op_type} has no outputs")
            if len(node.output) != 1 and node.op_type not in MULTI_OUTPUT_OPS:
                raise UnsupportedONNXOperatorError(
                    f"{node.op_type} must produce exactly one output in this profile"
                )
            minimum, maximum = spec.arity
            if len(node.input) < minimum or (maximum is not None and len(node.input) > maximum):
                raise UnsupportedONNXOperatorError(
                    f"{node.op_type} expects {minimum}..{maximum} inputs, got {len(node.input)}"
                )
            attribute_names = [a.name for a in node.attribute]
            if len(set(attribute_names)) != len(attribute_names):
                raise UnsupportedONNXOperatorError(f"{node.op_type} has duplicate attributes")
            for attribute_name in attribute_names:
                if attribute_name not in spec.allowed_attrs:
                    raise UnsupportedONNXOperatorError(
                        f"{node.op_type} has unsupported attribute {attribute_name}"
                    )
            missing = spec.required_attrs - set(attribute_names)
            if missing:
                raise UnsupportedONNXOperatorError(
                    f"{node.op_type} is missing required attribute(s) {sorted(missing)}"
                )
            for position in spec.constant_inputs:
                if position < len(node.input) and node.input[position]:
                    name = node.input[position]
                    if name in constants:
                        continue
                    # Computed integer chains (Shape -> Gather -> Concat) are
                    # resolved at run time; a float tensor here can never be.
                    if dtypes.get(name) in (I32, I64):
                        continue
                    raise UnsupportedONNXOperatorError(
                        f"{node.op_type} input {position} must be a constant or an "
                        f"integer shape value in this profile"
                    )
            unknown = [name for name in node.input if name and name not in defined]
            if unknown:
                raise UnsupportedONNXOperatorError(
                    f"{node.op_type} references undefined input(s) {unknown}"
                )
            for name in node.output:
                if not name:
                    raise UnsupportedONNXOperatorError(
                        f"{node.op_type} output elision is not admitted"
                    )
                if name in defined:
                    raise UnsupportedONNXOperatorError(f"{node.op_type} redefines tensor {name}")

            attrs = {a.name: _attribute_value(a) for a in node.attribute}
            info = GraphNode(index, node.op_type, node.domain or "ai.onnx", node.name or "",
                             list(node.input), list(node.output), attrs, spec)
            optional = OPTIONAL_INPUT_PLACEHOLDERS.get(node.op_type, frozenset())
            for position in sorted(optional):
                if position < len(info.inputs) and not info.inputs[position]:
                    # The lowering for this op reads the attribute/constant form at
                    # this position; the wire needs a well-formed slot to sit there.
                    placeholder = f"{info.output}__omitted_{position}"
                    # A single element, not an empty array: the wire declares a
                    # `Const` slot with a positive element count, and the lowering
                    # sees `__omitted_` and takes the attribute/constant path.
                    constants[placeholder] = np.zeros((1,), dtype=np.float32)
                    dtypes[placeholder] = F32
                    info.inputs[position] = placeholder
            nodes.append(info)

            if node.op_type == "SequenceEmpty":
                from .dtypes import ONNX_CAST_TO
                dtypes[info.output] = ONNX_CAST_TO.get(int(attrs.get("dtype", 1)), F32)
            elif node.op_type == "SequenceLength":
                dtypes[info.output] = I64
            elif node.op_type == "OptionalHasElement":
                dtypes[info.output] = I32
            elif node.op_type == "Constant":
                value = attrs.get("value")
                if value is None:
                    raise UnsupportedONNXOperatorError("Constant without value attribute")
                array = _demote_float(np.asarray(value))
                if array.ndim > 0:
                    array = np.ascontiguousarray(array)
                constants[info.output] = array
                dtypes[info.output] = _numpy_to_dtype(array)
            elif (
                node.op_type == "Cast"
                and len(node.input) == 1
                and node.input[0] in constants
            ):
                # A cast whose operand is already a constant is itself a constant.
                # Exporters routinely wrap floating bounds in `Cast(to=f32)`, which
                # leaves a consumer that requires a literal (e.g. a clipping bound)
                # looking at a computed value instead. Folding it here keeps every
                # downstream check honest: the value really is a constant.
                #
                # Only an exactly-equivalent cast is folded. `int -> float` is exact
                # for any value a shape can hold, so it folds; `float -> int`
                # truncates, and folding it would hide that loss from the graph.
                target = int(attrs.get("to", 0))
                source = constants[node.input[0]]
                folded = _fold_cast_to_constant(source, target)
                if folded is not None:
                    constants[info.output] = folded
                    dtypes[info.output] = _numpy_to_dtype(folded)
                else:
                    for out_name in info.outputs:
                        dtypes[out_name] = _output_dtype(info, dtypes, out_name)
            else:
                for out_name in info.outputs:
                    dtypes[out_name] = _output_dtype(info, dtypes, out_name)
            for name in node.output:
                defined.add(name)
                producer[name] = info

        output_names = [value.name for value in graph.output]
        output_shapes: Dict[str, Shape] = {}
        for value in graph.output:
            tensor = value.type.tensor_type
            if tensor is None or not tensor.HasField("shape"):
                continue
            dims: List[int] = []
            for dim in tensor.shape.dim:
                if dim.dim_value:
                    dims.append(int(dim.dim_value))
                else:
                    dims.append(1)
            output_shapes[value.name] = tuple(dims)
        for name in output_names:
            if name not in dtypes:
                raise UnsupportedONNXOperatorError(f"graph output {name} is never produced")

        _deblock_nchwc_conv_weights(nodes, constants)

        host_int = _classify_host_int(nodes, constants, dtypes)
        alias_nodes = {
            node.index: node.inputs[0]
            for node in nodes
            if node.op in ALIAS_OPS and node.output not in host_int
        }
        data_dependent = [node.output for node in nodes if node.op == "NonZero"]

        # Last consumer of every value, so the runtime can free an intermediate the
        # moment nothing else reads it. Graph outputs are excluded: they must survive
        # to the readback.
        last_use: Dict[str, int] = {}
        # Provenance: which value an alias node stands for. A consumer of an aliased
        # name really reads the source tensor, so the source must live at least as long.
        source_of: Dict[str, str] = {}
        for node in nodes:
            if node.index in alias_nodes:
                source_of[node.output] = alias_nodes[node.index]

        def origin(name: str) -> str:
            seen = set()
            while name in source_of and name not in seen:
                seen.add(name)
                name = source_of[name]
            return name

        for node in nodes:
            for name in node.inputs:
                if name:
                    last_use[name] = node.index
                    last_use[origin(name)] = node.index
        for name in output_names:
            last_use.pop(name, None)

        return cls(
            input_names=input_names,
            input_ranks=input_ranks,
            output_names=output_names,
            nodes=nodes,
            dtypes=dtypes,
            constants=constants,
            host_int_values=host_int,
            alias_nodes=alias_nodes,
            data_dependent=data_dependent,
            last_use=last_use,
            output_shapes=output_shapes,
            producer=producer,
            model_bytes=model_bytes,
        )

    # --------------------------------------------------------------- queries

    def is_host_int(self, name: str) -> bool:
        return name in self.host_int_values

    def dtype(self, name: str) -> str:
        return self.dtypes[name]


def _deblock_nchwc_conv_weights(
    nodes: Sequence[GraphNode], constants: Dict[str, np.ndarray], block: int = 8
) -> None:
    """Convert ORT ``com.microsoft.nchwc`` blocked Conv weights to plain NCHW once.

    ORT's NCHWc optimizer packs Conv weight initializers as:
    * ``[O//B, I//B, kh, kw, B, B]`` when ``I >= B`` (regular, 1x1, and padded Convs)
    * ``[O//B, I,    kh, kw, B]``    when ``I <  B`` (depthwise ``I=1`` and narrow inputs)

    Both layouts transpose back to ``[O, I, kh, kw]`` exactly (verified ``maxdiff=0.0``
    against all 13 unique weights of ``weightnet_v3.1_1024_p3_balance_cpu.onnx``).
    Doing this once in ``Plan`` keeps every backend (CPU, CUDA, Vulkan) accurate
    without adding pool kernels or per-run deblock overhead.
    """
    deblocked: Set[str] = set()
    for node in nodes:
        if node.op != "Conv" or node.domain != "com.microsoft.nchwc":
            continue
        if len(node.inputs) < 2:
            continue
        wname = node.inputs[1]
        if wname in deblocked or wname not in constants:
            continue
        w = np.asarray(constants[wname])
        if w.ndim != 4:
            continue
        co_t, ci_t, kh, kw = w.shape
        if co_t % block != 0:
            continue
        if ci_t >= block:
            if ci_t % block != 0:
                continue
            plain = (
                w.reshape(co_t // block, ci_t // block, kh, kw, block, block)
                .transpose(0, 5, 1, 4, 2, 3)
                .reshape(co_t, ci_t, kh, kw)
            )
        else:
            plain = (
                w.reshape(co_t // block, ci_t, kh, kw, block)
                .transpose(0, 4, 1, 2, 3)
                .reshape(co_t, ci_t, kh, kw)
            )
        constants[wname] = np.ascontiguousarray(plain)
        deblocked.add(wname)

    # Second pass: trim trailing zero-padded channels on NCHWc Conv weights once
    # at plan time (e.g. 40 padded -> 36 real) so runtime never uploads a trimmed
    # copy mid-batch (which broke Vulkan graph capture with VK_ERROR_DEVICE_LOST).
    # We only trim when the trailing slice is strictly zero.
    trimmed_dw_group: Dict[str, int] = {}
    for node in nodes:
        if node.op != "Conv" or node.domain != "com.microsoft.nchwc":
            continue
        if len(node.inputs) < 2:
            continue
        wname = node.inputs[1]
        if wname in trimmed_dw_group:
            node.attrs["group"] = trimmed_dw_group[wname]
            continue
        if wname not in constants:
            continue
        w = constants[wname]
        if w.ndim != 4:
            continue
        group = int(node.attrs.get("group", 1))
        if group == 1 and w.shape[1] >= block and w.shape[1] % block == 0:
            # Find last non-zero input channel: only trim trailing strictly-zero channels.
            nz = np.nonzero(np.abs(w).max(axis=(0, 2, 3)) > 0)[0]
            if nz.size and int(nz[-1]) + 1 < w.shape[1]:
                keep_ci = int(nz[-1]) + 1
                constants[wname] = np.ascontiguousarray(w[:, :keep_ci, :, :])
                w = constants[wname]
        elif group > 1 and w.shape[1] == 1 and w.shape[0] >= block and w.shape[0] % block == 0:
            nz = np.nonzero(np.abs(w).max(axis=(1, 2, 3)) > 0)[0]
            if nz.size and int(nz[-1]) + 1 < w.shape[0]:
                keep_co = int(nz[-1]) + 1
                constants[wname] = np.ascontiguousarray(w[:keep_co, :, :, :])
                node.attrs["group"] = keep_co
                trimmed_dw_group[wname] = keep_co
                if len(node.inputs) > 2 and node.inputs[2] in constants:
                    b = constants[node.inputs[2]]
                    if b.ndim == 1 and b.shape[0] > keep_co and np.all(b[keep_co:] == 0):
                        constants[node.inputs[2]] = np.ascontiguousarray(b[:keep_co])


def _classify_host_int(nodes: Sequence[GraphNode], constants: Dict[str, np.ndarray],
                       dtypes: Dict[str, str]) -> Set[str]:
    """Fixed-point classification of shape-metadata integer values."""
    host: Set[str] = set()
    for name, array in constants.items():
        if array.dtype.kind in "iub":
            host.add(name)

    changed = True
    while changed:
        changed = False
        for node in nodes:
            if node.op == "Constant":
                continue
            out = node.output
            if out in host or dtypes.get(out) not in (I32, I64):
                continue
            if node.op in HOST_INT_SOURCES:
                host.add(out)
                changed = True
                continue
            if node.op in HOST_INT_PROPAGATORS:
                operands = [name for name in node.inputs if name]
                if operands and all(name in host for name in operands):
                    host.add(out)
                    changed = True
    return host


def _fold_cast_to_constant(array: np.ndarray, target: int) -> Optional[np.ndarray]:
    """The value of casting a constant, or ``None`` when the cast is not exact.

    Returns ``None`` rather than an approximation: a fold that silently rounds
    would change the numbers the model declared while claiming to be the same
    constant. The caller then leaves the operator in the graph, so the cast is
    still executed and the loss (if any) stays visible where it belongs.

    Only conversions that reproduce the source value bit for bit are folded.
    """
    if array.dtype.kind in "iu" and target in (1, 11):
        # An integer to a float is exact while the integer stays inside the mantissa
        # of the target width. Anything wider would round, so it is not folded.
        widened = array.astype(np.float32)
        if not np.array_equal(widened.astype(array.dtype), array):
            return None
        return widened
    if array.dtype.kind == "i" and target == 7:
        return array.astype(np.int64)
    if array.dtype == np.int64 and target == 6:
        narrowed = array.astype(np.int32)
        if not np.array_equal(narrowed.astype(np.int64), array):
            return None
        return narrowed
    if array.dtype.kind == "f" and target in (1, 11):
        # Already f32 (or demoted to it); widening float to float is exact here.
        return _demote_float(array)
    return None


def _eval_const_node(
    node,
    consts: Dict[str, np.ndarray],
    shapes: Dict[str, List[Optional[int]]],
) -> Optional[np.ndarray]:
    """Evaluate a pure metadata/constant node with NumPy when all inputs are static."""
    from onnx import numpy_helper

    op = node.op_type
    attrs = {a.name: _attribute_value(a) for a in node.attribute}
    if op == "Constant":
        val = attrs.get("value")
        return np.asarray(val) if val is not None else None
    if op == "Shape":
        if not node.input or node.input[0] not in shapes:
            return None
        s = shapes[node.input[0]]
        if any(d is None for d in s):
            return None
        return np.asarray([int(d) for d in s], dtype=np.int64)
    if op == "Gather":
        if len(node.input) < 2:
            return None
        data_name, idx_name = node.input[0], node.input[1]
        if idx_name not in consts:
            return None
        idx_arr = np.asarray(consts[idx_name], dtype=np.int64)
        axis = int(attrs.get("axis", 0))
        if data_name in consts:
            return np.take(consts[data_name], idx_arr, axis=axis)
        # Partial Shape gather: allow Gather(Shape(x), idx) even when other dims are dynamic.
        if axis == 0 and idx_arr.ndim <= 1 and data_name in _SHAPE_ORIGINS:
            src_shape = shapes.get(_SHAPE_ORIGINS[data_name])
            if src_shape is not None:
                rank = len(src_shape)
                out_vals = []
                for raw_i in idx_arr.reshape(-1):
                    i = int(raw_i) + (rank if int(raw_i) < 0 else 0)
                    if not (0 <= i < rank) or src_shape[i] is None:
                        return None
                    out_vals.append(int(src_shape[i]))
                return np.asarray(out_vals, dtype=np.int64).reshape(idx_arr.shape)
        return None
    if any(inp and inp not in consts for inp in node.input):
        return None
    args = [consts[inp] if inp else None for inp in node.input]
    try:
        if op == "ConstantOfShape":
            shape = tuple(int(x) for x in np.asarray(args[0]).reshape(-1))
            fill = attrs.get("value")
            if fill is None:
                return np.zeros(shape, dtype=np.float32)
            fill_arr = np.asarray(fill)
            return np.full(shape, fill_arr.reshape(-1)[0], dtype=fill_arr.dtype)
        if op == "Identity":
            return np.asarray(args[0])
        if op == "Cast":
            to = int(attrs.get("to", 1))
            dt = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 11: np.float64}.get(to)
            return np.asarray(args[0]).astype(dt) if dt is not None else None
        if op == "Concat":
            axis = int(attrs.get("axis", 0))
            return np.concatenate([np.asarray(a) for a in args], axis=axis)
        if op == "Reshape":
            new_shape = tuple(int(x) for x in np.asarray(args[1]).reshape(-1))
            return np.reshape(np.asarray(args[0]), new_shape)
        if op == "Transpose":
            perm = attrs.get("perm")
            return np.transpose(np.asarray(args[0]), axes=list(perm) if perm is not None else None)
        if op == "Unsqueeze":
            arr = np.asarray(args[0])
            axes = attrs.get("axes")
            if axes is None and len(args) > 1 and args[1] is not None:
                axes = np.asarray(args[1]).reshape(-1).tolist()
            if axes is None:
                return None
            out = arr
            for ax in sorted(int(a) + (out.ndim + len(axes) if int(a) < 0 else 0) for a in axes):
                out = np.expand_dims(out, axis=ax)
            return out
        if op == "Squeeze":
            arr = np.asarray(args[0])
            axes = attrs.get("axes")
            if axes is None and len(args) > 1 and args[1] is not None:
                axes = np.asarray(args[1]).reshape(-1).tolist()
            if axes is None:
                return np.squeeze(arr)
            return np.squeeze(arr, axis=tuple(int(a) for a in axes))
        if op == "Slice":
            arr = np.asarray(args[0])
            starts = np.asarray(args[1], dtype=np.int64).reshape(-1)
            ends = np.asarray(args[2], dtype=np.int64).reshape(-1)
            axes = (
                np.asarray(args[3], dtype=np.int64).reshape(-1)
                if len(args) > 3 and args[3] is not None
                else np.arange(len(starts), dtype=np.int64)
            )
            steps = (
                np.asarray(args[4], dtype=np.int64).reshape(-1)
                if len(args) > 4 and args[4] is not None
                else np.ones(len(starts), dtype=np.int64)
            )
            slices = [slice(None)] * arr.ndim
            for s, e, ax, st in zip(starts, ends, axes, steps):
                a = int(ax) + (arr.ndim if int(ax) < 0 else 0)
                if not (0 <= a < arr.ndim):
                    return None
                dim = arr.shape[a]
                # Clamp extreme ONNX sentinel ends (e.g. INT64_MAX / -INT64_MAX).
                s_i, e_i, st_i = int(s), int(e), int(st)
                if st_i == 0:
                    return None
                if st_i > 0:
                    s_i = max(0, min(dim, s_i + dim if s_i < 0 else s_i))
                    e_i = max(0, min(dim, e_i + dim if e_i < 0 else e_i))
                else:
                    s_i = max(-1, min(dim - 1, s_i + dim if s_i < 0 else s_i))
                    e_i = max(-1, min(dim - 1, e_i + dim if e_i < 0 else e_i))
                slices[a] = slice(s_i, None if (st_i < 0 and e_i < 0) else e_i, st_i)
            return arr[tuple(slices)]
        if op == "Equal":
            return np.equal(np.asarray(args[0]), np.asarray(args[1]))
        if op == "Not":
            return np.logical_not(np.asarray(args[0], dtype=bool))
        if op == "And":
            return np.logical_and(np.asarray(args[0], dtype=bool), np.asarray(args[1], dtype=bool))
        if op == "Or":
            return np.logical_or(np.asarray(args[0], dtype=bool), np.asarray(args[1], dtype=bool))
    except Exception:  # noqa: BLE001
        return None
    return None


#: Transient map used only while evaluating partial Shape -> Gather chains inside
#: `_fold_static_if_nodes`.
_SHAPE_ORIGINS: Dict[str, str] = {}


def _propagate_partial_shape(
    node,
    consts: Dict[str, np.ndarray],
    shapes: Dict[str, List[Optional[int]]],
) -> Optional[List[Optional[int]]]:
    """Propagate known tensor dimensions for static ``If`` condition folding."""
    op = node.op_type
    attrs = {a.name: _attribute_value(a) for a in node.attribute}
    if op == "Shape" and node.input:
        _SHAPE_ORIGINS[node.output[0]] = node.input[0]
        if node.input[0] in shapes:
            return [len(shapes[node.input[0]])]
        return None
    if not node.input or node.input[0] not in shapes:
        return None
    in_s = list(shapes[node.input[0]])
    if op in ("Cast", "Identity", "Relu", "Sigmoid", "Tanh", "Abs", "Neg", "Sqrt",
              "Softplus", "Clip", "Erf", "Exp", "Log", "Round"):
        return in_s
    if op == "Pad":
        rank = len(in_s)
        if len(node.input) > 1 and node.input[1] in consts:
            pads = np.asarray(consts[node.input[1]], dtype=np.int64).reshape(-1)
            if len(pads) == 2 * rank:
                return [
                    None if d is None else int(d) + int(pads[i]) + int(pads[i + rank])
                    for i, d in enumerate(in_s)
                ]
        return [None] * rank
    if op == "Slice":
        rank = len(in_s)
        out = list(in_s)
        if len(node.input) >= 4 and node.input[3] in consts:
            axes = np.asarray(consts[node.input[3]], dtype=np.int64).reshape(-1)
            starts = np.asarray(consts[node.input[1]], dtype=np.int64).reshape(-1) if node.input[1] in consts else None
            ends = np.asarray(consts[node.input[2]], dtype=np.int64).reshape(-1) if node.input[2] in consts else None
            steps = (
                np.asarray(consts[node.input[4]], dtype=np.int64).reshape(-1)
                if len(node.input) > 4 and node.input[4] in consts
                else np.ones(len(axes), dtype=np.int64)
            )
            for idx, ax in enumerate(axes):
                a = int(ax) + (rank if int(ax) < 0 else 0)
                if not (0 <= a < rank):
                    continue
                dim = in_s[a]
                if dim is not None and starts is not None and ends is not None:
                    s_i, e_i, st_i = int(starts[idx]), int(ends[idx]), int(steps[idx])
                    if st_i > 0:
                        s_i = max(0, min(dim, s_i + dim if s_i < 0 else s_i))
                        e_i = max(0, min(dim, e_i + dim if e_i < 0 else e_i))
                        out[a] = max(0, (e_i - s_i + st_i - 1) // st_i)
                    else:
                        out[a] = None
                else:
                    out[a] = None
            return out
        return [None] * rank
    if op == "Unsqueeze":
        axes = attrs.get("axes")
        if axes is None and len(node.input) > 1 and node.input[1] in consts:
            axes = np.asarray(consts[node.input[1]], dtype=np.int64).reshape(-1).tolist()
        if axes is None:
            return None
        new_rank = len(in_s) + len(axes)
        norm_axes = sorted(int(a) + (new_rank if int(a) < 0 else 0) for a in axes)
        out = list(in_s)
        for ax in norm_axes:
            out.insert(ax, 1)
        return out
    if op == "Squeeze":
        axes = attrs.get("axes")
        if axes is None and len(node.input) > 1 and node.input[1] in consts:
            axes = np.asarray(consts[node.input[1]], dtype=np.int64).reshape(-1).tolist()
        if axes is None:
            return [d for d in in_s if d != 1]
        norm_axes = {int(a) + (len(in_s) if int(a) < 0 else 0) for a in axes}
        return [d for i, d in enumerate(in_s) if i not in norm_axes]
    if op == "Concat":
        axis = int(attrs.get("axis", 0))
        all_shapes = [shapes.get(inp) for inp in node.input]
        if any(s is None for s in all_shapes):
            return None
        rank = len(all_shapes[0])
        if any(len(s) != rank for s in all_shapes):
            return None
        ax = axis + (rank if axis < 0 else 0)
        out: List[Optional[int]] = []
        for i in range(rank):
            dims = [s[i] for s in all_shapes]
            if i == ax:
                out.append(None if any(d is None for d in dims) else sum(int(d) for d in dims))
            else:
                known = {d for d in dims if d is not None}
                out.append(next(iter(known)) if len(known) == 1 else None)
        return out
    return None


def _fold_static_if_nodes(model) -> int:
    """Fold ONNX ``If`` nodes whose boolean condition resolves statically.

    PyTorch exports patterns like ``stack(...).squeeze(1)`` as an ``If`` guarded
    by ``Equal(Gather(Shape(x), [1]), [1])``. When the condition is statically
    provable, inline the taken branch in memory; truly dynamic ``If`` nodes are
    left untouched so the registry keeps failing closed.
    """
    from onnx import helper, numpy_helper

    graph = model.graph
    folded = 0
    _SHAPE_ORIGINS.clear()
    try:
        consts: Dict[str, np.ndarray] = {}
        shapes: Dict[str, List[Optional[int]]] = {}
        for init in graph.initializer:
            arr = np.asarray(numpy_helper.to_array(init))
            consts[init.name] = arr
            shapes[init.name] = list(arr.shape)
        for vi in list(graph.input) + list(graph.value_info):
            if vi.name not in shapes and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                shapes[vi.name] = [
                    int(d.dim_value) if d.dim_value > 0 else None
                    for d in vi.type.tensor_type.shape.dim
                ]

        new_nodes = []
        for idx, node in enumerate(graph.node):
            if node.op_type == "If" and node.input and node.input[0] in consts:
                cond_arr = np.asarray(consts[node.input[0]], dtype=bool).reshape(-1)
                if cond_arr.size == 1:
                    branch_name = "then_branch" if bool(cond_arr[0]) else "else_branch"
                    branch_attr = next((a for a in node.attribute if a.name == branch_name), None)
                    if branch_attr is not None:
                        sub = branch_attr.g
                        if len(sub.output) == len(node.output):
                            prefix = f"__if_fold_{idx}_"
                            rename: Dict[str, str] = {}
                            branch_internal = {o for sn in sub.node for o in sn.output}
                            out_map = {so.name: no for so, no in zip(sub.output, node.output)}
                            for sn in sub.node:
                                sn_inputs = [rename.get(x, x) for x in sn.input]
                                sn_outputs = [
                                    out_map[x] if x in out_map else (prefix + x if x in branch_internal else x)
                                    for x in sn.output
                                ]
                                for old_o, new_o in zip(sn.output, sn_outputs):
                                    if old_o not in out_map:
                                        rename[old_o] = new_o
                                cloned = helper.make_node(
                                    sn.op_type,
                                    sn_inputs,
                                    sn_outputs,
                                    name=f"{prefix}{sn.name}" if sn.name else f"{prefix}{sn.op_type}",
                                    domain=sn.domain,
                                )
                                cloned.attribute.extend(sn.attribute)
                                new_nodes.append(cloned)
                                if len(cloned.output) == 1:
                                    val = _eval_const_node(cloned, consts, shapes)
                                    if val is not None:
                                        consts[cloned.output[0]] = val
                                        shapes[cloned.output[0]] = list(val.shape)
                                    else:
                                        ps = _propagate_partial_shape(cloned, consts, shapes)
                                        if ps is not None:
                                            shapes[cloned.output[0]] = ps
                            # Handle branch outputs that pass through an outer value directly.
                            for so, no in zip(sub.output, node.output):
                                if so.name not in branch_internal:
                                    ident = helper.make_node("Identity", [so.name], [no], name=f"{prefix}id")
                                    new_nodes.append(ident)
                            folded += 1
                            continue
            new_nodes.append(node)
            if len(node.output) == 1:
                val = _eval_const_node(node, consts, shapes)
                if val is not None:
                    consts[node.output[0]] = val
                    shapes[node.output[0]] = list(val.shape)
                else:
                    ps = _propagate_partial_shape(node, consts, shapes)
                    if ps is not None:
                        shapes[node.output[0]] = ps
        if folded:
            del graph.node[:]
            graph.node.extend(new_nodes)
        return folded
    finally:
        _SHAPE_ORIGINS.clear()


def _demote_float(array: np.ndarray) -> np.ndarray:
    """Widen any non-f32 float constant to f32: the profile executes f32 only.

    ``float64`` loses mantissa bits and ``float16`` gains precision; in both
    directions this is a **numeric** cast, never a bit reinterpretation, so the
    values stay the numbers the model declared. Applied on every path that
    materialises a constant array so the rest of the graph sees one float width.
    """
    if array.dtype in (np.float64, np.float16):
        return array.astype(np.float32)
    if array.dtype == np.bool_:
        return array.astype(np.int32)
    return array


def _numpy_to_dtype(array: np.ndarray) -> str:
    # float16 is demoted at plan-build time (see ``_demote_float``); it is admitted
    # here as f32 and never executed natively, so it is not a profile dtype.
    if array.dtype in (np.float32, np.float64, np.float16):
        return F32
    if array.dtype == np.int8:
        return I8
    if array.dtype == np.uint8:
        return U8
    if array.dtype == np.int32:
        return I32
    if array.dtype in (np.int64, np.uint32, np.uint64):
        return I64
    if array.dtype == np.bool_:
        return I32
    raise UnsupportedONNXOperatorError(f"unsupported constant dtype {array.dtype}")


def _attribute_value(attribute) -> Any:
    import onnx
    from onnx import helper, numpy_helper

    value = helper.get_attribute_value(attribute)
    if isinstance(value, onnx.TensorProto):
        array = _demote_float(numpy_helper.to_array(value))
        return np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _output_dtype(node: GraphNode, dtypes: Dict[str, str], out_name: str) -> str:
    op = node.op
    if op in MASK_OPS:
        return I32
    if op == "Shape":
        return I64
    if op == "TopK":
        if not node.inputs or dtypes.get(node.inputs[0]) != F32:
            input_dtype = dtypes.get(node.inputs[0]) if node.inputs else None
            raise UnsupportedONNXOperatorError(
                f"TopK input dtype {input_dtype!r} is unsupported; this profile admits FP32 only"
            )
        return F32 if out_name == node.outputs[0] else I64
    if op == "NonZero":
        if not node.inputs or dtypes.get(node.inputs[0]) not in (F32, I32):
            input_dtype = dtypes.get(node.inputs[0]) if node.inputs else None
            raise UnsupportedONNXOperatorError(
                f"NonZero input dtype {input_dtype!r} is unsupported; this profile admits FP32 and I32/BOOL"
            )
        return I64
    if op in ("ArgMax", "ArgMin"):
        return I32
    if op == "CastLike":
        if len(node.inputs) > 1 and node.inputs[1] in dtypes:
            return dtypes[node.inputs[1]]
        return F32
    if op == "NonMaxSuppression":
        return I64
    if op == "Unique":
        if len(node.outputs) > 1 and out_name != node.outputs[0]:
            return I64
        return dtypes.get(node.inputs[0], F32) if node.inputs else F32
    if op == "QuantizeLinear":
        out_dt = node.attrs.get("output_dtype")
        if out_dt is not None:
            from .dtypes import ONNX_CAST_TO
            return ONNX_CAST_TO.get(int(out_dt), U8)
        if len(node.inputs) > 2 and node.inputs[2] and node.inputs[2] in dtypes:
            return dtypes[node.inputs[2]]
        return U8
    if op == "DequantizeLinear":
        return dtypes.get(node.inputs[1], F32) if len(node.inputs) > 1 else F32
    if op == "DynamicQuantizeLinear":
        if out_name == node.outputs[0]:
            return U8
        if len(node.outputs) > 1 and out_name == node.outputs[1]:
            return F32
        return U8
    if op in ("ConvInteger", "MatMulInteger"):
        return I32
    if op in ("QLinearConv", "QLinearMatMul"):
        return dtypes.get(node.inputs[0], U8) if node.inputs else U8
    if op in ("RNN", "GRU", "LSTM"):
        return F32
    if op in ("RandomNormal", "RandomUniform"):
        from .dtypes import ONNX_CAST_TO
        return ONNX_CAST_TO.get(int(node.attrs.get("dtype", 1)), F32)
    if op in ("RandomNormalLike", "RandomUniformLike"):
        dtype_attr = node.attrs.get("dtype")
        if dtype_attr is not None:
            from .dtypes import ONNX_CAST_TO
            return ONNX_CAST_TO.get(int(dtype_attr), F32)
        return dtypes.get(node.inputs[0], F32) if node.inputs else F32
    if op == "Multinomial":
        from .dtypes import ONNX_CAST_TO
        return ONNX_CAST_TO.get(int(node.attrs.get("dtype", 6)), I32)
    if op in ("BlackmanWindow", "HammingWindow", "HannWindow", "MelWeightMatrix"):
        from .dtypes import ONNX_CAST_TO
        return ONNX_CAST_TO.get(int(node.attrs.get("output_datatype", 1)), F32)
    if op == "Bernoulli":
        dtype_attr = node.attrs.get("dtype")
        if dtype_attr is not None:
            from .dtypes import ONNX_CAST_TO
            return ONNX_CAST_TO.get(int(dtype_attr), dtypes.get(node.inputs[0], F32))
        return dtypes.get(node.inputs[0], F32)
    if op in ("NegativeLogLikelihoodLoss", "SoftmaxCrossEntropyLoss"):
        return dtypes.get(node.inputs[0], F32) if node.inputs else F32
    if op == "Loop":
        body = node.attrs.get("body")
        if body is not None:
            idx = node.outputs.index(out_name)
            bo = body.output[1 + idx]
            if bo.type.HasField("tensor_type"):
                return ONNX_ELEM_TYPE.get(bo.type.tensor_type.elem_type, F32)
        return F32
    if op == "Scan":
        body = node.attrs.get("body")
        if body is not None:
            idx = node.outputs.index(out_name)
            bo = body.output[idx]
            if bo.type.HasField("tensor_type"):
                return ONNX_ELEM_TYPE.get(bo.type.tensor_type.elem_type, F32)
        return F32
    if op == "If":
        then_b = node.attrs.get("then_branch")
        if then_b is not None:
            idx = node.outputs.index(out_name)
            bo = then_b.output[idx]
            if bo.type.HasField("tensor_type"):
                return ONNX_ELEM_TYPE.get(bo.type.tensor_type.elem_type, F32)
        return F32
    if op == "Dropout":
        if len(node.outputs) > 1 and out_name == node.outputs[1]:
            return I32
        return dtypes.get(node.inputs[0], F32) if node.inputs else F32
    if op == "Cast":
        from .dtypes import ONNX_CAST_TO

        target = int(node.attrs["to"])
        if target not in ONNX_CAST_TO:
            raise UnsupportedONNXOperatorError(f"Cast to unsupported element type {target}")
        return ONNX_CAST_TO[target]
    if op == "ConstantOfShape":
        value = node.attrs.get("value")
        if value is None:
            return I64
        array = np.asarray(value)
        if array.dtype == np.int32:
            return I32
        if array.dtype.kind in "iu":
            return I64
        return F32
    if op == "OneHot":
        # OneHot's element type comes from its third input (`values`); the
        # default first-input rule would inherit the int64 indices dtype.
        if len(node.inputs) > 2 and node.inputs[2] in dtypes:
            return dtypes[node.inputs[2]]
        return F32
    if op == "Range":
        return dtypes.get(node.inputs[0], F32) if node.inputs else F32
    if op == "Where":
        return dtypes.get(node.inputs[1], F32) if len(node.inputs) > 1 else F32
    if op == "Split":
        return dtypes.get(node.inputs[0], F32)
    first = node.inputs[0] if node.inputs else None
    if first and first in dtypes:
        return dtypes[first]
    return F32
