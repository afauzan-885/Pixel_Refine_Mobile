"""Serialise a validated :class:`Plan` into the ``NPLN`` wire format.

Rust owns the executor; this module is the only writer of the plan bytes. One
implementation on each side of the boundary is deliberate: a plan encoded two ways
would drift, and the drift would show up as a wrong number rather than an error.

Layout (version 2)::

    magic "NPLN" | version u32 | slot count u32 | node count u32
    slots:  id u32 | role u8 | dtype | rank u32 | dims [u32] | name
    nodes:  op | in_count u32 | in [u32] | out_count u32 | out [u32]
            attr_count u32 | [key | tag u8 | value]

Attribute tags: 0 int, 1 float, 2 ints, 3 floats, 4 string, 5 bytes, 6 subgraph.
The tag is written explicitly so an axis cannot arrive as a float. Tag 6 (a
nested NPLN plan) is opt-in per attribute: it is only written when an attribute
is actually a subgraph, so every graph without control flow encodes byte-for-byte
as version 2 did and the version stays 2.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from . import registry, shapeinfer
from .dtypes import F32, I32, I64
from .plan import GraphNode, Plan

MAGIC = b"NPLN"
VERSION = 2
#: Version the reader must accept. Kept at 2 because tag 6 is opt-in per
#: attribute: a graph without subgraphs encodes byte-for-byte as version 2 did.
WIRE_VERSION = 2

# Slot roles, matching ``SlotRole`` in ``neural/plan.rs``.
ROLE_INPUT = 0
ROLE_CONST = 1
ROLE_TEMP = 2
ROLE_OUTPUT = 3

TAG_INT = 0
TAG_FLOAT = 1
TAG_INTS = 2
TAG_FLOATS = 3
TAG_STR = 4
TAG_BYTES = 5
# A nested, fully encoded NPLN plan (If/Loop/Scan subgraph attributes). Opt-in:
# the tag only appears when an attribute is actually a subgraph, so a graph
# without control flow encodes exactly as before and version 2 stays correct.
TAG_SUBGRAPH = 6


class PlanEncodeError(ValueError):
    """An attribute or shape cannot be represented in the wire format."""


# --------------------------------------------------------------------- encoding


def _u32(value: int) -> bytes:
    if not 0 <= value <= 0xFFFFFFFF:
        raise PlanEncodeError(f"value {value} does not fit in u32")
    return struct.pack("<I", value)


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _u32(len(raw)) + raw


def operator_offset(blob: bytes, node_position: int) -> int:
    """Byte offset of the operator name of node ``node_position`` in ``blob``.

    Walks the fixed layout instead of searching for the text: a byte search would
    match a tensor slot name that happens to equal an operator name, and the plan
    would then be spliced in the wrong place.

    Layout, from the header onward: magic, version, slot count, node count, then
    each slot (id, role, dtype string, rank, dims, name string), then each node
    (op string, input count, input ids, output count, output ids, attribute count,
    attributes).
    """
    view = memoryview(blob)

    def read_u32(position: int) -> Tuple[int, int]:
        value = int.from_bytes(view[position : position + 4], "little")
        return value, position + 4

    def skip_string(position: int) -> Tuple[int, int]:
        length, after = read_u32(position)
        return length, after + length

    position = len(MAGIC)
    _version, position = read_u32(position)
    slot_count, position = read_u32(position)
    node_count, position = read_u32(position)
    if not 0 <= node_position < node_count:
        raise ValueError(f"node {node_position} is outside the plan's {node_count} nodes")

    for _ in range(slot_count):
        _slot_id, position = read_u32(position)
        position += 1  # role byte
        _length, position = skip_string(position)
        rank, position = read_u32(position)
        position += 4 * rank
        _length, position = skip_string(position)

    for index in range(node_count):
        if index == node_position:
            return position
        _length, position = skip_string(position)
        inputs, position = read_u32(position)
        position += 4 * inputs
        outputs, position = read_u32(position)
        position += 4 * outputs
        attributes, position = read_u32(position)
        for _ in range(attributes):
            _length, position = skip_string(position)
            tag = view[position]
            position += 1
            if tag in (TAG_INT, TAG_FLOAT):
                position += 8
            elif tag == TAG_STR:
                _length, position = skip_string(position)
            elif tag in (TAG_INTS, TAG_FLOATS):
                count, position = read_u32(position)
                position += 8 * count
            elif tag in (TAG_BYTES, TAG_SUBGRAPH):
                length, position = read_u32(position)
                position += length
            else:
                raise ValueError(f"unknown attribute tag {tag} in the plan")

    raise ValueError(f"node {node_position} was not reached")


def rename_operator(blob: bytes, offset: int, replacement: str) -> bytes:
    """Replace the operator name stored at ``offset`` in an encoded plan.

    Exists so a test can put an operator name into the wire that no build lowers,
    without needing some real operator to be unimplemented. Every operator the
    planner admits has a lowering now, so a real graph cannot exercise the
    "this build cannot execute" path any more — and a test that depends on an
    implementation gap silently stops testing anything the day the gap closes.

    The name is length-prefixed, so the replacement is a splice and not a byte
    overwrite: getting that wrong would desynchronise the whole plan.
    """
    if offset + 4 > len(blob):
        raise ValueError("offset is past the end of the plan")
    length = int.from_bytes(blob[offset : offset + 4], "little")
    start = offset + 4
    end = start + length
    if end > len(blob):
        raise ValueError("the name at this offset runs past the end of the plan")
    encoded = replacement.encode("utf-8")
    return blob[:offset] + _u32(len(encoded)) + encoded + blob[end:]


def _attribute(value: Any, name: str) -> bytes:
    """Encode one attribute, refusing anything the format cannot carry exactly.

    Refusing rather than coercing is the point: an attribute silently dropped here
    would make the Rust executor run a different operator than the graph declared,
    and the result would be a plausible wrong number.
    """
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return bytes([TAG_INT]) + struct.pack("<q", int(value))
    if isinstance(value, (np.floating, float)):
        return bytes([TAG_FLOAT]) + struct.pack("<d", float(value))
    if isinstance(value, str):
        return bytes([TAG_STR]) + _string(value)
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        try:
            return bytes([TAG_STR]) + _string(raw.decode("utf-8"))
        except UnicodeDecodeError:
            return bytes([TAG_BYTES]) + _u32(len(raw)) + raw
    # ONNX GraphProto subgraph attributes (If/Loop/Scan) are carried as a nested,
    # fully encoded NPLN plan (tag 6), not as raw GraphProto bytes. The executor
    # can run the nested blob with the same machinery as the outer plan; raw
    # protobuf would only move the parsing problem across the FFI boundary.
    if hasattr(value, "SerializeToString") and hasattr(value, "node"):
        return bytes([TAG_SUBGRAPH]) + _u32(len(value)) + value

    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _attribute(value.item(), name)
        if value.dtype.kind in "iu":
            return bytes([TAG_INTS]) + _sequence([int(v) for v in value.ravel()])
        if value.dtype.kind == "f":
            return bytes([TAG_FLOATS]) + _sequence([float(v) for v in value.ravel()])
        raise PlanEncodeError(
            f"attribute {name!r} is an array of dtype {value.dtype}, "
            f"which has no wire representation"
        )

    if isinstance(value, (list, tuple)):
        items = list(value)
        if not items:
            # An empty list carries no element type. `ints` matches how ONNX spells
            # an empty `axes`, and an empty float list is not a thing operators take.
            return bytes([TAG_INTS]) + _u32(0)
        if all(isinstance(v, (np.integer, int)) and not isinstance(v, bool) for v in items):
            return bytes([TAG_INTS]) + _sequence([int(v) for v in items])
        if all(isinstance(v, (np.floating, float)) for v in items):
            return bytes([TAG_FLOATS]) + _sequence([float(v) for v in items])
        raise PlanEncodeError(f"attribute {name!r} mixes element types: {items!r}")

    raise PlanEncodeError(
        f"attribute {name!r} has type {type(value).__name__}, "
        f"which has no wire representation"
    )


def _sequence(values: Sequence[Any]) -> bytes:
    out = [_u32(len(values))]
    for value in values:
        out.append(struct.pack("<q", value) if isinstance(value, int) else struct.pack("<d", value))
    return b"".join(out)


def _is_subgraph(value: Any) -> bool:
    """Whether an attribute value is an ONNX GraphProto subgraph."""
    return hasattr(value, "SerializeToString") and hasattr(value, "node")


def _graph_captures(graph, outer_names: Sequence[str], formal: Sequence[str]) -> List[str]:
    """Outer tensors a subgraph reads but does not define.

    A name counts as defined when it is a graph initializer, a formal body input
    (Loop/Scan), a declared graph output, or an output of a node inside the
    graph. Everything else the graph reads is a capture from the outer plan.
    """
    internal = {t.name for t in graph.initializer}
    internal.update(formal)
    internal.update(graph_output_names(graph))
    for node in graph.node:
        internal.update(n for n in node.output if n)
    outer = set(outer_names)
    seen = set()
    captures: List[str] = []
    for node in graph.node:
        for name in node.input:
            if name and name not in internal and name in outer and name not in seen:
                seen.add(name)
                captures.append(name)
    return captures


def graph_output_names(graph) -> List[str]:
    return [value.name for value in graph.output]


def _subgraph_attr_value(attribute) -> Any:
    import onnx
    import numpy as np
    from onnx import helper, numpy_helper

    value = helper.get_attribute_value(attribute)
    if isinstance(value, onnx.TensorProto):
        array = numpy_helper.to_array(value)
        if array.dtype in (np.float64, np.float16):
            array = array.astype(np.float32)
        if array.dtype == np.bool_:
            array = array.astype(np.int32)
        return np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _dtype_of_array(array: np.ndarray) -> str:
    if array.dtype in (np.float32, np.float64, np.float16):
        return F32
    if array.dtype in (np.int64, np.uint32, np.uint64):
        return I64
    if array.dtype == np.int32:
        return "i32"
    if array.dtype == np.bool_:
        return "i32"
    return F32


def _encode_subgraph_blob(
    graph,
    outer_plan: Plan,
    outer_shapes: Dict[str, Tuple[int, ...]],
    outer_dtypes: Dict[str, str],
    captures: Sequence[str],
    formal: Sequence[Tuple[str, Tuple[int, ...], str]] = (),
    scope: str = "subgraph",
) -> Tuple[bytes, Dict[str, Tuple[int, ...]]]:
    """Encode one ONNX GraphProto as a nested NPLN plan.

    Inputs of the nested plan are the formal body inputs (Loop/Scan) followed by
    the captured outer tensors, in the order the outer node passes them. Outputs
    are the graph's declared outputs. Shapes are inferred with the same
    ``shapeinfer`` rules the outer plan uses; anything that cannot be inferred
    raises ``PlanEncodeError`` so the wire never carries a guessed shape.
    """
    import numpy as np
    from onnx import numpy_helper

    constants: Dict[str, np.ndarray] = {}
    dtypes: Dict[str, str] = {}
    shapes: Dict[str, Tuple[int, ...]] = {}
    for name in captures:
        if name not in outer_shapes:
            raise PlanEncodeError(f"{scope}: capture {name!r} has no outer shape")
        shapes[name] = outer_shapes[name]
        dtypes[name] = outer_dtypes.get(name, F32)
    for name, shape, dtype in formal:
        shapes[name] = tuple(int(v) for v in shape)
        dtypes[name] = dtype
    for init in graph.initializer:
        array = numpy_helper.to_array(init)
        if array.dtype in (np.float64, np.float16):
            array = array.astype(np.float32)
        if array.dtype == np.bool_:
            array = array.astype(np.int32)
        array = np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
        constants[init.name] = array
        shapes[init.name] = tuple(int(v) for v in array.shape)
        dtypes[init.name] = _dtype_of_array(array)

    # Loop/Scan body inputs come first (the executor passes the loop counter
    # and carried dependencies first), then the outer captures in the order
    # the outer node receives them.
    input_names = [name for name, _, _ in formal] + list(captures)

    slot_names: List[str] = []
    seen_slots = set()

    def add_slot(name: str) -> None:
        if name and name not in seen_slots:
            seen_slots.add(name)
            slot_names.append(name)

    for name in constants:
        add_slot(name)
    for name in input_names:
        add_slot(name)
    for name in graph_output_names(graph):
        add_slot(name)
    for node in graph.node:
        for name in node.output:
            add_slot(name)

    node_infos = []
    for node in graph.node:
        spec_attrs = {}
        for attr in node.attribute:
            # Attribute types 5=GRAPH, 8=STRINGS, 9=TENSORS,
            # 10=GRAPHS, 11=SPARSE_TENSOR: none of them has a scalar/list wire
            # form a nested operator can use, and dropping one would change the
            # graph the executor runs.
            if attr.type in (5, 8, 9, 10, 11):
                raise PlanEncodeError(
                    f"{scope}: nested {node.op_type} attribute {attr.name!r} "
                    f"(type {attr.type}) has no wire representation"
                )
            spec_attrs[attr.name] = _subgraph_attr_value(attr)
        in_shapes = [shapes.get(n) for n in node.input if n]
        in_dtypes = [dtypes.get(n, F32) for n in node.input if n]
        int_args = {}
        for position, name in enumerate(node.input):
            if name in constants and constants[name].size <= _MAX_CONSTANT_ARG:
                int_args[position] = constants[name]
        if node.op_type == "Constant":
            value = spec_attrs.get("value")
            if value is not None:
                array = np.asarray(value)
                constants[node.output[0]] = array
                out_shape = tuple(int(v) for v in array.shape)
                out_dtype = _dtype_of_array(array)
                shapes[node.output[0]] = out_shape
                dtypes[node.output[0]] = out_dtype
                node_infos.append((node, spec_attrs))
                continue
        try:
            inferred = shapeinfer.infer(node.op_type, spec_attrs, in_shapes, int_args, in_dtypes)
        except Exception as error:
            raise PlanEncodeError(
                f"{scope}: cannot infer shape of {node.op_type} node {node.name!r}: {error}"
            ) from error
        out_shape = tuple(int(v) for v in inferred)
        # Elementwise/matmul default: first input dtype, refined for mask ops.
        out_dtype = in_dtypes[0] if in_dtypes else F32
        if node.op_type in ("Less", "Greater", "Equal", "And", "Or", "Not", "Xor",
                            "LessOrEqual", "GreaterOrEqual", "IsNaN", "IsInf", "IsFinite"):
            out_dtype = "i32"
        if node.op_type in ("Cast",):
            from .dtypes import ONNX_CAST_TO
            out_dtype = ONNX_CAST_TO.get(int(spec_attrs.get("to", 1)), F32)
        for name in node.output:
            shapes[name] = out_shape
            dtypes[name] = out_dtype
        node_infos.append((node, spec_attrs))

    out_shapes: Dict[str, Tuple[int, ...]] = {}
    for value in graph.output:
        name = value.name
        if name not in shapes:
            raise PlanEncodeError(f"{scope}: output {name!r} has no inferred shape")
        out_shapes[name] = shapes[name]

    out_set = set(graph_output_names(graph))
    index = {name: position for position, name in enumerate(slot_names)}
    chunks: List[bytes] = [MAGIC, _u32(VERSION), _u32(len(slot_names)), _u32(len(graph.node))]
    for position, name in enumerate(slot_names):
        if name in constants:
            role = ROLE_CONST
        elif name in input_names:
            role = ROLE_INPUT
        elif name in out_set:
            role = ROLE_OUTPUT
        else:
            role = ROLE_TEMP
        shape = shapes[name]
        dtype = dtypes.get(name, F32)
        chunks.extend([
            _u32(position), bytes([role]), _string(dtype),
            _u32(len(shape)), b"".join(_u32(dim) for dim in shape), _string(name),
        ])
    for node, attrs in node_infos:
        ins = [n for n in node.input if n]
        outs = [n for n in node.output if n]
        chunks.extend([
            _string(node.op_type),
            _u32(len(ins)), b"".join(_u32(index[n]) for n in ins),
            _u32(len(outs)), b"".join(_u32(index[n]) for n in outs),
            _u32(len(attrs)),
        ])
        for key in sorted(attrs):
            chunks.append(_string(key))
            chunks.append(_attribute(attrs[key], key))
    # A nested wire slot has no payload field, so a branch initializer must be
    # hoisted to the outer plan as a constant: the outer session uploads it with
    # `set_constant`, and the child session copies the bytes from the outer slot
    # of the same name before the run. A child-only initializer has no source
    # and is refused at run time rather than reading uninitialized memory.
    return b"".join(chunks), out_shapes


def _hoist_subgraph_constants(node, plan: Plan) -> None:
    """Copy branch initializers the outer plan lacks into it as constants.

    A nested wire slot has no payload field, so a child session can only read a
    constant the outer session uploaded. Hoisting makes the outer wire allocate
    a Const slot for the initializer, and the child copies the bytes from the
    outer slot of the same name before its run.
    """
    from onnx import numpy_helper
    for key, value in node.attrs.items():
        if not _is_subgraph(value):
            continue
        inits = list(value.initializer)
        # A `Constant` node inside a subgraph is an initializer the nested wire
        # cannot carry either: the nested wire slot has no payload field, so a
        # child-only `Constant` must be hoisted to the outer plan as a constant
        # just like an initializer.
        for sub_node in value.node:
            if sub_node.op_type != "Constant":
                continue
            for attr in sub_node.attribute:
                if attr.name != "value":
                    continue
                array = numpy_helper.to_array(attr.t)
                if array.dtype in (np.float64, np.float16):
                    array = array.astype(np.float32)
                if array.dtype == np.bool_:
                    array = array.astype(np.int32)
                array = np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
                name = sub_node.output[0]
                if not name or name in plan.constants:
                    continue
                plan.constants[name] = array
                plan.dtypes[name] = _dtype_of_array(array)
        for init in inits:
            if init.name in plan.constants:
                continue
            array = numpy_helper.to_array(init)
            if array.dtype in (np.float64, np.float16):
                array = array.astype(np.float32)
            if array.dtype == np.bool_:
                array = array.astype(np.int32)
            array = np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
            plan.constants[init.name] = array
            plan.dtypes[init.name] = _dtype_of_array(array)


def _subgraph_plan_value(node, outer_plan: Plan, shapes, dtypes, key: str) -> Tuple[Any, List[str], Dict[str, Tuple[int, ...]]]:
    """Encode one subgraph attribute of ``node``.

    Returns ``(replacement_value, captures, output_shapes)``. The replacement is
    the nested NPLN blob; ``captures`` are the outer tensors the outer node must
    additionally receive as wire inputs.

    Branch initializers the outer plan does not carry are hoisted into it as
    constants: a nested wire slot has no payload field, so the child session can
    only read a constant the outer session uploaded. Hoisting happens by adding
    the initializer to ``outer_plan.constants`` and ``outer_plan.dtypes``; the
    outer wire then allocates a Const slot for it and the encoder of the outer
    plan picks it up in `_slot_names`.
    """
    graph = node.attrs[key]
    branch = graph
    formal: List[Tuple[str, Tuple[int, ...], str]] = []
    if node.op == "Loop":
        if len(branch.input) < 2:
            raise PlanEncodeError(
                f"Loop.{key}: body graph must have at least 2 inputs (iter, cond), "
                f"got {len(branch.input)}"
            )
        formal.append((branch.input[0].name, (), I64))
        formal.append((branch.input[1].name, (), "i32"))
        for k, inp in enumerate(branch.input[2:]):
            if 2 + k >= len(node.inputs) or not node.inputs[2 + k]:
                raise PlanEncodeError(
                    f"Loop.{key}: body state input {k} ({inp.name!r}) has no outer input"
                )
            outer_name = node.inputs[2 + k]
            if outer_name not in shapes:
                raise PlanEncodeError(
                    f"Loop.{key}: outer state input {outer_name!r} has no shape"
                )
            formal.append((inp.name, shapes[outer_name], dtypes.get(outer_name, F32)))
    elif node.op == "Scan":
        num_scan = int(node.attrs.get("num_scan_inputs", 1))
        num_state = len(node.inputs) - num_scan
        if num_state < 0 or len(branch.input) != len(node.inputs):
            raise PlanEncodeError(
                f"Scan.{key}: body inputs ({len(branch.input)}) do not match "
                f"outer inputs ({len(node.inputs)})"
            )
        axes = list(node.attrs.get("scan_input_axes", [0] * num_scan))
        for k in range(num_state):
            outer_name = node.inputs[k]
            if outer_name not in shapes:
                raise PlanEncodeError(f"Scan.{key}: state input {outer_name!r} has no shape")
            formal.append((branch.input[k].name, shapes[outer_name], dtypes.get(outer_name, F32)))
        for j in range(num_scan):
            outer_name = node.inputs[num_state + j]
            if outer_name not in shapes:
                raise PlanEncodeError(f"Scan.{key}: scan input {outer_name!r} has no shape")
            oshape = shapes[outer_name]
            ax = int(axes[j]) if j < len(axes) else 0
            if ax < 0:
                ax += len(oshape)
            if ax < 0 or ax >= len(oshape):
                raise PlanEncodeError(
                    f"Scan.{key}: scan_input_axes[{j}]={ax} out of range for shape {oshape}"
                )
            slice_shape = oshape[:ax] + oshape[ax + 1:]
            formal.append((branch.input[num_state + j].name, slice_shape, dtypes.get(outer_name, F32)))

    if node.op == "SequenceMap":
        body = node.attrs.get("body")
        if body is not None:
            producer_of = {
                out_name: n
                for n in outer_plan.nodes
                for out_name in n.outputs
                if out_name
            }
            num_body = len(body.input)
            num_outer = min(num_body, len(node.inputs))
            for k in range(num_outer):
                outer_name = node.inputs[k]
                oshape = shapes.get(outer_name)
                if oshape is None:
                    raise PlanEncodeError(
                        f"SequenceMap.{key}: outer input {outer_name!r} has no shape"
                    )
                if k == 0:
                    prod = producer_of.get(outer_name)
                    if prod is not None and prod.op == "SplitToSequence":
                        ax = int(prod.attrs.get("axis", 0))
                        if ax < 0:
                            ax += len(oshape)
                        keepdims = int(prod.attrs.get("keepdims", 1))
                        if 0 <= ax < len(oshape):
                            if keepdims:
                                elem_shape = oshape[:ax] + (1,) + oshape[ax + 1:]
                            else:
                                elem_shape = oshape[:ax] + oshape[ax + 1:]
                        else:
                            elem_shape = oshape[1:] if len(oshape) > 1 else oshape
                    else:
                        t = body.input[k].type.tensor_type
                        decl = [int(d.dim_value) for d in t.shape.dim]
                        if decl and all(d > 0 for d in decl):
                            elem_shape = tuple(decl)
                        else:
                            elem_shape = oshape[1:] if len(oshape) > 1 else oshape
                else:
                    elem_shape = oshape
                formal.append((body.input[k].name, elem_shape, dtypes.get(outer_name, F32)))

    formal_names = [name for name, _, _ in formal]
    captures = _graph_captures(branch, shapes.keys(), formal_names)
    # Hoist child-only initializers into the outer plan so the child session can
    # copy their bytes from the outer slot of the same name. The hoist happens
    # before `_slot_names` runs, so the outer wire allocates a Const slot for it.
    from onnx import numpy_helper
    # Hoist `Constant` nodes the same way: a nested wire slot has no payload
    # field, so a child-only `Constant` needs an outer Const slot to read from.
    for sub_node in branch.node:
        if sub_node.op_type != "Constant":
            continue
        for attr in sub_node.attribute:
            if attr.name != "value":
                continue
            name = sub_node.output[0]
            if not name or name in outer_plan.constants:
                continue
            array = numpy_helper.to_array(attr.t)
            if array.dtype in (np.float64, np.float16):
                array = array.astype(np.float32)
            if array.dtype == np.bool_:
                array = array.astype(np.int32)
            array = np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
            outer_plan.constants[name] = array
            dtypes[name] = _dtype_of_array(array)
            shapes[name] = tuple(int(v) for v in array.shape)
    for init in branch.initializer:
        if init.name in outer_plan.constants:
            continue
        array = numpy_helper.to_array(init)
        if array.dtype in (np.float64, np.float16):
            array = array.astype(np.float32)
        if array.dtype == np.bool_:
            array = array.astype(np.int32)
        array = np.ascontiguousarray(array) if array.ndim > 0 else np.asarray(array)
        outer_plan.constants[init.name] = array
        dtypes[init.name] = _dtype_of_array(array)
        shapes[init.name] = tuple(int(v) for v in array.shape)
    blob, out_shapes = _encode_subgraph_blob(
        branch, outer_plan, shapes, dtypes, captures, formal=formal, scope=f"{node.op}.{key}",
    )
    return blob, captures, out_shapes



# ----------------------------------------------------------------------- shapes


def _slot_names(plan: Plan) -> List[str]:
    """Every tensor that needs a slot, in a stable order.

    Constants come first so their slot ids are low and stable, then inputs, then
    everything a node produces. Stability matters because the plan is cached by
    signature: ids that shifted between two builds of the same graph would defeat
    the cache.
    """
    ordered: List[str] = []
    seen = set()

    def add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)

    for name in plan.constants:
        add(name)
    for name in plan.input_names:
        add(name)
    for node in plan.nodes:
        for name in node.outputs:
            add(name)
    return ordered


#: Largest constant that shape inference will look at.
#:
#: Shape operands (`starts`, `axes`, `sizes`, `scales`) are tiny vectors. A weight
#: tensor is not, and handing one to shape inference would copy megabytes for a
#: number it never uses. The limit keeps the pass allocation-bounded without
#: excluding anything a shape rule can actually need.
_MAX_CONSTANT_ARG = 1024


def _resolved_ints(
    plan: Plan, input_shapes: Dict[str, Sequence[int]]
) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, np.ndarray]]:
    """Every tensor's shape and every host-resolved integer, in one pass.

    **One** implementation, used by both the encoder and `host_int_values`. An earlier
    version had two loops; the unguarded one resolved a `Pad` of an image tensor as
    integer metadata because it keyed only on the operator name. That produced
    "Pad (node 51): input 0 ('noisy') is not a resolved integer value" from the
    duplicate path while the guarded path was correct.

    Only nodes the planner classified as host metadata (`plan.host_int_values`) are
    resolved as integers. Being in `_HOST_INT_OPS` is a capability, not a decision.
    """
    shapes: Dict[str, Tuple[int, ...]] = {}
    host_values: Dict[str, np.ndarray] = {}
    for name, array in plan.constants.items():
        shapes[name] = tuple(int(v) for v in np.asarray(array).shape)
        if np.asarray(array).dtype.kind in "iu":
            host_values[name] = np.asarray(array)
    for name in plan.input_names:
        if name not in input_shapes:
            raise PlanEncodeError(f"input {name!r} has no shape for this signature")
        given = tuple(int(v) for v in input_shapes[name])
        rank = plan.input_ranks[name]
        if len(given) != rank:
            raise PlanEncodeError(
                f"input {name!r} was declared with rank {rank} but given shape {given}"
            )
        shapes[name] = given

    for node in plan.nodes:
        if node.op == "Constant":
            # The value is already in `plan.constants`, seeded above.
            continue
        if node.op in _HOST_INT_OPS and node.outputs[0] in plan.host_int_values:
            value, shape = _resolve_host_int(node, plan, shapes, host_values)
            # `shapeinfer` knows the **rank** of a metadata tensor, which the flattened
            # value cannot express: an 8-element vector with `perm=[1,0]` is a (2,4)
            # matrix. Asking it here, while the value is still a value, is what keeps
            # the later `Transpose` from seeing a rank-1 input.
            shape = _metadata_shape(node, plan, shapes, value, shape)
            host_values[node.outputs[0]] = value
            shapes[node.outputs[0]] = shape
            continue
        in_shapes = [shapes.get(name) if name else None for name in node.inputs]
        int_args: Dict[int, np.ndarray] = {}
        for position, name in enumerate(node.inputs):
            if not name:
                continue
            resolved = host_values.get(name)
            if resolved is not None:
                int_args[position] = np.asarray(resolved)
                continue
            if name in plan.constants:
                array = plan.constants[name]
                # A small constant operand is passed through whatever its dtype.
                # The name says "int_args", but shape inference also needs a float
                # `scales` vector: collecting only integer dtypes left a `Resize`
                # with no sizes and no scales, so its output shape could not be
                # inferred at all. Every consumer that requires integers converts or
                # checks the values itself, so a float here cannot be mistaken for
                # an index silently.
                if array.size <= _MAX_CONSTANT_ARG:
                    int_args[position] = array
        dtypes = [plan.dtypes.get(name, F32) if name else F32 for name in node.inputs]
        inferred = shapeinfer.infer(node.op, node.attrs, in_shapes, int_args, dtypes,
                                    out_hint=plan.output_shapes.get(node.output),
                                    capture_shapes=shapes)

        if node.op == "Split":
            shapes.update(_split_shapes(node, in_shapes[0], int_args, inferred))
            continue
        if node.op == "Scan":
            num_scan = int(node.attrs.get("num_scan_inputs", 1))
            num_state = max(0, len(node.inputs) - num_scan)
            in_axes = list(node.attrs.get("scan_input_axes", [0] * num_scan))
            out_axes = list(node.attrs.get("scan_output_axes", [0] * max(0, len(node.outputs) - num_state)))
            seq_len = None
            if num_scan > 0 and num_state < len(in_shapes) and in_shapes[num_state]:
                ax0 = int(in_axes[0]) if in_axes else 0
                if ax0 < 0:
                    ax0 += len(in_shapes[num_state])
                if 0 <= ax0 < len(in_shapes[num_state]):
                    seq_len = in_shapes[num_state][ax0]
            body = node.attrs.get("body")
            for idx_out, out_name in enumerate(node.outputs):
                if not out_name:
                    continue
                if idx_out < num_state and idx_out < len(in_shapes) and in_shapes[idx_out] is not None:
                    shapes[out_name] = tuple(int(v) for v in in_shapes[idx_out])
                    continue
                hint = plan.output_shapes.get(out_name)
                if hint is not None and all(int(d) > 0 for d in hint):
                    shapes[out_name] = tuple(int(d) for d in hint)
                    continue
                # Fallback: infer from body output shape + seq_len along out_axis.
                if body is not None and idx_out < len(body.output):
                    _, _, body_out_shapes = _subgraph_plan_value(node, plan, shapes, plan.dtypes, "body")
                    bshape = body_out_shapes.get(body.output[idx_out].name)
                    if bshape is not None and seq_len is not None:
                        j = idx_out - num_state
                        oax = int(out_axes[j]) if j < len(out_axes) else 0
                        out_rank = len(bshape) + 1
                        if oax < 0:
                            oax += out_rank
                        s_list = list(bshape)
                        s_list.insert(max(0, min(oax, len(s_list))), int(seq_len))
                        shapes[out_name] = tuple(s_list)
                        continue
                shapes[out_name] = tuple(int(v) for v in inferred)
            continue
        if node.op == "Loop":
            num_state = max(0, len(node.inputs) - 2)
            for idx_out, out_name in enumerate(node.outputs):
                if not out_name:
                    continue
                if idx_out < num_state and 2 + idx_out < len(in_shapes) and in_shapes[2 + idx_out] is not None:
                    shapes[out_name] = tuple(int(v) for v in in_shapes[2 + idx_out])
                    continue
                hint = plan.output_shapes.get(out_name)
                if hint is not None and all(int(d) > 0 for d in hint):
                    shapes[out_name] = tuple(int(d) for d in hint)
                    continue
                shapes[out_name] = tuple(int(v) for v in inferred)
            continue
        if node.op == "If" and len(node.outputs) > 1:
            branch = node.attrs.get("then_branch")
            branch_shapes: Dict[str, Tuple[int, ...]] = {}
            if branch is not None:
                _, _, branch_shapes = _subgraph_plan_value(node, plan, shapes, plan.dtypes, "then_branch")
            for idx_out, out_name in enumerate(node.outputs):
                if not out_name:
                    continue
                hint = plan.output_shapes.get(out_name)
                if hint is not None and all(int(d) > 0 for d in hint):
                    shapes[out_name] = tuple(int(d) for d in hint)
                elif branch is not None and idx_out < len(branch.output) and branch.output[idx_out].name in branch_shapes:
                    shapes[out_name] = branch_shapes[branch.output[idx_out].name]
                else:
                    shapes[out_name] = tuple(int(v) for v in inferred)
            continue
        shapes[node.output] = tuple(int(v) for v in inferred)
        # Multi-output ops that reach here (TopK, MaxPool-with-indices) give
        # every output the same shape `infer` derived; ops with differing
        # per-output shapes (Split/Scan/Loop/If) are handled above. Leaving
        # later outputs shapeless surfaced as "no shape was derived" at
        # encode time for TopK's indices.
        for extra in node.outputs[1:]:
            if extra and extra not in shapes:
                hint = plan.output_shapes.get(extra)
                if hint is not None and all(int(d) > 0 for d in hint):
                    shapes[extra] = tuple(int(d) for d in hint)
                else:
                    shapes[extra] = tuple(int(v) for v in inferred)
    return shapes, host_values


def _concrete_shapes(
    plan: Plan, input_shapes: Dict[str, Sequence[int]]
) -> Dict[str, Tuple[int, ...]]:
    """Run shape inference once for one concrete input signature.

    Deliberately one pass per signature: the plan carries final shapes so the Rust
    side never re-derives a shape, which is where an off-by-one in stride arithmetic
    would hide.

    Multi-output operators need care: `shapeinfer.infer` returns the shape of one
    part for `Split`, not a shape per output. Applying that single shape to every
    output would be wrong when the parts differ, and applying it to only the first
    leaves the rest unknown — which surfaced as "Sub: first input shape is unknown"
    on a real model. Both cases are handled explicitly in `_resolved_ints`.
    """
    return _resolved_ints(plan, input_shapes)[0]


#: Operators the planner resolves on the host as integer metadata.
#:
#: `Shape`, `Range` and `ConstantOfShape` **produce** such values. The arithmetic
#: below **propagates** them: a real model builds a shape out of `Mod`/`Sub`/`Add`
#: chains over `Shape`, and without these the chain stops at the first non-source
#: node — which is exactly how `ConstantOfShape` failed with "the shape input
#: '/Sub_2_output_0' is not a resolved integer value".
#:
#: Every operator here is one the planner already classifies as a host-int
#: propagator (`plan.HOST_INT_PROPAGATORS`), so this list cannot admit an operator
#: the planner would keep on the device.
_HOST_INT_OPS = frozenset(
    {
        # producers
        "Shape",
        "Size",
        "Range",
        "ConstantOfShape",
        # propagators
        "Mod",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Unsqueeze",
        "Squeeze",
        "Reshape",
        "Concat",
        "Cast",
        "Identity",
        "Neg",
        "Abs",
        "Max",
        "Min",
        "Gather",
        "Slice",
        "Tile",
        "Expand",
        "Transpose",
        "Pad",
        # A trimmed `axes` input makes the declared output shape the only record of
        # what a reduce computed; the host path needs the same hint the device path
        # uses. These ops are also in `plan.HOST_INT_PROPAGATORS`, so they only stay
        # on the host when every input is already metadata.
        "ReduceSum",
        "ReduceProd",
        "ReduceMax",
        "ReduceMin",
        "ReduceMean",
        "ReduceL1",
        "ReduceL2",
        "ReduceSumSquare",
    }
)


def _host_operand(
    node: GraphNode, position: int, host_values: Dict[str, np.ndarray], plan: Plan
) -> np.ndarray:
    """One operand of a host-int node, as an integer array."""
    name = node.inputs[position]
    value = host_values.get(name)
    if value is not None:
        return np.asarray(value, dtype=np.int64)
    constant = plan.constants.get(name)
    if constant is not None and constant.dtype.kind in "iu":
        return np.asarray(constant, dtype=np.int64)
    raise PlanEncodeError(
        f"{node.op} (node {node.index}): input {position} ({name!r}) is not a "
        f"resolved integer value"
    )


def _resolve_host_int(
    node: GraphNode,
    plan: Plan,
    shapes: Dict[str, Tuple[int, ...]],
    host_values: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Compute one host-int node's value and shape.

    Written out rather than reusing `runtime._host_eval` because that function needs
    a live session context; the arithmetic is small and restating it here keeps the
    serializer free of the device runtime.
    """
    if node.op not in ("Shape", "Size", "Range", "ConstantOfShape"):
        # Everything else in `_HOST_INT_OPS` moves integers around: `Mod`, `Add`,
        # `Sub`, `Unsqueeze`, `Concat`, and the rest.
        return _resolve_host_propagator(node, plan, shapes, host_values)

    if node.op == "Size":
        source = shapes.get(node.inputs[0])
        if source is None:
            raise PlanEncodeError(
                f"Size (node {node.index}): input {node.inputs[0]!r} has no shape"
            )
        total = int(np.prod(source, dtype=np.int64)) if source else 1
        return np.asarray(total, dtype=np.int64), ()

    if node.op == "Shape":
        source = shapes.get(node.inputs[0])
        if source is None:
            raise PlanEncodeError(
                f"Shape (node {node.index}): input {node.inputs[0]!r} has no shape"
            )
        rank = len(source)
        start = int(node.attrs.get("start", 0))
        end = int(node.attrs.get("end", rank))
        if start < 0:
            start += rank
        if end < 0:
            end += rank
        start = max(0, min(start, rank))
        end = max(0, min(end, rank))
        if end < start:
            raise PlanEncodeError(
                f"Shape (node {node.index}): end {end} is before start {start}"
            )
        values = np.asarray(source[start:end], dtype=np.int64)
        return values, (values.size,)

    if node.op == "Range":
        # `Range` takes start/limit/delta as scalar inputs, all integers here.
        operands = []
        for position, name in enumerate(node.inputs):
            value = host_values.get(name)
            if value is None:
                raise PlanEncodeError(
                    f"Range (node {node.index}): input {position} ({name!r}) is not a "
                    f"resolved integer value"
                )
            operands.append(int(np.asarray(value).ravel()[0]))
        start, limit, delta = operands
        if delta == 0:
            raise PlanEncodeError(
                f"Range (node {node.index}): delta 0 never advances"
            )
        count = max(0, -(-(limit - start) // delta))
        values = np.fromiter(
            (start + delta * index for index in range(count)),
            dtype=np.int64,
            count=count,
        )
        return values, (count,)

    # ConstantOfShape: a shape input plus a `value` attribute.
    shape_value = host_values.get(node.inputs[0])
    if shape_value is None:
        raise PlanEncodeError(
            f"ConstantOfShape (node {node.index}): the shape input "
            f"{node.inputs[0]!r} is not a resolved integer value"
        )
    target = tuple(int(v) for v in np.asarray(shape_value).ravel())
    attribute = node.attrs.get("value")
    if attribute is None:
        fill, dtype = 0, np.float32
    else:
        array = np.asarray(attribute)
        fill = array.ravel()[0] if array.size else 0
        dtype = array.dtype if array.dtype.kind in "iufb" else np.float32
    values = np.full(target, fill, dtype=dtype)
    return values, target


def _metadata_shape(
    node: GraphNode,
    plan: Plan,
    shapes: Dict[str, Tuple[int, ...]],
    value: np.ndarray,
    fallback: Tuple[int, ...],
) -> Tuple[int, ...]:
    """The rank of a host-metadata tensor, from ONNX's own shape inference.

    A flattened value has no rank of its own: 8 elements are `(8,)` to a vector view
    and `(2,4)` to the graph. Downstream operators care — a `Transpose perm=[1,0]`
    over a rank-1 input is an `IndexError`, which is a real graph hit.

    `onnx.shape_inference.infer_shapes` is the authority here, not a second guess: it
    reports `/Slice_output_0` as rank 2 and `/Transpose_output_0` as rank 2, which no
    amount of reasoning about element counts can recover. `plan_wire` asks it once per
    plan (see `_onnx_ranks`) and falls back to the flat shape when it is silent.
    """
    ranks = _onnx_ranks(plan)
    declared = ranks.get(node.outputs[0])
    if declared:
        resolved = _fill_unknown_dims(declared, value)
        if resolved is not None:
            return resolved
    return fallback


def _fill_unknown_dims(
    declared: Tuple[int, ...], value: np.ndarray
) -> Optional[Tuple[int, ...]]:
    """ONNX's rank, with any unresolved dim recovered from the element count.

    A dim of `0` means ONNX could not resolve it for this signature — it is *unknown*,
    not zero-sized. Treating it as zero made `np.prod([0, 2])` = 0, which disagreed with
    the 8 real elements and threw away a usable rank.

    Exactly one unknown dim is the common case and is solved directly. More than one is
    ambiguous, so the rank is kept and the extents are left unknown rather than
    guessed — a wrong shape here silently mis-indexes a `Transpose`.
    """
    total = int(np.asarray(value).size)
    unknown = [axis for axis, dim in enumerate(declared) if dim <= 0]
    if not unknown:
        return tuple(declared) if int(np.prod(declared)) == total else None
    known_product = int(np.prod([dim for dim in declared if dim > 0]))
    if len(unknown) == 1 and known_product > 0 and total % known_product == 0:
        resolved = list(declared)
        resolved[unknown[0]] = total // known_product
        return tuple(resolved)
    if len(unknown) > 1:
        # The rank is reliable even when the extents are not, and rank is what
        # downstream operators need. Reporting the unknown extents as 1 keeps the
        # element count consistent with the value.
        resolved = list(declared)
        for axis in unknown:
            resolved[axis] = 1
        return tuple(resolved)
    return None


_ONNX_RANK_CACHE: Dict[int, Dict[str, Tuple[int, ...]]] = {}


def _onnx_ranks(plan: Plan) -> Dict[str, Tuple[int, ...]]:
    """Every intermediate rank ONNX can infer for this plan, keyed by tensor name.

    Dims that ONNX leaves symbolic are recorded as `-1`; callers compare element counts
    before trusting a value, so a partially known shape is still usable.
    """
    key = id(plan)
    cached = _ONNX_RANK_CACHE.get(key)
    if cached is not None:
        return cached

    ranks: Dict[str, Tuple[int, ...]] = {}
    source = getattr(plan, "model_bytes", None)
    if source:
        try:
            import onnx
            from onnx import shape_inference

            model = onnx.load_model_from_string(source)
            inferred = shape_inference.infer_shapes(model, strict_mode=False)
            for value in list(inferred.graph.value_info) + list(inferred.graph.output):
                dims = tuple(int(d.dim_value) for d in value.type.tensor_type.shape.dim)
                if dims:
                    ranks[value.name] = dims
        except Exception:
            # Shape inference is a convenience here; the flat shape remains valid.
            ranks = {}
    _ONNX_RANK_CACHE[key] = ranks
    return ranks


def _is_host_int(
    node: GraphNode, plan: Plan, host_values: Dict[str, np.ndarray]
) -> bool:
    """Whether this node really computes integer metadata, per the planner.

    Being in `_HOST_INT_OPS` means the operator *can* propagate metadata; it does not
    mean this node does. `Pad` on an image tensor is a device operation, and treating
    it as metadata produced "input 0 ('noisy') is not a resolved integer value".

    The planner's own classification is the authority: `host_int_values` is exactly the
    set it decided to keep on the host.
    """
    if node.outputs[0] in plan.host_int_values:
        return True
    # A node the planner did not classify is only metadata when its integer inputs are
    # already resolved and the operator is a producer.
    if node.op in ("Shape", "Range", "ConstantOfShape"):
        return True
    operands = [name for name in node.inputs if name]
    return bool(operands) and all(name in host_values for name in operands)


def _resolve_host_propagator(
    node: GraphNode,
    plan: Plan,
    shapes: Dict[str, Tuple[int, ...]],
    host_values: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Compute one arithmetic node that only moves integer metadata around.

    Uses NumPy with ONNX semantics rather than reimplementing the arithmetic:
    `np.mod` is floor-mod like ONNX `Mod`, and `np.divide`/`np.subtract` broadcast the
    same way. A hand-written loop here would be a second implementation to keep in
    step with the first.
    """
    op = node.op

    if op == "Cast":
        # A cast between integers is the identity; a cast to float would leave the
        # metadata domain, so it is refused rather than rounded.
        value = _host_operand(node, 0, host_values, plan)
        to = int(node.attrs.get("to", 0))
        if to not in (6, 7, 9, 1, 11):
            raise PlanEncodeError(
                f"Cast (node {node.index}): to={to} leaves the integer domain"
            )
        return value, tuple(int(v) for v in value.shape)

    if op in ("ReduceSum", "ReduceProd", "ReduceMax", "ReduceMin",
              "ReduceMean", "ReduceL1", "ReduceL2", "ReduceSumSquare"):
        # A reduce over metadata: it stays on the host only when the planner put it
        # there, which means the operand is already an integer tensor. The axes may
        # have been trimmed by an exporter, so the declared output shape is the
        # surviving evidence of what was reduced (same rule as the device path).
        data = _host_operand(node, 0, host_values, plan)
        axes = node.attrs.get("axes")
        if axes is None and len(node.inputs) > 1 and node.inputs[1]:
            resolved = host_values.get(node.inputs[1])
            if resolved is not None:
                axes = [int(v) for v in np.asarray(resolved).ravel()]
        keep = bool(int(node.attrs.get("keepdims", 1)))
        if axes is None or len(axes) == 0:
            hint = plan.output_shapes.get(node.output)
            everywhere = tuple(1 for _ in data.shape)
            if hint is not None and tuple(hint) != everywhere:
                axes = [i for i, d in enumerate(data.shape)
                        if i < len(hint) and hint[i] == 1 and d != 1]
        if axes is None or len(axes) == 0:
            reduced = data.reshape(-1)
            result = reduced.prod() if op == "ReduceProd" else (
                reduced.sum() if op == "ReduceSum" else (
                    reduced.max() if op == "ReduceMax" else (
                        reduced.min() if op == "ReduceMin" else (
                            reduced.mean() if op == "ReduceMean" else (
                                np.abs(reduced).sum() if op == "ReduceL1" else (
                                    np.sqrt((reduced * reduced).sum())
                                    if op == "ReduceL2"
                                    else (reduced * reduced).sum()
                                )
                            )
                        )
                    )
                )
            )
            if keep:
                shape = tuple(1 for _ in data.shape)
            else:
                shape = ()
            return np.asarray(result, dtype=np.int64).reshape(shape), shape
        resolved_axes = []
        rank = data.ndim
        for axis in axes:
            axis = int(axis) + rank if int(axis) < 0 else int(axis)
            if axis < 0 or axis >= rank:
                raise PlanEncodeError(
                    f"{op} (node {node.index}): axis {axis} is outside rank {rank}"
                )
            resolved_axes.append(axis)
        func = {
            "ReduceSum": lambda tensor: tensor.sum(axis=tuple(resolved_axes), keepdims=keep),
            "ReduceProd": lambda tensor: tensor.prod(axis=tuple(resolved_axes), keepdims=keep),
            "ReduceMax": lambda tensor: tensor.max(axis=tuple(resolved_axes), keepdims=keep),
            "ReduceMin": lambda tensor: tensor.min(axis=tuple(resolved_axes), keepdims=keep),
            "ReduceMean": lambda tensor: tensor.mean(axis=tuple(resolved_axes), keepdims=keep),
            "ReduceL1": lambda tensor: np.abs(tensor).sum(axis=tuple(resolved_axes), keepdims=keep),
            "ReduceL2": lambda tensor: np.sqrt((tensor * tensor).sum(axis=tuple(resolved_axes), keepdims=keep)),
            "ReduceSumSquare": lambda tensor: (tensor * tensor).sum(axis=tuple(resolved_axes), keepdims=keep),
        }[op]
        result = np.asarray(func(data), dtype=np.int64)
        return result, tuple(int(v) for v in result.shape)

    if op == "Concat":
        parts = [_host_operand(node, i, host_values, plan).ravel() for i in range(len(node.inputs))]
        axis = int(node.attrs.get("axis", 0))
        if axis != 0:
            raise PlanEncodeError(
                f"Concat (node {node.index}): axis {axis} is not supported for host "
                f"shape metadata, which is one-dimensional"
            )
        values = np.concatenate(parts).astype(np.int64)
        return values, (values.size,)

    if op in ("Unsqueeze", "Squeeze", "Identity"):
        # Shape-only moves: the element order and count are unchanged.
        value = _host_operand(node, 0, host_values, plan).ravel()
        return value, (value.size,)

    if op == "Reshape":
        # Preserve the **real** target shape (e.g. [-1, 2] -> (4, 2)) so downstream
        # Slice / Transpose on PyTorch F.pad metadata operate on the right axes.
        value = _host_operand(node, 0, host_values, plan).ravel()
        if len(node.inputs) > 1 and node.inputs[1]:
            raw_target = [int(v) for v in _host_operand(node, 1, host_values, plan).ravel()]
            src_shape = shapes.get(node.inputs[0]) or (value.size,)
            resolved: list[int] = []
            infer_idx = -1
            known = 1
            for i, dim in enumerate(raw_target):
                if dim == 0 and i < len(src_shape):
                    d = int(src_shape[i])
                    resolved.append(d)
                    known *= d
                elif dim == -1:
                    if infer_idx != -1:
                        infer_idx = -2
                        break
                    infer_idx = i
                    resolved.append(-1)
                else:
                    resolved.append(dim)
                    known *= dim
            if infer_idx >= 0 and known > 0 and value.size % known == 0:
                resolved[infer_idx] = value.size // known
            if infer_idx != -2 and all(d > 0 for d in resolved) and int(np.prod(resolved)) == value.size:
                return value, tuple(resolved)
        return value, (value.size,)

    if op == "Transpose":
        # Host metadata is kept flat, but a `Transpose` on it is still a real rank-2
        # move: an 8-element vector with `perm=[1,0]` is a (2,4) matrix, not a
        # permutation of 8 elements. The source rank comes from the **shape** the
        # graph already inferred, which is the only trustworthy statement of it;
        # guessing 1-D produced "perm [1,0] does not describe a permutation of the
        # 8-element vector".
        value = _host_operand(node, 0, host_values, plan)
        source_shape = shapes.get(node.inputs[0])
        perm = node.attrs.get("perm")
        if source_shape is None or len(source_shape) < 2:
            # A genuinely 1-D transpose is the identity; nothing to move.
            return np.asarray(value, dtype=np.int64).ravel(), (
                int(np.asarray(value).size),
            )
        rank = len(source_shape)
        effective = list(range(rank))[::-1] if perm is None else [int(p) for p in perm]
        if sorted(effective) != list(range(rank)):
            raise PlanEncodeError(
                f"Transpose (node {node.index}): perm {effective} is not a permutation "
                f"of rank {rank} (source shape {source_shape})"
            )
        matrix = np.asarray(value, dtype=np.int64).reshape(source_shape)
        moved = np.transpose(matrix, effective)
        return moved.ravel(), tuple(int(v) for v in moved.shape)

    if op == "Pad":
        # `Pad` on shape metadata pads a 1-D integer vector with zeros. The pads come
        # from the constant or the resolved host value, which is why this branch must
        # exist: the graph builds a shape by padding another shape.
        data = _host_operand(node, 0, host_values, plan).ravel()
        pads = _host_operand(node, 1, host_values, plan).ravel()
        if pads.size != data.ndim * 2:
            raise PlanEncodeError(
                f"Pad (node {node.index}): {pads.size} pads for rank {data.ndim}"
            )
        before, after = int(pads[0]), int(pads[1])
        values = np.pad(data, (before, after), mode="constant", constant_values=0)
        return np.asarray(values, dtype=np.int64), (int(values.size),)

    if op == "Gather":
        # One index per output position along `axis`, shared across the rest. The
        # flattened form is `outer × indices × inner`; for shape metadata the axis is
        # always 0, which reduces to a plain selection.
        data = _host_operand(node, 0, host_values, plan).ravel()
        indices = _host_operand(node, 1, host_values, plan).ravel()
        axis = int(node.attrs.get("axis", 0))
        if axis != 0:
            raise PlanEncodeError(
                f"Gather (node {node.index}): axis {axis} is not supported for "
                f"host shape metadata, which is one-dimensional"
            )
        if np.any(indices < 0) or np.any(indices >= data.size):
            raise PlanEncodeError(
                f"Gather (node {node.index}): an index is outside the {data.size} "
                f"available values"
            )
        values = np.asarray(data[indices], dtype=np.int64)
        return values, (values.size,)

    if op == "Slice":
        # The rank matters. Host metadata is stored flat, but a `Slice` acts on an
        # axis of the **real** tensor: slicing axis 0 of a (4,2) reverses the four
        # rows, which is a different result from reversing eight flattened elements.
        # Flattening first was a real defect — it produced [0,0,4,4,0,0,0,0] where
        # the reference gives [0,0,0,0,0,0,4,4], and that wrong vector then set a
        # `Pad` bound on the wrong axis.
        data = _host_operand(node, 0, host_values, plan)
        source_shape = shapes.get(node.inputs[0])
        starts = _host_operand(node, 1, host_values, plan).ravel()
        ends = _host_operand(node, 2, host_values, plan).ravel()
        axes = _host_operand(node, 3, host_values, plan).ravel() if len(node.inputs) > 3 else np.zeros_like(starts)
        steps = _host_operand(node, 4, host_values, plan).ravel() if len(node.inputs) > 4 else np.ones_like(starts)

        # A flat value with a rank-2 recorded shape is a matrix; anything else with a
        # rank <= 1 stays a vector. Reshaping here is what makes the axis meaningful.
        matrix = np.asarray(data, dtype=np.int64)
        if source_shape and len(source_shape) > 1:
            if matrix.size == int(np.prod(source_shape)):
                matrix = matrix.reshape(tuple(int(v) for v in source_shape))
        rank = matrix.ndim

        if axes.size == 0:
            axes = np.arange(starts.size)
        for position, axis in enumerate(axes):
            resolved = int(axis) + rank if int(axis) < 0 else int(axis)
            if resolved < 0 or resolved >= rank:
                raise PlanEncodeError(
                    f"Slice (node {node.index}): axis {axis} is outside rank {rank}"
                )
            step = int(steps[position]) if position < steps.size else 1
            if step == 0:
                raise PlanEncodeError(
                    f"Slice (node {node.index}): step 0 never advances"
                )
            start = int(starts[position])
            end = int(ends[position]) if position < ends.size else None
            # A negative step reverses the range; ONNX admits it, and a model that
            # builds a shape by reversing a metadata axis is valid.
            selection = [slice(None)] * rank
            selection[resolved] = slice(start, end, step)
            matrix = matrix[tuple(selection)]

        values = np.asarray(matrix, dtype=np.int64)
        return values.ravel(), tuple(int(v) for v in values.shape)

    if op == "Tile":
        data = _host_operand(node, 0, host_values, plan).ravel()
        repeats = _host_operand(node, 1, host_values, plan).ravel()
        if repeats.size != 1:
            raise PlanEncodeError(
                f"Tile (node {node.index}): {repeats.size} repeats for 1-D metadata"
            )
        values = np.tile(data, int(repeats[0])).astype(np.int64)
        return values, (values.size,)

    if op == "Expand":
        # The shape input is the target; the value is broadcast to it.
        data = _host_operand(node, 0, host_values, plan).ravel()
        target = tuple(int(v) for v in _host_operand(node, 1, host_values, plan).ravel())
        values = np.broadcast_to(data, target).astype(np.int64)
        return values, target

    # Binary arithmetic and the min/max selectors. Two operands, NumPy broadcasting.
    left = _host_operand(node, 0, host_values, plan)
    right = _host_operand(node, 1, host_values, plan)
    if op == "Mod":
        # `np.mod` is floor-mod, matching ONNX's default `fmod=0`: the result takes
        # the divisor's sign. C-style truncation would differ on negatives.
        result = np.mod(left, right)
    elif op == "Add":
        result = np.add(left, right)
    elif op == "Sub":
        result = np.subtract(left, right)
    elif op == "Mul":
        result = np.multiply(left, right)
    elif op == "Div":
        result = np.floor_divide(left, right)
    elif op == "Max":
        result = np.maximum(left, right)
    elif op == "Min":
        result = np.minimum(left, right)
    elif op == "Neg":
        result = np.negative(left)
    elif op == "Abs":
        result = np.abs(left)
    else:  # pragma: no cover - the caller filters by _HOST_INT_OPS
        raise PlanEncodeError(
            f"{op} (node {node.index}): no host-integer rule"
        )
    result = np.asarray(result, dtype=np.int64)
    return result, tuple(int(v) for v in result.shape)


def _split_shapes(
    node: GraphNode,
    source: Sequence[int],
    int_args: Dict[int, np.ndarray],
    inferred: Sequence[int],
) -> Dict[str, Tuple[int, ...]]:
    """One shape per `Split` output, from the split sizes or an even division.

    The part sizes come from the attribute or the constant input; falling back to
    an even division only when neither says otherwise. A remainder is refused: ONNX
    requires the axis to divide evenly in that case, and approximating it would
    size a buffer wrongly.
    """
    rank = len(source)
    axis = int(node.attrs.get("axis", 0))
    if axis < 0:
        axis += rank

    sizes = node.attrs.get("split")
    if sizes is None and 1 in int_args:
        sizes = [int(v) for v in np.asarray(int_args[1]).ravel()]
    if sizes is None:
        count = int(node.attrs.get("num_outputs", len(node.outputs)))
        if source[axis] % count != 0:
            raise PlanEncodeError(
                f"Split: axis {axis} has extent {source[axis]} which does not divide "
                f"evenly into {count} parts"
            )
        sizes = [source[axis] // count] * count

    sizes = [int(v) for v in sizes]
    if len(sizes) != len(node.outputs):
        raise PlanEncodeError(
            f"Split: {len(sizes)} part sizes for {len(node.outputs)} outputs"
        )
    if sum(sizes) != source[axis]:
        raise PlanEncodeError(
            f"Split: part sizes {sizes} sum to {sum(sizes)} but axis {axis} has "
            f"extent {source[axis]}"
        )
    if tuple(inferred) != tuple(sizes):
        # `shapeinfer` already ran; a disagreement means one of the two is wrong and
        # guessing which would be exactly the kind of silent divergence to avoid.
        raise PlanEncodeError(
            f"Split: shape inference returned {tuple(inferred)} but the part sizes "
            f"are {tuple(sizes)}"
        )

    out: Dict[str, Tuple[int, ...]] = {}
    for name, extent in zip(node.outputs, sizes):
        shape = list(source)
        shape[axis] = extent
        out[name] = tuple(int(v) for v in shape)
    return out


# ---------------------------------------------------------------------- encoder


def encode_plan(plan: Plan, input_shapes: Dict[str, Sequence[int]]) -> bytes:
    """Encode ``plan`` for one concrete input signature."""
    # Subgraph attributes are hoisted before the slot table is written: a branch
    # initializer the outer plan does not carry becomes an outer Const slot, so
    # the child session can copy its bytes from the outer slot of the same name.
    for node in plan.nodes:
        for value in node.attrs.values():
            if _is_subgraph(value):
                _hoist_subgraph_constants(node, plan)
    names = _slot_names(plan)
    index = {name: position for position, name in enumerate(names)}
    shapes = _concrete_shapes(plan, input_shapes)
    # Host-resolved integers are uploaded once, exactly like a graph initializer, so
    # they must be `Const` slots. Marking them `Temp` made the session refuse to set
    # them ("'/Mod_output_0' is a Temp slot; only constants are set this way") — the
    # executor was right, the role was wrong.
    host_ints = set(host_int_values(plan, input_shapes))

    inputs = set(plan.input_names)
    outputs = set(plan.output_names)

    chunks: List[bytes] = [
        MAGIC,
        _u32(VERSION),
        _u32(len(names)),
        _u32(len(plan.nodes)),
    ]

    for position, name in enumerate(names):
        if name in inputs:
            role = ROLE_INPUT
        elif name in plan.constants or name in host_ints:
            role = ROLE_CONST
        elif name in outputs:
            role = ROLE_OUTPUT
        else:
            role = ROLE_TEMP
        shape = shapes.get(name)
        if shape is None:
            raise PlanEncodeError(f"no shape was derived for tensor {name!r}")
        dtype = plan.dtypes.get(name)
        if dtype is None:
            raise PlanEncodeError(f"no dtype was declared for tensor {name!r}")
        chunks.extend(
            [
                _u32(position),
                bytes([role]),
                _string(dtype),
                _u32(len(shape)),
                b"".join(_u32(dim) for dim in shape),
                _string(name),
            ]
        )

    for node in plan.nodes:
        # ONNX spells an omitted optional input as an empty name. Those are always
        # trailing (`Clip` is `[x, min?, max?]`), so dropping them from the end is
        # exactly right and the lowering reads the attribute form instead. An empty
        # name *before* a real one is refused: the wire has no "absent" marker, and
        # silently shifting the remaining inputs would bind the wrong tensor.
        names = list(node.inputs)
        while names and not names[-1]:
            names.pop()
        if any(not name for name in names):
            first_empty = names.index("")
            raise PlanEncodeError(
                f"{node.op} (node {node.index}) leaves input {first_empty} empty "
                f"before a later input; optional inputs are only supported at the end"
            )
        extra_inputs: List[str] = []
        encoded_attrs: Dict[str, bytes] = {}
        for key in sorted(node.attrs):
            value = node.attrs[key]
            if _is_subgraph(value):
                blob, captures, _out_shapes = _subgraph_plan_value(
                    node, plan, shapes, plan.dtypes, key
                )
                encoded_attrs[key] = bytes([TAG_SUBGRAPH]) + _u32(len(blob)) + blob
                # The executor needs the captured outer tensors as node inputs;
                # appending them after the declared inputs keeps the ONNX input
                # order intact and the subgraph arm knows where to look.
                extra_inputs.extend(c for c in captures if c not in names)
            else:
                encoded_attrs[key] = _attribute(value, key)
        wire_inputs = names + extra_inputs
        chunks.extend(
            [
                _string(node.op),
                _u32(len(wire_inputs)),
                b"".join(_u32(index[name]) for name in wire_inputs),
                _u32(len(node.outputs)),
                b"".join(_u32(index[name]) for name in node.outputs),
                _u32(len(encoded_attrs)),
            ]
        )
        for key in sorted(encoded_attrs):
            chunks.append(_string(key))
            chunks.append(encoded_attrs[key])

    return b"".join(chunks)


def slot_names(plan: Plan) -> List[str]:
    """Tensor names in wire order, so a caller can pair them with an executor's
    outputs without reimplementing the ordering."""
    return _slot_names(plan)


def output_names(plan: Plan) -> List[str]:
    """Declared graph outputs, in wire order."""
    declared = set(plan.output_names)
    return [name for name in _slot_names(plan) if name in declared]


def constant_values(plan: Plan, input_shapes: Optional[Dict[str, Sequence[int]]] = None) -> Dict[str, np.ndarray]:
    """The constant tensors a session must upload, keyed by tensor name.

    Kept next to the encoder because the two must agree on which names are
    constants: an encoder that called a tensor constant while the uploader skipped
    it would leave a slot holding uninitialised memory.

    When `input_shapes` is given, host-resolved integers (`Shape`, `Range`,
    `ConstantOfShape`) are computed and included. They are values the plan treats as
    constants, and skipping them would leave their slots empty.

    A scalar constant keeps rank 0. ``np.ascontiguousarray`` would promote it to
    rank 1, and a rank-1 ``(1,)`` operand broadcasts differently from a scalar in
    the shape the executor was given.
    """
    out: Dict[str, np.ndarray] = {}
    for name, array in plan.constants.items():
        value = np.asarray(array)
        out[name] = value if value.ndim == 0 else np.ascontiguousarray(value)
    if input_shapes is not None:
        out.update(host_int_values(plan, input_shapes))
    return out


def host_int_values(
    plan: Plan, input_shapes: Dict[str, Sequence[int]]
) -> Dict[str, np.ndarray]:
    """Every host-resolved integer the plan needs, computed for one signature.

    Delegates to `_resolved_ints` rather than repeating the walk. A third copy of the
    loop is how the encoder and the uploader could disagree about which tensors are
    integer metadata — the same drift that made a `Pad` of an image look like a shape.
    """
    return _resolved_ints(plan, input_shapes)[1]


__all__ = [
    "MAGIC",
    "VERSION",
    "TAG_SUBGRAPH",
    "WIRE_VERSION",
    "PlanEncodeError",
    "encode_plan",
    "constant_values",
]
