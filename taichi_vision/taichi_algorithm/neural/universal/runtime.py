"""Native ONNX execution on top of the compiled universal kernel pool.

``UniversalSession`` loads one ``neural_{backend}.tcm`` artifact (a pool of
pre-compiled kernels, not a per-model graph) and executes an arbitrary admitted
ONNX model by dispatching pool kernels step by step.

Design rules that keep the runtime honest:

* **Fail-closed.** Every operator must have a lowering in :data:`LOWER`.
  An unknown operator or a missing lowering raises
  :class:`UnsupportedStepError`/``UnsupportedONNXOperatorError``; nothing is
  ever skipped silently.
* **Shapes are runtime state.** Nothing about tensor extents is baked at
  construction. The same session can run several input sizes.
* **Shape metadata lives on the host.** ``Shape``/``Range``/``Reshape``
  targets and the integer chains built on them are evaluated with NumPy;
  only data-plane tensors touch the device.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

#: Ceiling for the reuse arena, in bytes. Two slots per (size, dtype) is plenty to
#: reuse buffers between nodes; an unbounded arena held 2.38 GiB per run measured with
#: tracemalloc (aot_dispatch.py:229), against ONNX Runtime's 1.04 GB for the model.
_ARENA_CAP_BYTES = 512 * 1024 * 1024

import numpy as np

from . import native_i64, shapeinfer
from .errors import UnsupportedONNXOperatorError, UnsupportedStepError
from .fusions import (
    BINARY_CODES as _BINARY_CODES,
    UNARY_CODES as _UNARY_CODES,
    build_fusion_plan,
    run_fused_dispatch,
)
from .plan import GraphNode, Plan
from .dtypes import F32, I32, I64, I8, U8, NUMPY_DTYPE, broadcast_strides, normalize_axis, pad_to, product

def _resolve_output(source, dst=None):
    """True when the result should stay resident (device-owned)."""
    from taichi.aot_engine import is_resident

    if dst is not None and is_resident(dst):
        return True
    if isinstance(source, dict):
        return any(is_resident(value) for value in source.values())
    if isinstance(source, (list, tuple)):
        return any(is_resident(value) for value in source)
    return is_resident(source)



Shape = Tuple[int, ...]
_MAX_RANGE_ELEMENTS = np.iinfo(np.int32).max
DEFAULT_POOL_DIR = Path("pixel_refine_desktop/ui/data/aot_assets/neural")
#: Archived spelling of the pool directory constant.
DEFAULT_AOT_NEURAL_DIR = DEFAULT_POOL_DIR
BACKEND_SUBDIRS = {"cuda": "nvidia", "vulkan": "vulkan", "opengl": "opengl", "cpu": "cpu"}


class _Ctx:
    """Mutable per-run state handed to every lowering."""

    def __init__(self, session: "UniversalSession"):
        self.session = session
        self.engine = session.engine
        self.module = session.module
        self.buffers: Dict[str, Any] = {}
        self.shapes: Dict[str, Shape] = {}
        self.host: Dict[str, np.ndarray] = {}
        # Per-run feed arrays. Integer feeds (Reduce axes, TopK k, Split
        # sizes) must be visible to const_arg so shape inference and host
        # lowerings resolve them from the actual values instead of falling
        # back to a guessed shape.
        self.feeds: Dict[str, np.ndarray] = {}
        self.dummy = session.dummy
        self.conv_activation_fusions: Dict[int, Tuple[int, str, int]] = {}
        self.fused_nodes: set = set()
        self.borrowed_outputs: bool = False
        # NU_PROFILE: lightweight overhead counters (off by default).
        import os as _os
        self.profile: bool = _os.environ.get("NU_PROFILE", "0") == "1"
        self.py_ns: int = 0
        self.rust_calls: int = 0
        self.pool_calls: int = 0
        self.host_copies: int = 0
        self.host_copy_bytes: int = 0

    def value(self, name: str) -> np.ndarray:
        if name in self.host:
            return self.host[name]
        if name in self.session.plan.constants:
            return self.session.plan.constants[name]
        raise UnsupportedStepError(f"value {name} is not available on the host")

    def has_value(self, name: str) -> bool:
        return name in self.host or name in self.session.plan.constants

    def const_arg(self, node: GraphNode, position: int) -> Optional[np.ndarray]:
        if position >= len(node.inputs):
            return None
        name = node.inputs[position]
        if not name or "__omitted_" in name:
            return None
        if name in self.host:
            return self.host[name]
        if name in self.feeds:
            return self.feeds[name]
        return self.session.plan.constants.get(name)

    def const_args(self, node: GraphNode) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for position, name in enumerate(node.inputs):
            if not name or "__omitted_" in name:
                continue
            if name in self.host:
                out[position] = self.host[name]
            elif name in self.feeds:
                out[position] = self.feeds[name]
            elif name in self.session.plan.constants:
                out[position] = self.session.plan.constants[name]
        return out

    def device(self, name: str):
        buf = self.buffers.get(name)
        if buf is None:
            value = np.asarray(self.value(name))
            shape = tuple(int(d) for d in value.shape)
            if name in self.session.plan.constants:
                buf = self.session.constant_buffer(name, value)
            elif name in self.host:
                # Host-evaluated metadata is immutable *within* a run but may
                # differ between runs, so it uses the per-run buffer cache with
                # read-only write skipping instead of the session-lifetime cache.
                buf = self.session.upload(
                    name, np.ascontiguousarray(value).reshape(-1), readonly=True
                )
            else:
                buf = self.session.upload(name, np.ascontiguousarray(value).reshape(-1))
            self.buffers[name] = buf
            self.shapes[name] = shape
        return buf

    def shape_of(self, name: str) -> Shape:
        shape = self.shapes.get(name)
        if shape is None:
            shape = tuple(int(d) for d in np.asarray(self.value(name)).shape)
            self.shapes[name] = shape
        return shape

    def dtype_of(self, name: str) -> str:
        """Declared dtype of a value, defaulting to f32 like the plan does."""
        return self.session.plan.dtypes.get(name, F32)

    def device_i32(self, name: str):
        """Device buffer holding ``name`` as int32.

        ONNX index tensors are int64. The pool kernels index with int32, so a
        value that is still on the host is narrowed here; a device-resident
        int64 index tensor is rejected rather than silently truncated.
        """
        key = f"{name}__i32"
        buf = self.buffers.get(key)
        if buf is not None:
            return buf
        current = self.buffers.get(name)
        if current is not None:
            if getattr(current, "dtype", None) == np.int32:
                return current
            raise UnsupportedStepError(
                f"{name} is a device-resident {self.session.plan.dtypes[name]} index tensor; "
                "index tensors must be resolvable on the host in this profile"
            )
        value = np.asarray(self.value(name)).astype(np.int64).ravel()
        if value.size and (value.min() < -(2 ** 31) or value.max() > 2 ** 31 - 1):
            raise UnsupportedStepError(f"index tensor {name} exceeds the int32 range")
        buf = self.session.upload(key, value.astype(np.int32))
        self.buffers[key] = buf
        return buf

    def infer_out(self, node: GraphNode, in_shapes: Sequence[Optional[Shape]]) -> Shape:
        out_hint = self.session.plan.output_shapes.get(node.output)
        return shapeinfer.infer(
            node.op,
            node.attrs,
            in_shapes,
            self.const_args(node),
            [self.session.plan.dtypes.get(n, F32) for n in node.inputs],
            out_hint=out_hint,
        )

    def alloc(self, name: str, shape: Shape, dtype: str = F32, *, borrowed: bool = False):
        # A borrowed run needs real device handles on its outputs, so the slot is
        # allocated through the device path. On a default run the same slot stays a
        # host array -- never both, or the readback contract becomes ambiguous.
        borrowed = bool(borrowed or (self.borrowed_outputs and name in self.session.plan.output_names))
        return self.session.alloc_slot(name, shape, dtype, self, borrowed=borrowed)

    def release_dead(self, graph_index: int) -> None:
        """Free every intermediate whose last consumer has just run.

        Without this the session kept one buffer per ONNX value for the whole run:
        peak working set on LightGlue was 8.7 GB against ONNX Runtime's 1.04 GB for the
        same input. `Plan.last_use` names the last reader of each value, so anything at
        or past this index is dead once the node has executed.

        The slot is returned to the arena keyed by (shape, dtype); the next tensor of
        that size reuses it instead of allocating. Reuse is what keeps the peak flat --
        allocating fresh per tensor was the 8.7 GB, and an *unbounded* arena was worse
        still (2.38 GiB per run, tracemalloc: aot_dispatch.py:229).
        """
        plan = self.session.plan
        if not plan.last_use:
            return
        # `plan.last_use` is fixed for the life of the plan, so an index keyed by the last
        # consumer turns this per-node scan from O(values) into O(dead-at-this-node). The
        # scan iterated all 400-odd entries for every node: 148k iterations per run of
        # rgb_denoise_v2_256, measured at ~450 ms of pure Python per run.
        index = self.session._last_use_index
        if index is None:
            index = {}
            for name, last in plan.last_use.items():
                index.setdefault(last, []).append(name)
            self.session._last_use_index = index
        live_ids: Optional[Dict[int, int]] = None
        for name in index.get(graph_index, ()):
            if name in self.session._kept_buffers or name in plan.output_names:
                continue
            # `last_use` counts direct reads. An alias target is read *through* the
            # aliasing node, and a fused node keeps reading the same buffer, so those
            # names stay pinned. Freeing one produced "graph buffer is no longer valid"
            # at /matcher/Mul_1.
            if name in plan.alias_nodes.values() or name in plan.constants:
                continue
            # Holder count of every registered name, taken BEFORE any pop: a buffer is
            # destroyed only when no other name still maps to it. Scanning
            # `self.buffers.values()` per released buffer cost 148k predicate calls per
            # run of the 256px denoiser; the counter answers the same question in O(1).
            if live_ids is None:
                live_ids = {}
                for value in self.buffers.values():
                    live_ids[id(value)] = live_ids.get(id(value), 0) + 1
            buf = self.buffers.pop(name, None)
            self.shapes.pop(name, None)
            self.session._nz.pop(name, None)
            if buf is None:
                continue
            base = id(buf)
            remaining = live_ids.get(base, 0) - 1
            if remaining > 0:
                live_ids[base] = remaining
                continue
            live_ids.pop(base, None)
            for key, value in list(self.session._run_buffer_cache.items()):
                if value is buf:
                    del self.session._run_buffer_cache[key]
            # Destroy the slot instead of pooling it. A per-shape arena is unbounded in
            # the number of distinct shapes (LightGlue alone has hundreds), so it held
            # 5.2 GiB after run 1 and 9.9 GiB after run 2 -- worse than no release at
            # all. Freeing outright keeps the peak at the largest live set, which is what
            # ONNX Runtime does between nodes.
            self.session._live = [b for b in self.session._live if b is not buf]
            self.session._forget_slot(buf)

    def alloc_temp(self, prefix: str, shape: Shape, dtype: str):
        """Allocate a scratch value under a name disjoint from every ONNX value."""
        plan = self.session.plan
        occupied = (set(plan.input_names) | set(plan.constants) | set(plan.producer)
                    | set(plan.output_names) | set(self.buffers) | set(self.shapes))
        name = prefix
        suffix = 0
        while name in occupied:
            suffix += 1
            name = f"{prefix}_{suffix}"
        return self.alloc(name, shape, dtype)

    def candidate_status(self):
        """Allocate and clear the CPU candidate's scalar error-status word."""
        if not self.session.int64_candidate:
            raise UnsupportedStepError("dynamic INT64 requires the isolated CPU candidate pool")
        status = self.alloc("__nu_i64_candidate_status", (1,), I32)
        self.module.run("nu_fill_i32", y=status, n=1, value=0)
        return status

    def check_candidate_status(self, status, operation: str):
        self.session._sync_if_device()
        code = int(np.asarray(status.to_numpy()).reshape(-1)[0])
        if code != 0:
            if operation == "Div":
                reason = "division by zero" if code & 1 else "signed INT64 division overflow"
            elif operation in ("Gather", "GatherElements"):
                reason = "out-of-range index"
            else:
                reason = "zero divisor"
            raise UnsupportedStepError(
                f"INT64 candidate {operation} failed closed: {reason} (status={code})"
            )


# --------------------------------------------------------------------------
# host (NumPy) evaluation of shape-metadata chains
# --------------------------------------------------------------------------


def _host_contiguous(value: Any) -> np.ndarray:
    array = np.asarray(value)
    return np.ascontiguousarray(array) if array.ndim > 0 else array


def _integer_range_spec(node: GraphNode, ctx: _Ctx) -> Tuple[int, int, int, int, str]:
    """Read ONNX integer Range operands without float conversion or precision loss."""
    dtype = ctx.session.plan.dtypes[node.output]
    if dtype not in (I32, I64):
        raise UnsupportedStepError(f"Range integer helper cannot handle output dtype {dtype}")
    values: List[int] = []
    for position in range(3):
        name = node.inputs[position]
        if ctx.session.plan.dtypes.get(name) != dtype:
            raise UnsupportedStepError("Range inputs must have the same admitted integer dtype")
        value = ctx.const_arg(node, position)
        if value is None:
            raise UnsupportedStepError(f"Range input {position} is unavailable on the host")
        array = np.asarray(value)
        if array.size != 1 or array.dtype.kind not in "iu":
            raise UnsupportedStepError(f"Range input {position} must be an integer scalar")
        values.append(int(array.reshape(-1)[0]))
    start, limit, delta = values
    if delta == 0:
        raise UnsupportedStepError("Range with zero step")
    if delta > 0:
        count = 0 if start >= limit else (limit - start - 1) // delta + 1
    else:
        step = -delta
        count = 0 if start <= limit else (start - limit - 1) // step + 1
    if count > _MAX_RANGE_ELEMENTS:
        raise UnsupportedStepError(
            f"Range output has {count} elements; this runtime's kernel ABI supports at most "
            f"{_MAX_RANGE_ELEMENTS}"
        )
    return start, limit, delta, count, dtype


def _host_eval(node: GraphNode, ctx: _Ctx) -> np.ndarray:
    op = node.op
    attrs = node.attrs

    def arg(position: int) -> np.ndarray:
        value = ctx.const_arg(node, position)
        if value is None:
            raise UnsupportedStepError(f"{op}: host input {position} missing")
        return np.asarray(value)

    if op == "Identity":
        return arg(0)
    if op == "Size":
        return np.asarray(arg(0).shape, dtype=np.int64)
    if op == "Shape":
        source = ctx.shape_of(node.inputs[0])
        rank = len(source)
        start = int(attrs.get("start", 0))
        end = int(attrs.get("end", rank))
        start = normalize_axis(start, rank)
        end = rank if end < 0 else end
        return np.asarray(source[start:end], dtype=np.int64)
    if op == "Range":
        dtype = ctx.session.plan.dtypes[node.output]
        if dtype in (I32, I64):
            start, _limit, delta, count, dtype = _integer_range_spec(node, ctx)
            numpy_dtype = np.int32 if dtype == I32 else np.int64
            return np.fromiter(
                (start + delta * index for index in range(count)),
                dtype=numpy_dtype, count=count,
            )
        raise UnsupportedStepError(f"Range host lowering does not admit dtype {dtype}")
    if op == "ConstantOfShape":
        shape = tuple(int(v) for v in arg(0).ravel())
        value_attr = attrs.get("value")
        fill: Any = 0
        dtype = np.int64
        if value_attr is not None:
            array = np.asarray(value_attr)
            fill = array.ravel()[0] if array.size else 0
            if array.dtype.kind in "iufb":
                dtype = array.dtype
        return np.full(shape, fill, dtype=dtype)
    if op == "Gather":
        data = arg(0)
        indices = arg(1).astype(np.int64)
        axis = normalize_axis(int(attrs.get("axis", 0)), data.ndim)
        return np.take(data, indices, axis=axis)
    if op == "Concat":
        arrays = [arg(i) for i in range(len(node.inputs))]
        axis = normalize_axis(int(attrs["axis"]), arrays[0].ndim)
        return np.concatenate(arrays, axis=axis)
    if op == "Split":
        data = arg(0)
        axis = normalize_axis(int(attrs.get("axis", 0)), data.ndim)
        split = attrs.get("split")
        if split is None and ctx.const_arg(node, 1) is not None:
            split = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
        if split is None:
            count = int(attrs.get("num_outputs", 2))
            split = [data.shape[axis] // count] * count
        sizes = [int(v) for v in split]
        parts = np.split(data, np.cumsum(sizes)[:-1], axis=axis)
        ctx.host[node.outputs[0]] = _host_contiguous(parts[0])
        for extra, part in zip(node.outputs[1:], parts[1:]):
            ctx.host[extra] = _host_contiguous(part)
        return _host_contiguous(parts[0])
    if op == "Slice":
        data = arg(0)
        starts = [int(v) for v in arg(1).ravel()]
        ends = [int(v) for v in arg(2).ravel()]
        axes = (
            [int(v) for v in arg(3).ravel()]
            if ctx.const_arg(node, 3) is not None
            else list(range(len(starts)))
        )
        steps = (
            [int(v) for v in arg(4).ravel()]
            if ctx.const_arg(node, 4) is not None
            else [1] * len(starts)
        )
        out = data
        for start, end, axis, step in zip(starts, ends, axes, steps):
            axis = normalize_axis(axis, data.ndim)
            indexer = [slice(None)] * out.ndim
            indexer[axis] = slice(start, end, step)
            out = out[tuple(indexer)]
        return _host_contiguous(out)
    if op in ("Add", "Sub", "Mul", "Div", "Mod", "Pow", "Equal", "Less", "Greater",
              "And", "Or", "Xor", "Max", "Min", "Sum"):
        arrays = [arg(i) for i in range(len(node.inputs))]
        def _onnx_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            if a.dtype.kind in "iu" and b.dtype.kind in "iu":
                out_dtype = np.result_type(a, b)
                a_i = a.astype(out_dtype, copy=False)
                b_i = b.astype(out_dtype, copy=False)
                q = np.abs(a_i) // np.abs(b_i)
                neg = (a_i < 0) ^ (b_i < 0)
                return np.where(neg, -q, q).astype(out_dtype, copy=False)
            return np.divide(a, b)

        funcs = {
            "Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": _onnx_div,
            "Mod": np.mod, "Pow": np.power, "Equal": np.equal, "Less": np.less,
            "Greater": np.greater, "And": np.logical_and, "Or": np.logical_or,
            "Xor": np.logical_xor, "Sum": np.add,
        }
        if op in ("Max", "Min"):
            reduced = np.maximum.reduce(arrays) if op == "Max" else np.minimum.reduce(arrays)
            return _host_contiguous(reduced)
        result = arrays[0]
        for other in arrays[1:]:
            result = funcs[op](result, other)
        return _host_contiguous(result)
    if op in ("Neg", "Abs", "Not"):
        data = arg(0)
        if op == "Neg":
            return _host_contiguous(-data)
        if op == "Abs":
            return _host_contiguous(np.abs(data))
        return np.logical_not(data).astype(np.int32)
    if op == "Clip":
        data = arg(0)
        low = attrs.get("min")
        high = attrs.get("max")
        if ctx.const_arg(node, 1) is not None:
            low = float(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
        if ctx.const_arg(node, 2) is not None:
            high = float(np.asarray(ctx.const_arg(node, 2)).ravel()[0])
        return _host_contiguous(
            np.clip(data, low if low is not None else -np.inf,
                    high if high is not None else np.inf)
        )
    if op == "Cast":
        from .dtypes import ONNX_CAST_TO

        target = ONNX_CAST_TO[int(attrs["to"])]
        return _host_contiguous(arg(0).astype(NUMPY_DTYPE[target]))
    if op == "Unsqueeze":
        data = arg(0)
        axes = attrs.get("axes")
        if axes is None:
            axes = [int(v) for v in arg(1).ravel()]
        return _host_contiguous(np.expand_dims(data, axis=tuple(int(a) for a in axes)))
    if op == "Squeeze":
        data = arg(0)
        axes = attrs.get("axes")
        if axes is None and ctx.const_arg(node, 1) is not None:
            axes = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
        if axes is None:
            return _host_contiguous(np.squeeze(data))
        return _host_contiguous(np.squeeze(data, axis=tuple(int(a) for a in axes)))
    if op == "Reshape":
        data = arg(0)
        target = [int(v) for v in arg(1).ravel()]
        allowzero = int(attrs.get("allowzero", 0))
        resolved: List[int] = []
        wildcard = -1
        for index, value in enumerate(target):
            if value == 0 and not allowzero:
                resolved.append(data.shape[index] if index < data.ndim else 1)
            elif value == -1:
                wildcard = index
                resolved.append(1)
            else:
                resolved.append(value)
        if wildcard >= 0:
            known = int(np.prod(resolved, dtype=np.int64))
            resolved[wildcard] = int(data.size) // known if known else 0
        return _host_contiguous(np.reshape(data, resolved))
    if op == "Flatten":
        data = arg(0)
        axis = normalize_axis(int(attrs.get("axis", 1)), data.ndim)
        head = int(np.prod(data.shape[:axis], dtype=np.int64)) if axis else 1
        tail = int(np.prod(data.shape[axis:], dtype=np.int64)) if axis < data.ndim else 1
        return _host_contiguous(np.reshape(data, (head or 1, tail or 1)))
    if op == "Where":
        return _host_contiguous(np.where(arg(0).astype(bool), arg(1), arg(2)))
    if op == "Tile":
        return _host_contiguous(np.tile(arg(0), [int(v) for v in arg(1).ravel()]))
    if op == "Expand":
        return _host_contiguous(
            np.broadcast_to(arg(0), tuple(int(v) for v in arg(1).ravel())).copy()
        )
    if op in ("ReduceSum", "ReduceProd", "ReduceMax", "ReduceMin", "ReduceMean"):
        data = arg(0)
        axes = attrs.get("axes")
        if axes is None and ctx.const_arg(node, 1) is not None:
            axes = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
        keep = bool(int(attrs.get("keepdims", 1)))
        func = {"ReduceSum": np.sum, "ReduceProd": np.prod, "ReduceMax": np.max,
                "ReduceMin": np.min, "ReduceMean": np.mean}[op]
        if axes is None or len(axes) == 0:
            # The axes input may have been trimmed by an exporter; the declared
            # output shape is then the surviving evidence of what was reduced.
            hint = ctx.session.plan.output_shapes.get(node.output)
            everywhere = tuple(1 for _ in data.shape)
            if hint is not None and tuple(hint) != everywhere:
                axes = [i for i, d in enumerate(data.shape)
                        if i < len(hint) and hint[i] == 1 and d != 1]
        if axes is None or len(axes) == 0:
            result = func(data)
            if keep:
                return _host_contiguous(np.full(data.shape, result))
            return _host_contiguous(np.asarray(result))
        axis = tuple(normalize_axis(int(a), data.ndim) for a in axes)
        return _host_contiguous(func(data, axis=axis, keepdims=keep))
    if op == "Transpose":
        # Shape metadata routinely moves through a Transpose (`Shape` -> `Slice` ->
        # `Transpose` -> `Reshape`). `plan` classifies it as a host-int propagator,
        # so the host evaluator must be able to finish the job; without this branch
        # the whole chain aborted at the transpose with "no host lowering".
        data = arg(0)
        perm = attrs.get("perm")
        if perm is None:
            perm = list(reversed(range(data.ndim)))
        return _host_contiguous(np.transpose(data, [int(p) for p in perm]))
    if op == "Identity":
        return _host_contiguous(arg(0))
    if op in ("ReorderInput", "ReorderOutput"):
        # nchwc layout marker: the universal runtime keeps NCHW, so the tensor is
        # passed through unchanged.
        return _host_contiguous(arg(0))
    raise UnsupportedStepError(f"no host lowering for {op}")


# --------------------------------------------------------------------------
# device lowerings
# --------------------------------------------------------------------------

_REDUCE_KERNELS = {
    "ReduceMean": "nu_reduce_mean", "ReduceSum": "nu_reduce_sum",
    "ReduceMax": "nu_reduce_max", "ReduceMin": "nu_reduce_min",
    "ReduceL2": "nu_reduce_l2",
    "ReduceProd": "nu_reduce_prod",
    "ReduceL1": "nu_reduce_l1",
    "ReduceSumSquare": "nu_reduce_sum_square",
}


def _unary_elu(node: GraphNode):
    return 32, float(node.attrs.get("alpha", 1.0)), 0.0


def _unary_celu(node: GraphNode):
    return 33, float(node.attrs.get("alpha", 1.0)), 0.0


def _unary_hard_sigmoid(node: GraphNode):
    return 36, float(node.attrs.get("alpha", 0.2)), float(node.attrs.get("beta", 0.5))


def _unary_thresholded_relu(node: GraphNode):
    return 39, float(node.attrs.get("alpha", 1.0)), 0.0


def _unary_shrink(node: GraphNode):
    return 41, float(node.attrs.get("bias", 0.0)), float(node.attrs.get("lambd", 0.5))


_UNARY_ATTR_LOWERINGS = {
    "Elu": _unary_elu,
    "Celu": _unary_celu,
    "HardSigmoid": _unary_hard_sigmoid,
    "ThresholdedRelu": _unary_thresholded_relu,
    "Shrink": _unary_shrink,
}


def _lower_unary(node: GraphNode, ctx: _Ctx) -> None:
    op = node.op
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    n = product(so)
    if op == "Clip":
        out_dtype = ctx.session.plan.dtypes[node.output]
        if out_dtype == I64:
            if not ctx.session.int64_candidate:
                raise UnsupportedStepError(
                    "dynamic INT64 Clip requires an enabled candidate pool"
                )
            low_i64 = int(node.attrs.get("min", np.iinfo(np.int64).min))
            high_i64 = int(node.attrs.get("max", np.iinfo(np.int64).max))
            if len(node.inputs) > 1 and node.inputs[1]:
                low_buf = ctx.device(node.inputs[1])
            else:
                low_buf = ctx.session.constant_buffer(
                    f"__clip_i64_lo_{node.output}",
                    np.asarray([low_i64], dtype=np.int64),
                )
            if len(node.inputs) > 2 and node.inputs[2]:
                high_buf = ctx.device(node.inputs[2])
            else:
                high_buf = ctx.session.constant_buffer(
                    f"__clip_i64_hi_{node.output}",
                    np.asarray([high_i64], dtype=np.int64),
                )
            ctx.module.run("nu_clip_i64", x=x, lo=low_buf, hi=high_buf, y=out, n=n)
            return
        low = float(node.attrs.get("min", -3.4028234663852886e38))
        high = float(node.attrs.get("max", 3.4028234663852886e38))
        if ctx.const_arg(node, 1) is not None:
            low = float(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
        if ctx.const_arg(node, 2) is not None:
            high = float(np.asarray(ctx.const_arg(node, 2)).ravel()[0])
        ctx.module.run("nu_clip_f32", x=x, y=out, n=n, lo=low, hi=high)
        return
    if op == "LeakyRelu":
        alpha = float(node.attrs.get("alpha", 0.01))
        if _try_rust_unary(ctx, x, out, so, 20, alpha, 0.0):
            return
        ctx.module.run("nu_unary_f32", x=x, y=out, n=n, code=20,
                       lo=alpha, hi=0.0)
        return
    if op == "Round":
        decimals = int(node.attrs.get("decimals", 0))
        if decimals != 0:
            raise UnsupportedStepError(
                f"Round with decimals={decimals} is not supported (only 0)"
            )
    if op in _UNARY_ATTR_LOWERINGS:
        code, low, high = _UNARY_ATTR_LOWERINGS[op](node)
        if _try_rust_unary(ctx, x, out, so, code, low, high):
            return
        ctx.module.run("nu_unary_f32", x=x, y=out, n=n, code=code, lo=low, hi=high)
        return
    code = _UNARY_CODES.get(op)
    if code is None:
        raise UnsupportedStepError(f"no unary lowering for {op}")
    if _try_rust_unary(ctx, x, out, so, code, 0.0, 0.0):
        return
    ctx.module.run("nu_unary_f32", x=x, y=out, n=n, code=code, lo=0.0, hi=0.0)


def _try_rust_unary(ctx: _Ctx, x, out, shape, code, lo=0.0, hi=0.0) -> bool:
    """Run an elementwise f32 unary through the Rust kernel when admissible.

    Codes 22+ exist only in the graph pool (Celu, HardSigmoid, Shrink and the
    other parameterised forms), so a request above the native table returns
    False instead of silently mapping onto a different function.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    if code is None or code > 21:
        return False
    if not _rust_native_ready(ctx.session):
        return False
    src_host = _rust_operand_nocopy(x, shape)
    dst_host = _rust_operand_nocopy(out, shape)
    if src_host is None or dst_host is None:
        return False
    try:
        from taichi import taichi_python

        taichi_python.unary_f32(_addr(dst_host), _addr(src_host), product(shape),
                                int(code), float(lo), float(hi))
    except Exception:
        return False
    ctx.session._rust_unary_used = True
    return True


def _try_rust_prelu(ctx: _Ctx, x, slope, out, si, ss, so) -> bool:
    """Run f32 PRelu through the Rust kernel when both operands are host-addressable.

    Measured on LightGlue: the pool kernel `nu_prelu` took 3.9 s over 8 nodes, the
    biggest being `(2, 80, 384, 512)` at 1.66 s. The Rust kernel is the same
    elementwise rule with a per-channel fast path, so it is a pure speed change.
    Only the zero-copy route is taken here: the earlier native attempt copied
    157 MB in and out and was slower than the pool (1213 ms against 1038 ms), so a
    buffer that is not already a host array keeps the pool path.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False
    if not _rust_native_ready(ctx.session):
        return False
    from taichi import taichi_python

    if not hasattr(taichi_python, "prelu_f32"):
        return False
    if len(si) > 8 or len(ss) > 8 or len(so) > 8:
        return False
    rank = len(so)
    x_host = _rust_operand_nocopy(x, si)
    s_host = _rust_operand_nocopy(slope, ss)
    y_host = _rust_operand_nocopy(out, so)
    if x_host is None or s_host is None or y_host is None:
        return False
    try:
        taichi_python.prelu_f32(
            _addr(y_host), _addr(x_host), _addr(s_host),
            [int(v) for v in so],
            pad_to([int(v) for v in si], rank, 1),
            pad_to([int(v) for v in ss], rank, 1),
            pad_to([int(v) for v in broadcast_strides(si, so)], rank, 0),
            pad_to([int(v) for v in broadcast_strides(ss, so)], rank, 0),
        )
    except Exception:
        return False
    ctx.session._rust_select_used = True
    return True


def _lower_prelu(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    slope = ctx.device(node.inputs[1])
    si = ctx.shape_of(node.inputs[0])
    ss = ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [si, ss])
    out = ctx.alloc(node.output, so, F32)
    if _try_rust_prelu(ctx, x, slope, out, si, ss, so):
        return
    slope_strides = broadcast_strides(ss, so)
    kwargs = {f"o{i}": value for i, value in enumerate(pad_to(so, 8))}
    kwargs.update({
        f"s{i}": value
        for i, value in enumerate(pad_to(slope_strides, 8, 0))
    })
    ctx.module.run("nu_prelu", x=x, slope=slope, y=out, n=product(so), **kwargs)


def _lower_binary(node: GraphNode, ctx: _Ctx) -> None:
    op = node.op
    a_name, b_name = node.inputs[0], node.inputs[1]
    sa, sb = ctx.shape_of(a_name), ctx.shape_of(b_name)
    so = ctx.infer_out(node, [sa, sb])
    out_dtype = ctx.session.plan.dtypes[node.output]
    out = ctx.alloc(node.output, so, out_dtype)
    a = ctx.device(a_name)
    b = ctx.device(b_name)
    n = product(so)
    if ctx.session.plan.dtypes.get(a_name) == I64 or ctx.session.plan.dtypes.get(b_name) == I64:
        if native_i64.binary(ctx, node, op, a, b, out, sa, sb, so, n):
            return
        if (not ctx.session.int64_candidate
                or op not in (
                    "Add", "Sub", "Mul", "Div", "Mod",
                    "Less", "Greater", "Equal", "GreaterOrEqual", "LessOrEqual",
                )
                or max(len(sa), len(sb), len(so)) > 8):
            raise UnsupportedStepError(
                f"dynamic INT64 {op} requires a matching candidate graph"
            )
        if op in ("Less", "Greater", "Equal", "GreaterOrEqual", "LessOrEqual"):
            cmp_code = {
                "Less": 0,
                "Greater": 1,
                "Equal": 2,
                "GreaterOrEqual": 0,
                "LessOrEqual": 1,
            }[op]
            invert = op in ("GreaterOrEqual", "LessOrEqual")
            cmp_out = ctx.alloc_temp("__i64_cmp_tmp", so, out_dtype) if invert else out
            if sa == sb == so:
                ctx.module.run("nu_i64_cmp_flat", a=a, b=b, y=cmp_out, n=n, code=cmp_code)
            else:
                kwargs = {"a": a, "b": b, "y": cmp_out, "n": n, "code": cmp_code}
                kwargs.update({f"o{i}": value for i, value in enumerate(pad_to(so, 8))})
                kwargs.update({f"a{i}": value for i, value in enumerate(pad_to(broadcast_strides(sa, so), 8, 0))})
                kwargs.update({f"b{i}": value for i, value in enumerate(pad_to(broadcast_strides(sb, so), 8, 0))})
                ctx.module.run("nu_i64_cmp_broadcast_candidate", **kwargs)
            if invert:
                ctx.module.run("nu_not_i32", a=cmp_out, y=out, n=n)
            return
        code = {"Add": 0, "Sub": 1, "Mul": 2, "Mod": 3, "Div": 4}[op]
        if sa == sb == so:
            status = ctx.candidate_status()
            ctx.module.run("nu_i64_binary_flat", a=a, b=b, y=out, n=n,
                           code=code, fmod=int(node.attrs.get("fmod", 0)), status=status)
        elif product(sb) == 1 and sa == so:
            status = ctx.candidate_status()
            ctx.module.run("nu_i64_binary_scalar_rhs", a=a, b=b, y=out, n=n,
                           code=code, fmod=int(node.attrs.get("fmod", 0)), status=status)
        else:
            status = ctx.candidate_status()
            kwargs = {
                "a": a, "b": b, "y": out, "n": n, "code": code,
                "fmod": int(node.attrs.get("fmod", 0)), "status": status,
            }
            kwargs.update({f"o{i}": value for i, value in enumerate(pad_to(so, 8))})
            kwargs.update({f"a{i}": value for i, value in enumerate(pad_to(broadcast_strides(sa, so), 8, 0))})
            kwargs.update({f"b{i}": value for i, value in enumerate(pad_to(broadcast_strides(sb, so), 8, 0))})
            ctx.module.run("nu_i64_binary_broadcast_candidate", **kwargs)
        if op in ("Div", "Mod"):
            ctx.check_candidate_status(status, op)
        return
    if op == "And":
        if sa != so or sb != so:
            if not ctx.session.int64_candidate:
                raise UnsupportedStepError("broadcast And requires an enabled candidate pool")
            def _bcast_i32(buf, s_in, tag):
                if s_in == so:
                    return buf
                src_i64 = ctx.alloc_temp(f"__and_bcast_s_{tag}", s_in, I64)
                dst_i64 = ctx.alloc_temp(f"__and_bcast_d_{tag}", so, I64)
                dst_i32 = ctx.alloc_temp(f"__and_bcast_o_{tag}", so, I32)
                ctx.module.run("nu_cast_i32_i64", x=buf, y=src_i64, n=product(s_in))
                bkw = {"x": src_i64, "y": dst_i64, "total": n}
                bkw.update({f"d{i}": v for i, v in enumerate(pad_to(so, 8))})
                bkw.update({f"s{i}": v for i, v in enumerate(pad_to(broadcast_strides(s_in, so), 8, 0))})
                ctx.module.run("nu_transpose_general_i64_candidate", **bkw)
                ctx.module.run("nu_cast_i64_i32", x=dst_i64, y=dst_i32, n=n)
                return dst_i32
            a = _bcast_i32(a, sa, "a")
            b = _bcast_i32(b, sb, "b")
        ctx.module.run("nu_and_i32", a=a, b=b, y=out, n=n)
        return
    if op in ("Max", "Min"):
        if _try_rust_binary(ctx, op, a, b, out, sa, sb, so):
            return
        code = 6 if op == "Max" else 5
        ctx.module.run("nu_binary_flat", a=a, b=b, y=out, n=n, code=code)
        return
    code = _BINARY_CODES[op]
    _fmod = int(node.attrs.get("fmod", 0)) if op == "Mod" else 0
    if _fmod:
        code = 12  # pool nu_binop truncated mod (aten::fmod)
    if _try_rust_binary(ctx, op, a, b, out, sa, sb, so, fmod=_fmod):
        return
    is_cmp = op in ("Less", "Greater", "Equal", "LessOrEqual", "GreaterOrEqual")
    flat = "nu_binary_cmp_flat" if is_cmp else "nu_binary_flat"
    scalar_rhs = "nu_binary_cmp_scalar_rhs" if is_cmp else "nu_binary_scalar_rhs"
    scalar_lhs = "nu_binary_cmp_scalar_lhs" if is_cmp else "nu_binary_scalar_lhs"
    broadcast = "nu_binary_cmp_broadcast" if is_cmp else "nu_binary_broadcast"
    pool_names = ctx.session.pool_graph_names
    # W8: specialised kernels for the three hot binary codes resolve the nu_binop
    # branch chain at kernel-selection time instead of once per element.
    spec = {0: "_add", 2: "_mul", 3: "_div"}.get(int(code)) if not is_cmp else None
    if sa == sb == so:
        # W2 measured SLOWER than the scalar kernel (u2 pairs halve the thread count
        # without enough ILP gain on Vulkan), so the u2 variants stay out of dispatch.
        if spec and (flat + spec) in pool_names:
            ctx.module.run(flat + spec, a=a, b=b, y=out, n=n)
        else:
            ctx.module.run(flat, a=a, b=b, y=out, n=n, code=code)
    elif product(sb) == 1:
        if spec and (scalar_rhs + spec) in pool_names:
            ctx.module.run(scalar_rhs + spec, a=a, b=b, y=out, n=n)
        else:
            ctx.module.run(scalar_rhs, a=a, b=b, y=out, n=n, code=code)
    elif product(sa) == 1:
        ctx.module.run(scalar_lhs, a=a, b=b, y=out, n=n, code=code)
    elif (not is_cmp and len(so) == 4 and sa == so
            and (sb == (1, so[1], 1, 1) or sb == (so[1], 1, 1))
            and "nu_binary_channel_rhs" in pool_names):
        ctx.module.run(
            "nu_binary_channel_rhs", a=a, b=b, y=out, n=n,
            channels=so[1], spatial=so[2] * so[3], code=code,
        )
    elif (not is_cmp and code in (0, 2) and len(so) == 4 and sb == so
            and (sa == (1, so[1], 1, 1) or sa == (so[1], 1, 1))
            and "nu_binary_channel_rhs" in pool_names):
        ctx.module.run(
            "nu_binary_channel_rhs", a=b, b=a, y=out, n=n,
            channels=so[1], spatial=so[2] * so[3], code=code,
        )
    elif (not is_cmp and len(so) == 4 and sa == so
            and (sb == (so[0], 1, so[2], so[3]) or (so[0] == 1 and sb == (1, so[2], so[3])))
            and "nu_binary_spatial_rhs" in pool_names):
        ctx.module.run(
            "nu_binary_spatial_rhs", a=a, b=b, y=out,
            n_batch=so[0], channels=so[1], spatial=so[2] * so[3], code=code,
        )
    elif (not is_cmp and code in (0, 2) and len(so) == 4 and sb == so
            and (sa == (so[0], 1, so[2], so[3]) or (so[0] == 1 and sa == (1, so[2], so[3])))
            and "nu_binary_spatial_rhs" in pool_names):
        ctx.module.run(
            "nu_binary_spatial_rhs", a=b, b=a, y=out,
            n_batch=so[0], channels=so[1], spatial=so[2] * so[3], code=code,
        )
    elif (not is_cmp and "nu_binary_broadcast4" in pool_names
            and (len(so) == 4 or (len(so) > 4 and all(d == 1 for d in so[:-4])))):
        # Rank-4 fast path (also handles leading-1 rank>4 shapes like (1,8,32,64,64)).
        so4 = so[-4:]
        sa4 = sa[-4:] if len(sa) >= 4 else sa
        sb4 = sb[-4:] if len(sb) >= 4 else sb
        as4 = broadcast_strides(sa4, so4)
        bs4 = broadcast_strides(sb4, so4)
        ctx.module.run(
            "nu_binary_broadcast4", a=a, b=b, y=out, n=n, code=code,
            o0=so4[0], o1=so4[1], o2=so4[2], o3=so4[3],
            a0=as4[0], a1=as4[1], a2=as4[2], a3=as4[3],
            b0=bs4[0], b1=bs4[1], b2=bs4[2], b3=bs4[3],
        )
    else:
        kwargs = {"a": a, "b": b, "y": out, "n": n, "code": code}
        kwargs.update({f"o{i}": v for i, v in enumerate(pad_to(so, 8))})
        kwargs.update({f"a{i}": v for i, v in enumerate(pad_to(broadcast_strides(sa, so), 8, 0))})
        kwargs.update({f"b{i}": v for i, v in enumerate(pad_to(broadcast_strides(sb, so), 8, 0))})
        ctx.module.run(broadcast, **kwargs)


# Byte ceiling for copying a binary operand to the host instead of dispatching the
# pool kernel. One pool dispatch measures ~17 ms flat, and a linear copy of a
# megabyte takes ~0.1 ms, so 4 MiB is still two orders of magnitude cheaper.
_RUST_BINARY_COPY_LIMIT_BYTES = 4 * 1024 * 1024


def _try_rust_binary(ctx: _Ctx, op, a, b, out, sa, sb, so, fmod=0) -> bool:
    """Run an f32 binary op through the Rust broadcast kernel when admissible.

    The native code table is its own wire format (Add 0, Sub 1, Mul 2, Div 3,
    Pow 4, Min 5, Max 6, Mod 7) and deliberately does not share the graph pool's
    numbering, where Min and Max are swapped. Mapping explicitly keeps the two
    tables from silently disagreeing.

    Comparisons are left to the graph kernels: their result is bool-typed, and
    the native kernel writes f32, so routing them here would reinterpret the
    output buffer.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    code = _RUST_BINARY_CODES.get(op)
    if code is None:
        return False
    if op == "Mod" and fmod:
        code = 8  # MOD_TRUNC in the Rust table (aten::fmod semantics)
    if not _rust_native_ready(ctx.session):
        return False
    if max(len(sa), len(sb), len(so)) > 8:
        return False
    a_host = _rust_operand_nocopy(a, sa)
    b_host = _rust_operand_nocopy(b, sb)
    y_host = _rust_operand_nocopy(out, so)
    y_copy = False
    if a_host is None or b_host is None or y_host is None:
        # A pool dispatch costs a flat ~17 ms here regardless of tensor size (measured
        # on LightGlue: 136 Add nodes = 2.9 s, most of them over 768-element tensors).
        # Where the operands are not host-addressable but are small, copying to the
        # host and writing the result back through `out.write()` is far cheaper than
        # dispatching -- and unlike a stale pointer it is correct on CPU, which the
        # conv path has been proving at 1.9e-06 parity. Above the threshold the copy
        # would not pay for itself, so those stay on the pool.
        elements = product(so)
        if elements * 4 > _RUST_BINARY_COPY_LIMIT_BYTES:
            return False
        try:
            a_host, _ = _rust_conv_operand(a, np.float32, sa)
            b_host, _ = _rust_conv_operand(b, np.float32, sb)
            y_host, y_copy = _rust_conv_operand(out, np.float32, so)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False
    try:
        from taichi import taichi_python

        # The stride map has one entry per *output* axis, so the operand shapes
        # must be padded to the same rank before the kernel sees them; it rejects
        # a map whose length disagrees with the declared rank.
        rank = len(so)
        a_padded = pad_to([int(v) for v in sa], rank, 1)
        b_padded = pad_to([int(v) for v in sb], rank, 1)
        taichi_python.binary_f32(
            _addr(y_host), _addr(a_host), _addr(b_host),
            [int(v) for v in so], a_padded, b_padded,
            [int(v) for v in broadcast_strides(sa, so)],
            [int(v) for v in broadcast_strides(sb, so)],
            int(code),
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(y_host).reshape(so))
    ctx.session._rust_binary_used = True
    return True


def _lower_logical(node: GraphNode, ctx: _Ctx) -> None:
    op = node.op
    a_name = node.inputs[0]
    sa = ctx.shape_of(a_name)
    a = ctx.device(a_name)
    out = ctx.alloc(node.output, sa, ctx.session.plan.dtypes[node.output])
    n = product(sa)
    if op == "Not":
        ctx.module.run("nu_not_i32", a=a, y=out, n=n)
        return
    b_name = node.inputs[1]
    b = ctx.device(b_name)
    sb = ctx.shape_of(b_name)
    if sa != sb:
        raise UnsupportedStepError(f"{op} requires equal operand shapes, got {sa} and {sb}")
    kernel = {"Or": "nu_or_i32", "Xor": "nu_xor_i32", "And": "nu_and_i32"}[op]
    ctx.module.run(kernel, a=a, b=b, y=out, n=n)


def _lower_sum(node: GraphNode, ctx: _Ctx) -> None:
    """Elementwise sum of N operands, evaluated as a chain of binary adds."""
    shapes = [ctx.shape_of(name) for name in node.inputs]
    so = shapes[0]
    for other in shapes[1:]:
        if other != so:
            so = shapeinfer.infer("Add", node.attrs, [so, other], {}, [F32, F32])
    if len(node.inputs) == 1:
        out = ctx.alloc(node.output, so, F32)
        ctx.module.run("nu_copy_f32", x=ctx.device(node.inputs[0]), y=out, n=product(so))
        return
    current = ctx.device(node.inputs[0])
    for position in range(1, len(node.inputs)):
        last = position == len(node.inputs) - 1
        name = node.output if last else f"{node.output}__sum{position}"
        out = ctx.alloc(name, so, F32)
        ctx.module.run("nu_binary_flat", a=current, b=ctx.device(node.inputs[position]),
                       y=out, n=product(so), code=0)
        current = out


def _lower_mean(node: GraphNode, ctx: _Ctx) -> None:
    """Elementwise mean of N operands: sum then divide by the count."""
    shapes = [ctx.shape_of(name) for name in node.inputs]
    so = shapes[0]
    for other in shapes[1:]:
        if other != so:
            so = shapeinfer.infer("Add", node.attrs, [so, other], {}, [F32, F32])
    if len(node.inputs) == 1:
        out = ctx.alloc(node.output, so, F32)
        ctx.module.run("nu_copy_f32", x=ctx.device(node.inputs[0]), y=out, n=product(so))
        return
    current = ctx.device(node.inputs[0])
    for position in range(1, len(node.inputs)):
        last = position == len(node.inputs) - 1
        name = node.output if last else f"{node.output}__mean{position}"
        out = ctx.alloc(name, so, F32)
        ctx.module.run("nu_binary_flat", a=current, b=ctx.device(node.inputs[position]),
                       y=out, n=product(so), code=0)
        current = out
    # Divide by N in-place: a single fused pass over the final buffer.
    # `nu_binary_scalar_rhs` reads b[0]; the flat variant reads b[i] and would
    # walk past the 1-element scalar buffer.
    #
    # The scalar is the reciprocal, not N itself: ONNX Mean computes
    # (a+b+c) * (1/N) as one f32 multiplication by the constant 1/N, while a
    # division by N is a different f32 rounding and drifted one ulp from ORT on
    # (2,3,4) inputs (measured: -0.71455437 vs -0.7145544, 5.96e-08).
    count = float(len(node.inputs))
    n = product(so)
    scalar = ctx.alloc(f"{node.output}__mean_scale", (1,), F32)
    ctx.module.run("nu_fill_f32", y=scalar, n=1, value=1.0 / count)
    ctx.module.run("nu_binary_scalar_rhs", a=current, b=scalar, y=out, n=n, code=2)


def _lower_where(node: GraphNode, ctx: _Ctx) -> None:
    cond = ctx.device(node.inputs[0])
    x = ctx.device(node.inputs[1])
    y = ctx.device(node.inputs[2])
    sc, sx, sy = ctx.shape_of(node.inputs[0]), ctx.shape_of(node.inputs[1]), ctx.shape_of(node.inputs[2])
    so = ctx.infer_out(node, [sc, sx, sy])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    n = product(so)
    if ctx.session.plan.dtypes[node.output] == I64:
        if not ctx.session.int64_candidate or max(len(sc), len(sx), len(sy), len(so)) > 8:
            raise UnsupportedStepError("dynamic INT64 Where requires CPU candidate graph")
        if sc == sx == sy == so:
            ctx.module.run("nu_where_i64_flat", cond=cond, x=x, other=y, out=out, n=n)
        else:
            if "nu_where_i64_broadcast_candidate" not in ctx.session.pool_graph_names:
                raise UnsupportedStepError("INT64 Where broadcast graph is missing from candidate pool")
            kwargs = {"cond": cond, "x": x, "other": y, "out": out, "n": n}
            kwargs.update({f"o{i}": v for i, v in enumerate(pad_to(so, 8))})
            kwargs.update({f"c{i}": v for i, v in enumerate(pad_to(broadcast_strides(sc, so), 8, 0))})
            kwargs.update({f"x{i}": v for i, v in enumerate(pad_to(broadcast_strides(sx, so), 8, 0))})
            kwargs.update({f"y{i}": v for i, v in enumerate(pad_to(broadcast_strides(sy, so), 8, 0))})
            ctx.module.run("nu_where_i64_broadcast_candidate", **kwargs)
        return
    if sc == sx == sy == so:
        ctx.module.run("nu_where_flat", cond=cond, x=x, y_in=y, out=out, n=n)
    elif product(sx) == 1 and sy == so and sc == so:
        ctx.module.run("nu_where_scalar_lhs", cond=cond, x=x, y_in=y, out=out, n=n)
    elif product(sy) == 1 and sx == so and sc == so:
        ctx.module.run("nu_where_scalar_rhs", cond=cond, x=x, y_in=y, out=out, n=n)
    else:
        kwargs = {"cond": cond, "x": x, "y_in": y, "out": out, "n": n}
        kwargs.update({f"o{i}": v for i, v in enumerate(pad_to(so, 8))})
        kwargs.update({f"c{i}": v for i, v in enumerate(pad_to(broadcast_strides(sc, so), 8, 0))})
        kwargs.update({f"x{i}": v for i, v in enumerate(pad_to(broadcast_strides(sx, so), 8, 0))})
        kwargs.update({f"y{i}": v for i, v in enumerate(pad_to(broadcast_strides(sy, so), 8, 0))})
        ctx.module.run("nu_where_broadcast", **kwargs)


def _conv_common(node: GraphNode, ctx: _Ctx):
    attrs = node.attrs
    x = ctx.device(node.inputs[0])
    w = ctx.device(node.inputs[1])
    si = ctx.shape_of(node.inputs[0])
    sw = ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [si, sw])
    out = ctx.alloc(node.output, so, F32)
    has_bias = len(node.inputs) > 2 and bool(node.inputs[2])
    bias = ctx.device(node.inputs[2]) if has_bias else ctx.dummy
    group = int(attrs.get("group", 1))
    # NCHWc Conv weights are deblocked and zero-tail trimmed once in
    # Plan._deblock_nchwc_conv_weights, so runtime sees plain NCHW weights with
    # zero mid-run uploads (required for Vulkan/CUDA graph capture).
    if (
        node.domain == "com.microsoft.nchwc"
        and len(si) == 4
        and len(sw) == 4
        and group > 1
        and sw[1] == 1
        and sw[0] > si[1]
    ):
        real = si[1]
        group = real
        sw = (real, sw[1], sw[2], sw[3])
        so = (so[0], real, so[2], so[3])
        out = ctx.alloc(node.output, so, F32)
    strides = [int(v) for v in attrs.get("strides", (1, 1))]
    dilations = [int(v) for v in attrs.get("dilations", (1, 1))]
    pads = shapeinfer.conv_pads(si[2:], sw[2:], attrs)
    act = 0
    if node.op == "FusedConv" or (node.op == "Conv" and node.domain == "com.microsoft.nchwc"):
        act_raw = attrs.get("activation", "")
        if isinstance(act_raw, bytes):
            act_raw = act_raw.decode("utf-8", errors="ignore")
        act = {"relu": 1, "sigmoid": 2, "tanh": 3, "gelu": 4}.get(
            str(act_raw).lower(), 0)
    elif node.op == "DmlFusedConv":
        act = {"relu": 1, "sigmoid": 2, "tanh": 3, "gelu": 4}.get(
            str(attrs.get("fused_activation", "")).lower(), 0)
    return x, w, bias, si, sw, so, out, has_bias, group, pads, strides, dilations, act


def _rust_conv_available() -> bool:
    """Whether the conv path can actually run against runtime buffers.

    The Rust kernels take raw pointers. A graph buffer exposes one only when its
    storage is a host array (`data_ptr()` -> non-zero); a buffer that lives
    behind a device handle reports 0 and must stay on the graph path, because a
    stale pointer would compute on the wrong bytes.
    """
    try:
        from taichi import taichi_python
    except ImportError:
        return False
    return hasattr(taichi_python, "conv2d_f32")


def _handle_of(buffer) -> Optional[int]:
    """Device address of an engine buffer, or ``None`` when not addressable."""
    data_ptr = getattr(buffer, "data_ptr", None)
    if data_ptr is None:
        return None
    try:
        address = int(data_ptr() if callable(data_ptr) else data_ptr)
    except (TypeError, ValueError, RuntimeError):
        return None
    return address or None


def _rust_kernels_use_device_buffers(session) -> bool:
    """Whether the Rust elementwise kernels would touch CUDA/Vulkan memory.

    The native kernels (`softmax_f32`, `conv2d_f32`, `unary_f32`, ...) are CPU-only:
    they take host pointers and write host memory. On a GPU backend `_rust_conv_operand`
    hands them a host copy and `out.write()` pushes it back, but that write path does
    not reach the device buffer the graphs then read, so every downstream node sees
    stale data (measured: rgb_denoise_256 came back with max_abs 1.0 against ONNX
    Runtime on CUDA and 6.9e-06 on CPU; a tiny Relu+Conv+Sigmoid model was exact on CPU
    and wrong at 0.82 on CUDA). Gate every native-kernel route to the CPU backend.
    """
    return getattr(session, "backend", "cpu") != "cpu"

def _rust_conv_operand(buffer, dtype, shape) -> Tuple[np.ndarray, bool]:
    """A host array the Rust kernel can write, plus whether it must be flushed back.

    Two kinds of buffer reach this point. A host-backed one (the v3 path's
    storage) *is* the memory the kernel should touch, so it is used directly and
    nothing is copied. A buffer that only lives behind a bridge handle has no
    host address; for those a contiguous host array is materialised, the kernel
    runs on it, and the caller writes it back. The copy is one linear pass over
    the tensor, which is negligible beside the work it replaces.
    """
    host = getattr(buffer, "_host_cache", None)
    if (host is not None and getattr(buffer, "host_addressable", False)
            and host.dtype == np.dtype(dtype) and host.size == product(shape)):
        return host.reshape(-1), False
    copied = np.ascontiguousarray(buffer.to_numpy(), dtype=dtype).reshape(-1)
    if not getattr(buffer, "host_addressable", False):
        # `to_numpy()` caches a host array on the buffer object; for a device buffer
        # that cache is pure retention. Measured 2.37 GiB per run via tracemalloc
        # (aot_dispatch.py:229) -- the copy above is already ours to use, so drop it.
        try:
            buffer._host_cache = None
        except Exception:
            pass
    return copied, True


def _rust_operand_nocopy(buffer, shape) -> Optional[np.ndarray]:
    """Host array backing `buffer` when touching it is genuinely zero-copy.

    The elementwise kernels are memory-bandwidth bound. Copying an operand to the
    host and copying the result back costs far more than the loop the kernel
    replaces, so only a buffer whose storage already *is* a host array qualifies.
    A buffer behind a bridge handle returns ``None`` and the graph kernel runs.
    """
    host = getattr(buffer, "_host_cache", None)
    if host is None or not buffer.host_addressable:
        # A buffer whose device handle exists but which no v3 graph has written yet
        # reports ``host_addressable = False``: its host array is fresh, not the
        # storage. Patching that array is correct only if the device copy is then
        # brought back in sync, and no caller here can guarantee that, so such a
        # buffer keeps the graph path.
        #
        # Measured on rgb_denoise_v2_256: every binary output slot came from the
        # bridge pool (handle set, ``_rust_written`` False), so all 129 binary ops
        # ran the Taichi kernel instead of ``binary_f32``. The fix belongs where the
        # slot is allocated, not in a pointer check that would go stale.
        return None
    if host.dtype != np.float32 or host.size != product(shape):
        return None
    return host.reshape(-1)


def _rust_native_ready(session) -> bool:
    """Whether native elementwise kernels may run for this session.

    The kernels take raw pointers, so they need at least one host-addressable or
    readable buffer; `_rust_conv_operand` covers both by copying when it must.
    Only backend support is checked here.
    """
    if getattr(session, "_capturing_static_graph", False):
        return False
    if not getattr(session, "use_rust_native", False):
        return False
    if getattr(session, "_rust_native_ok", None) is None:
        try:
            from taichi import taichi_python
        except ImportError:
            session._rust_native_ok = False
        else:
            session._rust_native_ok = all(
                hasattr(taichi_python, name)
                for name in ("unary_f32", "binary_f32", "movement_f32", "softmax_f32",
                             "normalize_f32", "instance_normalize_f32", "reduce_axis_f32",
                             "matmul_f32", "conv_transpose2d_f32")
            )
    return session._rust_native_ok


def _addr(array) -> int:
    return int(array.__array_interface__["data"][0])


#: Operator codes of the native `binary_f32` primitive. Separate from the graph
#: pool's table on purpose: the pool maps Max to 5 and Min to 6, the native kernel
#: has Min 5 and Max 6, and the two must not be conflated.
_RUST_BINARY_CODES = {
    "Add": 0, "Sub": 1, "Mul": 2, "Div": 3, "Pow": 4, "Min": 5, "Max": 6, "Mod": 7,
}

#: im2col scratch budget for the Rust convolution, in f32 elements (8 MiB).
#: Mirrors `CHUNK_SCRATCH_FLOATS` in `nn/conv.rs`: the kernel im2col's a row band
#: of the output instead of the whole plane, so this is what the workspace holds.
_CONV_CHUNK_FLOATS = 32 * 1024 * 1024


def _try_rust_conv(ctx: _Ctx, x, w, bias, out, si, sw, so, has_bias: bool,
                   group: int, pads, strides, dilations, act: int) -> bool:
    """Run the convolution through the Rust im2col+GEMM path when admitted.

    Admitted profile: f32, 4D NCHW, `dilation == 1`, any `group` that divides
    both channel counts (`group == 1` takes `conv2d_f32`, depthwise and other
    groupings take `conv2d_group_f32`). Everything else returns False so the
    existing Taichi dispatch handles it unchanged. The workspace is owned by the
    session, so no allocation happens in Rust.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    session = ctx.session
    if getattr(session, "_capturing_static_graph", False):
        return False
    if not getattr(session, "use_rust_conv", False):
        return False
    if dilations != [1, 1]:
        return False
    if len(si) != 4 or len(so) != 4:
        return False
    if group < 1 or si[1] % group or so[1] % group:
        return False
    if getattr(session, "_rust_conv_ready", None) is None:
        session._rust_conv_ready = _rust_conv_available()
    if not session._rust_conv_ready:
        return False

    n, ci, h, w_in = (int(v) for v in si)
    co, oh, ow = int(so[1]), int(so[2]), int(so[3])
    kh, kw = int(sw[2]), int(sw[3])
    elements = (ci // group) * kh * kw * oh * ow
    if elements <= 0:
        return False
    # Only a row band of the output is im2col'd at once, so the scratch the kernel
    # actually reads is `k * rows * ow`. Sizing it at the whole plane was the 1.57 GB
    # that put this engine's working set above ONNX Runtime's (see conv.rs).
    band = min(oh, max(1, _CONV_CHUNK_FLOATS // max(1, (ci // group) * kh * kw) // max(1, ow)))
    workspace_elements = (ci // group) * kh * kw * band * ow

    try:
        x_host, _ = _rust_conv_operand(x, np.float32, si)
        w_host, _ = _rust_conv_operand(w, np.float32, sw)
        y_host, y_copy = _rust_conv_operand(out, np.float32, so)
        bias_host = None
        if has_bias:
            bias_host, _ = _rust_conv_operand(bias, np.float32, (co,))
        # One workspace, sized for the largest conv, keyed by its element count.
        workspaces = getattr(session, "_rust_conv_workspaces", None)
        if workspaces is None:
            workspaces = {}
            session._rust_conv_workspaces = workspaces
        workspace = workspaces.get(workspace_elements)
        if workspace is None:
            workspace = session.acquire_slot(
                "__rust_conv_workspace", (workspace_elements,), F32
            )
            workspaces[workspace_elements] = workspace
        ws_host, _ = _rust_conv_operand(workspace, np.float32, (workspace_elements,))
    except (AttributeError, TypeError, ValueError, RuntimeError):
        # A buffer shape this path cannot model; the graph kernels take it.
        return False

    def address(array):
        return int(array.__array_interface__["data"][0])

    from taichi import taichi_python

    try:
        if group == 1:
            taichi_python.conv2d_f32(
                address(x_host), address(w_host),
                0 if bias_host is None else address(bias_host), address(y_host),
                n, ci, co, h, w_in, oh, ow, kh, kw,
                int(strides[0]), int(strides[1]), int(pads[0]), int(pads[1]),
                1 if has_bias else 0, int(act),
                address(ws_host), workspace_elements * 4,
            )
        else:
            taichi_python.conv2d_group_f32(
                address(x_host), address(w_host),
                0 if bias_host is None else address(bias_host), address(y_host),
                n=n, ci=ci, co=co, h=h, w_in=w_in, oh=oh, ow=ow, kh=kh, kw=kw,
                sh=int(strides[0]), sw=int(strides[1]),
                ph=int(pads[0]), pw=int(pads[1]), group=group,
                has_bias=1 if has_bias else 0, act=int(act),
                workspace_ptr=address(ws_host), workspace_bytes=workspace_elements * 4,
            )
    except Exception:
        # Never mask a real run: fall back to the Taichi kernel and remember not
        # to try again for this session.
        session._rust_conv_ready = False
        return False
    if y_copy:
        # The kernel wrote a transient array; publish it through the buffer's own
        # write path so the graph dispatch that follows sees the result.
        out.write(np.asarray(y_host).reshape(so))
    session._rust_conv_used = True
    return True


def _lower_conv(node: GraphNode, ctx: _Ctx) -> None:
    (x, w, bias, si, sw, so, out, has_bias, group, pads,
     strides, dilations, act) = _conv_common(node, ctx)
    fusion = ctx.conv_activation_fusions.get(node.index)
    output_name = node.output
    if fusion is not None:
        _activation_index, output_name, fused_act = fusion
        act = fused_act
    out = ctx.alloc(output_name, so, F32)
    if _try_rust_conv(ctx, x, w, bias, out, si, sw, so, has_bias, group,
                      pads, strides, dilations, act):
        return
    if (sw[2:] == (3, 3) and group == si[1] == so[1] and strides == [1, 1]
            and dilations == [1, 1] and pads == [1, 1, 1, 1]):
        ctx.module.run("nu_conv2d_depthwise_3x3_s1p1", x=x, w=w, b=bias, y=out,
                       n_batch=si[0], channels=si[1], h=si[2], w_in=si[3],
                       has_bias=1 if has_bias else 0, act=act)
        return
    if (sw[2:] == (3, 3) and group == si[1] == so[1] and strides == [1, 1]
            and so[2:] == si[2:] and pads[0] == pads[2] and pads[1] == pads[3]
            and "nu_conv2d_depthwise_3x3_dilated" in ctx.session.pool_graph_names):
        ctx.module.run("nu_conv2d_depthwise_3x3_dilated", x=x, w=w, b=bias, y=out,
                       n_batch=si[0], channels=si[1], h=si[2], w_in=si[3],
                       ph=pads[0], pw=pads[1], dh=dilations[0], dw=dilations[1],
                       has_bias=1 if has_bias else 0, act=act)
        return
    if (sw[2:] == (3, 3) and group == 1 and strides == [1, 1]
            and dilations == [1, 1] and pads == [1, 1, 1, 1]):
        if (
            ctx.session.backend == "cuda"
            and so[1] % 4 == 0
            and (so[2] * so[3]) >= 256
            and "nu_conv2d_generic_oc4_p4" in ctx.session.pool_graph_names
        ):
            ctx.module.run(
                "nu_conv2d_generic_oc4_p4",
                x=x, w=w, b=bias, y=out,
                n_batch=si[0], ci=si[1], co=so[1],
                h=si[2], w_in=si[3], oh=so[2], ow=so[3],
                kh=3, kw=3, sh=1, sw=1, ph=1, pw=1, dh=1, dw=1, group=1,
                has_bias=1 if has_bias else 0, act=act,
            )
            return
        ctx.module.run("nu_conv2d_3x3_s1p1", x=x, w=w, b=bias, y=out,
                       n_batch=si[0], ci=si[1], co=so[1], h=si[2], w_in=si[3],
                       has_bias=1 if has_bias else 0, act=act)
        return
    if (sw[2:] == (1, 1) and group == 1 and strides == [1, 1]
            and dilations == [1, 1] and pads == [0, 0, 0, 0]):
        hw = si[2] * si[3]
        pool_names = ctx.session.pool_graph_names
        if hw >= 256 and so[1] >= 4 and "nu_conv2d_1x1_oc4_p4" in pool_names:
            kname = "nu_conv2d_1x1_oc4_p4"
        elif "nu_conv2d_1x1_oc8" in pool_names:
            kname = "nu_conv2d_1x1_oc8"
        else:
            kname = "nu_conv2d_1x1"
        ctx.module.run(kname,
                       x=x, w=w, b=bias, y=out, n_batch=si[0],
                       ci=si[1], co=so[1], hw=hw,
                       has_bias=1 if has_bias else 0, act=act)
        return
    if (sw[2:] == (4, 4) and strides == [2, 2] and dilations == [1, 1]
            and pads == [0, 0, 0, 0]):
        ctx.module.run(
            "nu_conv2d_4x4_s2", x=x, w=w, b=bias, y=out,
            n_batch=si[0], ci=si[1], co=so[1], h=si[2], w_in=si[3],
            oh=so[2], ow=so[3], group=group,
            has_bias=1 if has_bias else 0, act=act,
        )
        return
    if (sw[2:] == (4, 4) and group == 1 and strides == [2, 2]
            and dilations == [1, 1] and pads[0] == pads[1] == pads[2] == pads[3]
            and "nu_conv2d_4x4_s2_pad" in ctx.session.pool_graph_names):
        # Unrolled 4x4 stride-2 taps with a padded window. The generic nu_conv2d
        # path measured 283 ms for the WeightNet bottleneck (ci41 co48, 128x128
        # -> 64x64); this kernel measured 159 ms at identical results. Guarded by
        # the artifact manifest, so the generic kernel stays the fallback until
        # the pool is recompiled (blocker B1b).
        ctx.module.run(
            "nu_conv2d_4x4_s2_pad", x=x, w=w, b=bias, y=out,
            n_batch=si[0], ci=si[1], co=so[1], h=si[2], w_in=si[3],
            oh=so[2], ow=so[3], kh=sw[2], kw=sw[3],
            sh=strides[0], sw=strides[1], ph=pads[0], pw=pads[1],
            dh=dilations[0], dw=dilations[1], group=group,
            has_bias=1 if has_bias else 0, act=act,
        )
        return
    if (sw[2:] == (4, 4) and group == 1 and strides == [1, 1]
            and dilations == [1, 1] and pads == [0, 0, 0, 0]
            and so[2] == si[2] - 3 and so[3] == si[3] - 3
            and "nu_conv2d_4x4_s1" in ctx.session.pool_graph_names):
        # Unrolled 4x4, stride 1, pad 0. Guarded by the artifact manifest, so the
        # generic kernel stays the fallback until the pool is rebuilt (blocker B1b).
        ctx.module.run(
            "nu_conv2d_4x4_s1", x=x, w=w, b=bias, y=out,
            n_batch=si[0], ci=si[1], co=so[1], h=si[2], w_in=si[3],
            oh=so[2], ow=so[3],
            has_bias=1 if has_bias else 0, act=act,
        )
        return
    pool_names = ctx.session.pool_graph_names
    oplane = so[2] * so[3]
    if (so[1] // group) % 4 == 0 and oplane >= 256 and "nu_conv2d_generic_oc4_p4" in pool_names:
        conv_kname = "nu_conv2d_generic_oc4_p4"
    elif (so[1] // group) % 4 == 0 and "nu_conv2d_generic_oc4" in pool_names:
        conv_kname = "nu_conv2d_generic_oc4"
    else:
        conv_kname = "nu_conv2d"
    ctx.module.run(
        conv_kname, x=x, w=w, b=bias, y=out, n_batch=si[0], ci=si[1], co=so[1],
        h=si[2], w_in=si[3], oh=so[2], ow=so[3], kh=sw[2], kw=sw[3],
        sh=strides[0], sw=strides[1], ph=pads[0], pw=pads[1],
        dh=dilations[0], dw=dilations[1], group=group,
        has_bias=1 if has_bias else 0, act=act,
    )


def _try_rust_conv_transpose(ctx: _Ctx, x, w, bias, out, si, sw, so, has_bias,
                             pads, strides, dilations, group) -> bool:
    """Run an f32 rank-4 ConvTranspose through the Rust kernel when admissible.

    The native primitive supports stride > 1, padding, and an optional bias, but
    refuses dilation and groups above 1 rather than approximating them; those stay
    on the graph kernel.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    if not _rust_native_ready(ctx.session):
        return False
    if len(si) != 4 or len(so) != 4:
        return False
    if dilations_not_one(dilations) or group != 1:
        return False
    x_host, _ = _rust_conv_operand(x, np.float32, si)
    w_host, _ = _rust_conv_operand(w, np.float32, sw)
    y_host, y_copy = _rust_conv_operand(out, np.float32, so)
    bias_host = None
    if has_bias:
        bias_host, _ = _rust_conv_operand(bias, np.float32, (so[1],))
    try:
        from taichi import taichi_python

        taichi_python.conv_transpose2d_f32(
            _addr(x_host), _addr(w_host),
            0 if bias_host is None else _addr(bias_host), _addr(y_host),
            n=si[0], ci=si[1], co=so[1], h=si[2], w_in=si[3],
            oh=so[2], ow=so[3], kh=sw[2], kw=sw[3],
            sh=int(strides[0]), sw=int(strides[1]),
            ph=int(pads[0]), pw=int(pads[1]),
            has_bias=1 if has_bias else 0, act=0, alpha=1.0,
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(y_host).reshape(so))
    ctx.session._rust_conv_transpose_used = True
    return True


def dilations_not_one(dilations) -> bool:
    return any(int(d) != 1 for d in dilations)


def _lower_conv_transpose(node: GraphNode, ctx: _Ctx) -> None:
    (x, w, bias, si, sw, so, out, has_bias, group, pads,
     strides, dilations, _act) = _conv_common(node, ctx)
    if _try_rust_conv_transpose(ctx, x, w, bias, out, si, sw, so, has_bias,
                                pads, strides, dilations, group):
        return
    pool_names = ctx.session.pool_graph_names
    if (sw[2] == strides[0] and sw[3] == strides[1]
            and pads[0] == 0 and pads[1] == 0 and pads[2] == 0 and pads[3] == 0
            and dilations[0] == 1 and dilations[1] == 1
            and so[2] == si[2] * strides[0] and so[3] == si[3] * strides[1]
            and (so[1] // group) % 4 == 0
            and "nu_conv_transpose2d_nonoverlap_oc4" in pool_names):
        ctx.module.run(
            "nu_conv_transpose2d_nonoverlap_oc4", x=x, w=w, b=bias, y=out,
            n_batch=si[0], ci=si[1], co=so[1], h=si[2], w_in=si[3],
            oh=so[2], ow=so[3], kh=sw[2], kw=sw[3], group=group,
            has_bias=1 if has_bias else 0, act=0,
        )
        return
    ct_kname = (
        "nu_conv_transpose2d_oc4"
        if (so[1] // group) % 4 == 0 and "nu_conv_transpose2d_oc4" in pool_names
        else "nu_conv_transpose2d"
    )
    ctx.module.run(
        ct_kname, x=x, w=w, b=bias, y=out, n_batch=si[0],
        ci=si[1], co=so[1], h=si[2], w_in=si[3], oh=so[2], ow=so[3],
        kh=sw[2], kw=sw[3], sh=strides[0], sw=strides[1], ph=pads[0],
        pw=pads[1], dh=dilations[0], dw=dilations[1], group=group,
        has_bias=1 if has_bias else 0, act=0,
    )


def _rust_matmul_broadcast(a, b, out, sa, sb, so, trans_b: bool) -> bool:
    """Run a batch-broadcast f32 MatMul through the Rust primitive.

    `matmul_broadcast_f32` advances each operand by its own stride per batch item
    (`a_step`/`b_step`), so a `(1, S, H) x (B, H, S)` product needs no materialised
    copy. Sending it to the graph kernel instead cost LightGlue's attention blocks
    their entire runtime: 85 of 86 MatMuls took the pool path even though the native
    kernel was measured 6x faster.
    """
    batch = max(*_matmul_batches(sa, sb))
    a_step = 0 if len(sa) <= 2 or _matmul_batches(sa, sb)[0] == 1 else sa[-2] * sa[-1]
    b_step = 0 if len(sb) <= 2 or _matmul_batches(sa, sb)[1] == 1 else sb[-2] * sb[-1]
    m, k, n_dim = sa[-2], sa[-1], sb[-1]
    a_host, a_copy = _rust_conv_operand(a, np.float32, sa)
    b_host, b_copy = _rust_conv_operand(b, np.float32, sb)
    y_host, y_copy = _rust_conv_operand(out, np.float32, so)
    try:
        from taichi import taichi_python

        taichi_python.matmul_broadcast_f32(
            _addr(y_host), _addr(a_host), _addr(b_host), 0,
            m=m, k=k, n=n_dim, batch=batch, alpha=1.0, beta=0.0,
            trans_a=False, trans_b=bool(trans_b), has_c=False,
            a_step=a_step, b_step=b_step,
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(y_host).reshape(so))
    return True


def _matmul_batches(sa, sb):
    return (product(sa[:-2]) if len(sa) > 2 else 1,
            product(sb[:-2]) if len(sb) > 2 else 1)


def _try_rust_matmul(ctx: _Ctx, a, b, out, sa, sb, so, trans_b) -> bool:
    """Run an f32 MatMul through the Rust kernel when admissible.

    The native primitive covers the 2D and batched (broadcast-free) case with
    `alpha=1, beta=0`. A broadcast batch (one operand's batch extent is 1) has no
    stride that a flat `batch` loop can express, so it stays on the graph kernel.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    if not _rust_native_ready(ctx.session):
        return False
    if len(sa) < 2 or len(sb) < 2 or len(so) < 2:
        return False
    if any(d <= 0 for d in (*sa, *sb, *so)):
        return False
    batch_a = product(sa[:-2]) if len(sa) > 2 else 1
    batch_b = product(sb[:-2]) if len(sb) > 2 else 1
    # A broadcast batch goes to `matmul_broadcast_f32`, which takes one stride per
    # operand (full matrix size, or 0 for the broadcast side). It must not reach the
    # flat `matmul_f32`: that one walks both operands with a single stride, so a
    # broadcast was once passed with `batch = max(...)` while `a` sat at its
    # single-batch extent, and LightGlue's attention died with an access violation
    # inside `matmul_f32` (runtime.py:1193) -- a crash, not a wrong number. The two
    # entry points exist precisely to keep that ambiguity impossible.
    if batch_a != batch_b:
        return _rust_matmul_broadcast(a, b, out, sa, sb, so, trans_b)
    batch = batch_a
    m, k, n_dim = sa[-2], sa[-1], sb[-1]
    # Pass the real operand shapes. Handing a `(2,S,H)` buffer over as `(S,H)` made
    # `_rust_conv_operand` see a size mismatch, materialise a contiguous host copy, and
    # copy the result back -- 26.9 s of the model's 71 s for products this size.
    a_host, a_copy = _rust_conv_operand(a, np.float32, sa)
    b_host, b_copy = _rust_conv_operand(b, np.float32, sb)
    y_host, y_copy = _rust_conv_operand(out, np.float32, so)
    try:
        from taichi import taichi_python

        taichi_python.matmul_f32(
            _addr(y_host), _addr(a_host), _addr(b_host), 0,
            m=m, k=k, n=n_dim, batch=batch,
            alpha=1.0, beta=0.0,
            trans_a=False, trans_b=bool(trans_b), has_c=False,
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(y_host).reshape(so))
    ctx.session._rust_matmul_used = True
    return True


def _lower_matmul(node: GraphNode, ctx: _Ctx) -> None:
    a_name, b_name = node.inputs[0], node.inputs[1]
    sa, sb = ctx.shape_of(a_name), ctx.shape_of(b_name)
    so = ctx.infer_out(node, [sa, sb])
    out = ctx.alloc(node.output, so, F32)
    a = ctx.device(a_name)
    b = ctx.device(b_name)
    m, k, n_dim = sa[-2], sa[-1], sb[-1]
    batch_a = product(sa[:-2]) if len(sa) > 2 else 1
    batch_b = product(sb[:-2]) if len(sb) > 2 else 1
    trans_b = node.op == "FusedMatMul" and int(node.attrs.get("transB", 0)) != 0
    kernel = "nu_matmul_transb" if trans_b else "nu_matmul"
    batch = max(batch_a, batch_b)
    if _try_rust_matmul(ctx, a, b, out, sa, sb, so, trans_b):
        return
    ctx.module.run(
        kernel, a=a, b=b, y=out, batch=batch, m=m, k=k, n=n_dim,
        a_batch_stride=m * k if batch_a > 1 else 0,
        b_batch_stride=(n_dim * k if trans_b else k * n_dim) if batch_b > 1 else 0,
    )


def _try_rust_gemm(ctx: _Ctx, a, b, out, sa, sb, so, *, trans_a: bool, trans_b: bool,
                   alpha: float, beta: float, c, sc) -> bool:
    """Run an f32 Gemm through the Rust primitive when admissible.

    `nu_gemm` reads its bias as a full `(m, n)` region, so a 1-D `(n,)` bias (the
    normal ONNX form: `Gemm(x, W, b)`) was read past its end -- measured on
    LightGlue as an intermittent access violation in the first `Gemm` node of the
    matcher. The Rust kernel takes the broadcast mode explicitly (`0` full, `1`
    per column, `2` scalar, `3` per row) and validates the declared length, so
    every index stays inside a region the caller sized.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False
    if not _rust_native_ready(ctx.session):
        return False
    from taichi import taichi_python

    if not hasattr(taichi_python, "gemm_f32"):
        return False
    if len(sa) != 2 or len(sb) != 2 or len(so) != 2:
        return False
    if any(d <= 0 for d in (*sa, *sb, *so)):
        return False
    m, k, n_dim = so[0], (sa[1] if not trans_a else sa[0]), so[1]
    if c is None:
        c_mode, c_len = 2, 1
        c_host = np.zeros(1, np.float32)
    else:
        if sc == (n_dim,):
            c_mode, c_len = 1, n_dim
        elif sc == (m,):
            c_mode, c_len = 3, m
        elif sc == (m, n_dim) or sc == (1, n_dim) or sc == (m, 1):
            c_mode = 0
            c_len = m * n_dim
            if sc != (m, n_dim):
                # A (1, n) or (m, 1) bias is a column/row broadcast in disguise;
                # materialise the full shape instead of inventing a fourth mode.
                c_arr = np.asarray(c.to_numpy() if hasattr(c, "to_numpy") else c,
                                   dtype=np.float32)
                c_host = np.ascontiguousarray(np.broadcast_to(c_arr, (m, n_dim)))
                c_len = m * n_dim
                return _rust_gemm_call(ctx, a, b, out, sa, sb, so, trans_a, trans_b,
                                       alpha, beta, c_host, c_len, 0)
        elif product(sc) == 1:
            c_mode, c_len = 2, 1
        else:
            return False
        try:
            c_host, c_copy = _rust_conv_operand(c, np.float32, sc)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False
        if c_copy:
            c_host = np.ascontiguousarray(c_host, dtype=np.float32)
    return _rust_gemm_call(ctx, a, b, out, sa, sb, so, trans_a, trans_b,
                           alpha, beta, c_host, c_len, c_mode)


def _rust_gemm_call(ctx, a, b, out, sa, sb, so, trans_a, trans_b, alpha, beta,
                    c_host, c_len, c_mode) -> bool:
    from taichi import taichi_python

    a_host, _ = _rust_conv_operand(a, np.float32, sa)
    b_host, _ = _rust_conv_operand(b, np.float32, sb)
    y_host, y_copy = _rust_conv_operand(out, np.float32, so)
    try:
        taichi_python.gemm_f32(
            _addr(y_host), _addr(a_host), _addr(b_host),
            _addr(c_host) if c_host is not None else 0,
            so[0], (sa[1] if not trans_a else sa[0]), so[1],
            alpha=float(alpha), beta=float(beta),
            trans_a=bool(trans_a), trans_b=bool(trans_b),
            has_c=c_host is not None, c_len=int(c_len), c_mode=int(c_mode),
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(y_host).reshape(so))
    ctx.session._rust_matmul_used = True
    return True


def _lower_gemm(node: GraphNode, ctx: _Ctx) -> None:
    attrs = node.attrs
    a_name, b_name = node.inputs[0], node.inputs[1]
    sa, sb = ctx.shape_of(a_name), ctx.shape_of(b_name)
    so = ctx.infer_out(node, [sa, sb])
    trans_a = int(attrs.get("transA", 0))
    trans_b = int(attrs.get("transB", 0))
    alpha = float(attrs.get("alpha", 1.0))
    beta = float(attrs.get("beta", 1.0))
    has_c = len(node.inputs) > 2 and bool(node.inputs[2])
    a = ctx.device(a_name)
    b = ctx.device(b_name)
    out = ctx.alloc(node.output, so, F32)
    sc: Optional[Shape] = None
    if has_c:
        c_name = node.inputs[2]
        c = ctx.device(c_name)
        sc = ctx.shape_of(c_name)
    else:
        c = None
    if _try_rust_gemm(ctx, a, b, out, sa, sb, so, trans_a=bool(trans_a),
                      trans_b=bool(trans_b), alpha=alpha, beta=beta, c=c, sc=sc):
        return
    # Graph-pool fallback: `nu_gemm` indexes `c[idx]` over the whole (m, n) output,
    # so a broadcast bias must be expanded before it sees it. Sending a `(n,)` bias
    # straight through read past its end (segfault on LightGlue).
    if has_c and tuple(sc) != tuple(so) and beta != 0.0:
        c_arr = np.asarray(c.to_numpy() if hasattr(c, "to_numpy") else c,
                           dtype=np.float32).reshape(sc)
        expanded = np.ascontiguousarray(np.broadcast_to(c_arr, tuple(so)))
        bias_name = f"{node.output}__gemm_bias"
        c = ctx.session.upload(bias_name, expanded.reshape(-1))
        ctx.buffers[bias_name] = c
        ctx.shapes[bias_name] = tuple(so)
    elif has_c and tuple(sc) != tuple(so):
        has_c = False
    k = sa[1] if trans_a == 0 else sa[0]
    if not has_c:
        c = ctx.dummy
    ctx.module.run(
        "nu_gemm", a=a, b=b, c=c, y=out, m=so[0], k=k, n=so[1],
        trans_a=trans_a, trans_b=trans_b,
        alpha=alpha, beta=beta if has_c else 0.0,
        has_c=1 if has_c else 0,
    )


_RUST_REDUCE_CODES = {"ReduceMean": 0, "ReduceSum": 1, "ReduceMax": 2, "ReduceMin": 3,
                     "ReduceProd": 4, "ReduceSumSquare": 5}


def _try_rust_reduce(ctx: _Ctx, x, out, si, axis, op) -> bool:
    """Run an f32 single-axis Reduce through the Rust kernel when admissible.

    The native primitive covers Mean/Sum/Max/Min over one axis of a contiguous
    tensor. ReduceL2 has its own native kernel, but it is not part of the same
    code table, so it stays on the graph path here.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    code = _RUST_REDUCE_CODES.get(op)
    if code is None or not _rust_native_ready(ctx.session):
        return False
    if any(d <= 0 for d in si):
        return False
    out_shape = so_reduce_shape(si, axis)
    src_host, _ = _rust_conv_operand(x, np.float32, si)
    dst_host, y_copy = _rust_conv_operand(out, np.float32, out_shape)
    try:
        from taichi import taichi_python

        taichi_python.reduce_axis_f32(
            _addr(dst_host), _addr(src_host),
            product(si[:axis]) if axis else 1, si[axis],
            product(si[axis + 1:]) if axis + 1 < len(si) else 1,
            int(code), True,
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(dst_host).reshape(out_shape))
    ctx.session._rust_reduce_used = True
    return True


def so_reduce_shape(si, axis):
    return tuple(1 if i == axis else d for i, d in enumerate(si))


def _lower_reduce(node: GraphNode, ctx: _Ctx) -> None:
    op = node.op
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    if op == "ArgMax":
        if int(node.attrs.get("select_last_index", 0)) != 0:
            raise UnsupportedStepError("ArgMax with select_last_index != 0 is not supported")
        rank = len(si)
        axis = normalize_axis(int(node.attrs.get("axis", 0)), rank)
        if axis == rank - 1:
            ctx.module.run("nu_argmax_last", x=x, y=out, rows=product(si[:-1]), cols=si[-1])
            return
        # Move the reduced axis to the last dimension via generic transpose so
        # `nu_argmax_last` handles any axis without requiring a new pool kernel.
        perm = [i for i in range(rank) if i != axis] + [axis]
        tx_shape = tuple(si[p] for p in perm)
        tx = ctx.alloc_temp("__argmax_tx", tx_shape, ctx.session.plan.dtypes[node.inputs[0]])
        in_strides = [1] * rank
        for idx_s in range(rank - 2, -1, -1):
            in_strides[idx_s] = in_strides[idx_s + 1] * si[idx_s + 1]
        perm_strides = [in_strides[p] for p in perm]
        tkw = {"x": x, "y": tx, "total": product(tx_shape)}
        tkw.update({f"d{i}": v for i, v in enumerate(pad_to(tx_shape, 8))})
        tkw.update({f"s{i}": v for i, v in enumerate(pad_to(perm_strides, 8, 0))})
        ctx.module.run("nu_transpose_general", **tkw)
        ctx.module.run("nu_argmax_last", x=tx, y=out, rows=product(tx_shape[:-1]), cols=tx_shape[-1])
        return
    axes = node.attrs.get("axes")
    if axes is None and ctx.const_arg(node, 1) is not None:
        axes = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    rank = len(si)
    if axes is None or len(axes) == 0:
        # No axes attribute and no axes input: either the model genuinely reduces
        # everything, or an exporter trimmed the axes input and the declared
        # output shape is the only evidence left. Prefer the hint when it
        # contradicts the reduce-everything result.
        hint = ctx.session.plan.output_shapes.get(node.output)
        everywhere = tuple(1 for _ in si)
        if hint is not None and tuple(hint) != everywhere:
            axes = [i for i, d in enumerate(si)
                    if i < len(hint) and hint[i] == 1 and d != 1]
    if axes is None or len(axes) == 0:
        axes = list(range(rank))
    axes = sorted(normalize_axis(int(a), rank) for a in axes)
    kernel = _REDUCE_KERNELS[op]
    if len(axes) == rank:
        total = product(si)
        # Coalesced deterministic 2-stage reduction for large full-tensor
        # ReduceMean / ReduceSum on GPU: the single-thread loop over 1M+
        # elements took 186 ms on MX150, while inner=chunk gives coalesced
        # warp reads and equal-sized chunks keep ReduceMean mathematically exact.
        if (
            op in ("ReduceMean", "ReduceSum")
            and ctx.session.backend != "cpu"
            and total >= 4096
        ):
            chunk = 0
            for cand in (1024, 512, 256, 128, 64, 32):
                if total % cand == 0 and total // cand >= 16:
                    chunk = cand
                    break
            if chunk > 0:
                mid = total // chunk
                # If mid is still huge, insert a middle stage so no thread loops >1024x.
                tmp1 = ctx.alloc_temp(f"{node.output}__r2s1", (chunk,), out_dtype := ctx.session.plan.dtypes[node.output])
                ctx.module.run(kernel, x=x, y=tmp1, outer_size=1,
                               axis_dim=mid, inner_size=chunk)
                ctx.module.run(kernel, x=tmp1, y=out, outer_size=1,
                               axis_dim=chunk, inner_size=1)
                return
        # Deterministic single-axis reduction over the flattened tensor; the
        # atomic-accumulate variant is avoided because its summation order is
        # not reproducible and drifts from the reference by a large margin.
        if op == "ReduceSum":
            ctx.module.run("nu_reduce_sum", x=x, y=out, outer_size=1,
                           axis_dim=total, inner_size=1)
        elif op == "ReduceMean":
            ctx.module.run("nu_reduce_mean", x=x, y=out, outer_size=1,
                           axis_dim=total, inner_size=1)
        else:
            ctx.module.run(kernel, x=x, y=out, outer_size=1, axis_dim=total,
                           inner_size=1)
        return
    current = x
    current_shape = si
    for position, axis in enumerate(reversed(axes)):
        real_axis = axis if position == 0 else axis
        interim_shape = tuple(d for i, d in enumerate(current_shape) if i != real_axis)
        last = position == len(axes) - 1
        if last:
            interim = ctx.alloc(node.output, so, F32)
        else:
            interim = ctx.alloc(f"{node.output}__r{position}", interim_shape, F32)
        outer = product(current_shape[:real_axis]) if real_axis else 1
        inner = product(current_shape[real_axis + 1:]) if real_axis + 1 < len(current_shape) else 1
        if (position == 0 and _try_rust_reduce(ctx, current, interim,
                                               current_shape, real_axis, op)):
            pass
        else:
            ctx.module.run(kernel, x=current, y=interim, outer_size=outer,
                           axis_dim=current_shape[real_axis], inner_size=inner)
        current = interim
        current_shape = interim_shape
    if current_shape != so:
        ctx.module.run("nu_copy_f32", x=current, y=out, n=product(so))


def _try_rust_norm(ctx: _Ctx, x, out, si, axis, eps, scale, bias) -> bool:
    """Run an f32 LayerNormalization through the Rust normalize kernel.

    The native primitive normalises the axis between `outer` and `inner`, which is
    what a LayerNorm over a contiguous last axis reduces to. A non-f32 tensor or a
    buffer without a host array returns False and the graph kernel runs.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    if not _rust_native_ready(ctx.session):
        return False
    if axis + 1 != len(si) or any(d <= 0 for d in si):
        return False
    src_host, _ = _rust_conv_operand(x, np.float32, si)
    dst_host, y_copy = _rust_conv_operand(out, np.float32, si)
    scale_host = bias_host = None
    has_scale = bool(scale is not None and bias is not None)
    if has_scale:
        scale_host, _ = _rust_conv_operand(scale, np.float32, (si[axis],))
        bias_host, _ = _rust_conv_operand(bias, np.float32, (si[axis],))
    try:
        from taichi import taichi_python

        taichi_python.normalize_f32(
            _addr(dst_host), _addr(src_host),
            product(si[:axis]), si[axis],
            product(si[axis + 1:]) if axis + 1 < len(si) else 1,
            float(eps), 1 if has_scale else 0,
            0 if scale_host is None else _addr(scale_host),
            0 if bias_host is None else _addr(bias_host),
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(dst_host).reshape(si))
    ctx.session._rust_norm_used = True
    return True


def _try_rust_softmax(ctx: _Ctx, x, out, si, axis) -> bool:
    """Run an f32 Softmax through the Rust kernel when admissible."""
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    if not _rust_native_ready(ctx.session):
        return False
    if any(d <= 0 for d in si):
        return False
    src_host, _ = _rust_conv_operand(x, np.float32, si)
    dst_host, y_copy = _rust_conv_operand(out, np.float32, si)
    try:
        from taichi import taichi_python

        taichi_python.softmax_f32(
            _addr(dst_host), _addr(src_host),
            product(si[:axis]), si[axis],
            product(si[axis + 1:]) if axis + 1 < len(si) else 1,
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(dst_host).reshape(si))
    ctx.session._rust_softmax_used = True
    return True


def _try_rust_instance_norm(ctx: _Ctx, x, out, si, eps, scale, bias) -> bool:
    """Run an f32 rank-4 InstanceNormalization through the Rust kernel."""
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    if not _rust_native_ready(ctx.session):
        return False
    if len(si) != 4 or any(d <= 0 for d in si):
        return False
    src_host, _ = _rust_conv_operand(x, np.float32, si)
    dst_host, y_copy = _rust_conv_operand(out, np.float32, si)
    scale_host = bias_host = None
    has_scale = bool(scale is not None and bias is not None)
    if has_scale:
        scale_host, _ = _rust_conv_operand(scale, np.float32, (si[1],))
        bias_host, _ = _rust_conv_operand(bias, np.float32, (si[1],))
    try:
        from taichi import taichi_python

        taichi_python.instance_normalize_f32(
            _addr(dst_host), _addr(src_host),
            si[0] * si[1], si[2] * si[3], si[1], float(eps),
            1 if has_scale else 0,
            0 if scale_host is None else _addr(scale_host),
            0 if bias_host is None else _addr(bias_host),
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(dst_host).reshape(si))
    ctx.session._rust_instance_norm_used = True
    return True


def _lower_norm(node: GraphNode, ctx: _Ctx) -> None:
    op = node.op
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    eps = float(node.attrs.get("epsilon", 1e-5))
    if op == "InstanceNormalization":
        if ctx.session.plan.dtypes[node.inputs[0]] != F32:
            raise UnsupportedStepError("InstanceNormalization in this profile requires FP32 input")
        if len(si) != 4:
            raise UnsupportedStepError("InstanceNormalization in this profile requires rank-4 NCHW input")
        spatial = product(si[2:])
        if spatial <= 0:
            raise UnsupportedStepError("InstanceNormalization requires a non-empty spatial dimension")
        has_scale = len(node.inputs) > 1 and bool(node.inputs[1])
        has_bias = len(node.inputs) > 2 and bool(node.inputs[2])
        if has_scale:
            if ctx.session.plan.dtypes[node.inputs[1]] != F32:
                raise UnsupportedStepError("InstanceNormalization scale must be FP32")
            if ctx.shape_of(node.inputs[1]) != (si[1],):
                raise UnsupportedStepError("InstanceNormalization scale must have shape [channels]")
        if has_bias:
            if ctx.session.plan.dtypes[node.inputs[2]] != F32:
                raise UnsupportedStepError("InstanceNormalization bias must be FP32")
            if ctx.shape_of(node.inputs[2]) != (si[1],):
                raise UnsupportedStepError("InstanceNormalization bias must have shape [channels]")
        scale = ctx.device(node.inputs[1]) if has_scale else ctx.dummy
        bias = ctx.device(node.inputs[2]) if has_bias else ctx.dummy
        if _try_rust_instance_norm(ctx, x, out, si, eps,
                                   scale if has_scale else None,
                                   bias if has_bias else None):
            return
        # NOTE: the packet-4 candidate graph is deliberately NOT used. Measured
        # against a float64 reference at RAFT's real shapes it does not normalise
        # correctly: output std came out 1.63-1.65 where it must be 1.0, and
        # maxdiff was 2.9-3.7 absolute (2x64x180x240, 2x96x90x120, 2x64x4x8 all
        # wrong). The plain `nu_instance_norm` below matches the reference to
        # 2.5e-05 at the same shapes, so whatever the packet path saves in FP
        # ordering it loses in correctness. Re-enabling it requires a parity test
        # at real shapes first.
        ctx.module.run("nu_instance_norm", x=x, scale=scale, bias=bias, y=out,
                       n_batch=si[0], channels=si[1], spatial=si[2] * si[3],
                       eps=eps, has_scale=1 if has_scale else 0,
                       has_bias=1 if has_bias else 0, act=0)
        return
    if op == "LayerNormalization":
        axis = normalize_axis(int(node.attrs.get("axis", -1)), len(si))
        outer = product(si[:axis]) if axis else 1
        has_scale = len(node.inputs) > 1 and bool(node.inputs[1])
        has_bias = len(node.inputs) > 2 and bool(node.inputs[2])
        scale = ctx.device(node.inputs[1]) if has_scale else ctx.dummy
        bias = ctx.device(node.inputs[2]) if has_bias else ctx.dummy
        if _try_rust_norm(ctx, x, out, si, axis, eps,
                          scale if has_scale else None,
                          bias if has_bias else None):
            return
        # W6 measured: fast wins for axis 64/112 (1.2 vs 1.0 ms, 5.4 vs 3.9 ms) and
        # roughly ties at 32; at axis 24 the median is slower (single-pass overhead on
        # tiny rows) and at 128 the median is close but min is better. Keep fast only
        # where it measured clearly ahead.
        axis_dim = product(si[axis:])
        # W6e: nu_layer_norm_fast_un4 is slightly faster in isolation (64: 0.965->0.896,
        # 112: 2.521->2.243, 128: 2.156->1.968 ms) but changed end-to-end ORT DML parity
        # from 1.19e-6 to 1.61e-6 even with axis 24/32 kept generic (measured), so the
        # dispatch stays on nu_layer_norm_fast (1.19e-6) and the un4 kernel is not selected.
        use_fast = axis_dim >= 32 and "nu_layer_norm_fast" in ctx.session.pool_graph_names
        ctx.module.run("nu_layer_norm_fast" if use_fast else "nu_layer_norm",
                       x=x, scale=scale, bias=bias, y=out,
                       outer_size=outer, axis_dim=axis_dim, eps=eps,
                       has_scale=1 if has_scale else 0,
                       has_bias=1 if has_bias else 0, act=0)
        return
    if op == "BatchNormalization":
        ctx.module.run(
            "nu_batch_norm", x=x, scale=ctx.device(node.inputs[1]),
            bias=ctx.device(node.inputs[2]), mean=ctx.device(node.inputs[3]),
            var=ctx.device(node.inputs[4]), y=out, n_batch=si[0], channels=si[1],
            spatial=product(si[2:]), eps=eps, act=0,
        )
        return
    axis = normalize_axis(int(node.attrs.get("axis", -1)), len(si))
    outer = product(si[:axis]) if axis else 1
    inner = product(si[axis + 1:]) if axis + 1 < len(si) else 1
    kernel = "nu_softmax" if op == "Softmax" else "nu_log_softmax"
    if op == "Softmax" and _try_rust_softmax(ctx, x, out, si, axis):
        return
    ctx.module.run(kernel, x=x, y=out, outer_size=outer, axis_dim=si[axis], inner_size=inner)


def _lower_gather(node: GraphNode, ctx: _Ctx) -> None:
    data_name, index_name = node.inputs[0], node.inputs[1]
    data = ctx.device(data_name)
    data_dtype = ctx.session.plan.dtypes[data_name]
    index_dtype = ctx.session.plan.dtypes[index_name]
    dynamic_i64_indices = index_dtype == I64 and index_name in ctx.buffers
    native_path = (data_dtype == I64 or index_dtype == I64) and native_i64.available()
    if node.op == "Gather" and data_dtype == I64:
        indices = None  # Promoted/checked below, before any narrowing.
    elif node.op == "GatherElements" and index_dtype == I64:
        if native_path:
            indices = ctx.device(index_name)
        elif data_dtype not in (F32, I64) or not ctx.session.int64_candidate:
            raise UnsupportedStepError("INT64 GatherElements requires supported data dtype and CPU candidate graph")
        else:
            indices = ctx.device(index_name)
    elif node.op == "Gather" and dynamic_i64_indices:
        if native_path:
            indices = ctx.device(index_name)
        elif not ctx.session.int64_candidate or data_dtype not in (F32, I64):
            raise UnsupportedStepError("dynamic INT64 Gather indices require CPU candidate graph")
        else:
            indices = ctx.device(index_name)
    else:
        indices = ctx.device_i32(index_name)
    sd, si = ctx.shape_of(node.inputs[0]), ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [sd, si])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    axis = normalize_axis(int(node.attrs.get("axis", 0)), len(sd))
    outer = product(sd[:axis]) if axis else 1
    inner = product(sd[axis + 1:]) if axis + 1 < len(sd) else 1
    if node.op == "Gather":
        if data_dtype == I64 or (dynamic_i64_indices and index_dtype == I64):
            # `data` may be a compile-time constant with no device buffer yet;
            # the native path uploads it on demand. The index operand must itself
            # be i64 — a narrowed i32 buffer is a different layout.
            if native_i64.gather(ctx, node, data if data_name in ctx.buffers else None,
                                 indices, out, sd, si, so, axis):
                return
        if data_dtype == I64:
            if (not ctx.session.int64_candidate
                    or "nu_gather_i64_indices_i64_candidate" not in ctx.session.pool_graph_names):
                raise UnsupportedStepError("INT64 Gather data requires the checked CPU candidate graph")
            if index_dtype == I32:
                indices_i32 = ctx.device(index_name)
                indices = ctx.alloc_temp(f"__nu_gather_i64_indices_{node.index}", si, I64)
                ctx.module.run("nu_cast_i32_i64", x=indices_i32, y=indices, n=product(si))
            elif index_dtype == I64:
                indices = ctx.device(index_name)
            else:
                raise UnsupportedStepError(
                    f"INT64 Gather data with index dtype {index_dtype} is unsupported"
                )
            status = ctx.candidate_status()
            ctx.module.run("nu_gather_i64_indices_i64_candidate", data=data,
                           indices=indices, y=out, status=status, outer_size=outer,
                           indices_size=product(si), axis_dim=sd[axis], inner_size=inner)
            ctx.check_candidate_status(status, "Gather")
            return
        if dynamic_i64_indices:
            # Narrow the indices to i32 and use the plain gather.
            #
            # The candidate kernels below read `indices[ii]` with a *computed* i32
            # index, and this AOT backend returns element 0 for that expression on an
            # i64 buffer: measured standalone with indices `[0,3,7,9,2,5]`, the kernel
            # loaded 0 for every element while `indices[i]` with the loop variable
            # worked. LightGlue's `/extractor/Gather_9` (393216x128 gathered by a
            # 2x1024 i64 index) therefore produced 1024 identical rows and the whole
            # matcher went uniform. Casting first is exact for any index that fits i32,
            # which ONNX tensor axes always do; the i64 buffer is only used because the
            # graph declares it that way.
            indices_i32 = ctx.alloc_temp(f"__nu_gather_idx_i32_{node.index}", si, I32)
            ctx.module.run("nu_cast_i64_i32", x=indices, y=indices_i32,
                           n=product(si))
            ctx.module.run("nu_gather", data=data, indices=indices_i32, y=out,
                           outer_size=outer, indices_size=product(si),
                           axis_dim=sd[axis], inner_size=inner)
        elif data_dtype == I64:
            if not ctx.session.int64_candidate:
                raise UnsupportedStepError("INT64 Gather data requires the CPU candidate graph")
            ctx.module.run("nu_gather_i64_candidate", data=data, indices=indices, y=out,
                           outer_size=outer, indices_size=product(si),
                           axis_dim=sd[axis], inner_size=inner)
        else:
            ctx.module.run("nu_gather", data=data, indices=indices, y=out,
                           outer_size=outer, indices_size=product(si),
                           axis_dim=sd[axis], inner_size=inner)
    else:
        if data_dtype == F32 and index_dtype == I64:
            if not ctx.session.int64_candidate:
                raise UnsupportedStepError(
                    "INT64 GatherElements requires an enabled candidate pool"
                )
            idx_i32 = ctx.alloc_temp("__gather_el_idx_i32", si, I32)
            ctx.module.run("nu_cast_i64_i32", x=indices, y=idx_i32, n=product(si))
            ctx.module.run("nu_gather_elements", data=data, indices=idx_i32, y=out,
                           outer_size=outer, axis_dim_data=sd[axis],
                           axis_dim_idx=si[axis], inner_size=inner)
        elif index_dtype == I64 or data_dtype == I64:
            if not ctx.session.int64_candidate:
                raise UnsupportedStepError(
                    "INT64 GatherElements requires an enabled candidate pool"
                )
            idx_buf = indices
            if index_dtype != I64:
                idx_buf = ctx.alloc_temp("__gather_el_idx_i64", si, I64)
                ctx.module.run("nu_cast_i32_i64", x=indices, y=idx_buf, n=product(si))
            status = ctx.candidate_status()
            kernel = ("nu_gather_elements_i64_data_i64_indices_candidate"
                      if data_dtype == I64 else "nu_gather_elements_i64_indices_candidate")
            ctx.module.run(kernel, data=data,
                           indices=idx_buf, y=out, status=status, outer_size=outer,
                           axis_dim_data=sd[axis], axis_dim_idx=si[axis], inner_size=inner)
            ctx.check_candidate_status(status, "GatherElements")
        else:
            ctx.module.run("nu_gather_elements", data=data, indices=indices, y=out,
                           outer_size=outer, axis_dim_data=sd[axis],
                           axis_dim_idx=si[axis], inner_size=inner)


def _try_rust_split(ctx: _Ctx, x, out, si, so, axis, offset, size) -> bool:
    """`Split` along one axis through the Rust band-copy kernel (f32).

    The pool kernel `nu_copy_split_axis` measured 152 ms on LightGlue's
    `(2, 129, 384, 512)` split; the Rust kernel is a per-block memcpy and takes
    ~10 ms. Only f32 and zero-copy operands qualify: a device buffer or an i64
    tensor keeps the graph path unchanged.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False
    if not _rust_native_ready(ctx.session):
        return False
    source = _rust_operand_nocopy(x, si)
    target = _rust_operand_nocopy(out, so)
    if source is None or target is None:
        return False
    try:
        from taichi import taichi_python

        taichi_python.split_axis_f32(
            _addr(target), _addr(source), [int(v) for v in si],
            int(axis), int(offset), int(size),
        )
    except Exception:
        return False
    ctx.session._rust_movement_used = True
    return True


def _try_rust_concat(ctx: _Ctx, parts, shapes, out, so, axis) -> bool:
    """`Concat` through the Rust band-copy kernel (f32, zero-copy only)."""
    if _rust_kernels_use_device_buffers(ctx.session):
        return False
    if not _rust_native_ready(ctx.session):
        return False
    target = _rust_operand_nocopy(out, so)
    if target is None:
        return False
    hosts = []
    for part, shape in zip(parts, shapes):
        host = _rust_operand_nocopy(part, shape)
        if host is None:
            return False
        hosts.append(host)
    try:
        from taichi import taichi_python

        taichi_python.concat_f32(
            _addr(target), [_addr(h) for h in hosts],
            [[int(v) for v in shape] for shape in shapes], int(axis),
        )
    except Exception:
        return False
    ctx.session._rust_movement_used = True
    return True


def _lower_concat(node: GraphNode, ctx: _Ctx) -> None:
    first_shape = ctx.shape_of(node.inputs[0])
    axis = normalize_axis(int(node.attrs["axis"]), len(first_shape))
    so = ctx.infer_out(node, [ctx.shape_of(n) for n in node.inputs])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    is_i64 = ctx.session.plan.dtypes[node.output] == I64
    if is_i64 and not ctx.session.int64_candidate:
        shapes = [ctx.shape_of(name) for name in node.inputs]
        parts = [ctx.device(name) for name in node.inputs]
        if native_i64.concat(ctx, node, parts, out, shapes, so, axis):
            return
        raise UnsupportedStepError("INT64 Concat requires the isolated CPU candidate pool")
    outer = product(so[:axis]) if axis else 1
    inner = product(so[axis + 1:]) if axis + 1 < len(so) else 1
    if not is_i64 and ctx.session.plan.dtypes[node.inputs[0]] == F32:
        parts = [ctx.device(name) for name in node.inputs]
        shapes = [ctx.shape_of(name) for name in node.inputs]
        if _try_rust_concat(ctx, parts, shapes, out, so, axis):
            return
    pool_names = ctx.session.pool_graph_names
    if len(node.inputs) == 2:
        dim_a = ctx.shape_of(node.inputs[0])[axis]
        dim_b = ctx.shape_of(node.inputs[1])[axis]
        if not is_i64 and outer == 1 and "nu_concat2_contig" in pool_names:
            # W3: outer==1 -> y = [a, b] is two contiguous copies (no odometer/div).
            ctx.module.run("nu_concat2_contig", a=ctx.device(node.inputs[0]),
                           b=ctx.device(node.inputs[1]), y=out,
                           n_a=dim_a * inner, n_b=dim_b * inner)
            return
        ctx.module.run("nu_concat2_i64_candidate" if is_i64 else "nu_concat2", a=ctx.device(node.inputs[0]),
                       b=ctx.device(node.inputs[1]), y=out, outer_size=outer,
                       dim_a=dim_a, dim_b=dim_b, inner_size=inner)
        return
    offset = 0
    inputs = node.inputs
    if not is_i64 and outer == 1 and "nu_concat4_contig" in pool_names:
        idx = 0
        while idx < len(inputs):
            rem = len(inputs) - idx
            if rem >= 3:
                n0, n1, n2, n3 = inputs[idx], inputs[idx + 1], inputs[idx + 2], (
                    inputs[idx + 3] if rem >= 4 else inputs[idx]
                )
                s0 = ctx.shape_of(n0)[axis]
                s1 = ctx.shape_of(n1)[axis]
                s2 = ctx.shape_of(n2)[axis]
                s3 = ctx.shape_of(n3)[axis] if rem >= 4 else 0
                ctx.module.run(
                    "nu_concat4_contig",
                    a=ctx.device(n0),
                    b=ctx.device(n1),
                    c=ctx.device(n2),
                    d=ctx.device(n3),
                    dst=out,
                    dst_offset=offset * inner,
                    n_a=s0 * inner,
                    n_b=s1 * inner,
                    n_c=s2 * inner,
                    n_d=s3 * inner,
                )
                offset += s0 + s1 + s2 + s3
                idx += 4 if rem >= 4 else 3
                continue
            name = inputs[idx]
            shape = ctx.shape_of(name)
            ctx.module.run(
                "nu_copy_concat_contig",
                src=ctx.device(name),
                dst=out,
                n=shape[axis] * inner,
                dst_offset=offset * inner,
            )
            offset += shape[axis]
            idx += 1
        return
    for name in inputs:
        shape = ctx.shape_of(name)
        if not is_i64 and outer == 1 and "nu_copy_concat_contig" in pool_names:
            ctx.module.run("nu_copy_concat_contig", src=ctx.device(name), dst=out,
                           n=shape[axis] * inner, dst_offset=offset * inner)
        else:
            ctx.module.run("nu_copy_concat_axis_i64_candidate" if is_i64 else "nu_copy_concat_axis", src=ctx.device(name), dst=out,
                           outer_size=outer, src_axis_dim=shape[axis],
                           dst_axis_dim=so[axis], axis_offset=offset, inner_size=inner)
        offset += shape[axis]


def _lower_split(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    is_i64 = ctx.session.plan.dtypes[node.inputs[0]] == I64
    axis = normalize_axis(int(node.attrs.get("axis", 0)), len(si))
    split = node.attrs.get("split")
    if split is None and ctx.const_arg(node, 1) is not None:
        split = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    if split is None:
        count = int(node.attrs.get("num_outputs", len(node.outputs)))
        sizes = [si[axis] // count] * count
    else:
        sizes = [int(v) for v in split]
    outer = product(si[:axis]) if axis else 1
    inner = product(si[axis + 1:]) if axis + 1 < len(si) else 1
    if is_i64 and not ctx.session.int64_candidate and native_i64.available():
        offset = 0
        for name, size in zip(node.outputs, sizes):
            out_shape = tuple(size if i == axis else d for i, d in enumerate(si))
            out = ctx.alloc(name, out_shape, ctx.session.plan.dtypes[name])
            if not native_i64.split(ctx, node, x, out, si, out_shape, axis, offset):
                raise UnsupportedStepError("INT64 Split requires the isolated CPU candidate pool")
            offset += size
        return
    if is_i64 and not ctx.session.int64_candidate:
        raise UnsupportedStepError("INT64 Split requires the isolated CPU candidate pool")
    offset = 0
    for name, size in zip(node.outputs, sizes):
        out_shape = tuple(size if i == axis else d for i, d in enumerate(si))
        out = ctx.alloc(name, out_shape, ctx.session.plan.dtypes[name])
        if (not is_i64 and ctx.session.plan.dtypes[node.inputs[0]] == F32
                and _try_rust_split(ctx, x, out, si, out_shape, axis, offset, size)):
            offset += size
            continue
        if not is_i64 and outer == 1 and "nu_slice_contig" in ctx.session.pool_graph_names:
            # W4: outer==1 -> the split chunk is a contiguous block of src.
            ctx.module.run("nu_slice_contig", src=x, dst=out, n=size * inner, src_offset=offset * inner)
            offset += size
            continue
        ctx.module.run("nu_copy_split_axis_i64_candidate" if is_i64 else "nu_copy_split_axis", src=x, dst=out, outer_size=outer,
                       src_axis_dim=si[axis], dst_axis_dim=size,
                       axis_offset=offset, inner_size=inner)
        offset += size


def _lower_reorder(node: GraphNode, ctx: _Ctx) -> None:
    """nchwc block-layout marker: keep NCHW, but honour the declared channel count.

    The blocked Conv pads its output up to a multiple of the block size, so the
    physical tensor can carry more channels than the graph means (`channels=1` over
    8 physical channels, `channels=36` over 40). The tensor contents are already
    NCHW, so only a channel-prefix slice is needed; when the declared count matches
    the physical count the value passes through untouched.
    """
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    if tuple(so) != tuple(si) and len(si) == 4 and so[1] < si[1]:
        ctx.module.run("nu_slice_axis", src=x, dst=out, outer_size=si[0],
                       src_axis_dim=si[1], dst_axis_dim=so[1], start=0, step=1,
                       inner_size=si[2] * si[3])
        return
    ctx.module.run("nu_copy_f32", x=x, y=out, n=product(so))


def _lower_slice(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    is_i64 = ctx.session.plan.dtypes[node.inputs[0]] == I64
    starts = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    ends = [int(v) for v in np.asarray(ctx.const_arg(node, 2)).ravel()]
    axes = (
        [int(v) for v in np.asarray(ctx.const_arg(node, 3)).ravel()]
        if ctx.const_arg(node, 3) is not None
        else list(range(len(starts)))
    )
    steps = (
        [int(v) for v in np.asarray(ctx.const_arg(node, 4)).ravel()]
        if ctx.const_arg(node, 4) is not None
        else [1] * len(starts)
    )
    if is_i64 and not ctx.session.int64_candidate:
        if len(axes) == 1:
            so_native = ctx.infer_out(node, [si])
            output = ctx.alloc(node.output, so_native, ctx.session.plan.dtypes[node.output])
            if native_i64.slice_axis(
                ctx, node, x, output, si, so_native,
                normalize_axis(axes[0], len(si)), starts[0], steps[0],
            ):
                return
        raise UnsupportedStepError("INT64 Slice requires the isolated CPU candidate pool")
    so = ctx.infer_out(node, [si])
    pool_names = ctx.session.pool_graph_names
    # Single-pass 4D NCHW crop fast path for multi-axis step==1 Slice (eliminates
    # chaining nu_slice_axis + nu_slice_rows and the intermediate buffer).
    if (not is_i64 and len(si) == 4 and len(starts) > 1
            and all(int(s) == 1 for s in steps)
            and "nu_slice_4d_crop" in pool_names):
        st4 = [0, 0, 0, 0]
        cnt4 = list(si)
        valid_4d = True
        for start, end, raw_axis in zip(starts, ends, axes):
            axis = normalize_axis(raw_axis, 4)
            dim = si[axis]
            rs = start + dim if start < 0 else start
            re = end + dim if end < 0 else end
            rs = max(0, min(rs, dim))
            re = max(0, min(re, dim))
            cnt = max(0, re - rs)
            if axis < 0 or axis >= 4:
                valid_4d = False
                break
            st4[axis] = rs
            cnt4[axis] = cnt
        if valid_4d and tuple(cnt4) == so:
            out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
            ctx.module.run(
                "nu_slice_4d_crop", src=x, dst=out,
                n_out=so[0], c_out=so[1], h_out=so[2], w_out=so[3],
                c_src=si[1], h_src=si[2], w_src=si[3],
                n_start=st4[0], c_start=st4[1], h_start=st4[2], w_start=st4[3],
            )
            return
    current = x
    current_shape = si
    for position, (start, end, raw_axis, step) in enumerate(zip(starts, ends, axes, steps)):
        axis = normalize_axis(raw_axis, len(si))
        dim = current_shape[axis]
        resolved_start = start + dim if start < 0 else start
        resolved_end = end + dim if end < 0 else end
        if step > 0:
            resolved_start = max(0, min(resolved_start, dim))
            resolved_end = max(0, min(resolved_end, dim))
            count = max(0, -(-(resolved_end - resolved_start) // step))
        else:
            resolved_start = max(-1, min(resolved_start, dim - 1))
            resolved_end = max(-1, resolved_end)
            count = max(0, -(-(resolved_start - resolved_end) // (-step)))
        out_shape = tuple(count if i == axis else d for i, d in enumerate(current_shape))
        last = position == len(starts) - 1
        name = node.output if last else f"{node.output}__s{position}"
        out = ctx.alloc(name, out_shape, ctx.session.plan.dtypes[node.output])
        outer = product(current_shape[:axis]) if axis else 1
        inner = product(current_shape[axis + 1:]) if axis + 1 < len(current_shape) else 1
        pool_names = ctx.session.pool_graph_names
        if not is_i64 and step == 1 and outer == 1 and "nu_slice_contig" in pool_names:
            # W4: outer==1, step==1 -> one contiguous block copy with an offset.
            ctx.module.run("nu_slice_contig", src=current, dst=out, n=count * inner,
                           src_offset=resolved_start * inner)
        elif not is_i64 and step == 1 and inner == 1 and "nu_slice_rows" in pool_names:
            # W4: inner==1, step==1 -> row-wise copy, 2-D grid, no div/mod.
            ctx.module.run("nu_slice_rows", src=current, dst=out, outer_size=outer,
                           src_axis_dim=current_shape[axis], dst_axis_dim=count,
                           start=resolved_start)
        else:
            ctx.module.run("nu_slice_axis_i64_candidate" if is_i64 else "nu_slice_axis", src=current, dst=out, outer_size=outer,
                           src_axis_dim=current_shape[axis], dst_axis_dim=count,
                           start=resolved_start, step=step, inner_size=inner)
        current = out
        current_shape = out_shape
    if current_shape != so:
        ctx.module.run("nu_copy_i64_candidate" if is_i64 else "nu_copy_f32", x=current, y=ctx.buffers[node.output],
                       n=product(so))


def _lower_pad(node: GraphNode, ctx: _Ctx) -> None:
    mode = str(node.attrs.get("mode", "constant"))
    if mode not in ("constant", "edge", "reflect", "replicate"):
        raise UnsupportedStepError(f"Pad mode {mode} is not admitted")
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    pads = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    if len(si) != 4:
        raise UnsupportedStepError(f"Pad admits rank-4 inputs only, got {si}")
    if mode == "constant":
        value = 0.0
        if ctx.const_arg(node, 2) is not None:
            value = float(np.asarray(ctx.const_arg(node, 2)).ravel()[0])
        ctx.module.run("nu_pad_4d_constant", x=x, y=out, nc=si[0] * si[1],
                       h_in=si[2], w_in=si[3], h_out=so[2], w_out=so[3],
                       pad_top=pads[2], pad_left=pads[3], value=value)
    else:
        # `edge` repeats the border sample, `reflect` mirrors without repeating it.
        # ONNX has no separate `replicate`; exporters use it for `edge`, so both map
        # to the clamp path.
        kernel_mode = 1 if mode == "reflect" else 0
        ctx.module.run("nu_pad_4d_edge", x=x, y=out, nc=si[0] * si[1],
                       h_in=si[2], w_in=si[3], h_out=so[2], w_out=so[3],
                       pad_top=pads[2], pad_left=pads[3], mode=kernel_mode)


def _try_rust_movement(ctx: _Ctx, x, out, si, so, perm) -> bool:
    """Run an f32 Transpose through the Rust movement kernel when admissible.

    The native primitive takes the same map the graph kernel derives: output axis
    `i` walks the source axis `perm[i]`, so the strides are the source's
    contiguous strides permuted into output order. A rank above 8 or a non-f32
    tensor returns False and the graph kernel runs.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False

    if not _rust_native_ready(ctx.session):
        return False
    if len(si) != len(so) or len(si) > 8 or sorted(perm) != list(range(len(si))):
        return False
    src_host, _ = _rust_conv_operand(x, np.float32, si)
    dst_host, y_copy = _rust_conv_operand(out, np.float32, so)
    try:
        from taichi import taichi_python

        own = [1] * len(si)
        running = 1
        for axis in range(len(si) - 1, -1, -1):
            own[axis] = running
            running *= si[axis]
        mapped = [own[int(p)] for p in perm]
        taichi_python.movement_f32(
            _addr(dst_host), _addr(src_host), [int(v) for v in so],
            product(si), 0, [int(v) for v in mapped],
        )
    except Exception:
        return False
    if y_copy:
        out.write(np.asarray(dst_host).reshape(so))
    ctx.session._rust_movement_used = True
    return True


def _transpose_2d_plan(dims8, strides8):
    """Return (rows, cols) when the 8-dim permutation is a 2-D transpose (W5).

    A 2-D transpose is x[row * cols + col] -> y[col * rows + row].  The plan is
    checked against the padded (dims, mapped strides) arrays produced by
    _lower_transpose: active dims are split into an inner group A (row-major with
    base-1 strides) and an outer group B (row-major scaled by prod(A)).  Anything
    else returns None and the generic odometer kernel runs.
    """
    act = [i for i in range(len(dims8)) if dims8[i] > 1]
    if len(act) < 2:
        return None
    def _prod(xs):
        out = 1
        for v in xs:
            out *= int(v)
        return out
    for t in range(1, len(act)):
        a = act[:t]
        b = act[t:]
        da = [int(dims8[i]) for i in a]
        db = [int(dims8[i]) for i in b]
        sa = [int(strides8[i]) for i in a]
        sb = [int(strides8[i]) for i in b]
        ok = True
        for j, idx in enumerate(a):
            want = _prod(da[j + 1:])
            if sa[j] != want:
                ok = False
                break
        if not ok:
            continue
        pa = _prod(da)
        for j, idx in enumerate(b):
            want = _prod(db[j + 1:]) * pa
            if sb[j] != want:
                ok = False
                break
        if ok:
            return (_prod(db), pa)
    return None

def _lower_transpose(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    # A NonZero input has a data-dependent extent along the column axis. Downstream
    # Transpose/Split/Squeeze read that extent from the *actual* nonzero count, not
    # from the plan's capacity: LightGlue's matcher emitted `(2, 2048)` here while ORT
    # gave `(2, 971)`, and every later op inherited the padded width. Resolve the real
    # length before allocating anything downstream.
    src_name = node.inputs[0]
    if src_name in ctx.session.plan.data_dependent and src_name in ctx.session.live_nonzero_counts():
        si = (si[0], ctx.session.nonzero_length(src_name))
        ctx.shapes[src_name] = si
        so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    perm = node.attrs.get("perm")
    if perm is None:
        perm = list(range(len(si)))[::-1]
    strides = [1] * len(si)
    running = 1
    for axis in range(len(si) - 1, -1, -1):
        strides[axis] = running
        running *= si[axis]
    mapped = [strides[int(p)] for p in perm]
    kwargs_dims = pad_to(so, 8)
    kwargs_strides = pad_to(mapped, 8, 0)
    kwargs = {"x": x, "y": out, "total": product(so)}
    kwargs.update({f"d{i}": v for i, v in enumerate(kwargs_dims)})
    kwargs.update({f"s{i}": v for i, v in enumerate(kwargs_strides)})
    if ctx.session.plan.dtypes[node.inputs[0]] == I64:
        if not ctx.session.int64_candidate:
            if native_i64.transpose(ctx, node, x, out, si, so, perm):
                return
            raise UnsupportedStepError("INT64 Transpose requires the isolated CPU candidate pool")
        ctx.module.run("nu_transpose_general_i64_candidate", **kwargs)
    else:
        if _try_rust_movement(ctx, x, out, si, so, perm):
            return
        if "nu_transpose_4x4" in ctx.session.pool_graph_names:
            plan2d = _transpose_2d_plan(kwargs_dims, kwargs_strides)
            if plan2d is not None:
                rows, cols = plan2d
                if rows % 4 == 0 and cols % 4 == 0:
                    # W5: 4x4 register-tiled transpose (rows = src rows, cols = src cols).
                    ctx.module.run("nu_transpose_4x4", x=x, y=out, rows=rows, cols=cols,
                                   src_stride=cols, dst_stride=rows,
                                   src_offset=0, dst_offset=0)
                    return
        ctx.module.run("nu_transpose_general", **kwargs)


def _lower_expand(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    kwargs = {"x": x, "y": out, "total": product(so)}
    kwargs.update({f"d{i}": v for i, v in enumerate(pad_to(so, 8))})
    kwargs.update({f"s{i}": v for i, v in enumerate(pad_to(broadcast_strides(si, so), 8, 0))})
    in_dtype = ctx.session.plan.dtypes[node.inputs[0]]
    if in_dtype == I64:
        if not ctx.session.int64_candidate:
            if si != so and native_i64.expand(ctx, node, x, out, si, so):
                return
            raise UnsupportedStepError("INT64 Expand requires the isolated CPU candidate pool")
        ctx.module.run("nu_transpose_general_i64_candidate", **kwargs)
    elif in_dtype == I32:
        if not ctx.session.int64_candidate:
            raise UnsupportedStepError("INT32 Expand requires an enabled candidate pool")
        x_i64 = ctx.alloc_temp("__expand_i32_src_i64", si, I64)
        y_i64 = ctx.alloc_temp("__expand_i32_dst_i64", so, I64)
        ctx.module.run("nu_cast_i32_i64", x=x, y=x_i64, n=product(si))
        ikw = dict(kwargs, x=x_i64, y=y_i64)
        ctx.module.run("nu_transpose_general_i64_candidate", **ikw)
        ctx.module.run("nu_cast_i64_i32", x=y_i64, y=out, n=product(so))
    else:
        ctx.module.run("nu_transpose_general", **kwargs)


def _lower_tile(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out_dtype = ctx.session.plan.dtypes[node.output]
    out = ctx.alloc(node.output, so, out_dtype)
    repeats = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    rank = max(len(si), len(repeats))
    padded_in = pad_to(si, rank)
    padded_rep = pad_to(repeats, rank)
    if out_dtype == I64:
        if not ctx.session.int64_candidate:
            raise UnsupportedStepError("INT64 Tile requires an enabled candidate pool")
        # When every repeated axis has size 1, Tile is identical to Expand.
        if all(r == 1 or d == 1 for d, r in zip(padded_in, padded_rep)):
            kwargs = {"x": x, "y": out, "total": product(so)}
            kwargs.update({f"d{i}": v for i, v in enumerate(pad_to(so, 8))})
            kwargs.update({f"s{i}": v for i, v in enumerate(pad_to(broadcast_strides(si, so), 8, 0))})
            ctx.module.run("nu_transpose_general_i64_candidate", **kwargs)
            return
        raise UnsupportedStepError(
            f"INT64 Tile with repeated non-unit axis is not yet lowered (shape={si}, repeats={repeats})"
        )
    inner = [padded_in[i] for i in range(rank)]
    kwargs = {"x": x, "y": out, "total": product(so)}
    kwargs.update({f"d{i}": v for i, v in enumerate(pad_to(so, 8))})
    kwargs.update({f"i{i}": v for i, v in enumerate(pad_to(inner, 8, 1))})
    kwargs.update({f"t{i}": v for i, v in enumerate(pad_to(padded_rep, 8, 1))})
    ctx.module.run("nu_tile_general", **kwargs)


def _lower_space_to_depth(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    mode = str(node.attrs.get("mode", "DCR") or "DCR")
    if mode not in ("DCR", "CRD"):
        raise UnsupportedStepError(
            f"{node.op}: mode {mode!r} is not \"DCR\" or \"CRD\""
        )
    block = int(node.attrs["blocksize"])
    if node.op == "SpaceToDepth":
        if mode != "DCR":
            raise UnsupportedStepError(
                "SpaceToDepth: only the DCR mode has a lowering in this build"
            )
        ctx.module.run("nu_space_to_depth", x=x, y=out, n_batch=si[0], channels=si[1],
                       h=si[2], w=si[3], block=block)
        return
    ctx.module.run("nu_depth_to_space", x=x, y=out, n_batch=si[0], channels=si[1],
                   h=si[2], w=si[3], block=block,
                   channel_major=1 if mode == "CRD" else 0)


def _lower_pool(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    if node.op == "GlobalAveragePool":
        ctx.module.run("nu_global_average_pool2d", x=x, y=out, n_batch=si[0],
                       channels=si[1], spatial=product(si[2:]))
        return
    kernel = [int(v) for v in node.attrs["kernel_shape"]]
    strides = [int(v) for v in node.attrs.get("strides", (1, 1))]
    dilations = [int(v) for v in node.attrs.get("dilations", (1, 1))]
    pads = [int(v) for v in node.attrs.get("pads", (0,) * (2 * len(kernel)))]
    if len(pads) == len(kernel):
        pads = pads + pads
    if node.op == "AveragePool":
        vertical_graph = "nu_average_pool2d_2x2_vertical_candidate"
        has_vertical_candidate = (
            ctx.session.int64_candidate
            and vertical_graph in ctx.session.pool_graph_names
        )
        if has_vertical_candidate:
            vertical_candidate_matches = (
                node.domain == "ai.onnx"
                and ctx.session.plan.dtypes[node.inputs[0]] == F32
                and len(si) == 4
                and all(dimension > 0 for dimension in si)
                and kernel == [2, 2]
                and strides == [2, 2]
                and pads == [0, 0, 0, 0]
                and str(node.attrs.get("auto_pad", "NOTSET")) == "NOTSET"
                and int(node.attrs.get("ceil_mode", 0)) == 0
                and int(node.attrs.get("count_include_pad", 0)) == 1
                and so == (si[0], si[1], si[2] // 2, si[3] // 2)
            )
            if vertical_candidate_matches:
                ctx.module.run(
                    vertical_graph, x=x, y=out, n_batch=si[0], channels=si[1],
                    h=si[2], w=si[3], oh=so[2], ow=so[3],
                )
                return
            # The V18 candidate pool carries both reduction-order graphs. If
            # the exact vertical-order guard misses, continue to normal lowering.
        elif (ctx.session.int64_candidate and kernel == [2, 2]
                and "nu_average_pool2d_2x2_pair_candidate" in ctx.session.pool_graph_names):
            ctx.module.run(
                "nu_average_pool2d_2x2_pair_candidate", x=x, y=out,
                n_batch=si[0], channels=si[1], h=si[2], w=si[3],
                oh=so[2], ow=so[3], sh=strides[0], sw=strides[1],
                ph=pads[0], pw=pads[1],
                count_include_pad=int(node.attrs.get("count_include_pad", 0)),
            )
            return
        ctx.module.run("nu_average_pool2d", x=x, y=out, n_batch=si[0],
                       channels=si[1], h=si[2], w=si[3], oh=so[2], ow=so[3],
                       kh=kernel[0], kw=kernel[1], sh=strides[0], sw=strides[1],
                       ph=pads[0], pw=pads[1],
                       count_include_pad=int(node.attrs.get("count_include_pad", 0)))
    else:
        ctx.module.run("nu_max_pool2d", x=x, y=out, n_batch=si[0], channels=si[1],
                       h=si[2], w=si[3], oh=so[2], ow=so[3], kh=kernel[0],
                       kw=kernel[1], sh=strides[0], sw=strides[1],
                       ph=pads[0], pw=pads[1], dh=dilations[0], dw=dilations[1])


def _try_rust_resize(ctx: _Ctx, x, out, si, so, mode, ctm, nearest_mode) -> bool:
    """`Resize` f32 NCHW through the Rust kernel (zero-copy operands only).

    The pool kernel `nu_resize_2d` measured 272 ms on `(2, 64, 192, 256) -> 384x512`
    against ~15 ms of memory bandwidth; the Rust kernel is parallel over planes.
    Only mode linear/nearest, 4-D NCHW, f32 and host-backed operands qualify.
    """
    if _rust_kernels_use_device_buffers(ctx.session):
        return False
    if not _rust_native_ready(ctx.session):
        return False
    if len(si) != 4 or len(so) != 4:
        return False
    source = _rust_operand_nocopy(x, si)
    target = _rust_operand_nocopy(out, so)
    if source is None or target is None:
        return False
    try:
        from taichi import taichi_python

        if mode == 0:
            taichi_python.resize_linear_f32(
                _addr(target), _addr(source),
                n=int(si[0]), c=int(si[1]), h=int(si[2]), w=int(si[3]),
                oh=int(so[2]), ow=int(so[3]),
                ctm=int(ctm), align_corners=(ctm == 2),
            )
        else:
            taichi_python.resize_nearest_f32(
                _addr(target), _addr(source),
                n=int(si[0]), c=int(si[1]), h=int(si[2]), w=int(si[3]),
                oh=int(so[2]), ow=int(so[3]),
                ctm=int(ctm), nearest_mode=int(nearest_mode),
                align_corners=(ctm == 2),
            )
    except Exception:
        return False
    ctx.session._rust_movement_used = True
    return True


def _lower_resize(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    scales = ctx.const_arg(node, 2)
    if scales is None:
        # The kernel divides the output coordinate by the scale, so the scale must be
        # out/in (ONNX `scales` semantics: 8.0 for a 128 -> 1024 upsample). Computing
        # in/out here inverted every lookup and clamped the whole image to the border.
        scale_h = so[2] / si[2] if si[2] else 1.0
        scale_w = so[3] / si[3] if si[3] else 1.0
    else:
        values = [float(v) for v in np.asarray(scales).ravel()]
        scale_h, scale_w = values[2], values[3]
    mode_attr = str(node.attrs.get("mode", "nearest"))
    mode = 0 if mode_attr in ("linear", "bilinear") else 1
    ctm_attr = str(node.attrs.get("coordinate_transformation_mode", "half_pixel"))
    # The Rust kernel numbers the transforms differently from the graph kernel
    # (Rust: half_pixel 0, asymmetric 1, align_corners 2), so map explicitly.
    rust_ctm = {"half_pixel": 0, "asymmetric": 1, "align_corners": 2}.get(ctm_attr, 0)
    nearest_attr = str(node.attrs.get("nearest_mode", "round_prefer_floor"))
    rust_nearest = {
        "round_prefer_floor": 0, "round_prefer_ceil": 1, "floor": 2, "ceil": 3,
    }.get(nearest_attr, 0)
    # The Rust kernel derives its own sampling grid from `oh/ow` and does not need
    # the ONNX scales; the earlier gate compared `scale_h` (out/in) against `si/so`
    # (in/out), which are inverses, so the Rust path only ever ran at scale 1 and
    # every real Resize fell back to `nu_resize_2d` (140 ms/call measured).
    if (mode in (0, 1) and ctm_attr in ("half_pixel", "asymmetric", "align_corners")
            and len(si) == 4 and ctx.session.plan.dtypes[node.inputs[0]] == F32
            and _try_rust_resize(ctx, x, out, si, so, mode, rust_ctm, rust_nearest)):
        return
    half_pixel = {"half_pixel": 1, "asymmetric": 0, "align_corners": 2}.get(ctm_attr, 1)
    ctx.module.run("nu_resize_2d", x=x, y=out, n_batch=si[0], channels=si[1],
                   h_in=si[2], w_in=si[3], h_out=so[2], w_out=so[3],
                   scale_h=scale_h, scale_w=scale_w, mode=mode, half_pixel=half_pixel,
                   nearest_mode=rust_nearest)


def _lower_topk(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    k = int(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
    axis = normalize_axis(int(node.attrs.get("axis", -1)), len(si))
    output_shape = tuple(k if i == axis else d for i, d in enumerate(si))
    values = ctx.alloc(node.outputs[0], output_shape, F32)
    index_dtype = ctx.session.plan.dtypes[node.outputs[1]]
    if index_dtype == I64:
        # Last-axis TopK keeps its indices in i32 and widens them afterwards.
        #
        # The AOT backend cannot be trusted with a loop that stores f32 *and* i64 in
        # the same iteration: measured in isolation, adding the i64 store turns the
        # f32 value into an integer (`127.349556` -> `127.0`), because the value's
        # slot is read back as i32 and the F32 store arm then runs `fcvt_from_sint`.
        # `nu_topk_last` writes f32 values and i32 indices only, which is exact, and
        # `nu_cast_i32_i64` widens the selection afterwards over just `rows * k`
        # elements. The i64-candidate kernel stays for the non-last-axis case.
        if axis == len(si) - 1:
            # Native TopK first: the pool kernel `nu_topk_last` measured 2.7 s on
            # LightGlue's extractor (2 x 196608 -> k=1024), the Rust kernel 10 ms.
            if native_i64.topk_last(
                ctx, node, x, values, ctx.alloc(node.outputs[1], output_shape, I64),
                product(si[:-1]), si[-1], k, ctx.session.plan.dtypes[node.inputs[0]],
            ):
                return
            inner_i32 = ctx.alloc(f"{node.outputs[1]}__i32", output_shape, I32)
            taken = ctx.alloc(f"{node.outputs[0]}__taken",
                              (product(si[:-1]) * si[-1],), I32)
            ctx.module.run("nu_fill_i32", y=taken,
                           n=product(si[:-1]) * si[-1], value=0)
            ctx.module.run("nu_topk_last", x=x, values=values, indices=inner_i32,
                           taken=taken, rows=product(si[:-1]), cols=si[-1], k=k,
                           largest=int(node.attrs.get("largest", 1)))
            indices = ctx.alloc(node.outputs[1], output_shape, I64)
            ctx.module.run("nu_cast_i32_i64", x=inner_i32, y=indices,
                           n=product(output_shape))
            return
        if (not ctx.session.int64_candidate
                or "nu_topk_axis_i64_indices_candidate" not in ctx.session.pool_graph_names):
            if native_i64.topk_last(
                ctx, node, x, values, ctx.alloc(node.outputs[1], output_shape, I64),
                product(si[:-1]), si[-1], k, ctx.session.plan.dtypes[node.inputs[0]],
            ):
                return
            raise UnsupportedStepError(
                "ONNX TopK INT64 indices require the isolated CPU candidate graph")
        indices = ctx.alloc(node.outputs[1], output_shape, I64)
        outer = product(si[:axis]) if axis else 1
        inner = product(si[axis + 1:]) if axis + 1 < len(si) else 1
        axis_dim = si[axis]
        largest = int(node.attrs.get("largest", 1))
        # Exact parallel TopK via repeated `nu_argmax_last` + masking.
        # Avoids the `for row in range(rows)` scalar-local race in
        # `nu_topk_axis_i64_indices_candidate` and the CUDA `while`-loop
        # defect in `nu_topk_last`.
        rank = len(si)
        rows = outer * inner
        in_dtype = ctx.session.plan.dtypes[node.inputs[0]]
        if axis == rank - 1:
            tx_shape = si
            x_base = x
        else:
            perm = [i for i in range(rank) if i != axis] + [axis]
            tx_shape = tuple(si[p] for p in perm)
            x_base = ctx.alloc_temp("__topk_tx", tx_shape, in_dtype)
            in_strides = [1] * rank
            for idx_s in range(rank - 2, -1, -1):
                in_strides[idx_s] = in_strides[idx_s + 1] * si[idx_s + 1]
            tkw = {"x": x, "y": x_base, "total": product(tx_shape)}
            tkw.update({f"d{i}": v for i, v in enumerate(pad_to(tx_shape, 8))})
            tkw.update({f"s{i}": v for i, v in enumerate(pad_to([in_strides[p] for p in perm], 8, 0))})
            ctx.module.run("nu_transpose_general", **tkw)

        work_shape = (rows, axis_dim)
        total_work = rows * axis_dim
        x_work = ctx.alloc_temp("__topk_work", work_shape, F32)
        if largest != 0:
            ctx.module.run("nu_copy_f32", x=x_base, y=x_work, n=total_work)
            sentinel_val = -3.4028234663852886e38
        else:
            ctx.module.run("nu_unary_f32", x=x_base, y=x_work, n=total_work, code=1, lo=0.0, hi=0.0)
            sentinel_val = -3.4028234663852886e38

        sentinel_buf = ctx.session.constant_buffer(
            "__topk_neg_inf_f32", np.asarray([sentinel_val], dtype=np.float32)
        )
        col_range_buf = ctx.session.constant_buffer(
            f"__topk_cols_{axis_dim}",
            np.arange(axis_dim, dtype=np.float32).reshape(1, axis_dim),
        )
        tmp_vals_shape = tx_shape[:-1] + (k,)
        tmp_vals = ctx.alloc_temp("__topk_vals_t", tmp_vals_shape, F32)
        tmp_idx_i32 = ctx.alloc_temp("__topk_idx_t_i32", tmp_vals_shape, I32)
        row_idx_i32 = ctx.alloc_temp("__topk_row_idx_i32", (rows, 1), I32)
        row_idx_f32 = ctx.alloc_temp("__topk_row_idx_f32", (rows, 1), F32)
        row_val_f32 = ctx.alloc_temp("__topk_row_val_f32", (rows, 1), F32)
        row_eq_i32 = ctx.alloc_temp("__topk_row_eq_i32", work_shape, I32)
        x_next = ctx.alloc_temp("__topk_work_next", work_shape, F32)
        # Collect into (rows, k) slices by simple broadcast/concat? No — write directly
        # via `nu_where_broadcast` on a k-column index mask!
        col_k_buf = ctx.session.constant_buffer(
            f"__topk_k_{k}",
            np.arange(k, dtype=np.float32).reshape(1, k),
        )
        zero_i32_vals = ctx.alloc_temp("__topk_zero_vals", (rows, k), F32)
        zero_i32_idx = ctx.alloc_temp("__topk_zero_idx", (rows, k), F32)
        ctx.module.run("nu_fill_f32", y=zero_i32_vals, n=rows * k, value=0.0)
        ctx.module.run("nu_fill_f32", y=zero_i32_idx, n=rows * k, value=0.0)
        acc_vals = zero_i32_vals
        acc_idx_f32 = zero_i32_idx
        eq_k_i32 = ctx.alloc_temp("__topk_eq_k", (rows, k), I32)
        next_vals = ctx.alloc_temp("__topk_next_vals", (rows, k), F32)
        next_idx_f32 = ctx.alloc_temp("__topk_next_idx_f32", (rows, k), F32)

        for j in range(k):
            j_buf = ctx.session.constant_buffer(
                f"__topk_j_{j}", np.asarray([float(j)], dtype=np.float32)
            )
            ctx.module.run("nu_argmax_last", x=x_work, y=row_idx_i32, rows=rows, cols=axis_dim)
            ctx.module.run(
                "nu_gather_elements",
                data=x_work, indices=row_idx_i32, y=row_val_f32,
                outer_size=1, axis_dim_data=axis_dim, axis_dim_idx=1, inner_size=1,
            ) if rows == 1 else ctx.module.run(
                "nu_gather_elements",
                data=x_work, indices=row_idx_i32, y=row_val_f32,
                outer_size=rows, axis_dim_data=axis_dim, axis_dim_idx=1, inner_size=1,
            )
            ctx.module.run("nu_cast_i32_f32", x=row_idx_i32, y=row_idx_f32, n=rows)
            # Scatter j-th value/index into column j of (rows, k).
            ckw = {
                "a": col_k_buf, "b": j_buf, "y": eq_k_i32,
                "n": rows * k, "code": _BINARY_CODES["Equal"],
                "o0": 1, "o1": 1, "o2": 1, "o3": 1, "o4": 1, "o5": 1, "o6": 1, "o7": 1,
                "a0": 0, "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0, "a7": 0,
                "b0": 0, "b1": 0, "b2": 0, "b3": 0, "b4": 0, "b5": 0, "b6": 0, "b7": 0,
            }
            ckw["o6"], ckw["o7"] = rows, k
            ckw["a7"] = 1
            ctx.module.run("nu_binary_cmp_broadcast", **ckw)
            wkw = {
                "cond": eq_k_i32, "x": row_val_f32, "y_in": acc_vals, "out": next_vals, "n": rows * k,
                "o0": 1, "o1": 1, "o2": 1, "o3": 1, "o4": 1, "o5": 1, "o6": rows, "o7": k,
                "c0": 0, "c1": 0, "c2": 0, "c3": 0, "c4": 0, "c5": 0, "c6": k, "c7": 1,
                "x0": 0, "x1": 0, "x2": 0, "x3": 0, "x4": 0, "x5": 0, "x6": 1, "x7": 0,
                "y0": 0, "y1": 0, "y2": 0, "y3": 0, "y4": 0, "y5": 0, "y6": k, "y7": 1,
            }
            ctx.module.run("nu_where_broadcast", **wkw)
            wkw["x"], wkw["y_in"], wkw["out"] = row_idx_f32, acc_idx_f32, next_idx_f32
            ctx.module.run("nu_where_broadcast", **wkw)
            acc_vals, next_vals = next_vals, acc_vals
            acc_idx_f32, next_idx_f32 = next_idx_f32, acc_idx_f32
            # Mask selected column out of x_work before the next argmax pass.
            if j + 1 < k:
                mkw = {
                    "a": col_range_buf, "b": row_idx_f32, "y": row_eq_i32,
                    "n": total_work, "code": _BINARY_CODES["Equal"],
                    "o0": 1, "o1": 1, "o2": 1, "o3": 1, "o4": 1, "o5": 1, "o6": rows, "o7": axis_dim,
                    "a0": 0, "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0, "a7": 1,
                    "b0": 0, "b1": 0, "b2": 0, "b3": 0, "b4": 0, "b5": 0, "b6": 1, "b7": 0,
                }
                ctx.module.run("nu_binary_cmp_broadcast", **mkw)
                ukw = {
                    "cond": row_eq_i32, "x": sentinel_buf, "y_in": x_work, "out": x_next, "n": total_work,
                    "o0": 1, "o1": 1, "o2": 1, "o3": 1, "o4": 1, "o5": 1, "o6": rows, "o7": axis_dim,
                    "c0": 0, "c1": 0, "c2": 0, "c3": 0, "c4": 0, "c5": 0, "c6": axis_dim, "c7": 1,
                    "x0": 0, "x1": 0, "x2": 0, "x3": 0, "x4": 0, "x5": 0, "x6": 0, "x7": 0,
                    "y0": 0, "y1": 0, "y2": 0, "y3": 0, "y4": 0, "y5": 0, "y6": axis_dim, "y7": 1,
                }
                ctx.module.run("nu_where_broadcast", **ukw)
                x_work, x_next = x_next, x_work

        if largest == 0:
            ctx.module.run("nu_unary_f32", x=acc_vals, y=tmp_vals, n=rows * k, code=1, lo=0.0, hi=0.0)
        else:
            ctx.module.run("nu_copy_f32", x=acc_vals, y=tmp_vals, n=rows * k)
        ctx.module.run("nu_cast_f32_i32", x=acc_idx_f32, y=tmp_idx_i32, n=rows * k)

        if axis == rank - 1:
            ctx.module.run("nu_copy_f32", x=tmp_vals, y=values, n=rows * k)
            ctx.module.run("nu_cast_i32_i64", x=tmp_idx_i32, y=indices, n=rows * k)
        else:
            # Transpose back from tx_shape[:-1] + (k,) to output_shape.
            perm_inv = [0] * rank
            for new_pos, old_pos in enumerate(perm):
                perm_inv[old_pos] = new_pos
            tv_strides = [1] * rank
            for idx_s in range(rank - 2, -1, -1):
                tv_strides[idx_s] = tv_strides[idx_s + 1] * tmp_vals_shape[idx_s + 1]
            inv_strides = [tv_strides[p] for p in perm_inv]
            vkw = {"x": tmp_vals, "y": values, "total": rows * k}
            vkw.update({f"d{i}": v for i, v in enumerate(pad_to(output_shape, 8))})
            vkw.update({f"s{i}": v for i, v in enumerate(pad_to(inv_strides, 8, 0))})
            ctx.module.run("nu_transpose_general", **vkw)
            idx_i32_out = ctx.alloc_temp("__topk_idx_out_i32", output_shape, I32)
            tmp_idx_f32_t = ctx.alloc_temp("__topk_idx_f32_t", tmp_vals_shape, F32)
            out_idx_f32 = ctx.alloc_temp("__topk_idx_f32_out", output_shape, F32)
            ctx.module.run("nu_cast_i32_f32", x=tmp_idx_i32, y=tmp_idx_f32_t, n=rows * k)
            ikw = dict(vkw, x=tmp_idx_f32_t, y=out_idx_f32)
            ctx.module.run("nu_transpose_general", **ikw)
            ctx.module.run("nu_cast_f32_i32", x=out_idx_f32, y=idx_i32_out, n=rows * k)
            ctx.module.run("nu_cast_i32_i64", x=idx_i32_out, y=indices, n=rows * k)
        return
    if axis != len(si) - 1:
        raise UnsupportedStepError("TopK admits the last axis only in this profile")
    indices = ctx.alloc(node.outputs[1], output_shape, index_dtype)
    # `nu_topk_last` clears and writes `taken[c]` for every row it processes, so the
    # scratch must be large enough for one full row **per row index**. It was sized
    # `(si[-1],)` -- a single row -- while the kernel loops `for r in range(rows)`;
    # with `rows > 1` both rows wrote the same `taken` array, so the second row
    # cleared the first row's marks mid-pass and TopK returned indices belonging to
    # the wrong row. LightGlue (2 x 196608 -> TopK 1024) then divided those indices
    # by a per-image extent, producing `Div` outputs of 1e16 instead of 271.
    taken = ctx.alloc(f"{node.outputs[0]}__taken", (product(si[:-1]) * si[-1],), I32)
    ctx.module.run("nu_fill_i32", y=taken, n=si[-1], value=0)
    ctx.module.run("nu_topk_last", x=x, values=values, indices=indices, taken=taken,
                   rows=product(si[:-1]), cols=si[-1], k=k,
                   largest=int(node.attrs.get("largest", 1)))


def _lower_nonzero(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    total = product(si)
    rank = len(si)
    counter = ctx.alloc(f"{node.output}__counter", (1,), I32)
    ctx.module.run("nu_fill_i32", y=counter, n=1, value=0)
    nonzero_input_dtype = ctx.session.plan.dtypes[node.inputs[0]]
    serial_nonzero_graph = None
    if ctx.session.int64_candidate:
        if (nonzero_input_dtype == F32
                and "nu_nonzero_scatter_serial_i64_candidate" in ctx.session.pool_graph_names):
            serial_nonzero_graph = "nu_nonzero_scatter_serial_i64_candidate"
        elif (nonzero_input_dtype == I32
                and "nu_nonzero_scatter_serial_i32_i64_candidate" in ctx.session.pool_graph_names):
            serial_nonzero_graph = "nu_nonzero_scatter_serial_i32_i64_candidate"
    serial_nonzero = serial_nonzero_graph is not None
    if not serial_nonzero and native_i64.available():
        # Native path: same (rank, capacity) layout the reader expects, so
        # `record_nonzero`/reshape at readback stays identical.
        out_native = ctx.alloc(node.output, (rank, total), I64)
        if native_i64.nonzero(ctx, node, x, out_native, counter, si):
            ctx.session.record_nonzero(node.output, counter, rank)
            return
    out = ctx.alloc(node.output, (rank, total), I64 if serial_nonzero else I32)
    kwargs = {"x": x, "out": out, "counter": counter, "total": total,
              "capacity": total, "rank": rank}
    kwargs.update({f"d{i}": v for i, v in enumerate(pad_to(si, 8))})
    if serial_nonzero:
        ctx.module.run(serial_nonzero_graph, **kwargs)
    else:
        ctx.module.run("nu_nonzero_scatter", **kwargs)
    ctx.session.record_nonzero(node.output, counter, rank)
    # Repack into the exact `(rank, count)` layout ORT reports.
    #
    # The scatter buffer is capacity-sized, so its axis rows carry `count` real
    # coordinates followed by padding. The plan hands downstream ops the capacity
    # shape, and a transpose of the padded buffer reads padding as coordinates:
    # LightGlue's matcher emitted 1024 rows where ORT had 971. Packing here keeps one
    # canonical layout for both the readback and the graph, and the count is known
    # only after the scatter has run, so this cannot move earlier.
    if ctx.session.int64_candidate:
        ctx.session._sync_if_device()
        count = int(np.asarray(counter.to_numpy()).ravel()[0])
        if 0 < count < total:
            packed = ctx.alloc(f"{node.output}__packed", (rank, count), I64)
            ctx.module.run("nu_pack_nonzero_i64_candidate", src=out, dst=packed,
                           rank=rank, capacity=total, count=count)
            ctx.buffers[node.output] = packed
            ctx.shapes[node.output] = (rank, count)


def _rust_attention(ctx: _Ctx, node: GraphNode, q, k, v, out, n_batch: int, seq: int,
                    hidden: int, heads: int, sq) -> bool:
    """Run f32 MultiHeadAttention through the Rust kernel when admissible.

    `nu_attention` is the correct-but-slow path: measured on one LightGlue block
    (`2 x 1024 x 256`, 8 heads) it took 2.61 s against numpy's 0.39 s, and across the
    18 attention nodes it was 59.2% of the model's wall time. The Rust kernel is the
    same algorithm with blocked dot products, so the switch is a pure speed change.
    """
    if not _rust_native_ready(ctx.session):
        return False
    if len(sq) != 3 or hidden % heads or n_batch * seq * hidden <= 0:
        return False
    # `_rust_conv_operand` materialises a host array when the buffer lives behind a
    # bridge handle and reports whether it must be flushed back. Requiring a
    # zero-copy operand instead (as an earlier version did) silently kept every
    # attention node on the slow graph kernel: no buffer is host-backed here.
    q_host, _q_copy = _rust_conv_operand(q, np.float32, sq)
    k_host, _k_copy = _rust_conv_operand(k, np.float32, sq)
    v_host, _v_copy = _rust_conv_operand(v, np.float32, sq)
    out_host, out_copy = _rust_conv_operand(out, np.float32, sq)
    try:
        from taichi import taichi_python

        taichi_python.multi_head_attention_f32(
            _addr(out_host), _addr(q_host), _addr(k_host), _addr(v_host),
            batch=n_batch, query_length=seq, key_length=seq,
            hidden=hidden, num_heads=heads,
        )
    except Exception:
        return False
    if out_copy:
        out.write(np.asarray(out_host).reshape(sq))
    ctx.session._rust_attention_used = True
    return True


def _lower_attention(node: GraphNode, ctx: _Ctx) -> None:
    q = ctx.device(node.inputs[0])
    k = ctx.device(node.inputs[1])
    v = ctx.device(node.inputs[2])
    sq = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [sq])
    out = ctx.alloc(node.output, so, F32)
    heads = int(node.attrs["num_heads"])
    hidden = sq[-1]
    if hidden % heads:
        raise UnsupportedStepError(f"MHA hidden {hidden} not divisible by heads {heads}")
    n_batch = product(sq[:-2]) if len(sq) > 2 else 1
    seq = sq[-2]
    if _rust_attention(ctx, node, q, k, v, out, n_batch, seq, hidden, heads, sq):
        return
    ctx.module.run("nu_attention", q=q, k=k, v=v, y=out,
                   scores=ctx.alloc_temp(
                       f"__nu_attention_scores_{node.index}",
                       (n_batch * heads * seq * seq,), F32),
                   n_batch=n_batch, seq=seq,
                   hidden=hidden, heads=heads,
                   scale=1.0 / math.sqrt(hidden // heads))


def _lower_fill(node: GraphNode, ctx: _Ctx) -> None:
    shape_arg = ctx.const_arg(node, 0)
    if shape_arg is None:
        raise UnsupportedStepError("ConstantOfShape requires a constant shape")
    shape = tuple(int(v) for v in np.asarray(shape_arg).ravel())
    dtype = ctx.session.plan.dtypes[node.output]
    out = ctx.alloc(node.output, shape, dtype)
    value = 0.0
    if node.attrs.get("value") is not None:
        value = float(np.asarray(node.attrs["value"]).ravel()[0])
    if native_i64.fill_i64(ctx, node, out, shape, value, dtype):
        return
    kernel = {"f32": "nu_fill_f32", "i32": "nu_fill_i32", "i64": "nu_fill_i64"}[dtype]
    ctx.module.run(kernel, y=out, n=product(shape), value=value)


def _lower_eye_like(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX EyeLike: a square identity (optionally offset by k) of the input shape."""
    si = ctx.shape_of(node.inputs[0])
    if len(si) != 2 or si[0] != si[1]:
        raise UnsupportedStepError(f"EyeLike requires a square 2-D input, got {si}")
    dtype = ctx.session.plan.dtypes[node.output]
    n = si[0]
    k = int(node.attrs.get("k", 0))
    out = ctx.alloc(node.output, si, dtype)
    ctx.module.run("nu_fill_f32", y=out, n=n * n, value=0.0)
    # A single diagonal band fits one flat pass: row r contributes the element
    # at r * n + (r + k) when that column is inside the matrix.
    ctx.module.run("nu_eye_like", y=out, n=n, k=k)


def _lower_gather_nd(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX GatherND with batch_dims=0 (the only admitted form)."""
    data = ctx.device(node.inputs[0])
    indices = ctx.device_i32(node.inputs[1])
    sd, si = ctx.shape_of(node.inputs[0]), ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [sd, si])
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    index_rank = int(si[-1]) if si else 0
    if index_rank > 3:
        raise UnsupportedStepError(
            f"GatherND with index_rank {index_rank} exceeds the unrolled stride chain (3)"
        )
    # `data_inner` is the product of the trailing dims past the indexed prefix
    # (4 for full-element indices on a (2,3,4) data); the index tuple addresses
    # the leading `index_rank` axes, so the kernel needs those extents for its
    # strides and negative-index wrap.
    data_inner = product(sd[index_rank:]) if index_rank <= len(sd) else 1
    indices_count = product(si[:-1]) if len(si) > 1 else 1
    tkw = dict(
        data=data, indices=indices, y=out,
        data_inner=data_inner, indices_count=indices_count, index_rank=index_rank,
        data_rank=len(sd),
    )
    tkw.update({f"d{i}": v for i, v in enumerate(pad_to(sd, 8))})
    ctx.module.run("nu_gather_nd", **tkw)


def _lower_compress(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX Compress: keep the elements whose condition value is non-zero."""
    data = ctx.device(node.inputs[0])
    cond = ctx.device_i32(node.inputs[1])
    sd, sc = ctx.shape_of(node.inputs[0]), ctx.shape_of(node.inputs[1])
    axis = node.attrs.get("axis")
    if axis is None:
        # Flattened form: the condition matches the data element for element.
        total = product(sd)
        if product(sc) != total:
            raise UnsupportedStepError(
                f"Compress flattened expects {total} condition values, got {product(sc)}"
            )
    else:
        axis = normalize_axis(int(axis), len(sd))
        orig_sd = sd
        if product(sc) != orig_sd[axis]:
            raise UnsupportedStepError(
                f"Compress expects {orig_sd[axis]} condition values along axis {axis}, "
                f"got {product(sc)}"
            )
        cond_host = ctx.const_arg(node, 1)
        if cond_host is None:
            raise UnsupportedStepError(
                "Compress with an axis requires a host-resident condition in this profile"
            )
        count = int(np.count_nonzero(np.asarray(cond_host).ravel()))
        # Move the compressed axis to position 0 so `nu_compress` reads each
        # condition entry once per slice of length `data_inner = prod(other dims)`
        # and compacts surviving slices in source order.
        perm = [axis] + [i for i in range(len(orig_sd)) if i != axis]
        if perm != list(range(len(orig_sd))):
            tx_shape = tuple(orig_sd[p] for p in perm)
            tx = ctx.alloc_temp(f"__compress_tx_{node.index}", tx_shape, F32)
            in_strides = [1] * len(orig_sd)
            for idx_s in range(len(orig_sd) - 2, -1, -1):
                in_strides[idx_s] = in_strides[idx_s + 1] * orig_sd[idx_s + 1]
            perm_strides = [in_strides[p] for p in perm]
            tkw = {"x": data, "y": tx, "total": product(tx_shape)}
            tkw.update({f"d{i}": v for i, v in enumerate(pad_to(tx_shape, 8))})
            tkw.update({f"s{i}": v for i, v in enumerate(pad_to(perm_strides, 8, 0))})
            ctx.module.run("nu_transpose_general", **tkw)
            data = tx
            sd = tx_shape
        total = product(sd)
        data_inner = total // sd[0]
        declared = orig_sd[:axis] + (count,) + orig_sd[axis + 1:]
        flat_shape = (count,) + sd[1:]
        if axis == 0:
            out = ctx.alloc(node.output, declared, ctx.dtype_of(node.output))
            ctx.module.run(
                "nu_compress", data=data, condition=cond, y=out, total=total,
                data_inner=data_inner,
            )
        else:
            flat = ctx.alloc_temp(f"__compress_flat_{node.index}", flat_shape,
                                  ctx.dtype_of(node.output))
            ctx.module.run(
                "nu_compress", data=data, condition=cond, y=flat, total=total,
                data_inner=data_inner,
            )
            out = ctx.alloc(node.output, declared, ctx.dtype_of(node.output))
            # Un-transpose from (count, other axes...) back to original axis order.
            perm_inv = [0] * len(orig_sd)
            for dst_idx, src_idx in enumerate(perm):
                perm_inv[src_idx] = dst_idx
            flat_strides = [1] * len(flat_shape)
            for idx_s in range(len(flat_shape) - 2, -1, -1):
                flat_strides[idx_s] = flat_strides[idx_s + 1] * flat_shape[idx_s + 1]
            inv_strides = [flat_strides[p] for p in perm_inv]
            tkw = {"x": flat, "y": out, "total": product(declared)}
            tkw.update({f"d{i}": v for i, v in enumerate(pad_to(declared, 8))})
            tkw.update({f"s{i}": v for i, v in enumerate(pad_to(inv_strides, 8, 0))})
            ctx.module.run("nu_transpose_general", **tkw)
        ctx.shapes[node.output] = tuple(int(d) for d in declared)
        return
    # The output length is data-dependent: count the surviving elements on the
    # host from the condition (it is a small host-resident vector), then allocate
    # exactly that many outputs so the flat compaction never writes past the end.
    cond_host = ctx.const_arg(node, 1)
    if cond_host is None:
        # The condition may live on the device; fall back to a full-size scratch
        # plus a host copy so the kernel cannot overrun the output.
        count = total
    else:
        count = int(np.count_nonzero(np.asarray(cond_host).ravel()))
    so = ctx.infer_out(node, [sd, sc])
    if so and all(d is not None for d in so) and all(isinstance(d, int) for d in so):
        # A declared hint is the exact surviving count for the flattened form;
        # never widen the kernel loop past the real data size.
        declared_count = int(product(so))
        if declared_count < total:
            total = declared_count
        elif declared_count <= total:
            count = declared_count
    out = ctx.alloc(node.output, (count,), ctx.dtype_of(node.output))
    ctx.module.run("nu_compress", data=data, condition=cond, y=out, total=total, data_inner=1)
    ctx.shapes[node.output] = (count,)


def _lower_onehot(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX OneHot: expand indices along a new axis of `depth` values."""
    indices = ctx.device_i32(node.inputs[0])
    values = ctx.device(node.inputs[2])
    si = ctx.shape_of(node.inputs[0])
    # `depth` is the scalar second input (opset 18); the output shape comes from
    # the shape-inference rule, which places `depth` at the requested axis.
    depth_arg = ctx.const_arg(node, 1)
    if depth_arg is None:
        raise UnsupportedStepError("OneHot: depth must be a constant input")
    depth = int(np.asarray(depth_arg).ravel()[0])
    axis = int(node.attrs.get("axis", -1))
    so = ctx.infer_out(node, [si, (1,)])
    out = ctx.alloc(node.output, so, ctx.dtype_of(node.output))
    # ONNX places the one-hot axis at `axis`; the kernel flattens the output to
    # `[prefix, depth, suffix]` and pairs (outer, axis) with outer walking the
    # prefix and suffix in row-major order. A negative axis counts from the end
    # of the OUTPUT rank (len(si) + 1); translate it once here so the kernel sees
    # the axis position without re-deriving the rank.
    out_rank = len(so) if so else len(si) + 1
    # A negative axis counts from the end of the OUTPUT rank (len(si) + 1);
    # translate it once here so the kernel sees the axis position without
    # re-deriving the rank.
    if axis < 0:
        axis += out_rank
    prefix = 1
    for dim in so[:axis]:
        prefix *= int(dim)
    suffix = 1
    for dim in so[axis + 1:]:
        suffix *= int(dim)
    ctx.module.run(
        "nu_onehot", indices=indices, values=values, y=out,
        indices_size=product(si), depth=depth,
        outer_count=prefix, tail_count=suffix,
    )
    ctx.shapes[node.output] = tuple(int(d) for d in so)


def _lower_range(node: GraphNode, ctx: _Ctx) -> None:
    dtype = ctx.session.plan.dtypes[node.output]
    if dtype in (I32, I64):
        start, _limit, delta, count, dtype = _integer_range_spec(node, ctx)
    else:
        values = [float(np.asarray(ctx.const_arg(node, i)).ravel()[0]) for i in range(3)]
        if values[2] == 0:
            raise UnsupportedStepError("Range with zero step")
        count = max(0, int(math.ceil((values[1] - values[0]) / values[2])))
        if count > _MAX_RANGE_ELEMENTS:
            raise UnsupportedStepError("Range output exceeds the supported kernel element count")
    out = ctx.alloc(node.output, (count,), dtype)
    if dtype == F32:
        ctx.module.run("nu_range_f32", y=out, n=count, start=values[0], delta=values[2])
    elif dtype == I32:
        ctx.module.run("nu_range_i32", y=out, n=count, start=start, delta=delta)
    else:
        ctx.module.run("nu_range_i64", y=out, n=count, start=start, delta=delta)


def _lower_cast(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    src = ctx.session.plan.dtypes[node.inputs[0]]
    dst = ctx.session.plan.dtypes[node.output]
    out = ctx.alloc(node.output, si, dst)
    n = product(si)
    if src == dst and src == I64:
        # Same-dtype i64 "cast" is a copy; the pool copy graph needs the
        # candidate artifact, so use the native path when it is available.
        if native_i64.cast_i64(ctx, node, x, out, si, src, dst):
            return
    if src != dst and (src == I64 or dst == I64):
        # The pool's i64 copy/cast graphs need the candidate artifact; the native
        # conversion covers every admitted direction without it.
        if native_i64.cast_i64(ctx, node, x, out, si, src, dst):
            return
    if src == dst:
        if src == F32:
            ctx.module.run("nu_cast_f32_f32", x=x, y=out, n=n)
        elif src == I64:
            ctx.module.run("nu_cast_i64_i64", x=x, y=out, n=n)
        else:
            ctx.module.run("nu_cast_i32_i32", x=x, y=out, n=n)
        return
    if dst == I32 and src == F32 and int(node.attrs.get("to", 0)) == 9:
        # Cast to BOOL (declared i32 in this profile): 0 is false, NaN is true.
        ctx.module.run("nu_cast_f32_bool", x=x, y=out, n=n)
        return
    if dst == I32 and src == I64 and int(node.attrs.get("to", 0)) == 9:
        ctx.module.run("nu_cast_i32_bool", x=x, y=out, n=n)
        return
    ctx.module.run(f"nu_cast_{src}_{dst}", x=x, y=out, n=n)


def _lower_hardmax(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX Hardmax: 1 at the first (default) or last max along the axis."""
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    rank = len(si)
    axis = normalize_axis(int(node.attrs.get("axis", -1)), rank)
    select_last = int(node.attrs.get("select_last_index", 0))
    if axis != rank - 1:
        # Move the axis to the last position, mirroring the ArgMax strategy.
        perm = [i for i in range(rank) if i != axis] + [axis]
        tx_shape = tuple(si[p] for p in perm)
        tx = ctx.alloc_temp("__hardmax_tx", tx_shape, F32)
        in_strides = [1] * rank
        for idx_s in range(rank - 2, -1, -1):
            in_strides[idx_s] = in_strides[idx_s + 1] * si[idx_s + 1]
        perm_strides = [in_strides[p] for p in perm]
        tkw = {"x": x, "y": tx, "total": product(tx_shape)}
        tkw.update({f"d{i}": v for i, v in enumerate(pad_to(tx_shape, 8))})
        tkw.update({f"s{i}": v for i, v in enumerate(pad_to(perm_strides, 8, 0))})
        ctx.module.run("nu_transpose_general", **tkw)
        rows, cols = product(tx_shape[:-1]), tx_shape[-1]
    else:
        rows, cols = product(si[:-1]), si[-1]
        tx = x
    # The hardmax result is in transposed layout when the axis was moved;
    # it must be transposed back into the original shape before landing in
    # `out` (previously the transposed bytes were stored as-is).
    hm = out if axis == rank - 1 else ctx.alloc_temp("__hardmax_hm", tx_shape, F32)
    if select_last:
        # Flip the sign to turn "last max" into "first max" of -x, then flip back.
        neg = ctx.alloc_temp("__hardmax_neg", (rows * cols,), F32)
        ctx.module.run("nu_unary_f32", x=tx, y=neg, n=rows * cols, code=8, lo=0.0, hi=0.0)
        ctx.module.run("nu_hardmax", x=neg, y=hm, rows=rows, cols=cols)
    else:
        ctx.module.run("nu_hardmax", x=tx, y=hm, rows=rows, cols=cols)
    if axis != rank - 1:
        inv = [0] * rank
        for pos, ax in enumerate(perm):
            inv[ax] = pos
        hm_strides = [1] * rank
        for idx_s in range(rank - 2, -1, -1):
            hm_strides[idx_s] = hm_strides[idx_s + 1] * tx_shape[idx_s + 1]
        back_strides = [hm_strides[inv[i]] for i in range(rank)]
        tkw = {"x": hm, "y": out, "total": product(so)}
        tkw.update({f"d{i}": v for i, v in enumerate(pad_to(so, 8))})
        tkw.update({f"s{i}": v for i, v in enumerate(pad_to(back_strides, 8, 0))})
        ctx.module.run("nu_transpose_general", **tkw)


def _lower_trilu(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX Trilu: keep the upper or lower triangle of the last two axes."""
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    if len(si) < 2:
        raise UnsupportedStepError("Trilu requires rank >= 2")
    k = 0
    if ctx.const_arg(node, 1) is not None:
        k = int(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
    upper = 1 if str(node.attrs.get("upper", "1")).lower() in ("1", "true") else 0
    rows, cols = si[-2], si[-1]
    batch = product(si[:-2])
    total = batch * rows * cols
    # Reuse the flat 2-D kernel over the whole batch: the row/col indexing is
    # identical per matrix, and `rows*cols` covers the batch.
    ctx.module.run("nu_trilu", x=x, y=out, rows=total // cols if cols else 0,
                   cols=cols, k=k, upper=upper)


def _lower_bitwise(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX BitwiseAnd/Or/Xor on int32 or int64."""
    op = node.op
    a = ctx.device(node.inputs[0])
    b = ctx.device(node.inputs[1])
    sa, sb = ctx.shape_of(node.inputs[0]), ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [sa, sb])
    dtype = ctx.session.plan.dtypes[node.output]
    out = ctx.alloc(node.output, so, dtype)
    code = {"BitwiseAnd": 0, "BitwiseOr": 1, "BitwiseXor": 2}[op]
    n = product(so)
    if dtype == I64:
        ctx.module.run("nu_bitwise_i64", a=a, b=b, y=out, n=n, code=code)
    else:
        ctx.module.run("nu_bitwise_i32", a=a, b=b, y=out, n=n, code=code)


def _lower_bitwise_not(node: GraphNode, ctx: _Ctx) -> None:
    a = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    dtype = ctx.session.plan.dtypes[node.output]
    out = ctx.alloc(node.output, si, dtype)
    n = product(si)
    if dtype == I64:
        ctx.module.run("nu_bitwise_not_i64", a=a, y=out, n=n)
    else:
        ctx.module.run("nu_bitwise_not_i32", a=a, y=out, n=n)


def _lower_bitshift(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX BitShift with `direction` in {LEFT, RIGHT}."""
    direction_attr = str(node.attrs.get("direction", "LEFT"))
    if direction_attr not in ("LEFT", "RIGHT"):
        raise UnsupportedStepError(f"BitShift direction {direction_attr!r} not admitted")
    direction = 0 if direction_attr == "LEFT" else 1
    a = ctx.device(node.inputs[0])
    b = ctx.device(node.inputs[1])
    sa, sb = ctx.shape_of(node.inputs[0]), ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [sa, sb])
    dtype = ctx.session.plan.dtypes[node.output]
    out = ctx.alloc(node.output, so, dtype)
    n = product(so)
    if dtype == I64:
        ctx.module.run("nu_bit_shift_i64", a=a, b=b, y=out, n=n, direction=direction)
    else:
        ctx.module.run("nu_bit_shift_i32", a=a, b=b, y=out, n=n, direction=direction)


def _lower_isnan(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    out = ctx.alloc(node.output, si, I32)
    ctx.module.run("nu_isnan", x=x, y=out, n=product(si))


def _lower_isinf(node: GraphNode, ctx: _Ctx) -> None:
    detect_pos = int(bool(node.attrs.get("detect_positive", 1)))
    detect_neg = int(bool(node.attrs.get("detect_negative", 1)))
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    out = ctx.alloc(node.output, si, I32)
    ctx.module.run("nu_isinf", x=x, y=out, n=product(si),
                   detect_pos=detect_pos, detect_neg=detect_neg)


def _lower_isfinite(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    out = ctx.alloc(node.output, si, I32)
    ctx.module.run("nu_isfinite", x=x, y=out, n=product(si))


def _lower_atan2(node: GraphNode, ctx: _Ctx) -> None:
    a = ctx.device(node.inputs[0])
    b = ctx.device(node.inputs[1])
    sa, sb = ctx.shape_of(node.inputs[0]), ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [sa, sb])
    out = ctx.alloc(node.output, so, F32)
    ctx.module.run("nu_atan2", a=a, b=b, y=out, n=product(so))


def _lower_cast_like(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX CastLike: cast input 0 to the dtype of input 1."""
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    src = ctx.session.plan.dtypes[node.inputs[0]]
    dst = ctx.session.plan.dtypes[node.inputs[1]]
    out = ctx.alloc(node.output, si, dst)
    n = product(si)
    if src == dst:
        kernel = {"f32": "nu_copy_f32", "i32": "nu_copy_i32", "i64": "nu_copy_i64"}[src]
        ctx.module.run(kernel, x=x, y=out, n=n)
        return
    if src == I64 or dst == I64:
        if native_i64.cast_i64(ctx, node, x, out, si, src, dst):
            return
    ctx.module.run(f"nu_cast_{src}_{dst}", x=x, y=out, n=n)


def _lower_grid_sample(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    sg = ctx.shape_of(node.inputs[1])
    grid = ctx.device(node.inputs[1])
    so = ctx.infer_out(node, [si, sg])
    if len(si) != 4 or len(so) != 4:
        raise UnsupportedStepError(
            f"GridSample admits 4D input/output only, got in={si} out={so}"
        )
    out = ctx.alloc(node.output, so, F32)
    mode_attr = str(node.attrs.get("mode", "bilinear"))
    if mode_attr not in ("bilinear", "nearest"):
        raise UnsupportedStepError(
            f"GridSample admits bilinear/nearest mode only, got {mode_attr!r}"
        )
    padding_attr = str(node.attrs.get("padding_mode", "zeros"))
    if padding_attr not in ("zeros", "border"):
        raise UnsupportedStepError(
            f"GridSample admits zeros/border padding only, got {padding_attr!r}"
        )
    ctx.module.run(
        "nu_grid_sample_2d", x=x, grid=grid, y=out,
        n_batch=si[0], channels=si[1], h_in=si[2], w_in=si[3],
        h_out=so[2], w_out=so[3],
        mode=0 if mode_attr == "bilinear" else 1,
        padding=0 if padding_attr == "zeros" else 1,
        align_corners=int(node.attrs.get("align_corners", 0)),
    )


def _lower_scatter_nd(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX ScatterND with ``reduction=none``.

    Graph inputs are the data tensor, an index tensor of shape ``[..., k]`` and
    an updates tensor. The pool kernel works on flat contiguous buffers: it
    copies ``data`` to the output, then overwrites each addressed slice with the
    matching row of ``updates``. A slice is a contiguous run because only the
    leading ``k`` axes are addressed.
    """
    reduction = node.attrs.get("reduction", b"none")
    if isinstance(reduction, bytes):
        reduction = reduction.decode("utf-8", errors="replace")
    if str(reduction).lower() not in ("none", "0"):
        raise UnsupportedStepError(
            f"ScatterND admits reduction=none only, got {reduction!r}"
        )

    data = ctx.device(node.inputs[0])
    indices = ctx.device_i32(node.inputs[1])
    updates = ctx.device(node.inputs[2])
    sd = ctx.shape_of(node.inputs[0])
    si = ctx.shape_of(node.inputs[1])
    su = ctx.shape_of(node.inputs[2])
    so = tuple(sd)
    out = ctx.alloc(node.output, so, F32)

    if not si:
        raise UnsupportedStepError("ScatterND requires a rank>=1 indices tensor")
    k = int(si[-1])
    if k <= 0 or k > len(sd):
        raise UnsupportedStepError(
            f"ScatterND index depth {k} does not fit data rank {len(sd)}"
        )
    rows = product(si[:-1])
    inner = product(sd[k:])
    if product(su) != rows * inner:
        raise UnsupportedStepError(
            f"ScatterND updates shape {su} does not match {rows} rows of {inner}"
        )
    kwargs = {
        "base": data, "indices": indices, "updates": updates, "y": out,
        "total": product(sd), "k": k, "rows": rows, "inner": inner,
        "rank_base": 8 - len(sd),
    }
    kwargs.update({f"d{i}": v for i, v in enumerate(pad_to(sd, 8))})
    ctx.module.run("nu_scatter_nd_f32", **kwargs)


def _require_cpu_host(ctx: _Ctx, op: str) -> None:
    backend = getattr(ctx.session, "backend", "cpu")
    if backend != "cpu":
        raise UnsupportedStepError(
            f"{op} host lowering is CPU-only (got backend={backend!r}); "
            "no silent GPU->CPU fallback is allowed"
        )


def _read_np(ctx: _Ctx, name: str, shape: Optional[Shape] = None) -> np.ndarray:
    """Read a tensor as a contiguous NumPy array on CPU."""
    if name in ctx.host:
        arr = np.asarray(ctx.host[name])
    else:
        buf = ctx.device(name)
        ctx.session._sync_if_device()
        arr = np.asarray(buf.to_numpy())
    if shape is not None and arr.size == product(shape):
        arr = arr.reshape(shape)
    return np.array(arr, copy=True, order="C")


def _write_np(ctx: _Ctx, name: str, arr: np.ndarray, dtype: str) -> None:
    """Write a NumPy array into a newly allocated slot."""
    np_dt = NUMPY_DTYPE[dtype]
    arr = np.ascontiguousarray(arr, dtype=np_dt)
    out = ctx.alloc(name, tuple(arr.shape), dtype)
    out.write(arr.reshape(-1))


def _lower_dropout(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX Dropout in inference mode: identity output + optional all-true mask."""
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    dtype = ctx.session.plan.dtypes[node.outputs[0]]
    out = ctx.alloc(node.outputs[0], si, dtype)
    copy_kernel = {"f32": "nu_copy_f32", "i32": "nu_copy_i32", "i64": "nu_copy_i64"}[dtype]
    ctx.module.run(copy_kernel, x=x, y=out, n=product(si))
    if len(node.outputs) > 1:
        mask = ctx.alloc(node.outputs[1], si, I32)
        ctx.module.run("nu_fill_i32", y=mask, n=product(si), value=1)


def _lower_upsample(node: GraphNode, ctx: _Ctx) -> None:
    """Legacy ONNX Upsample (opset 7/9/10): delegate to Resize semantics."""
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    scale_h = so[2] / si[2] if len(si) == 4 and si[2] else 1.0
    scale_w = so[3] / si[3] if len(si) == 4 and si[3] else 1.0
    if len(node.inputs) > 1 and ctx.const_arg(node, 1) is not None:
        values = [float(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
        if len(values) >= 4:
            scale_h, scale_w = values[2], values[3]
    mode_attr = str(node.attrs.get("mode", "nearest")).lower()
    mode = 0 if mode_attr in ("linear", "bilinear") else 1
    if (len(si) == 4 and ctx.session.plan.dtypes[node.inputs[0]] == F32
            and _try_rust_resize(ctx, x, out, si, so, mode, 1, 2)):
        return
    ctx.module.run("nu_resize_2d", x=x, y=out, n_batch=si[0], channels=si[1],
                   h_in=si[2], w_in=si[3], h_out=so[2], w_out=so[3],
                   scale_h=scale_h, scale_w=scale_w, mode=mode, half_pixel=0,
                   nearest_mode=2)


def _lower_scatter_elements(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX ScatterElements (and legacy Scatter opset 9/10) on CPU host."""
    _require_cpu_host(ctx, node.op)
    sd = ctx.shape_of(node.inputs[0])
    si = ctx.shape_of(node.inputs[1])
    su = ctx.shape_of(node.inputs[2])
    axis = normalize_axis(int(node.attrs.get("axis", 0)), len(sd))
    reduction = str(node.attrs.get("reduction", "none")).lower()
    dtype = ctx.session.plan.dtypes[node.output]
    data = _read_np(ctx, node.inputs[0], sd).copy()
    indices = _read_np(ctx, node.inputs[1], si).astype(np.int64)
    updates = _read_np(ctx, node.inputs[2], su)
    indices = np.where(indices < 0, indices + sd[axis], indices)
    grid = list(np.meshgrid(*[np.arange(d) for d in si], indexing="ij"))
    grid[axis] = indices
    idx_tuple = tuple(grid)
    if reduction == "none":
        data[idx_tuple] = updates
    elif reduction == "add":
        np.add.at(data, idx_tuple, updates)
    elif reduction == "mul":
        np.multiply.at(data, idx_tuple, updates)
    elif reduction == "max":
        np.maximum.at(data, idx_tuple, updates)
    elif reduction == "min":
        np.minimum.at(data, idx_tuple, updates)
    else:
        raise UnsupportedStepError(f"{node.op} unsupported reduction={reduction!r}")
    _write_np(ctx, node.output, data, dtype)


def _wave3_rust():
    from taichi import taichi_python
    return taichi_python if hasattr(taichi_python, "lp_pool2d_f32") else None


def _lower_argmin(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX ArgMin: native Rust argmin_f32 on CPU; negate + nu_argmax_last on GPU."""
    if int(node.attrs.get("select_last_index", 0)) != 0:
        raise UnsupportedStepError("ArgMin with select_last_index != 0 is not supported")
    si = ctx.shape_of(node.inputs[0])
    rank = len(si)
    axis = normalize_axis(int(node.attrs.get("axis", 0)), rank)
    if getattr(ctx.session, "backend", "cpu") == "cpu":
        x_np = _read_np(ctx, node.inputs[0], si)
        tp = _wave3_rust()
        if tp is not None and x_np.dtype == np.float32:
            so = ctx.infer_out(node, [si])
            out_np = np.empty(so, dtype=np.int64)
            outer = product(si[:axis]) if axis else 1
            inner = product(si[axis + 1:]) if axis + 1 < rank else 1
            tp.argmin_f32(_addr(out_np), _addr(x_np), outer, si[axis], inner)
            _write_np(ctx, node.output, out_np, ctx.session.plan.dtypes[node.output])
            return
        res = np.argmin(x_np, axis=axis)
        if int(node.attrs.get("keepdims", 1)):
            res = np.expand_dims(res, axis=axis)
        _write_np(ctx, node.output, res, ctx.session.plan.dtypes[node.output])
        return
    x = ctx.device(node.inputs[0])
    so = ctx.infer_out(node, [si])
    dtype_in = ctx.session.plan.dtypes[node.inputs[0]]
    neg = ctx.alloc_temp("__argmin_neg", si, dtype_in)
    ctx.module.run("nu_unary_f32", x=x, y=neg, n=product(si), code=8, lo=0.0, hi=0.0)
    out = ctx.alloc(node.output, so, ctx.session.plan.dtypes[node.output])
    if axis == rank - 1:
        ctx.module.run("nu_argmax_last", x=neg, y=out, rows=product(si[:-1]), cols=si[-1])
        return
    perm = [i for i in range(rank) if i != axis] + [axis]
    tx_shape = tuple(si[p] for p in perm)
    tx = ctx.alloc_temp("__argmin_tx", tx_shape, dtype_in)
    in_strides = [1] * rank
    for idx_s in range(rank - 2, -1, -1):
        in_strides[idx_s] = in_strides[idx_s + 1] * si[idx_s + 1]
    perm_strides = [in_strides[p] for p in perm]
    tkw = {"x": neg, "y": tx, "total": product(tx_shape)}
    tkw.update({f"d{i}": v for i, v in enumerate(pad_to(tx_shape, 8))})
    tkw.update({f"s{i}": v for i, v in enumerate(pad_to(perm_strides, 8, 0))})
    ctx.module.run("nu_transpose_general", **tkw)
    ctx.module.run("nu_argmax_last", x=tx, y=out, rows=product(tx_shape[:-1]), cols=tx_shape[-1])


def _lower_global_max_pool(node: GraphNode, ctx: _Ctx) -> None:
    x = ctx.device(node.inputs[0])
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    out = ctx.alloc(node.output, so, F32)
    ctx.module.run("nu_max_pool2d", x=x, y=out, n_batch=si[0], channels=si[1],
                   h=si[2], w=si[3], oh=1, ow=1, kh=si[2], kw=si[3],
                   sh=1, sw=1, ph=0, pw=0, dh=1, dw=1)


def _lower_global_lp_pool(node: GraphNode, ctx: _Ctx) -> None:
    p = float(node.attrs.get("p", 2))
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    if getattr(ctx.session, "backend", "cpu") == "cpu":
        x_np = _read_np(ctx, node.inputs[0], si)
        tp = _wave3_rust()
        if tp is not None and x_np.dtype == np.float32:
            out_np = np.empty(so, dtype=np.float32)
            tp.global_lp_pool_f32(_addr(out_np), _addr(x_np), si[0], si[1], product(si[2:]), p)
            _write_np(ctx, node.output, out_np, F32)
            return
        xr = x_np.reshape(si[0], si[1], -1)
        if p == 2.0:
            res = np.sqrt(np.einsum("ncs,ncs->nc", xr, xr))
        elif p == 1.0:
            res = np.sum(np.abs(xr), axis=2)
        else:
            res = np.power(np.sum(np.power(np.abs(xr), np.float32(p)), axis=2), np.float32(1.0 / p))
        _write_np(ctx, node.output, res.reshape(so), F32)
        return
    x = ctx.device(node.inputs[0])
    n = product(si)
    abs_buf = ctx.alloc_temp("__glp_abs", si, F32)
    ctx.module.run("nu_unary_f32", x=x, y=abs_buf, n=n, code=7, lo=0.0, hi=0.0)
    p_buf = ctx.session.constant_buffer(f"__glp_p_{node.output}", np.asarray([p], dtype=np.float32))
    pow_buf = ctx.alloc_temp("__glp_pow", si, F32)
    ctx.module.run("nu_binary_scalar_rhs", a=abs_buf, b=p_buf, y=pow_buf, n=n, code=4)
    sum_buf = ctx.alloc_temp("__glp_sum", so, F32)
    ctx.module.run("nu_reduce_sum", x=pow_buf, y=sum_buf, outer_size=si[0] * si[1],
                   axis_dim=product(si[2:]), inner_size=1)
    inv_p = ctx.session.constant_buffer(f"__glp_invp_{node.output}", np.asarray([1.0 / p], dtype=np.float32))
    out = ctx.alloc(node.output, so, F32)
    ctx.module.run("nu_binary_scalar_rhs", a=sum_buf, b=inv_p, y=out, n=product(so), code=4)


def _lower_lp_pool(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    p = float(node.attrs.get("p", 2))
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    _, _, oh, ow = so[0], so[1], so[2], so[3]
    kernel = [int(v) for v in node.attrs["kernel_shape"]]
    strides = [int(v) for v in node.attrs.get("strides", (1, 1))]
    dilations = [int(v) for v in node.attrs.get("dilations", (1, 1))]
    pads = [int(v) for v in node.attrs.get("pads", (0,) * (2 * len(kernel)))]
    if len(pads) == len(kernel):
        pads = pads + pads
    x = _read_np(ctx, node.inputs[0], si)
    tp = _wave3_rust()
    if tp is not None and x.dtype == np.float32 and len(si) == 4:
        out_np = np.empty(so, dtype=np.float32)
        tp.lp_pool2d_f32(
            _addr(out_np), _addr(x),
            si[0], si[1], si[2], si[3], so[2], so[3],
            kernel[0], kernel[1], strides[0], strides[1],
            pads[0], pads[1], dilations[0], dilations[1], p,
        )
        _write_np(ctx, node.output, out_np, F32)
        return
    if p == 2.0:
        x_p = x * x
    elif p == 1.0:
        x_p = np.abs(x)
    else:
        x_p = np.power(np.abs(x), np.float32(p))
    if any(pads):
        x_p = np.pad(x_p, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])), mode="constant")
    kh, kw = kernel[0], kernel[1]
    sh, sw = strides[0], strides[1]
    dh, dw = dilations[0], dilations[1]
    acc = np.zeros(so, dtype=np.float32)
    for ih in range(kh):
        y0 = ih * dh
        y1 = y0 + oh * sh
        for iw in range(kw):
            x0 = iw * dw
            x1 = x0 + ow * sw
            acc += x_p[:, :, y0:y1:sh, x0:x1:sw]
    if p == 2.0:
        np.sqrt(acc, out=acc)
    elif p != 1.0:
        np.power(acc, np.float32(1.0 / p), out=acc)
    _write_np(ctx, node.output, acc, F32)


def _lower_lp_norm(node: GraphNode, ctx: _Ctx) -> None:
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    axis = normalize_axis(int(node.attrs.get("axis", -1)), len(si))
    p = float(node.attrs.get("p", 2))
    if getattr(ctx.session, "backend", "cpu") == "cpu":
        x_np = _read_np(ctx, node.inputs[0], si)
        tp = _wave3_rust()
        if tp is not None and x_np.dtype == np.float32:
            out_np = np.empty(si, dtype=np.float32)
            outer = product(si[:axis]) if axis else 1
            inner = product(si[axis + 1:]) if axis + 1 < len(si) else 1
            tp.lp_norm_f32(_addr(out_np), _addr(x_np), outer, si[axis], inner, p)
            _write_np(ctx, node.output, out_np, F32)
            return
        if p == 2.0:
            norm = np.sqrt(np.sum(x_np * x_np, axis=axis, keepdims=True))
        elif p == 1.0:
            norm = np.sum(np.abs(x_np), axis=axis, keepdims=True)
        else:
            norm = np.power(np.sum(np.power(np.abs(x_np), np.float32(p)), axis=axis, keepdims=True), np.float32(1.0 / p))
        _write_np(ctx, node.output, x_np / norm, F32)
        return
    outer = product(si[:axis]) if axis else 1
    axis_dim = si[axis]
    inner = product(si[axis + 1:]) if axis + 1 < len(si) else 1
    n = product(si)
    x = ctx.device(node.inputs[0])
    abs_buf = ctx.alloc_temp("__lpn_abs", si, F32)
    ctx.module.run("nu_unary_f32", x=x, y=abs_buf, n=n, code=7, lo=0.0, hi=0.0)
    p_buf = ctx.session.constant_buffer(f"__lpn_p_{node.output}", np.asarray([p], dtype=np.float32))
    pow_buf = ctx.alloc_temp("__lpn_pow", si, F32)
    ctx.module.run("nu_binary_scalar_rhs", a=abs_buf, b=p_buf, y=pow_buf, n=n, code=4)
    norm_shape = tuple(1 if i == axis else d for i, d in enumerate(si))
    sum_buf = ctx.alloc_temp("__lpn_sum", norm_shape, F32)
    ctx.module.run("nu_reduce_sum", x=pow_buf, y=sum_buf, outer_size=outer,
                   axis_dim=axis_dim, inner_size=inner)
    inv_p = ctx.session.constant_buffer(f"__lpn_invp_{node.output}", np.asarray([1.0 / p], dtype=np.float32))
    norm_buf = ctx.alloc_temp("__lpn_norm", norm_shape, F32)
    ctx.module.run("nu_binary_scalar_rhs", a=sum_buf, b=inv_p, y=norm_buf, n=product(norm_shape), code=4)
    out = ctx.alloc(node.output, so, F32)
    bkw = {"a": x, "b": norm_buf, "y": out, "n": n, "code": 3}
    o_pad = pad_to(so, 8)
    a_strides = pad_to(broadcast_strides(si, so), 8, 0)
    b_strides = pad_to(broadcast_strides(norm_shape, so), 8, 0)
    bkw.update({f"o{i}": v for i, v in enumerate(o_pad)})
    bkw.update({f"a{i}": v for i, v in enumerate(a_strides)})
    bkw.update({f"b{i}": v for i, v in enumerate(b_strides)})
    ctx.module.run("nu_binary_broadcast", **bkw)


def _lower_group_norm(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX GroupNormalization (supports both opset 18 scale[G] and opset 21 scale[C])."""
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    n_b, c = si[0], si[1]
    spatial = product(si[2:])
    num_groups = int(node.attrs["num_groups"])
    eps = np.float32(node.attrs.get("epsilon", 1e-5))
    if getattr(ctx.session, "backend", "cpu") == "cpu":
        x_np = _read_np(ctx, node.inputs[0], si)
        scale_np = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1]))
        bias_np = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2]))
        tp = _wave3_rust()
        if tp is not None and x_np.dtype == np.float32:
            out_np = np.empty(si, dtype=np.float32)
            tp.group_norm_f32(
                _addr(out_np), _addr(x_np), _addr(scale_np), _addr(bias_np),
                n_b, c, num_groups, spatial, scale_np.size, float(eps),
            )
            _write_np(ctx, node.output, out_np, F32)
            return
        xg = x_np.reshape(n_b, num_groups, -1)
        mean = xg.mean(axis=2, keepdims=True)
        diff = xg - mean
        var = np.mean(diff * diff, axis=2, keepdims=True)
        normed = (diff / np.sqrt(var + eps)).reshape(si)
        aff_shape = (1, scale_np.size) + (1,) * (len(si) - 2)
        out_np = normed * scale_np.reshape(aff_shape) + bias_np.reshape(aff_shape)
        _write_np(ctx, node.output, out_np, F32)
        return
    group_size = (c // num_groups) * spatial
    x = ctx.device(node.inputs[0])
    scale = ctx.device(node.inputs[1])
    bias = ctx.device(node.inputs[2])
    s_shape = ctx.shape_of(node.inputs[1])
    normed = ctx.alloc_temp("__gn_norm", so, F32)
    ctx.module.run("nu_layer_norm", x=x, scale=ctx.dummy, bias=ctx.dummy, y=normed,
                   outer_size=n_b * num_groups, axis_dim=group_size, eps=float(eps),
                   has_scale=0, has_bias=0, act=0)
    aff_shape = (1, s_shape[0], 1, 1) if len(si) == 4 else (1, s_shape[0]) + (1,) * (len(si) - 2)
    scaled = ctx.alloc_temp("__gn_scaled", so, F32)
    out = ctx.alloc(node.output, so, F32)
    o_pad = pad_to(so, 8)
    a_strides = pad_to(broadcast_strides(so, so), 8, 0)
    b_strides = pad_to(broadcast_strides(aff_shape, so), 8, 0)
    mkw = {"a": normed, "b": scale, "y": scaled, "n": product(so), "code": 2}
    mkw.update({f"o{i}": v for i, v in enumerate(o_pad)})
    mkw.update({f"a{i}": v for i, v in enumerate(a_strides)})
    mkw.update({f"b{i}": v for i, v in enumerate(b_strides)})
    ctx.module.run("nu_binary_broadcast", **mkw)
    akw = {"a": scaled, "b": bias, "y": out, "n": product(so), "code": 0}
    akw.update({f"o{i}": v for i, v in enumerate(o_pad)})
    akw.update({f"a{i}": v for i, v in enumerate(a_strides)})
    akw.update({f"b{i}": v for i, v in enumerate(b_strides)})
    ctx.module.run("nu_binary_broadcast", **akw)


def _lower_mvn(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX MeanVarianceNormalization: (x - mean) / sqrt(var) along axes."""
    _require_cpu_host(ctx, node.op)
    si = ctx.shape_of(node.inputs[0])
    axes_raw = node.attrs.get("axes", (0, 2, 3))
    axes = tuple(sorted(normalize_axis(int(a), len(si)) for a in axes_raw))
    x = _read_np(ctx, node.inputs[0], si)
    tp = _wave3_rust()
    if tp is not None and x.dtype == np.float32 and len(si) == 4 and axes == (0, 2, 3):
        out_np = np.empty(si, dtype=np.float32)
        tp.mvn_nchw_f32(_addr(out_np), _addr(x), si[0], si[1], si[2] * si[3])
        _write_np(ctx, node.output, out_np, F32)
        return
    mean = x.mean(axis=axes, keepdims=True)
    diff = x - mean
    std = np.sqrt(np.mean(diff * diff, axis=axes, keepdims=True))
    diff /= std
    _write_np(ctx, node.output, diff, F32)


def _lower_lrn(node: GraphNode, ctx: _Ctx) -> None:
    """ONNX Local Response Normalization (LRN) with O(N) prefix-sum along channels."""
    _require_cpu_host(ctx, node.op)
    si = ctx.shape_of(node.inputs[0])
    size = int(node.attrs["size"])
    alpha = np.float32(node.attrs.get("alpha", 1e-4))
    beta = np.float32(node.attrs.get("beta", 0.75))
    bias = np.float32(node.attrs.get("bias", 1.0))
    x = _read_np(ctx, node.inputs[0], si)
    tp = _wave3_rust()
    if tp is not None and x.dtype == np.float32 and len(si) >= 3:
        out_np = np.empty(si, dtype=np.float32)
        tp.lrn_f32(
            _addr(out_np), _addr(x), si[0], si[1], product(si[2:]),
            size, float(alpha), float(beta), float(bias),
        )
        _write_np(ctx, node.output, out_np, F32)
        return
    x_sq = x * x
    c = si[1]
    pad_lo = (size - 1) // 2
    pad_hi = size // 2
    cs_shape = list(si)
    cs_shape[1] = c + 1
    cs = np.zeros(cs_shape, dtype=np.float32)
    np.cumsum(x_sq, axis=1, out=cs[:, 1:])
    lo = np.maximum(0, np.arange(c) - pad_lo)
    hi = np.minimum(c, np.arange(c) + pad_hi + 1)
    sq_sum = cs[:, hi] - cs[:, lo]
    denom = np.power(bias + (alpha / np.float32(size)) * sq_sum, beta)
    _write_np(ctx, node.output, x / denom, F32)


def _lower_reduce_log_sum(node: GraphNode, ctx: _Ctx) -> None:
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    x = ctx.device(node.inputs[0])
    axes = node.attrs.get("axes")
    if axes is None and ctx.const_arg(node, 1) is not None:
        axes = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    rank = len(si)
    if axes is None or len(axes) == 0:
        axes = list(range(rank))
    axes = sorted(normalize_axis(int(a), rank) for a in axes)
    current = x
    cur_shape = si
    for pos, ax in enumerate(reversed(axes)):
        interim_shape = tuple(d for i, d in enumerate(cur_shape) if i != ax)
        interim = ctx.alloc_temp(f"__rls_{pos}", interim_shape if interim_shape else (1,), F32)
        outer = product(cur_shape[:ax]) if ax else 1
        inner = product(cur_shape[ax + 1:]) if ax + 1 < len(cur_shape) else 1
        ctx.module.run("nu_reduce_sum", x=current, y=interim, outer_size=outer,
                       axis_dim=cur_shape[ax], inner_size=inner)
        current = interim
        cur_shape = interim_shape
    out = ctx.alloc(node.output, so, F32)
    ctx.module.run("nu_unary_f32", x=current, y=out, n=product(so), code=13, lo=0.0, hi=0.0)


def _lower_reduce_log_sum_exp(node: GraphNode, ctx: _Ctx) -> None:
    si = ctx.shape_of(node.inputs[0])
    so = ctx.infer_out(node, [si])
    axes = node.attrs.get("axes")
    if axes is None and ctx.const_arg(node, 1) is not None:
        axes = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    rank = len(si)
    if axes is None or len(axes) == 0:
        axes = list(range(rank))
    axes_t = tuple(sorted(normalize_axis(int(a), rank) for a in axes))
    keep = bool(int(node.attrs.get("keepdims", 1)))
    if getattr(ctx.session, "backend", "cpu") == "cpu":
        x = _read_np(ctx, node.inputs[0], si).astype(np.float32)
        m = np.max(x, axis=axes_t, keepdims=True)
        lse = m + np.log(np.sum(np.exp(x - m), axis=axes_t, keepdims=True))
        if not keep:
            lse = np.squeeze(lse, axis=axes_t)
        _write_np(ctx, node.output, lse.reshape(so), F32)
        return
    _require_cpu_host(ctx, node.op)


def _lower_center_crop_pad(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    si = ctx.shape_of(node.inputs[0])
    target_vals = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    rank = len(si)
    axes = node.attrs.get("axes")
    if axes is None:
        axes = list(range(rank))
    else:
        axes = [normalize_axis(int(a), rank) for a in axes]
    dtype = ctx.session.plan.dtypes[node.output]
    x = _read_np(ctx, node.inputs[0], si)
    slices = [slice(None)] * rank
    pads = [(0, 0)] * rank
    for ax, tdim in zip(axes, target_vals):
        cur = si[ax]
        if tdim < cur:
            diff = cur - tdim
            start = (diff + 1) // 2 if diff % 2 == 1 else diff // 2
            slices[ax] = slice(start, start + tdim)
        elif tdim > cur:
            diff = tdim - cur
            pad_before = diff // 2
            pad_after = diff - pad_before
            pads[ax] = (pad_before, pad_after)
    cropped = x[tuple(slices)]
    if any(p[0] > 0 or p[1] > 0 for p in pads):
        cropped = np.pad(cropped, pads, mode="constant", constant_values=0)
    _write_np(ctx, node.output, cropped, dtype)


def _lower_reverse_sequence(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    si = ctx.shape_of(node.inputs[0])
    batch_axis = normalize_axis(int(node.attrs.get("batch_axis", 1)), len(si))
    time_axis = normalize_axis(int(node.attrs.get("time_axis", 0)), len(si))
    dtype = ctx.session.plan.dtypes[node.output]
    x = _read_np(ctx, node.inputs[0], si)
    seq_lens = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.int64).ravel()
    y = x.copy()
    for b_idx, slen in enumerate(seq_lens):
        if slen <= 1:
            continue
        idx = [slice(None)] * len(si)
        idx[batch_axis] = b_idx
        idx[time_axis] = slice(0, int(slen))
        t_idx = tuple(idx)
        y[t_idx] = np.flip(x[t_idx], axis=time_axis - (1 if batch_axis < time_axis else 0))
    _write_np(ctx, node.output, y, dtype)


def _lower_cumsum(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    si = ctx.shape_of(node.inputs[0])
    axis_val = int(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
    axis = normalize_axis(axis_val, len(si))
    exclusive = bool(int(node.attrs.get("exclusive", 0)))
    reverse = bool(int(node.attrs.get("reverse", 0)))
    dtype = ctx.session.plan.dtypes[node.output]
    x = _read_np(ctx, node.inputs[0], si)
    work = np.flip(x, axis=axis) if reverse else x
    if exclusive:
        z_shape = list(si)
        z_shape[axis] = 1
        zeros = np.zeros(z_shape, dtype=work.dtype)
        cs = np.cumsum(work, axis=axis)
        sl = [slice(None)] * len(si)
        sl[axis] = slice(0, si[axis] - 1)
        res = np.concatenate([zeros, cs[tuple(sl)]], axis=axis)
    else:
        res = np.cumsum(work, axis=axis)
    if reverse:
        res = np.flip(res, axis=axis)
    _write_np(ctx, node.output, res, dtype)


def _lower_einsum(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    eq = str(node.attrs["equation"])
    arrs = [_read_np(ctx, name, ctx.shape_of(name)) for name in node.inputs]
    dtype = ctx.session.plan.dtypes[node.output]
    res = np.einsum(eq, *arrs)
    _write_np(ctx, node.output, res, dtype)


def _lower_affine_grid(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    theta = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float64)
    size = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    align_corners = bool(int(node.attrs.get("align_corners", 0)))
    n_b = size[0]
    if len(size) == 4:
        _, _, h, w = size
        if align_corners:
            gh = np.linspace(-1.0, 1.0, h, dtype=np.float64) if h > 1 else np.zeros(1, dtype=np.float64)
            gw = np.linspace(-1.0, 1.0, w, dtype=np.float64) if w > 1 else np.zeros(1, dtype=np.float64)
        else:
            gh = (np.arange(h, dtype=np.float64) * 2.0 + 1.0) / h - 1.0
            gw = (np.arange(w, dtype=np.float64) * 2.0 + 1.0) / w - 1.0
        yy, xx = np.meshgrid(gh, gw, indexing="ij")
        ones = np.ones_like(xx)
        base = np.stack([xx, yy, ones], axis=-1).reshape(-1, 3)  # (H*W, 3)
        grid = np.matmul(base[None, :, :], np.transpose(theta, (0, 2, 1))).reshape(n_b, h, w, 2)
    else:
        _, _, d, h, w = size
        def _axis_grid(m):
            if align_corners:
                return np.linspace(-1.0, 1.0, m, dtype=np.float64) if m > 1 else np.zeros(1, dtype=np.float64)
            return (np.arange(m, dtype=np.float64) * 2.0 + 1.0) / m - 1.0
        zz, yy, xx = np.meshgrid(_axis_grid(d), _axis_grid(h), _axis_grid(w), indexing="ij")
        ones = np.ones_like(xx)
        base = np.stack([xx, yy, zz, ones], axis=-1).reshape(-1, 4)
        grid = np.matmul(base[None, :, :], np.transpose(theta, (0, 2, 1))).reshape(n_b, d, h, w, 3)
    _write_np(ctx, node.output, grid.astype(np.float32), F32)


def _lower_max_unpool(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    sx = ctx.shape_of(node.inputs[0])
    si = ctx.shape_of(node.inputs[1])
    so = ctx.infer_out(node, [sx, si])
    x = _read_np(ctx, node.inputs[0], sx).ravel()
    idx = _read_np(ctx, node.inputs[1], si).astype(np.int64).ravel()
    n_b, c = so[0], so[1]
    spatial_size = product(so[2:])
    total = n_b * c * spatial_size
    out = np.zeros(total, dtype=np.float32)
    out[idx] = x
    _write_np(ctx, node.output, out.reshape(so), F32)


def _lower_max_roi_pool(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    sx = ctx.shape_of(node.inputs[0])
    sr = ctx.shape_of(node.inputs[1])
    x = _read_np(ctx, node.inputs[0], sx).astype(np.float32)
    rois = _read_np(ctx, node.inputs[1], sr).astype(np.float32)
    ph, pw = [int(v) for v in node.attrs["pooled_shape"]]
    scale = float(node.attrs.get("spatial_scale", 1.0))
    n_r = rois.shape[0]
    c, h, w = sx[1], sx[2], sx[3]
    out = np.zeros((n_r, c, ph, pw), dtype=np.float32)
    for r in range(n_r):
        bi = int(rois[r, 0])
        x1 = int(round(rois[r, 1] * scale))
        y1 = int(round(rois[r, 2] * scale))
        x2 = int(round(rois[r, 3] * scale))
        y2 = int(round(rois[r, 4] * scale))
        roi_w = max(x2 - x1 + 1, 1)
        roi_h = max(y2 - y1 + 1, 1)
        bin_h = roi_h / ph
        bin_w = roi_w / pw
        for ih in range(ph):
            for iw in range(pw):
                hs = max(0, min(h, y1 + int(np.floor(ih * bin_h))))
                he = max(0, min(h, y1 + int(np.ceil((ih + 1) * bin_h))))
                ws = max(0, min(w, x1 + int(np.floor(iw * bin_w))))
                we = max(0, min(w, x1 + int(np.ceil((iw + 1) * bin_w))))
                if he <= hs or we <= ws:
                    out[r, :, ih, iw] = 0.0
                else:
                    out[r, :, ih, iw] = np.max(x[bi, :, hs:he, ws:we], axis=(1, 2))
    _write_np(ctx, node.output, out, F32)


def _bilinear_sample(img: np.ndarray, y: float, x: float) -> float:
    h, w = img.shape
    if y < -1.0 or y > h or x < -1.0 or x > w:
        return 0.0
    y = max(y, 0.0)
    x = max(x, 0.0)
    y_low = int(y)
    x_low = int(x)
    if y_low >= h - 1:
        y_high = y_low = h - 1
        y = float(y_low)
    else:
        y_high = y_low + 1
    if x_low >= w - 1:
        x_high = x_low = w - 1
        x = float(x_low)
    else:
        x_high = x_low + 1
    ly = y - y_low
    lx = x - x_low
    hy = 1.0 - ly
    hx = 1.0 - lx
    return (hy * hx * img[y_low, x_low] + hy * lx * img[y_low, x_high]
            + ly * hx * img[y_high, x_low] + ly * lx * img[y_high, x_high])


def _lower_roi_align(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    sx = ctx.shape_of(node.inputs[0])
    sr = ctx.shape_of(node.inputs[1])
    sb = ctx.shape_of(node.inputs[2])
    x = _read_np(ctx, node.inputs[0], sx).astype(np.float32)
    rois = _read_np(ctx, node.inputs[1], sr).astype(np.float32)
    batch_idx = _read_np(ctx, node.inputs[2], sb).astype(np.int64).ravel()
    mode = str(node.attrs.get("mode", "avg")).lower()
    ctm = str(node.attrs.get("coordinate_transformation_mode", "half_pixel")).lower()
    oh = int(node.attrs.get("output_height", 1))
    ow = int(node.attrs.get("output_width", 1))
    sr_attr = int(node.attrs.get("sampling_ratio", 0))
    scale = float(node.attrs.get("spatial_scale", 1.0))
    offset = 0.5 if ctm == "half_pixel" else 0.0
    n_r = rois.shape[0]
    c = sx[1]
    out = np.zeros((n_r, c, oh, ow), dtype=np.float32)
    for r in range(n_r):
        bi = int(batch_idx[r])
        x1 = rois[r, 0] * scale - offset
        y1 = rois[r, 1] * scale - offset
        x2 = rois[r, 2] * scale - offset
        y2 = rois[r, 3] * scale - offset
        roi_w = max(x2 - x1, 1.0) if ctm != "half_pixel" else x2 - x1
        roi_h = max(y2 - y1, 1.0) if ctm != "half_pixel" else y2 - y1
        bin_h = roi_h / oh
        bin_w = roi_w / ow
        gh = sr_attr if sr_attr > 0 else int(np.ceil(roi_h / oh))
        gw = sr_attr if sr_attr > 0 else int(np.ceil(roi_w / ow))
        gh = max(gh, 1)
        gw = max(gw, 1)
        for ch in range(c):
            plane = x[bi, ch]
            for ph in range(oh):
                for pw in range(ow):
                    vals = []
                    for iy in range(gh):
                        yy = y1 + ph * bin_h + (iy + 0.5) * bin_h / gh
                        for ix in range(gw):
                            xx = x1 + pw * bin_w + (ix + 0.5) * bin_w / gw
                            vals.append(_bilinear_sample(plane, yy, xx))
                    out[r, ch, ph, pw] = max(vals) if mode == "max" else float(sum(vals) / len(vals))
    _write_np(ctx, node.output, out, F32)


def _lower_deform_conv(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    sx = ctx.shape_of(node.inputs[0])
    sw = ctx.shape_of(node.inputs[1])
    soff = ctx.shape_of(node.inputs[2])
    x = _read_np(ctx, node.inputs[0], sx).astype(np.float32)
    w = _read_np(ctx, node.inputs[1], sw).astype(np.float32)
    off = _read_np(ctx, node.inputs[2], soff).astype(np.float32)
    bias = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3])).astype(np.float32) if len(node.inputs) > 3 and node.inputs[3] else None
    mask = _read_np(ctx, node.inputs[4], ctx.shape_of(node.inputs[4])).astype(np.float32) if len(node.inputs) > 4 and node.inputs[4] else None
    n_b, c_in, h, wi = sx
    c_out, c_per_g, kh, kw = sw
    group = int(node.attrs.get("group", 1))
    off_group = int(node.attrs.get("offset_group", 1))
    pads = [int(v) for v in node.attrs.get("pads", (0, 0, 0, 0))]
    if len(pads) == 2:
        pads = [pads[0], pads[1], pads[0], pads[1]]
    strides = [int(v) for v in node.attrs.get("strides", (1, 1))]
    dilations = [int(v) for v in node.attrs.get("dilations", (1, 1))]
    oh, ow = soff[2], soff[3]
    out = np.zeros((n_b, c_out, oh, ow), dtype=np.float32)
    c_out_per_g = c_out // group
    c_in_per_og = c_in // off_group
    for n in range(n_b):
        for co in range(c_out):
            g = co // c_out_per_g
            acc = np.zeros((oh, ow), dtype=np.float32)
            for ci_l in range(c_per_g):
                ci = g * c_per_g + ci_l
                og = ci // c_in_per_og
                for ih_k in range(kh):
                    for iw_k in range(kw):
                        k_idx = ih_k * kw + iw_k
                        wt = w[co, ci_l, ih_k, iw_k]
                        for y_o in range(oh):
                            for x_o in range(ow):
                                dy = off[n, (og * kh * kw + k_idx) * 2, y_o, x_o]
                                dx = off[n, (og * kh * kw + k_idx) * 2 + 1, y_o, x_o]
                                yy = y_o * strides[0] - pads[0] + ih_k * dilations[0] + dy
                                xx = x_o * strides[1] - pads[1] + iw_k * dilations[1] + dx
                                val = 0.0
                                if -1.0 < yy < h and -1.0 < xx < wi:
                                    y0 = int(np.floor(yy))
                                    x0 = int(np.floor(xx))
                                    y1 = y0 + 1
                                    x1 = x0 + 1
                                    ly = yy - y0
                                    lx = xx - x0
                                    for py, wy in ((y0, 1.0 - ly), (y1, ly)):
                                        if 0 <= py < h:
                                            for px, wx in ((x0, 1.0 - lx), (x1, lx)):
                                                if 0 <= px < wi:
                                                    val += x[n, ci, py, px] * wy * wx
                                if mask is not None:
                                    val *= mask[n, og * kh * kw + k_idx, y_o, x_o]
                                acc[y_o, x_o] += val * wt
            if bias is not None:
                acc += bias[co]
            out[n, co] = acc
    _write_np(ctx, node.output, out, F32)


def _lower_col2im(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    sx = ctx.shape_of(node.inputs[0])
    x = _read_np(ctx, node.inputs[0], sx)
    img_shape = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
    blk_shape = [int(v) for v in np.asarray(ctx.const_arg(node, 2)).ravel()]
    n_b, c_blk, _ = sx
    kh, kw = blk_shape[0], blk_shape[1]
    oh, ow = img_shape[0], img_shape[1]
    c = c_blk // (kh * kw)
    dilations = [int(v) for v in node.attrs.get("dilations", (1, 1))]
    pads = [int(v) for v in node.attrs.get("pads", (0, 0, 0, 0))]
    if len(pads) == 2:
        pads = [pads[0], pads[1], pads[0], pads[1]]
    strides = [int(v) for v in node.attrs.get("strides", (1, 1))]
    sh, sw = strides[0], strides[1]
    dh, dw = dilations[0], dilations[1]
    ph0, pw0, ph1, pw1 = pads
    col_h = (oh + ph0 + ph1 - dh * (kh - 1) - 1) // sh + 1
    col_w = (ow + pw0 + pw1 - dw * (kw - 1) - 1) // sw + 1
    tp = _wave3_rust()
    if tp is not None and x.dtype == np.float32:
        out_np = np.empty((n_b, c, oh, ow), dtype=np.float32)
        tp.col2im_f32(
            _addr(out_np), _addr(x), n_b, c, oh, ow, kh, kw,
            col_h, col_w, sh, sw, ph0, pw0, dh, dw,
        )
        _write_np(ctx, node.output, out_np, F32)
        return
    out_p = np.zeros((n_b, c, oh + ph0 + ph1, ow + pw0 + pw1), dtype=np.float32)
    xr = x.reshape(n_b, c, kh, kw, col_h, col_w)
    for ih in range(kh):
        y0 = ih * dh
        y1 = y0 + col_h * sh
        for iw in range(kw):
            x0 = iw * dw
            x1 = x0 + col_w * sw
            out_p[:, :, y0:y1:sh, x0:x1:sw] += xr[:, :, ih, iw]
    out = out_p[:, :, ph0:ph0 + oh, pw0:pw0 + ow]
    _write_np(ctx, node.output, out, F32)


def _lower_nms(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    boxes = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    scores = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.float32)
    max_out = int(np.asarray(ctx.const_arg(node, 2)).ravel()[0]) if len(node.inputs) > 2 and node.inputs[2] else 0
    iou_thr = float(np.asarray(ctx.const_arg(node, 3)).ravel()[0]) if len(node.inputs) > 3 and node.inputs[3] else 0.0
    score_thr = float(np.asarray(ctx.const_arg(node, 4)).ravel()[0]) if len(node.inputs) > 4 and node.inputs[4] else 0.0
    cpb = int(node.attrs.get("center_point_box", 0))
    n_b, n_cls, _ = scores.shape
    selected = []
    for b in range(n_b):
        for cls in range(n_cls):
            sc = scores[b, cls]
            bx = boxes[b]
            if cpb == 1:
                cx, cy, w, h = bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]
                y1, x1, y2, x2 = cy - h / 2, cx - w / 2, cy + h / 2, cx + w / 2
            else:
                y1 = np.minimum(bx[:, 0], bx[:, 2])
                x1 = np.minimum(bx[:, 1], bx[:, 3])
                y2 = np.maximum(bx[:, 0], bx[:, 2])
                x2 = np.maximum(bx[:, 1], bx[:, 3])
            order = np.argsort(-sc, kind="stable")
            keep = []
            for idx in order:
                if sc[idx] <= score_thr:
                    break
                suppress = False
                for k_idx in keep:
                    iy1 = max(y1[idx], y1[k_idx])
                    ix1 = max(x1[idx], x1[k_idx])
                    iy2 = min(y2[idx], y2[k_idx])
                    ix2 = min(x2[idx], x2[k_idx])
                    inter = max(0.0, iy2 - iy1) * max(0.0, ix2 - ix1)
                    area_a = max(0.0, y2[idx] - y1[idx]) * max(0.0, x2[idx] - x1[idx])
                    area_b = max(0.0, y2[k_idx] - y1[k_idx]) * max(0.0, x2[k_idx] - x1[k_idx])
                    union = area_a + area_b - inter
                    if union > 0 and (inter / union) > iou_thr:
                        suppress = True
                        break
                if not suppress:
                    keep.append(int(idx))
                    if max_out > 0 and len(keep) >= max_out:
                        break
            for k_idx in keep:
                selected.append((b, cls, k_idx))
    res = np.asarray(selected, dtype=np.int64).reshape(-1, 3) if selected else np.zeros((0, 3), dtype=np.int64)
    _write_np(ctx, node.output, res, I64)


def _lower_unique(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0]))
    sorted_flag = bool(int(node.attrs.get("sorted", 1)))
    axis_attr = node.attrs.get("axis")
    axis = normalize_axis(int(axis_attr), x.ndim) if axis_attr is not None else None
    y, indices, inv, counts = np.unique(
        x, return_index=True, return_inverse=True, return_counts=True, axis=axis
    )
    if not sorted_flag:
        order = np.argsort(indices, kind="stable")
        y = np.take(y, order, axis=axis) if axis is not None else y[order]
        inv_map = np.empty_like(order)
        inv_map[order] = np.arange(len(order))
        inv = inv_map[inv]
        indices = indices[order]
        counts = counts[order]
    dtype0 = ctx.session.plan.dtypes[node.outputs[0]]
    _write_np(ctx, node.outputs[0], y, dtype0)
    if len(node.outputs) > 1:
        _write_np(ctx, node.outputs[1], indices.astype(np.int64), I64)
    if len(node.outputs) > 2:
        _write_np(ctx, node.outputs[2], inv.astype(np.int64).reshape(-1), I64)
    if len(node.outputs) > 3:
        _write_np(ctx, node.outputs[3], counts.astype(np.int64), I64)


def _lower_det(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    res = np.linalg.det(x).astype(np.float32)
    _write_np(ctx, node.output, np.asarray(res, dtype=np.float32), F32)


def _nll_loss_np(log_p: np.ndarray, target: np.ndarray, weight: Optional[np.ndarray],
                 ignore_index: Optional[int], reduction: str) -> np.ndarray:
    tp = _wave3_rust()
    if tp is not None and log_p.dtype == np.float32 and target.dtype == np.int64:
        n_b, c = log_p.shape[0], log_p.shape[1]
        extra = log_p.shape[2:]
        s_len = product(extra) if extra else 1
        red_code = 0 if reduction == "none" else (1 if reduction == "sum" else 2)
        out_np = np.empty((n_b, s_len) if red_code == 0 else (), dtype=np.float32)
        w_arr = np.ascontiguousarray(weight, dtype=np.float32) if weight is not None else None
        tp.nll_loss_f32(
            _addr(out_np), _addr(log_p), _addr(target),
            _addr(w_arr) if w_arr is not None else 0, w_arr is not None,
            n_b, c, s_len,
            int(ignore_index) if ignore_index is not None else 0,
            ignore_index is not None, red_code,
        )
        return out_np.reshape((n_b,) + extra) if red_code == 0 else out_np
    n_b, c = log_p.shape[0], log_p.shape[1]
    extra = log_p.shape[2:]
    lp_flat = log_p.reshape(n_b, c, -1)
    s_len = lp_flat.shape[2]
    tg_flat = target.reshape(n_b, s_len).astype(np.int64, copy=False)
    valid = (tg_flat != ignore_index) if ignore_index is not None else np.ones_like(tg_flat, dtype=bool)
    safe_tg = np.where(valid, tg_flat, 0)
    picked = lp_flat[np.arange(n_b)[:, None], safe_tg, np.arange(s_len)[None, :]]
    if weight is not None:
        w = weight[safe_tg] * valid
        losses = -picked * w
        weights_used = w
    else:
        losses = np.where(valid, -picked, np.float32(0.0))
        weights_used = valid
    if reduction == "none":
        return losses.astype(np.float32).reshape((n_b,) + extra)
    if reduction == "sum":
        return np.asarray(np.sum(losses), dtype=np.float32)
    denom = float(np.sum(weights_used))
    return np.asarray(np.sum(losses) / denom if denom > 0 else np.nan, dtype=np.float32)


def _lower_nll_loss(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    t = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.int64)
    w = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32) if len(node.inputs) > 2 and node.inputs[2] else None
    ignore_idx = node.attrs.get("ignore_index")
    if ignore_idx is not None:
        ignore_idx = int(ignore_idx)
    reduction = str(node.attrs.get("reduction", "mean")).lower()
    res = _nll_loss_np(x, t, w, ignore_idx, reduction)
    _write_np(ctx, node.output, res, F32)


def _lower_softmax_ce_loss(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    scores = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    labels = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.int64)
    w = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32) if len(node.inputs) > 2 and node.inputs[2] else None
    ignore_idx = node.attrs.get("ignore_index")
    if ignore_idx is not None:
        ignore_idx = int(ignore_idx)
    reduction = str(node.attrs.get("reduction", "mean")).lower()
    m = np.max(scores, axis=1, keepdims=True)
    log_p = (scores - m) - np.log(np.sum(np.exp(scores - m), axis=1, keepdims=True))
    res = _nll_loss_np(log_p, labels, w, ignore_idx, reduction)
    _write_np(ctx, node.outputs[0], res, F32)
    if len(node.outputs) > 1:
        _write_np(ctx, node.outputs[1], log_p.astype(np.float32), F32)


def _lower_bernoulli(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    p = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    seed = node.attrs.get("seed")
    rng = np.random.default_rng(int(seed) if seed is not None else 0)
    samples = rng.binomial(1, np.clip(p, 0.0, 1.0))
    dtype = ctx.session.plan.dtypes[node.output]
    _write_np(ctx, node.output, samples, dtype)


def _lower_random_normal(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    shape = tuple(int(v) for v in node.attrs["shape"]) if node.op == "RandomNormal" else ctx.shape_of(node.inputs[0])
    mean = float(node.attrs.get("mean", 0.0))
    scale = float(node.attrs.get("scale", 1.0))
    seed = node.attrs.get("seed")
    rng = np.random.default_rng(int(seed) if seed is not None else 0)
    out = rng.normal(loc=mean, scale=scale, size=shape)
    _write_np(ctx, node.output, out, ctx.session.plan.dtypes[node.output])


def _lower_random_uniform(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    shape = tuple(int(v) for v in node.attrs["shape"]) if node.op == "RandomUniform" else ctx.shape_of(node.inputs[0])
    low = float(node.attrs.get("low", 0.0))
    high = float(node.attrs.get("high", 1.0))
    seed = node.attrs.get("seed")
    rng = np.random.default_rng(int(seed) if seed is not None else 0)
    out = rng.uniform(low=low, high=high, size=shape)
    _write_np(ctx, node.output, out, ctx.session.plan.dtypes[node.output])


def _lower_multinomial(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    logits = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float64)
    sample_size = int(node.attrs.get("sample_size", 1))
    seed = node.attrs.get("seed")
    rng = np.random.default_rng(int(seed) if seed is not None else 0)
    m = np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits - m)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    n_b, c = probs.shape
    out = np.zeros((n_b, sample_size), dtype=np.int64)
    for b in range(n_b):
        out[b] = rng.choice(c, size=sample_size, p=probs[b])
    _write_np(ctx, node.output, out, ctx.session.plan.dtypes[node.output])


def _window_fn(op: str, n: int, periodic: bool) -> np.ndarray:
    if n <= 0:
        return np.zeros((0,), dtype=np.float32)
    if n == 1:
        return np.ones((1,), dtype=np.float32)
    denom = float(n) if periodic else float(n - 1)
    k = np.arange(n, dtype=np.float64)
    if op == "BlackmanWindow":
        a0, a1, a2 = 0.42, 0.5, 0.08
        return (a0 - a1 * np.cos(2.0 * np.pi * k / denom) + a2 * np.cos(4.0 * np.pi * k / denom)).astype(np.float32)
    if op == "HammingWindow":
        return (25.0 / 46.0 - (21.0 / 46.0) * np.cos(2.0 * np.pi * k / denom)).astype(np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * k / denom)).astype(np.float32)


def _lower_window(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    n = int(np.asarray(ctx.const_arg(node, 0)).ravel()[0])
    periodic = bool(int(node.attrs.get("periodic", 1)))
    w = _window_fn(node.op, n, periodic)
    _write_np(ctx, node.output, w, ctx.session.plan.dtypes[node.output])


def _lower_mel_weight_matrix(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    num_mel = int(np.asarray(ctx.const_arg(node, 0)).ravel()[0])
    dft_len = int(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
    sample_rate = float(np.asarray(ctx.const_arg(node, 2)).ravel()[0])
    low_hz = float(np.asarray(ctx.const_arg(node, 3)).ravel()[0])
    high_hz = float(np.asarray(ctx.const_arg(node, 4)).ravel()[0])
    num_spec = dft_len // 2 + 1
    freq_bins = np.arange(0, num_mel + 2, dtype=np.float64)
    low_mel = 2595.0 * np.log10(1.0 + low_hz / 700.0)
    high_mel = 2595.0 * np.log10(1.0 + high_hz / 700.0)
    mel_step = (high_mel - low_mel) / freq_bins.shape[0]
    freq_bins = freq_bins * mel_step + low_mel
    freq_bins = 700.0 * (np.power(10.0, freq_bins / 2595.0) - 1.0)
    freq_bins = (((dft_len + 1) * freq_bins) // sample_rate).astype(np.int64)
    out = np.zeros((num_spec, num_mel), dtype=np.float32)
    for i in range(num_mel):
        left = int(freq_bins[i])
        center = int(freq_bins[i + 1])
        right = int(freq_bins[i + 2])
        low_to_center = center - left
        if low_to_center == 0:
            if 0 <= center < num_spec:
                out[center, i] = 1.0
        else:
            for j in range(left, center + 1):
                if 0 <= j < num_spec:
                    out[j, i] = float(j - left) / float(low_to_center)
        center_to_high = right - center
        if center_to_high > 0:
            for j in range(center, right):
                if 0 <= j < num_spec:
                    out[j, i] = float(right - j) / float(center_to_high)
    _write_np(ctx, node.output, out, ctx.session.plan.dtypes[node.output])


def _lower_dft(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    inverse = bool(int(node.attrs.get("inverse", 0)))
    onesided = bool(int(node.attrs.get("onesided", 0)))
    if len(node.inputs) > 2 and node.inputs[2] and ctx.const_arg(node, 2) is not None:
        axis = normalize_axis(int(np.asarray(ctx.const_arg(node, 2)).ravel()[0]), x.ndim)
    else:
        axis = normalize_axis(int(node.attrs.get("axis", -2)), x.ndim)
    dft_len = None
    if len(node.inputs) > 1 and node.inputs[1] and ctx.const_arg(node, 1) is not None:
        dft_len = int(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
    is_complex = (x.shape[-1] == 2)
    cx = (x[..., 0] + 1j * x[..., 1]) if is_complex else x[..., 0]
    if dft_len is None:
        dft_len = cx.shape[axis]
    if inverse:
        res = np.fft.ifft(cx, n=dft_len, axis=axis)
    else:
        res = np.fft.fft(cx, n=dft_len, axis=axis)
        if onesided:
            sl = [slice(None)] * res.ndim
            sl[axis] = slice(0, dft_len // 2 + 1)
            res = res[tuple(sl)]
    out = np.stack([res.real, res.imag], axis=-1).astype(np.float32)
    _write_np(ctx, node.output, out, F32)


def _lower_stft(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    sig = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    frame_step = int(np.asarray(ctx.const_arg(node, 1)).ravel()[0])
    window = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32) if len(node.inputs) > 2 and node.inputs[2] else None
    frame_length = int(np.asarray(ctx.const_arg(node, 3)).ravel()[0]) if len(node.inputs) > 3 and node.inputs[3] and ctx.const_arg(node, 3) is not None else (len(window) if window is not None else 0)
    onesided = bool(int(node.attrs.get("onesided", 1)))
    if sig.ndim == 2:
        sig = sig[:, :, None]
    n_b, sig_len, _ = sig.shape
    if window is None:
        window = np.ones((frame_length,), dtype=np.float32)
    n_frames = (sig_len - frame_length) // frame_step + 1
    out_bins = frame_length // 2 + 1 if onesided else frame_length
    out = np.zeros((n_b, n_frames, out_bins, 2), dtype=np.float32)
    for b in range(n_b):
        for f in range(n_frames):
            start = f * frame_step
            frame = sig[b, start:start + frame_length, 0] * window
            spec = np.fft.rfft(frame) if onesided else np.fft.fft(frame)
            out[b, f, :, 0] = spec.real
            out[b, f, :, 1] = spec.imag
    _write_np(ctx, node.output, out, F32)


def _rnn_act(x: np.ndarray, name: str, clip: Optional[float] = None) -> np.ndarray:
    if clip is not None:
        x = np.clip(x, -clip, clip)
    n = name.lower()
    if n == "tanh":
        return np.tanh(x)
    if n == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if n == "relu":
        return np.maximum(x, 0.0)
    raise UnsupportedStepError(f"RNN activation {name!r} unsupported")


def _lower_rnn(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    w = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.float32)
    r = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32)
    hidden = int(node.attrs["hidden_size"])
    direction = str(node.attrs.get("direction", "forward"))
    layout = int(node.attrs.get("layout", 0))
    clip = float(node.attrs["clip"]) if "clip" in node.attrs else None
    b_in = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3])).astype(np.float32) if len(node.inputs) > 3 and node.inputs[3] else None
    h0 = _read_np(ctx, node.inputs[5], ctx.shape_of(node.inputs[5])).astype(np.float32) if len(node.inputs) > 5 and node.inputs[5] else None
    if layout == 1:
        x = np.transpose(x, (1, 0, 2))
        if h0 is not None:
            h0 = np.transpose(h0, (1, 0, 2))
    seq_len, batch_size, _ = x.shape
    num_dir = 2 if direction == "bidirectional" else 1
    acts = list(node.attrs.get("activations", ["Tanh"] * num_dir))
    while len(acts) < num_dir:
        acts.append("Tanh")
    y_all = np.zeros((seq_len, num_dir, batch_size, hidden), dtype=np.float32)
    y_h = np.zeros((num_dir, batch_size, hidden), dtype=np.float32)
    for d in range(num_dir):
        is_rev = (direction == "reverse") or (d == 1)
        t_order = range(seq_len - 1, -1, -1) if is_rev else range(seq_len)
        h_t = h0[d].copy() if h0 is not None else np.zeros((batch_size, hidden), dtype=np.float32)
        wd, rd = w[d], r[d]
        bd = (b_in[d, :hidden] + b_in[d, hidden:]) if b_in is not None else np.zeros((hidden,), dtype=np.float32)
        for t in t_order:
            h_t = _rnn_act(x[t] @ wd.T + h_t @ rd.T + bd, str(acts[d]), clip)
            y_all[t, d] = h_t
        y_h[d] = h_t
    if layout == 1:
        y_all = np.transpose(y_all, (2, 0, 1, 3))
        y_h = np.transpose(y_h, (1, 0, 2))
    if node.outputs[0]:
        _write_np(ctx, node.outputs[0], y_all, F32)
    if len(node.outputs) > 1 and node.outputs[1]:
        _write_np(ctx, node.outputs[1], y_h, F32)


def _lower_gru(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    w = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.float32)
    r = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32)
    hidden = int(node.attrs["hidden_size"])
    direction = str(node.attrs.get("direction", "forward"))
    layout = int(node.attrs.get("layout", 0))
    lbr = int(node.attrs.get("linear_before_reset", 0))
    clip = float(node.attrs["clip"]) if "clip" in node.attrs else None
    b_in = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3])).astype(np.float32) if len(node.inputs) > 3 and node.inputs[3] else None
    h0 = _read_np(ctx, node.inputs[5], ctx.shape_of(node.inputs[5])).astype(np.float32) if len(node.inputs) > 5 and node.inputs[5] else None
    if layout == 1:
        x = np.transpose(x, (1, 0, 2))
        if h0 is not None:
            h0 = np.transpose(h0, (1, 0, 2))
    seq_len, batch_size, input_size = x.shape
    num_dir = 2 if direction == "bidirectional" else 1
    tp = _wave3_rust()
    if tp is not None and layout == 0 and x.dtype == np.float32:
        y_all = np.empty((seq_len, num_dir, batch_size, hidden), dtype=np.float32)
        y_h = np.empty((num_dir, batch_size, hidden), dtype=np.float32)
        y_c = np.empty((num_dir, batch_size, hidden), dtype=np.float32)
        tp.lstm_f32(
            _addr(y_all), _addr(y_h), _addr(y_c),
            _addr(x), _addr(w), _addr(r),
            _addr(b_in) if b_in is not None else 0, b_in is not None,
            _addr(h0) if h0 is not None else 0, h0 is not None,
            _addr(c0) if c0 is not None else 0, c0 is not None,
            seq_len, batch_size, input_size, hidden, num_dir,
            direction == "reverse", clip is not None, float(clip) if clip is not None else 0.0,
        )
        if node.outputs[0]:
            _write_np(ctx, node.outputs[0], y_all, F32)
        if len(node.outputs) > 1 and node.outputs[1]:
            _write_np(ctx, node.outputs[1], y_h, F32)
        if len(node.outputs) > 2 and node.outputs[2]:
            _write_np(ctx, node.outputs[2], y_c, F32)
        return
    y_all = np.zeros((seq_len, num_dir, batch_size, hidden), dtype=np.float32)
    y_h = np.zeros((num_dir, batch_size, hidden), dtype=np.float32)
    for d in range(num_dir):
        is_rev = (direction == "reverse") or (d == 1)
        t_order = range(seq_len - 1, -1, -1) if is_rev else range(seq_len)
        h_t = h0[d].copy() if h0 is not None else np.zeros((batch_size, hidden), dtype=np.float32)
        Wz, Wr, Wh = np.split(w[d], 3, axis=0)
        Rz, Rr, Rh = np.split(r[d], 3, axis=0)
        if b_in is not None:
            wbz, wbr, wbh, rbz, rbr, rbh = np.split(b_in[d], 6, axis=0)
        else:
            wbz = wbr = wbh = rbz = rbr = rbh = 0.0
        for t in t_order:
            xt = x[t]
            z = _rnn_act(xt @ Wz.T + h_t @ Rz.T + wbz + rbz, "sigmoid", clip)
            rg = _rnn_act(xt @ Wr.T + h_t @ Rr.T + wbr + rbr, "sigmoid", clip)
            if lbr == 0:
                h_cand = _rnn_act(xt @ Wh.T + (rg * h_t) @ Rh.T + wbh + rbh, "tanh", clip)
            else:
                h_cand = _rnn_act(xt @ Wh.T + rg * (h_t @ Rh.T + rbh) + wbh, "tanh", clip)
            h_t = (1.0 - z) * h_cand + z * h_t
            y_all[t, d] = h_t
        y_h[d] = h_t
    if layout == 1:
        y_all = np.transpose(y_all, (2, 0, 1, 3))
        y_h = np.transpose(y_h, (1, 0, 2))
    if node.outputs[0]:
        _write_np(ctx, node.outputs[0], y_all, F32)
    if len(node.outputs) > 1 and node.outputs[1]:
        _write_np(ctx, node.outputs[1], y_h, F32)


def _lower_lstm(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    w = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.float32)
    r = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32)
    hidden = int(node.attrs["hidden_size"])
    direction = str(node.attrs.get("direction", "forward"))
    layout = int(node.attrs.get("layout", 0))
    clip = float(node.attrs["clip"]) if "clip" in node.attrs else None
    b_in = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3])).astype(np.float32) if len(node.inputs) > 3 and node.inputs[3] else None
    h0 = _read_np(ctx, node.inputs[5], ctx.shape_of(node.inputs[5])).astype(np.float32) if len(node.inputs) > 5 and node.inputs[5] else None
    c0 = _read_np(ctx, node.inputs[6], ctx.shape_of(node.inputs[6])).astype(np.float32) if len(node.inputs) > 6 and node.inputs[6] else None
    if layout == 1:
        x = np.transpose(x, (1, 0, 2))
        if h0 is not None:
            h0 = np.transpose(h0, (1, 0, 2))
        if c0 is not None:
            c0 = np.transpose(c0, (1, 0, 2))
    seq_len, batch_size, input_size = x.shape
    num_dir = 2 if direction == "bidirectional" else 1
    tp = _wave3_rust()
    if tp is not None and layout == 0 and x.dtype == np.float32:
        y_all = np.empty((seq_len, num_dir, batch_size, hidden), dtype=np.float32)
        y_h = np.empty((num_dir, batch_size, hidden), dtype=np.float32)
        y_c = np.empty((num_dir, batch_size, hidden), dtype=np.float32)
        tp.lstm_f32(
            _addr(y_all), _addr(y_h), _addr(y_c),
            _addr(x), _addr(w), _addr(r),
            _addr(b_in) if b_in is not None else 0, b_in is not None,
            _addr(h0) if h0 is not None else 0, h0 is not None,
            _addr(c0) if c0 is not None else 0, c0 is not None,
            seq_len, batch_size, input_size, hidden, num_dir,
            direction == "reverse", clip is not None, float(clip) if clip is not None else 0.0,
        )
        if node.outputs[0]:
            _write_np(ctx, node.outputs[0], y_all, F32)
        if len(node.outputs) > 1 and node.outputs[1]:
            _write_np(ctx, node.outputs[1], y_h, F32)
        if len(node.outputs) > 2 and node.outputs[2]:
            _write_np(ctx, node.outputs[2], y_c, F32)
        return
    y_all = np.zeros((seq_len, num_dir, batch_size, hidden), dtype=np.float32)
    y_h = np.zeros((num_dir, batch_size, hidden), dtype=np.float32)
    y_c = np.zeros((num_dir, batch_size, hidden), dtype=np.float32)
    for d in range(num_dir):
        is_rev = (direction == "reverse") or (d == 1)
        t_order = range(seq_len - 1, -1, -1) if is_rev else range(seq_len)
        h_t = h0[d].copy() if h0 is not None else np.zeros((batch_size, hidden), dtype=np.float32)
        c_t = c0[d].copy() if c0 is not None else np.zeros((batch_size, hidden), dtype=np.float32)
        w_t = np.ascontiguousarray(w[d].T)
        r_t = np.ascontiguousarray(r[d].T)
        b_sum = (b_in[d, :4 * hidden] + b_in[d, 4 * hidden:]) if b_in is not None else None
        x_proj = x.reshape(seq_len * batch_size, -1) @ w_t
        if b_sum is not None:
            x_proj += b_sum
        x_proj = x_proj.reshape(seq_len, batch_size, 4 * hidden)
        h_s = hidden
        h2 = 2 * hidden
        h3 = 3 * hidden
        for t in t_order:
            gates = x_proj[t] + h_t @ r_t
            if clip is not None:
                np.clip(gates, -clip, clip, out=gates)
            sig = gates[:, :h3]
            np.negative(sig, out=sig)
            np.exp(sig, out=sig)
            sig += 1.0
            np.reciprocal(sig, out=sig)
            gi = sig[:, :h_s]
            go = sig[:, h_s:h2]
            gf = sig[:, h2:h3]
            gc = np.tanh(gates[:, h3:])
            c_t = gf * c_t + gi * gc
            h_t = go * np.tanh(c_t)
            y_all[t, d] = h_t
        y_h[d] = h_t
        y_c[d] = c_t
    if layout == 1:
        y_all = np.transpose(y_all, (2, 0, 1, 3))
        y_h = np.transpose(y_h, (1, 0, 2))
        y_c = np.transpose(y_c, (1, 0, 2))
    if node.outputs[0]:
        _write_np(ctx, node.outputs[0], y_all, F32)
    if len(node.outputs) > 1 and node.outputs[1]:
        _write_np(ctx, node.outputs[1], y_h, F32)
    if len(node.outputs) > 2 and node.outputs[2]:
        _write_np(ctx, node.outputs[2], y_c, F32)


def _quant_broadcast(val: np.ndarray, rank: int, axis: int) -> np.ndarray:
    if val.ndim == 0 or val.size == 1:
        return val.reshape((1,) * rank)
    shape = [1] * rank
    shape[axis] = val.size
    return val.reshape(shape)


def _lower_quantize_linear(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    sc = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.float32)
    out_dt = ctx.session.plan.dtypes[node.output]
    np_dt = NUMPY_DTYPE[out_dt]
    axis = normalize_axis(int(node.attrs.get("axis", 1)), x.ndim)
    sc_b = _quant_broadcast(sc, x.ndim, axis)
    if len(node.inputs) > 2 and node.inputs[2]:
        zp = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32)
        zp_b = _quant_broadcast(zp, x.ndim, axis)
    else:
        zp_b = 0.0
    info = np.iinfo(np_dt)
    y = np.clip(np.rint(x / sc_b) + zp_b, info.min, info.max).astype(np_dt)
    _write_np(ctx, node.output, y, out_dt)


def _lower_dequantize_linear(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    sc = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.float32)
    axis = normalize_axis(int(node.attrs.get("axis", 1)), x.ndim)
    sc_b = _quant_broadcast(sc, x.ndim, axis)
    if len(node.inputs) > 2 and node.inputs[2]:
        zp = _read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2])).astype(np.float32)
        zp_b = _quant_broadcast(zp, x.ndim, axis)
    else:
        zp_b = 0.0
    y = ((x - zp_b) * sc_b).astype(np.float32)
    _write_np(ctx, node.output, y, F32)


def _lower_dynamic_quantize_linear(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float32)
    x_min = float(min(0.0, np.min(x)))
    x_max = float(max(0.0, np.max(x)))
    scale = np.float32((x_max - x_min) / 255.0)
    if scale == 0.0:
        scale = np.float32(1.0)
    zp = np.uint8(np.clip(np.rint(-x_min / scale), 0, 255))
    y = np.clip(np.rint(x / scale) + np.float32(zp), 0, 255).astype(np.uint8)
    _write_np(ctx, node.outputs[0], y, U8)
    _write_np(ctx, node.outputs[1], np.asarray(scale, dtype=np.float32), F32)
    _write_np(ctx, node.outputs[2], np.asarray(zp, dtype=np.uint8), U8)


def _conv2d_np(x: np.ndarray, w: np.ndarray, bias: Optional[np.ndarray],
               attrs: Dict[str, Any]) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64)
    n_b, c_in, h, wi = x64.shape
    c_out, c_per_g, kh, kw = w64.shape
    group = int(attrs.get("group", 1))
    pads = shapeinfer.conv_pads((h, wi), (kh, kw), attrs)
    strides = [int(v) for v in attrs.get("strides", (1, 1))]
    dilations = [int(v) for v in attrs.get("dilations", (1, 1))]
    sh, sw = strides[0], strides[1]
    dh, dw = dilations[0], dilations[1]
    oh = (h + pads[0] + pads[2] - dh * (kh - 1) - 1) // sh + 1
    ow = (wi + pads[1] + pads[3] - dw * (kw - 1) - 1) // sw + 1
    xp = np.pad(x64, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])), mode="constant") if any(pads) else x64
    cols = np.empty((n_b, c_in, kh, kw, oh, ow), dtype=np.float64)
    for ih in range(kh):
        y0 = ih * dh
        y1 = y0 + oh * sh
        for iw in range(kw):
            x0 = iw * dw
            x1 = x0 + ow * sw
            cols[:, :, ih, iw] = xp[:, :, y0:y1:sh, x0:x1:sw]
    if group == 1:
        col_2d = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n_b * oh * ow, c_in * kh * kw)
        w_2d = w64.reshape(c_out, c_per_g * kh * kw)
        out = (col_2d @ w_2d.T).reshape(n_b, oh, ow, c_out).transpose(0, 3, 1, 2)
    else:
        out = np.empty((n_b, c_out, oh, ow), dtype=np.float64)
        co_per_g = c_out // group
        for g in range(group):
            cg = cols[:, g * c_per_g:(g + 1) * c_per_g].transpose(0, 4, 5, 1, 2, 3).reshape(n_b * oh * ow, c_per_g * kh * kw)
            wg = w64[g * co_per_g:(g + 1) * co_per_g].reshape(co_per_g, c_per_g * kh * kw)
            out[:, g * co_per_g:(g + 1) * co_per_g] = (cg @ wg.T).reshape(n_b, oh, ow, co_per_g).transpose(0, 3, 1, 2)
    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float64).reshape(1, -1, 1, 1)
    return out


def _lower_conv_integer(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float64)
    w = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.float64)
    x_zp = float(np.asarray(_read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2]))).ravel()[0]) if len(node.inputs) > 2 and node.inputs[2] else 0.0
    w_zp = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3])).astype(np.float64) if len(node.inputs) > 3 and node.inputs[3] else 0.0
    w_zp_b = _quant_broadcast(w_zp, 4, 0) if isinstance(w_zp, np.ndarray) else w_zp
    res = _conv2d_np(x - x_zp, w - w_zp_b, None, node.attrs).astype(np.int32)
    _write_np(ctx, node.output, res, I32)


def _lower_matmul_integer(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    a = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.int64)
    b = _read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1])).astype(np.int64)
    a_zp = int(np.asarray(_read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2]))).ravel()[0]) if len(node.inputs) > 2 and node.inputs[2] else 0
    b_zp = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3])).astype(np.int64) if len(node.inputs) > 3 and node.inputs[3] else 0
    res = np.matmul(a - a_zp, b - b_zp).astype(np.int32)
    _write_np(ctx, node.output, res, I32)


def _lower_qlinear_conv(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    tp = _wave3_rust()
    x_raw = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0]))
    w_raw = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3]))
    if tp is not None and x_raw.dtype == np.uint8 and w_raw.dtype == np.uint8:
        xs = float(np.asarray(_read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1]))).ravel()[0])
        xz = float(np.asarray(_read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2]))).ravel()[0])
        ws_arr = np.ascontiguousarray(_read_np(ctx, node.inputs[4], ctx.shape_of(node.inputs[4])), dtype=np.float32).ravel()
        wz_arr = np.ascontiguousarray(_read_np(ctx, node.inputs[5], ctx.shape_of(node.inputs[5])), dtype=np.uint8).ravel()
        ys = float(np.asarray(_read_np(ctx, node.inputs[6], ctx.shape_of(node.inputs[6]))).ravel()[0])
        yz = float(np.asarray(_read_np(ctx, node.inputs[7], ctx.shape_of(node.inputs[7]))).ravel()[0])
        b_arr = np.ascontiguousarray(_read_np(ctx, node.inputs[8], ctx.shape_of(node.inputs[8])), dtype=np.int64).ravel() if len(node.inputs) > 8 and node.inputs[8] else None
        n_b, c_in, h_i, w_i = x_raw.shape
        c_out, _, kh, kw = w_raw.shape
        group = int(node.attrs.get("group", 1))
        pads = shapeinfer.conv_pads((h_i, w_i), (kh, kw), node.attrs)
        strides = [int(v) for v in node.attrs.get("strides", (1, 1))]
        dilations = [int(v) for v in node.attrs.get("dilations", (1, 1))]
        oh = (h_i + pads[0] + pads[2] - dilations[0] * (kh - 1) - 1) // strides[0] + 1
        ow = (w_i + pads[1] + pads[3] - dilations[1] * (kw - 1) - 1) // strides[1] + 1
        out_np = np.empty((n_b, c_out, oh, ow), dtype=np.uint8)
        tp.qlinear_conv2d_u8(
            _addr(out_np), _addr(x_raw), xs, xz, _addr(w_raw),
            _addr(ws_arr), _addr(wz_arr), ws_arr.size == c_out,
            ys, yz, _addr(b_arr) if b_arr is not None else 0, b_arr is not None,
            n_b, c_in, h_i, w_i, c_out, kh, kw, oh, ow,
            strides[0], strides[1], pads[0], pads[1], dilations[0], dilations[1], group,
        )
        _write_np(ctx, node.output, out_np, U8)
        return
    x = x_raw.astype(np.float64)
    xs = float(np.asarray(_read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1]))).ravel()[0])
    xz = float(np.asarray(_read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2]))).ravel()[0])
    w = w_raw.astype(np.float64)
    ws = _quant_broadcast(_read_np(ctx, node.inputs[4], ctx.shape_of(node.inputs[4])).astype(np.float64), 4, 0)
    wz = _quant_broadcast(_read_np(ctx, node.inputs[5], ctx.shape_of(node.inputs[5])).astype(np.float64), 4, 0)
    ys = float(np.asarray(_read_np(ctx, node.inputs[6], ctx.shape_of(node.inputs[6]))).ravel()[0])
    yz = float(np.asarray(_read_np(ctx, node.inputs[7], ctx.shape_of(node.inputs[7]))).ravel()[0])
    bias = _read_np(ctx, node.inputs[8], ctx.shape_of(node.inputs[8])).astype(np.float64) * (xs * ws.reshape(-1)) if len(node.inputs) > 8 and node.inputs[8] else None
    xf = (x - xz) * xs
    wf = (w - wz) * ws
    yf = _conv2d_np(xf, wf, bias, node.attrs)
    out_dt = ctx.session.plan.dtypes[node.output]
    np_dt = NUMPY_DTYPE[out_dt]
    info = np.iinfo(np_dt)
    y = np.clip(np.rint(yf / ys) + yz, info.min, info.max).astype(np_dt)
    _write_np(ctx, node.output, y, out_dt)


def _lower_qlinear_matmul(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    a = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0])).astype(np.float64)
    a_s = float(np.asarray(_read_np(ctx, node.inputs[1], ctx.shape_of(node.inputs[1]))).ravel()[0])
    a_z = float(np.asarray(_read_np(ctx, node.inputs[2], ctx.shape_of(node.inputs[2]))).ravel()[0])
    b = _read_np(ctx, node.inputs[3], ctx.shape_of(node.inputs[3])).astype(np.float64)
    b_s = float(np.asarray(_read_np(ctx, node.inputs[4], ctx.shape_of(node.inputs[4]))).ravel()[0])
    b_z = float(np.asarray(_read_np(ctx, node.inputs[5], ctx.shape_of(node.inputs[5]))).ravel()[0])
    y_s = float(np.asarray(_read_np(ctx, node.inputs[6], ctx.shape_of(node.inputs[6]))).ravel()[0])
    y_z = float(np.asarray(_read_np(ctx, node.inputs[7], ctx.shape_of(node.inputs[7]))).ravel()[0])
    yf = np.matmul((a - a_z) * a_s, (b - b_z) * b_s)
    out_dt = ctx.session.plan.dtypes[node.output]
    np_dt = NUMPY_DTYPE[out_dt]
    info = np.iinfo(np_dt)
    y = np.clip(np.rint(yf / y_s) + y_z, info.min, info.max).astype(np_dt)
    _write_np(ctx, node.output, y, out_dt)


def _get_objects(ctx: _Ctx) -> Dict[str, Any]:
    objs = getattr(ctx, "_objects", None)
    if objs is None:
        objs = {}
        setattr(ctx, "_objects", objs)
    return objs


def _read_obj_or_np(ctx: _Ctx, name: str) -> Any:
    objs = _get_objects(ctx)
    if name in objs:
        return objs[name]
    return _read_np(ctx, name, ctx.shape_of(name) if name in ctx.shapes else None)


def _eval_subgraph(graph_proto, ctx: _Ctx, feeds: Dict[str, Any]) -> List[Any]:
    """Run an ONNX subgraph through our own universal runtime on CPU (cached)."""
    outer_objs = _get_objects(ctx)
    cache = getattr(ctx.session, "_subgraph_cache", None)
    if cache is None:
        cache = {}
        setattr(ctx.session, "_subgraph_cache", cache)
    meta_cache = getattr(ctx.session, "_subgraph_meta_cache", None)
    if meta_cache is None:
        meta_cache = {}
        setattr(ctx.session, "_subgraph_meta_cache", meta_cache)

    gp_id = id(graph_proto)
    needed_outer = meta_cache.get(gp_id)
    if needed_outer is None:
        sub_in_names = {v.name for v in graph_proto.input}
        sub_init_names = {i.name for i in graph_proto.initializer}
        sub_internal = sub_in_names | sub_init_names
        for n in graph_proto.node:
            for o in n.output:
                if o:
                    sub_internal.add(o)
        needed_outer = []
        seen = set()
        for n in graph_proto.node:
            for inp in n.input:
                if inp and inp not in sub_internal and inp not in seen:
                    needed_outer.append(inp)
                    seen.add(inp)
        needed_outer = tuple(needed_outer)
        meta_cache[gp_id] = needed_outer

    run_feeds: Dict[str, Any] = dict(feeds)
    sig_parts = []
    outer_vals = []
    for name in needed_outer:
        if name in outer_objs:
            val = outer_objs[name]
        elif name in ctx.session.plan.constants:
            val = ctx.session.plan.constants[name]
        elif name in ctx.host or name in ctx.buffers:
            val = _read_np(ctx, name, ctx.shape_of(name) if name in ctx.shapes else None)
        else:
            continue
        run_feeds[name] = val
        if isinstance(val, np.ndarray):
            sig_parts.append((name, val.dtype.str, val.shape))
        else:
            sig_parts.append((name, type(val).__name__, ()))
        outer_vals.append((name, val))

    cache_key = (gp_id, tuple(sig_parts))
    sub_sess = cache.get(cache_key)
    if sub_sess is None:
        from onnx import helper, TensorProto
        from taichi_vision.neural import load

        new_inputs = list(graph_proto.input)
        for name, val in outer_vals:
            if isinstance(val, np.ndarray):
                et = helper.np_dtype_to_tensor_dtype(val.dtype) if val.dtype != np.bool_ else TensorProto.BOOL
                new_inputs.append(helper.make_tensor_value_info(name, et, list(val.shape)))
            else:
                new_inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]))

        g = helper.make_graph(
            list(graph_proto.node),
            graph_proto.name or "sub",
            new_inputs,
            list(graph_proto.output),
            list(graph_proto.initializer),
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
        m.ir_version = 10
        sub_sess = load(m.SerializeToString(), backend="cpu")
        cache[cache_key] = sub_sess
    safe_feeds = {
        k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
        for k, v in run_feeds.items()
    }
    return [np.array(r, copy=True) for r in sub_sess.run(None, safe_feeds)]


def _lower_seq_empty(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    _get_objects(ctx)[node.output] = []


def _lower_seq_construct(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    _get_objects(ctx)[node.output] = [_read_obj_or_np(ctx, n) for n in node.inputs]


def _lower_seq_length(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    seq = _get_objects(ctx)[node.inputs[0]]
    _write_np(ctx, node.output, np.asarray(len(seq), dtype=np.int64), I64)


def _lower_seq_at(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    seq = _get_objects(ctx)[node.inputs[0]]
    pos = int(np.asarray(_read_obj_or_np(ctx, node.inputs[1])).ravel()[0])
    val = np.asarray(seq[pos])
    _write_np(ctx, node.output, val, ctx.session.plan.dtypes[node.output])


def _lower_seq_insert(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    seq = list(_get_objects(ctx)[node.inputs[0]])
    val = _read_obj_or_np(ctx, node.inputs[1])
    if len(node.inputs) > 2 and node.inputs[2]:
        pos = int(np.asarray(_read_obj_or_np(ctx, node.inputs[2])).ravel()[0])
        if pos < 0:
            pos += len(seq)
        seq.insert(pos, val)
    else:
        seq.append(val)
    _get_objects(ctx)[node.output] = seq


def _lower_seq_erase(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    seq = list(_get_objects(ctx)[node.inputs[0]])
    if len(node.inputs) > 1 and node.inputs[1]:
        pos = int(np.asarray(_read_obj_or_np(ctx, node.inputs[1])).ravel()[0])
        seq.pop(pos)
    else:
        seq.pop()
    _get_objects(ctx)[node.output] = seq


def _lower_concat_from_seq(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    seq = [np.asarray(t) for t in _get_objects(ctx)[node.inputs[0]]]
    axis = int(node.attrs["axis"])
    new_axis = int(node.attrs.get("new_axis", 0))
    if new_axis:
        res = np.stack(seq, axis=axis)
    else:
        res = np.concatenate(seq, axis=axis)
    _write_np(ctx, node.output, res, ctx.session.plan.dtypes[node.output])


def _lower_split_to_seq(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    x = _read_np(ctx, node.inputs[0], ctx.shape_of(node.inputs[0]))
    axis = normalize_axis(int(node.attrs.get("axis", 0)), x.ndim)
    keepdims = int(node.attrs.get("keepdims", 1))
    if len(node.inputs) > 1 and node.inputs[1] and ctx.const_arg(node, 1) is not None:
        sp = np.asarray(ctx.const_arg(node, 1)).ravel()
        if sp.size == 1:
            size = int(sp[0])
            parts = [np.take(x, range(i, min(i + size, x.shape[axis])), axis=axis)
                     for i in range(0, x.shape[axis], size)]
        else:
            idxs = np.cumsum(sp[:-1]).astype(np.int64)
            parts = np.split(x, idxs, axis=axis)
    else:
        parts = np.split(x, x.shape[axis], axis=axis)
        if not keepdims:
            parts = [np.squeeze(p, axis=axis) for p in parts]
    _get_objects(ctx)[node.output] = [np.ascontiguousarray(p) for p in parts]


def _lower_seq_map(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    body = node.attrs["body"]
    seq = _get_objects(ctx)[node.inputs[0]]
    extra = [_read_obj_or_np(ctx, n) for n in node.inputs[1:]]
    out_lists = [[] for _ in node.outputs]
    for idx in range(len(seq)):
        feeds = {body.input[0].name: np.asarray(seq[idx])}
        for k, ev in enumerate(extra):
            feeds[body.input[1 + k].name] = np.asarray(ev[idx] if isinstance(ev, list) else ev)
        res = _eval_subgraph(body, ctx, feeds)
        for o_i, rv in enumerate(res):
            out_lists[o_i].append(np.asarray(rv))
    objs = _get_objects(ctx)
    for o_name, lst in zip(node.outputs, out_lists):
        objs[o_name] = lst


def _lower_optional(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    objs = _get_objects(ctx)
    if node.inputs and node.inputs[0]:
        objs[node.output] = _read_obj_or_np(ctx, node.inputs[0])
    else:
        objs[node.output] = None


def _lower_optional_has_element(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    if not node.inputs or not node.inputs[0]:
        has = False
    else:
        has = _get_objects(ctx).get(node.inputs[0], _read_obj_or_np(ctx, node.inputs[0])) is not None
    _write_np(ctx, node.output, np.asarray(int(has), dtype=np.int32), I32)


def _lower_optional_get_element(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    val = _get_objects(ctx)[node.inputs[0]]
    if val is None:
        raise UnsupportedStepError("OptionalGetElement called on empty optional")
    if isinstance(val, np.ndarray):
        _write_np(ctx, node.output, val, ctx.session.plan.dtypes[node.output])
    else:
        _get_objects(ctx)[node.output] = val


def _lower_if(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    cond = bool(np.asarray(_read_obj_or_np(ctx, node.inputs[0])).ravel()[0])
    branch = node.attrs["then_branch"] if cond else node.attrs["else_branch"]
    res = _eval_subgraph(branch, ctx, {})
    objs = _get_objects(ctx)
    for o_name, rv in zip(node.outputs, res):
        if isinstance(rv, np.ndarray):
            _write_np(ctx, o_name, rv, ctx.session.plan.dtypes[o_name])
        else:
            objs[o_name] = rv


def _lower_loop(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    body = node.attrs["body"]
    trip_count = int(np.asarray(_read_obj_or_np(ctx, node.inputs[0])).ravel()[0]) if node.inputs[0] else 10**9
    cond = bool(np.asarray(_read_obj_or_np(ctx, node.inputs[1])).ravel()[0]) if node.inputs[1] else True
    v_deps = [_read_obj_or_np(ctx, n) for n in node.inputs[2:]]
    num_dep = len(v_deps)
    num_scan = len(node.outputs) - num_dep
    # Native Rust fast path for `Add(acc, const)` + `Identity(cond)` loop bodies.
    tp = _wave3_rust()
    if (tp is not None and cond and num_dep == 1 and num_scan == 0
            and len(body.node) == 2 and isinstance(v_deps[0], np.ndarray)
            and v_deps[0].dtype == np.float32):
        add_n = next((n for n in body.node if n.op_type == "Add"), None)
        id_n = next((n for n in body.node if n.op_type == "Identity"), None)
        if add_n is not None and id_n is not None and body.input[2].name in add_n.input:
            other_name = add_n.input[1] if add_n.input[0] == body.input[2].name else add_n.input[0]
            init_map = {init.name: init for init in body.initializer}
            if other_name in init_map:
                from onnx import numpy_helper
                c_arr = np.asarray(numpy_helper.to_array(init_map[other_name]), dtype=np.float32).ravel()
                if c_arr.size == 1:
                    out_np = np.empty_like(v_deps[0])
                    tp.loop_add_const_f32(_addr(out_np), _addr(v_deps[0]), v_deps[0].size, max(0, trip_count), float(c_arr[0]))
                    _write_np(ctx, node.outputs[0], out_np, ctx.session.plan.dtypes[node.outputs[0]])
                    return
    scans = [[] for _ in range(num_scan)]
    dep_is_scalar = [
        bool(body.input[2 + k].type.HasField("tensor_type")
             and len(body.input[2 + k].type.tensor_type.shape.dim) == 0)
        for k in range(num_dep)
    ]
    i = 0
    while i < trip_count and cond:
        feeds = {
            body.input[0].name: np.asarray(i, dtype=np.int64),
            body.input[1].name: np.asarray(cond, dtype=np.bool_),
        }
        for k, val in enumerate(v_deps):
            if dep_is_scalar[k] and isinstance(val, np.ndarray) and val.size == 1:
                feeds[body.input[2 + k].name] = np.asarray(val).reshape(())
            else:
                feeds[body.input[2 + k].name] = val
        res = _eval_subgraph(body, ctx, feeds)
        cond = bool(np.asarray(res[0]).ravel()[0])
        v_deps = list(res[1:1 + num_dep])
        for s_i in range(num_scan):
            scans[s_i].append(np.asarray(res[1 + num_dep + s_i]))
        i += 1
    for k, val in enumerate(v_deps):
        o_name = node.outputs[k]
        if isinstance(val, np.ndarray):
            _write_np(ctx, o_name, val, ctx.session.plan.dtypes[o_name])
        else:
            _get_objects(ctx)[o_name] = val
    for s_i in range(num_scan):
        o_name = node.outputs[num_dep + s_i]
        arr = np.stack(scans[s_i], axis=0) if scans[s_i] else np.zeros((0,), dtype=np.float32)
        _write_np(ctx, o_name, arr, ctx.session.plan.dtypes[o_name])


def _lower_scan(node: GraphNode, ctx: _Ctx) -> None:
    _require_cpu_host(ctx, node.op)
    body = node.attrs["body"]
    num_scan_in = int(node.attrs["num_scan_inputs"])
    num_state = len(node.inputs) - num_scan_in
    states = [_read_np(ctx, n, ctx.shape_of(n)) for n in node.inputs[:num_state]]
    scan_ins = [_read_np(ctx, n, ctx.shape_of(n)) for n in node.inputs[num_state:]]
    num_scan_out = len(node.outputs) - num_state
    seq_len = scan_ins[0].shape[0]
    tp = _wave3_rust()
    if (tp is not None and num_state == 1 and num_scan_in == 1 and num_scan_out == 1
            and len(body.node) == 2 and states[0].dtype == np.float32 and scan_ins[0].dtype == np.float32):
        add_n = next((n for n in body.node if n.op_type == "Add"), None)
        id_n = next((n for n in body.node if n.op_type == "Identity"), None)
        if (add_n is not None and id_n is not None
                and set(add_n.input) == {body.input[0].name, body.input[1].name}
                and body.output[0].name == add_n.output[0]
                and body.output[1].name == id_n.output[0]
                and id_n.input[0] == add_n.output[0]):
            st_out = np.empty_like(states[0])
            y_out = np.empty_like(scan_ins[0])
            tp.scan_cumsum_f32(_addr(st_out), _addr(y_out), _addr(states[0]), _addr(scan_ins[0]), seq_len, states[0].size)
            _write_np(ctx, node.outputs[0], st_out, ctx.session.plan.dtypes[node.outputs[0]])
            _write_np(ctx, node.outputs[1], y_out, ctx.session.plan.dtypes[node.outputs[1]])
            return
    scan_outs = [[] for _ in range(num_scan_out)]
    for t in range(seq_len):
        feeds = {}
        for k, st in enumerate(states):
            feeds[body.input[k].name] = st
        for k, si in enumerate(scan_ins):
            feeds[body.input[num_state + k].name] = si[t]
        res = _eval_subgraph(body, ctx, feeds)
        states = [np.asarray(r) for r in res[:num_state]]
        for k in range(num_scan_out):
            scan_outs[k].append(np.asarray(res[num_state + k]))
    for k, st in enumerate(states):
        _write_np(ctx, node.outputs[k], st, ctx.session.plan.dtypes[node.outputs[k]])
    for k in range(num_scan_out):
        o_name = node.outputs[num_state + k]
        _write_np(ctx, o_name, np.stack(scan_outs[k], axis=0), ctx.session.plan.dtypes[o_name])


LOWER: Dict[str, Any] = {
    "Relu": _lower_unary, "Sigmoid": _lower_unary, "Tanh": _lower_unary,
    "Gelu": _lower_unary, "Softplus": _lower_unary, "Abs": _lower_unary,
    "Sqrt": _lower_unary, "Neg": _lower_unary, "Erf": _lower_unary,
    "Exp": _lower_unary, "Log": _lower_unary, "Floor": _lower_unary,
    "Ceil": _lower_unary, "Sin": _lower_unary, "Cos": _lower_unary,
    "Reciprocal": _lower_unary, "Sign": _lower_unary, "LeakyRelu": _lower_unary,
    "Acos": _lower_unary, "Asin": _lower_unary, "Atan": _lower_unary,
    "Asinh": _lower_unary, "Acosh": _lower_unary, "Atanh": _lower_unary,
    "Sinh": _lower_unary, "Cosh": _lower_unary, "Tan": _lower_unary,
    "Round": _lower_unary, "Elu": _lower_unary, "Celu": _lower_unary,
    "Selu": _lower_unary, "Mish": _lower_unary, "HardSigmoid": _lower_unary,
    "HardSwish": _lower_unary, "Softsign": _lower_unary,
    "ThresholdedRelu": _lower_unary, "Swish": _lower_unary, "Shrink": _lower_unary,
    "Clip": _lower_unary, "PRelu": _lower_prelu,
    "Add": _lower_binary, "Sub": _lower_binary, "Mul": _lower_binary,
    "Div": _lower_binary, "Pow": _lower_binary, "Max": _lower_binary,
    "Min": _lower_binary, "Mod": _lower_binary, "Less": _lower_binary,
    "Greater": _lower_binary, "Equal": _lower_binary, "And": _lower_binary,
    "LessOrEqual": _lower_binary, "GreaterOrEqual": _lower_binary,
        "Or": _lower_logical, "Xor": _lower_logical, "Not": _lower_logical,
        "Sum": _lower_sum,
        "Mean": _lower_mean,
        "Where": _lower_where,
    "BitwiseAnd": _lower_bitwise, "BitwiseOr": _lower_bitwise,
    "BitwiseXor": _lower_bitwise, "BitwiseNot": _lower_bitwise_not,
    "BitShift": _lower_bitshift,
    "Atan2": _lower_atan2,
    "IsNaN": _lower_isnan, "IsInf": _lower_isinf, "IsInfinity": _lower_isinf,
    "IsFinite": _lower_isfinite,
    "Dropout": _lower_dropout,
    "Upsample": _lower_upsample,
    "Scatter": _lower_scatter_elements,
    "ScatterElements": _lower_scatter_elements,
    "ArgMin": _lower_argmin,
    "GlobalMaxPool": _lower_global_max_pool,
    "GlobalLpPool": _lower_global_lp_pool,
    "LpPool": _lower_lp_pool,
    "LpNormalization": _lower_lp_norm,
    "GroupNormalization": _lower_group_norm,
    "MeanVarianceNormalization": _lower_mvn,
    "LRN": _lower_lrn,
    "ReduceLogSum": _lower_reduce_log_sum,
    "ReduceLogSumExp": _lower_reduce_log_sum_exp,
    "CenterCropPad": _lower_center_crop_pad,
    "ReverseSequence": _lower_reverse_sequence,
    "CumSum": _lower_cumsum,
    "Einsum": _lower_einsum,
    "AffineGrid": _lower_affine_grid,
    "MaxUnpool": _lower_max_unpool,
    "MaxRoiPool": _lower_max_roi_pool,
    "RoiAlign": _lower_roi_align,
    "DeformConv": _lower_deform_conv,
    "Col2Im": _lower_col2im,
    "NonMaxSuppression": _lower_nms,
    "Unique": _lower_unique,
    "Det": _lower_det,
    "NegativeLogLikelihoodLoss": _lower_nll_loss,
    "SoftmaxCrossEntropyLoss": _lower_softmax_ce_loss,
    "Bernoulli": _lower_bernoulli,
    "RandomNormal": _lower_random_normal,
    "RandomNormalLike": _lower_random_normal,
    "RandomUniform": _lower_random_uniform,
    "RandomUniformLike": _lower_random_uniform,
    "Multinomial": _lower_multinomial,
    "BlackmanWindow": _lower_window,
    "HammingWindow": _lower_window,
    "HannWindow": _lower_window,
    "MelWeightMatrix": _lower_mel_weight_matrix,
    "DFT": _lower_dft,
    "STFT": _lower_stft,
    "RNN": _lower_rnn,
    "GRU": _lower_gru,
    "LSTM": _lower_lstm,
    "QuantizeLinear": _lower_quantize_linear,
    "DequantizeLinear": _lower_dequantize_linear,
    "DynamicQuantizeLinear": _lower_dynamic_quantize_linear,
    "ConvInteger": _lower_conv_integer,
    "MatMulInteger": _lower_matmul_integer,
    "QLinearConv": _lower_qlinear_conv,
    "QLinearMatMul": _lower_qlinear_matmul,
    "SequenceEmpty": _lower_seq_empty,
    "SequenceConstruct": _lower_seq_construct,
    "SequenceLength": _lower_seq_length,
    "SequenceAt": _lower_seq_at,
    "SequenceInsert": _lower_seq_insert,
    "SequenceErase": _lower_seq_erase,
    "SequenceMap": _lower_seq_map,
    "ConcatFromSequence": _lower_concat_from_seq,
    "SplitToSequence": _lower_split_to_seq,
    "Optional": _lower_optional,
    "OptionalGetElement": _lower_optional_get_element,
    "OptionalHasElement": _lower_optional_has_element,
    "If": _lower_if,
    "Loop": _lower_loop,
    "Scan": _lower_scan,
    "Trilu": _lower_trilu,
    "CastLike": _lower_cast_like,
    "Conv": _lower_conv, "FusedConv": _lower_conv, "DmlFusedConv": _lower_conv,
    "ConvTranspose": _lower_conv_transpose,
    "MatMul": _lower_matmul, "FusedMatMul": _lower_matmul, "Gemm": _lower_gemm,
    "ReduceMean": _lower_reduce, "ReduceSum": _lower_reduce,
    "ReduceMax": _lower_reduce, "ReduceMin": _lower_reduce,
    "ReduceL2": _lower_reduce, "ArgMax": _lower_reduce,
    "ReduceProd": _lower_reduce, "ReduceL1": _lower_reduce,
    "ReduceSumSquare": _lower_reduce, "Hardmax": _lower_hardmax,
    "InstanceNormalization": _lower_norm, "LayerNormalization": _lower_norm,
    "BatchNormalization": _lower_norm, "Softmax": _lower_norm, "LogSoftmax": _lower_norm,
    "Gather": _lower_gather, "GatherElements": _lower_gather,
    "Concat": _lower_concat, "Split": _lower_split, "Slice": _lower_slice,
    "Pad": _lower_pad, "Transpose": _lower_transpose, "Expand": _lower_expand,
    "ReorderInput": _lower_reorder, "ReorderOutput": _lower_reorder,
    "Tile": _lower_tile, "SpaceToDepth": _lower_space_to_depth,
    "DepthToSpace": _lower_space_to_depth,
    "AveragePool": _lower_pool, "MaxPool": _lower_pool,
    "GlobalAveragePool": _lower_pool, "Resize": _lower_resize,
    "TopK": _lower_topk, "NonZero": _lower_nonzero,
    "MultiHeadAttention": _lower_attention, "ConstantOfShape": _lower_fill,
    "Range": _lower_range, "Cast": _lower_cast,
    "GridSample": _lower_grid_sample,
    "ScatterND": _lower_scatter_nd,
    "EyeLike": _lower_eye_like,
    "GatherND": _lower_gather_nd,
    "Compress": _lower_compress,
    "OneHot": _lower_onehot,
}


def _check_backend_dtype_support(plan: Plan, backend: str) -> None:
    """Reject runtime tensor dtypes omitted from a backend-qualified pool."""
    if backend != "vulkan":
        return
    device_i64 = sorted(
        name for name, dtype in plan.dtypes.items()
        if dtype == I64 and name not in plan.constants and name not in plan.host_int_values
    )
    if device_i64:
        raise UnsupportedONNXOperatorError(
            "Vulkan neural pool does not support dynamic INT64 tensors in this "
            f"profile; values={device_i64[:8]}. Use a backend with INT64 kernels "
            "or a model profile that keeps INT64 values in host shape metadata."
        )


def _read_pool_graph_names(tcm_path: Path, backend: str = "cpu") -> set:
    """Read the graph manifest so optional fusions never call a missing graph.

    Two artifact formats reach this point. A legacy artifact is a ZIP whose
    ``__content__`` entry carries the ``cgraph:`` lines; a v3 artifact is not a
    ZIP at all, so its graph names come from the loader's own manifest.
    """
    import zipfile

    try:
        with zipfile.ZipFile(tcm_path) as archive:
            content = archive.read("__content__").decode("utf-8", errors="replace")
    except (zipfile.BadZipFile, ValueError):
        return _read_v3_graph_names(tcm_path, backend)
    except (OSError, KeyError) as exc:
        raise UnsupportedONNXOperatorError(
            f"cannot read universal pool graph manifest from {tcm_path}: {exc}"
        ) from exc
    return {
        line.split(":", 1)[1].strip()
        for line in content.splitlines()
        if line.startswith("cgraph:")
    }


def _read_v3_graph_names(tcm_path: Path, backend: str = "cpu") -> set:
    """Read a v3 artifact's graph names through the loader, without a device."""
    import taichi as ti

    try:
        # `arch=` is mandatory for anything but cpu: the loader checks the arch tag
        # baked into the module and refuses a mismatch ("module targets arch tag 3,
        # this runtime is 0"), so a CUDA pool looked absent even though it was installed.
        loaded = ti.taichi_python.load_tcm(str(tcm_path), arch=backend, prewarm=False)
        names = loaded.graph_names() if hasattr(loaded, "graph_names") else ()
        return {str(name) for name in names}
    except Exception as exc:  # noqa: BLE001 - the message names the artifact
        raise UnsupportedONNXOperatorError(
            f"cannot read universal pool graph manifest from {tcm_path}: {exc}"
        ) from exc


def _taichi_version_str(version) -> str:
    """Format ``ti.__version__`` whether it is a string or a tuple."""
    if isinstance(version, str):
        return version
    return ".".join(str(part) for part in version)


def _validate_candidate_manifest_v2(
    candidate: dict,
    pool_path: Path,
    backend: str = "cpu",
) -> bool:
    """Validate source-qualified candidate compiler policy and target provenance."""
    try:
        import taichi as ti

        from .static_graph import (
            _configured_runtime_abi,
            _kernel_source_fingerprint,
            _sha256_file,
            _target_identity,
        )

        resolved_backend = str(backend).lower()
        return (
            candidate.get("schema_version") == 2
            and str(candidate.get("backend", "")).lower() == resolved_backend
            and candidate.get("runtime_abi") == _configured_runtime_abi()
            and candidate.get("target_identity") == _target_identity(resolved_backend)
            and candidate.get("taichi_version") == _taichi_version_str(ti.__version__)
            and candidate.get("kernel_sources_sha256") == _kernel_source_fingerprint()
            and candidate.get("tcm_sha256") == _sha256_file(pool_path)
            and candidate.get("compile_options") == {"fast_math": False}
        )
    except (OSError, TypeError, ValueError, ImportError):
        return False


class UniversalInferenceSession:
    """Drop-in ONNX inference session backed by the universal kernel pool.

    The constructor mirrors the archived universal runtime so existing callers
    keep working unchanged: ``model_path_or_bytes``, ``backend``, ``providers``,
    ``model_name``, ``weights_source`` and ``input_shapes``.
    """

    def __init__(
        self,
        model_path_or_bytes: Union[str, Path, bytes],
        backend: str = "auto",
        providers: Optional[Sequence[str]] = None,
        model_name: Optional[str] = None,
        weights_source: Optional[Union[str, Path, bytes, dict]] = None,
        input_shapes: Optional[Dict[str, Sequence[int]]] = None,
        pool_dir: Optional[Union[str, Path]] = None,
        ring_slots: int = 2,
        use_buffer_session: bool = True,
        use_rust_conv: bool = True,
        use_rust_native: bool = True,
    ):
        from taichi.aot_engine import (
            AOTEngine,
            engine as global_engine,
            get_backend_name,
        )

        if providers:
            backend = _resolve_provider_backend(providers, fallback=backend)
        resolved = str(backend).strip().lower()
        if resolved in ("auto", "default", ""):
            resolved = str(get_backend_name()).lower()
        self.backend = resolved
        self.model_name = model_name
        self.weights_source = weights_source
        self.input_shapes = dict(input_shapes) if input_shapes else None
        self.ring_slots = max(1, int(ring_slots))
        self.use_buffer_session = bool(use_buffer_session)
        #: Route admitted Conv shapes through the Rust im2col+GEMM path.
        self.use_rust_conv = bool(use_rust_conv)
        #: Route admitted elementwise ops through the Rust `unary_f32`/`binary_f32`.
        self.use_rust_native = bool(use_rust_native)
        self._rust_conv_ready: Optional[bool] = None
        self._rust_conv_used = False
        #: Native elementwise path state (`unary_f32` / `binary_f32`).
        self._rust_native_ok: Optional[bool] = None
        self._rust_unary_used = False
        self._rust_binary_used = False

        current = str(global_engine.arch).lower()
        if current != self.backend:
            os.environ["AOT_ARCH"] = self.backend
            self.engine = AOTEngine(arch=self.backend)
        else:
            self.engine = global_engine._live() if hasattr(global_engine, "_live") else global_engine

        if isinstance(model_path_or_bytes, (str, Path)):
            path = Path(model_path_or_bytes).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Model not found: {path}")
            model_bytes = path.read_bytes()
        else:
            model_bytes = bytes(model_path_or_bytes)

        if self.input_shapes:
            from .compat import prepare_static_model

            model_bytes = prepare_static_model(model_bytes, self.input_shapes)
        self.model_bytes = model_bytes
        self.plan = Plan.from_model_bytes(model_bytes)
        _check_backend_dtype_support(self.plan, self.backend)

        base = Path(pool_dir) if pool_dir is not None else None
        pool_path = _find_pool_tcm(self.backend, base)
        if pool_path is None:
            raise FileNotFoundError(
                f"universal pool TCM for backend '{self.backend}' not found under "
                f"{base or os.environ.get('PIXEL_REFINE_NEURAL_POOL_DIR') or DEFAULT_POOL_DIR}; "
                "stage the C++ pipeline artifact as universal/<backend>/neural_<backend>.tcm "
                "and verify its cgraph manifest against kernels.KERNEL_NAMES"
            )
        self.pool_path = pool_path
        self.pool_graph_names = _read_pool_graph_names(pool_path, self.backend)
        self.int64_candidate = False
        marker = pool_path.parent / "candidate_manifest.json"
        if marker.is_file():
            try:
                import json

                candidate = json.loads(marker.read_text(encoding="utf-8"))
                required = set(candidate.get("graphs", ()))
                if candidate.get("kind") in {
                    "neural_universal_int64_cpu_candidate_v17",
                    "neural_universal_int64_cpu_candidate_v18",
                    "neural_universal_int64_cuda_candidate_v18",
                    "neural_universal_int64_vulkan_candidate_v18",
                }:
                    self.int64_candidate = (
                        _validate_candidate_manifest_v2(candidate, pool_path, self.backend)
                        and bool(required)
                        and required.issubset(self.pool_graph_names)
                    )
                else:
                    self.int64_candidate = (
                        self.backend == "cpu"
                        and candidate.get("kind") in {
                        "neural_universal_int64_cpu_candidate_v1",
                        "neural_universal_int64_cpu_candidate_v2",
                        "neural_universal_int64_cpu_candidate_v3",
                        "neural_universal_int64_cpu_candidate_v4",
                        "neural_universal_int64_cpu_candidate_v5",
                        "neural_universal_int64_cpu_candidate_v6",
                        "neural_universal_int64_cpu_candidate_v7",
                        "neural_universal_int64_cpu_candidate_v8",
                        "neural_universal_int64_cpu_candidate_v9",
                        "neural_universal_int64_cpu_candidate_v10",
                        "neural_universal_int64_cpu_candidate_v11",
                        "neural_universal_int64_cpu_candidate_v12",
                        "neural_universal_int64_cpu_candidate_v13",
                        "neural_universal_int64_cpu_candidate_v14",
                        "neural_universal_int64_cpu_candidate_v15",
                        }
                        and bool(required)
                        and required.issubset(self.pool_graph_names)
                    )
            except (OSError, ValueError, TypeError):
                self.int64_candidate = False
        # Archived spelling of the loaded pool artifact.
        self.tcm_path = pool_path
        self.module = self.engine.load(str(pool_path))
        self.dummy = self.engine.allocate((1,), dtype=np.float32, is_vector=False)
        self._live: List[Any] = []
        self._run_buffer_cache: Dict[Tuple[str, Shape, str], Any] = {}
        #: Session-lifetime device copies of graph constants (uploaded once).
        self._constant_cache: Dict[Tuple[str, Shape, str], Any] = {}
        #: Last host bytes written per upload key (skips redundant writes).
        self._upload_snapshot: Dict[Tuple[str, Shape, str], np.ndarray] = {}
        self._run_signature: Optional[Tuple[Any, ...]] = None
        self._run_needs_sync = False
        self._nz: Dict[str, Tuple[Any, int]] = {}
        #: Buffers currently owned by the session, keyed by tensor name.
        self.buffers: Dict[str, Any] = {}
        #: Tagged scratch/ring ownership for this session. Steady-state runs
        #: already reuse cached slots, so the session adds cross-signature reuse,
        #: ring slots for borrowed outputs, and one auditable owner for cleanup.
        self.buffer_session = self._open_buffer_session()
        #: Names whose buffers must survive a run (inputs, borrowed outputs).
        self._kept_buffers: set = set()
        #: Slots handed back by `release_dead`, keyed by (element count, dtype). An arena:
        #: the next tensor of the same size takes one of these instead of allocating, which
        #: is what keeps peak working set flat across a run.
        self._free_slots: Dict[Tuple[tuple, str], list] = {}
        self._free_slot_bytes = 0
        #: `plan.last_use` inverted to `{last consumer index: [names]}`, built on first use.
        self._last_use_index: Optional[Dict[int, List[str]]] = None

    # ------------------------------------------------------------- helpers

    def _open_buffer_session(self):
        """Create the tagged scratch/ring owner for this session.

        ``BufferSession`` is the venv's native ownership facade. It is optional:
        when the installed ``taichi`` build does not expose it, the session keeps
        its previous engine-only allocation path and reports that fact.
        """
        if not self.use_buffer_session:
            self.buffer_session_available = False
            return None
        try:
            from taichi.buffer_session import BufferSession
        except ImportError:
            self.buffer_session_available = False
            return None
        session = BufferSession(
            engine=self.engine, sync_on_exit=False,
            tag=f"neural_universal_{self.backend}", ring_slots=self.ring_slots,
        )
        self.buffer_session_available = True
        return session

    def _sync_if_device(self) -> None:
        """Synchronize the engine only when a device-backed bridge is already open.

        ``GraphEngine.sync()`` reads ``self.handle``, whose getter *opens* the legacy
        C++ bridge (``native_bridge.init_engine``) as a side effect. On the v3 CPU
        path that is destructive rather than harmless: once the bridge exists,
        ``allocate()`` hands out handle-backed buffers instead of host arrays, and a
        later graph call then runs on stale bytes. Measured on LightGlue CPU: the
        first ``Gemm`` after the int64 ``Mod`` status check segfaulted with an
        access violation because its inputs had become device buffers.
        """
        if not self._bridge_closed():
            self.engine.sync()

    def _bridge_closed(self) -> bool:
        """Whether the legacy C++ bridge has not been opened for this engine.

        The v3 path runs graphs against host NumPy arrays and never needs it. Keeping
        it closed is what keeps every allocation host-backed, which is the condition
        the Rust native kernels rely on (they take raw host pointers).
        """
        engine = getattr(self, "engine", None)
        return getattr(engine, "_bridge_handle", None) is None

    @staticmethod
    def _seed_host_cache(buffer, shape: Shape, np_dtype) -> None:
        """Give a fresh buffer a host array so the first graph call need not read it back.

        The v3 dispatch path executes graphs **in place against the buffer's host
        array**. When that array does not exist yet it calls ``_readback()`` first,
        which copies the whole device buffer to the host — for a freshly allocated
        scratch slot that copy is pure waste, and it happened once per produced
        tensor (385 device reads per run of a 256px model). Seeding zeros costs a
        memset and removes the read entirely. Buffers that arrive with a host
        array already (ring slots, cached slots) are left untouched.
        """
        if getattr(buffer, "_host_cache", None) is not None:
            return
        try:
            flat = (max(1, product(shape)),)
            buffer._host_cache = np.zeros(flat, dtype=np_dtype)
            buffer._rust_written = False
        except (AttributeError, TypeError):
            # Not a GraphBuffer (another bridge flavour); nothing to seed.
            pass

    def acquire_slot(self, name: str, shape: Shape, dtype: str):
        """Allocate a slot owned by the buffer session.

        Allocation deliberately goes through ``engine.allocate`` — the same call
        the runtime used before — and the session then *adopts* the buffer. That
        keeps memory placement and host accessibility byte-identical to the
        measured baseline while giving the session one owner for lifecycle.
        """
        np_dtype = NUMPY_DTYPE[dtype]
        flat_shape = (max(1, product(shape)),)
        buffer = self.engine.allocate(flat_shape, dtype=np_dtype, is_vector=False)
        self._seed_host_cache(buffer, flat_shape, np_dtype)
        if self.buffer_session is not None:
            try:
                self.buffer_session.own(buffer)
            except Exception:
                pass
        return buffer

    def acquire_output_slot(self, name: str, shape: Shape, dtype: str):
        """Allocate an output that may outlive the call (borrowed output).

        The borrowed-output contract is *device* residency: a caller that asks for
        ``borrowed_outputs=True`` gets a buffer with a real handle and reads it back
        itself. That is the one place the legacy bridge is genuinely required, so it
        is opened here explicitly rather than as a side effect of an unrelated sync.
        """
        np_dtype = NUMPY_DTYPE[dtype]
        flat_shape = (max(1, product(shape)),)
        if self.buffer_session is not None:
            if self._bridge_closed():
                # Opening the bridge is what makes `view` return a device-backed
                # handle; every other slot in this session stays host-backed.
                self.engine.sync()
            buffer = self.buffer_session.view(
                flat_shape, dtype=np_dtype, tag=f"output::{name}"
            )
        else:
            buffer = self.engine.allocate(flat_shape, dtype=np_dtype, is_vector=False)
        self._seed_host_cache(buffer, flat_shape, np_dtype)
        return buffer

    def download(self, name: str, buffer):
        """Host readback into the session's host scratch slot."""
        if self.buffer_session is not None:
            host = self.buffer_session.acquire_host(
                buffer.shape, dtype=buffer.dtype, tag=f"host::{name}"
            )
            native_read = getattr(buffer, "to_numpy", None)
            if native_read is not None:
                return native_read(out=host)
        return buffer.to_numpy()

    #: Host snapshots of what was last written per upload key. Comparing against
    #: them lets an unchanged tensor skip the write entirely, which also keeps
    #: the bridge's ``_host_cache`` valid so the kernel call does not have to read
    #: the buffer back from the device first.
    _UPLOAD_SNAPSHOT_LIMIT = 1 << 20

    def upload(self, name: str, array: np.ndarray, readonly: bool = False):
        contiguous = np.ascontiguousarray(array)
        key = (name, tuple(contiguous.shape), np.dtype(contiguous.dtype).str)
        buf = self._run_buffer_cache.get(key)
        # A GPU-resident `DeviceArray` slot (the CUDA/Vulkan AOT path) has neither a bridge
        # `handle` nor a `_host_cache`, so the liveness test below called it dead and every
        # graph constant was re-copied to the device once per run (197 uploads per run of
        # rgb_denoise_v2_256, ~0.3 s of the wall). A read-only constant whose bytes still
        # match the snapshot is already resident: return it.
        if (
            readonly
            and buf is not None
            and getattr(buf, "_device_array", None) is not None
        ):
            snapshot = self._upload_snapshot.get(key)
            if (
                snapshot is not None
                and snapshot.shape == contiguous.shape
                and contiguous.nbytes <= self._UPLOAD_SNAPSHOT_LIMIT
                and np.array_equal(snapshot, contiguous)
            ):
                return buf
        live = buf is not None and (
            getattr(buf, "handle", None) is not None
            or getattr(buf, "_host_cache", None) is not None
        )
        if live:
            if readonly:
                snapshot = self._upload_snapshot.get(key)
                if (snapshot is not None
                        and snapshot.shape == contiguous.shape
                        and contiguous.nbytes <= self._UPLOAD_SNAPSHOT_LIMIT
                        and np.array_equal(snapshot, contiguous)):
                    # Byte-identical to what is already resident, and this tensor
                    # is read-only (host-evaluated metadata or a graph constant,
                    # never a graph output): skip the copy. Every write also drops
                    # the bridge's host array, forcing a full device readback
                    # before the next graph call touches the same buffer.
                    return buf
            if getattr(buf, "handle", None) is not None:
                self.engine.write_into(buf, contiguous, synchronize=False)
            elif self._bridge_closed() or getattr(buf, "_host_cache", None) is not None:
                # Host-backed slot on the v3 path: write the host array directly.
                # `buffer_session.upload_if_needed` funnels through
                # `AOTEngine.write_into`, whose `sync()` **opens** the legacy
                # bridge as a side effect; from then on every allocation is
                # device-backed and the Rust elementwise kernels lose their
                # zero-copy route (measured on LightGlue: run 1 at 10 s, run 2
                # at 16 s, because PRelu/TopK fell back to the pool kernels).
                host = getattr(buf, "_host_cache", None)
                if host is None or host.size < contiguous.size:
                    buf._host_cache = np.ascontiguousarray(
                        contiguous, dtype=buf.dtype
                    ).reshape(-1)
                    buf._rust_written = True
                else:
                    host[: contiguous.size] = contiguous
                    buf._rust_written = True
            elif self.buffer_session is not None:
                self.buffer_session.upload_if_needed(
                    contiguous, tag=f"upload::{name}"
                )
            else:
                self.engine.write_into(buf, contiguous, synchronize=False)
            if readonly:
                self._remember_upload(key, contiguous)
            return buf
        if self.buffer_session is not None and not self._bridge_closed():
            # Identity-cached upload: identical host data is not re-uploaded,
            # and mutating the same array updates the resident copy in place.
            #
            # Only when the legacy bridge is open: ``upload_if_needed`` is a
            # device-oriented path that funnels through ``AOTEngine.write_into``,
            # whose ``sync()`` opens the bridge as a side effect. Doing that while
            # the session is still running the v3 host path silently converts every
            # later allocation to a device-backed buffer, and each of those then
            # pays a full device->host readback per graph call. Measured on
            # rgb_denoise_v2_256: run 1 had 608 host buffers and 0 device buffers;
            # run 2 had 199 host / 409 device, and all 129 binary ops stopped
            # reaching the Rust ``binary_f32`` kernel because their output slots no
            # longer reported ``host_addressable``.
            buf, _cached = self.buffer_session.upload_if_needed(
                contiguous, tag=f"upload::{name}"
            )
        else:
            buf = self.engine.upload(contiguous, is_vector=False)
            if self.buffer_session is not None:
                try:
                    self.buffer_session.own(buf)
                except Exception:
                    pass
        self._run_buffer_cache[key] = buf
        self._live.append(buf)
        self._kept_buffers.add(name)
        if readonly:
            self._remember_upload(key, contiguous)
        return buf

    def _remember_upload(self, key, array: np.ndarray) -> None:
        if array.nbytes > self._UPLOAD_SNAPSHOT_LIMIT:
            self._upload_snapshot.pop(key, None)
            return
        self._upload_snapshot[key] = np.array(array, copy=True)

    def constant_buffer(self, name: str, array: np.ndarray):
        """Device copy of a graph constant, written at most once per session.

        Model constants never change while the session lives, yet every
        ``ctx.device()`` call for one used to re-run ``write_into`` — 199 host to
        device copies per run of a 256px denoiser, about 0.6s of pure overhead.
        The cache is keyed by name/shape/dtype and lives for the session.
        """
        contiguous = np.ascontiguousarray(array)
        key = (name, tuple(contiguous.shape), np.dtype(contiguous.dtype).str)
        buf = self._constant_cache.get(key)
        if buf is not None and (
            getattr(buf, "handle", None) is not None
            or getattr(buf, "_host_cache", None) is not None
            or getattr(buf, "_device_array", None) is not None
        ):
            return buf
        buf = self.upload(name, contiguous, readonly=True)
        self._constant_cache[key] = buf
        return buf

    def alloc_slot(self, name: str, shape: Shape, dtype: str, ctx: _Ctx, *, borrowed: bool = False):
        np_dtype = NUMPY_DTYPE[dtype]
        key = (name, (max(1, product(shape)),), np.dtype(np_dtype).str)
        buf = self._run_buffer_cache.get(key)
        # A borrowed output must be device-resident. A cached slot from an earlier
        # default run is host-backed, and reusing it would hand the caller a handle-less
        # buffer while the contract says "device buffer that stays valid until the next
        # run". So a borrowed request never accepts that cache entry.
        reusable = buf is not None and getattr(buf, "handle", None) is not None
        if not borrowed:
            reusable = buf is not None
        if not reusable and not borrowed:
            # Take from the reuse arena first: a slot released by `release_dead` under
            # the same (shape, dtype) is already allocated and its memory is paid for.
            pool = self._free_slots.get(
                (tuple(int(v) for v in shape), str(np.dtype(np_dtype))))
            if pool:
                buf = pool.pop()
                self._run_buffer_cache[key] = buf
                ctx.buffers[name] = buf
                ctx.shapes[name] = tuple(shape)
                return buf
        if not reusable:
            if borrowed:
                buf = self.acquire_output_slot(name, shape, dtype)
                self._kept_buffers.add(name)
            else:
                buf = self.acquire_slot(name, shape, dtype)
            self._run_buffer_cache[key] = buf
            self._live.append(buf)
        ctx.buffers[name] = buf
        ctx.shapes[name] = tuple(shape)
        return buf

    def record_nonzero(self, name: str, counter, rank: int) -> None:
        self._nz[name] = (counter, rank)

    def live_nonzero_counts(self) -> set:
        return set(self._nz)

    def nonzero_length(self, name: str) -> int:
        """Actual number of nonzeros written for `name` in the current run.

        The plan only knows the capacity (`rank x total`), so every downstream op that
        used the plan width inherited the padded extent and LightGlue's matcher emitted
        1024 rows instead of 971. Reading the counter is one small device read per
        consumer, and the value is already final because its producer has run.
        """
        counter, _rank = self._nz[name]
        self._sync_if_device()
        return int(np.asarray(counter.to_numpy()).ravel()[0])

    def _drop_conv_workspaces(self) -> None:
        """Release the cached im2col workspaces (see `_try_rust_conv`)."""
        workspaces = getattr(self, "_rust_conv_workspaces", None)
        if not workspaces:
            return
        self._rust_conv_workspaces = {}
        for workspace in workspaces.values():
            self._forget_slot(workspace)
        self._run_buffer_cache = {
            key: value for key, value in self._run_buffer_cache.items()
            if all(value is not workspace for workspace in workspaces.values())
        }

    def _drop_conv_workspace(self, workspace) -> None:
        """Release one cached im2col workspace (see `_try_rust_conv`)."""
        self._forget_slot(workspace)
        self._run_buffer_cache = {
            key: value for key, value in self._run_buffer_cache.items()
            if value is not workspace
        }

    def _forget_slot(self, buf) -> None:
        """Drop `buf` from the buffer session's owned set, then destroy it.

        `acquire_slot` registers every allocation with `buffer_session.own(...)`, but
        nothing ever unregistered one. The Rust session's `owned_count` therefore grew
        930 -> 1531 -> 2131 across three runs and the working set grew 2.7 -> 5.0 -> 7.3
        GB with it (ONNX Runtime: 1.04 GB flat). Releasing here keeps the count flat.
        """
        session = self.session.buffer_session if hasattr(self, "session") else self.buffer_session
        if session is not None:
            try:
                session.release_buffer(buf)
            except Exception:
                pass
        try:
            buf.destroy()
        except Exception:
            pass

    def _release_run_buffers(self, *, synchronize: bool = False) -> None:
        """Retire cached invocation buffers when the input signature changes."""
        if synchronize and self._run_signature is not None:
            self._sync_if_device()
        self._run_needs_sync = False
        previous = self._live
        self._live = []
        self.buffers = {}
        self._run_buffer_cache.clear()
        self._run_signature = None
        self._kept_buffers = set()
        session = getattr(self, "buffer_session", None)
        if session is not None:
            # The buffer session owns every slot it handed out; releasing them
            # through it keeps one owner and avoids double-free on destroy().
            try:
                session.release_all_except()
                return
            except Exception:
                pass
        for buffer in previous:
            try:
                buffer.destroy()
            except Exception:
                pass

    # ---------------------------------------------------------------- run

    def run(
        self,
        output_names: Optional[Sequence[str]] = None,
        input_feed: Optional[Dict[str, Any]] = None,
        borrowed_outputs: bool = False,
        step_limit: Optional[int] = None,
        step_callback: Optional[Any] = None,
    ) -> List[Any]:
        """Execute the model; Vulkan replays the whole graph in Rust when possible."""
        if (
            self.backend == "vulkan"
            and not borrowed_outputs
            and not step_limit
            and step_callback is None
        ):
            from .vk_exec import try_vulkan_exec_run

            handled, result = try_vulkan_exec_run(self, output_names, input_feed)
            if handled:
                return result
        if (
            self.backend == "cuda"
            and not borrowed_outputs
            and not step_limit
            and step_callback is None
        ):
            from .cuda_exec import try_cuda_exec_run

            handled, result = try_cuda_exec_run(self, output_names, input_feed)
            if handled:
                return result
        return self._run_python(
            output_names,
            input_feed,
            borrowed_outputs=borrowed_outputs,
            step_limit=step_limit,
            step_callback=step_callback,
        )

    def _run_python(
        self,
        output_names: Optional[Sequence[str]] = None,
        input_feed: Optional[Dict[str, Any]] = None,
                
        borrowed_outputs: bool = False,
        step_limit: Optional[int] = None,
        step_callback: Optional[Any] = None,
    ) -> List[Any]:
        """Execute the model.

        The signature matches the archived universal runtime so existing callers
        keep working: ``output_names``, ``input_feed``, ``_resident_output``,
        ``borrowed_outputs``, ``step_limit`` and ``step_callback``.

        ``borrowed_outputs`` returns device buffers that stay valid until the
        next call to :meth:`run`; ``step_limit`` stops after N graph steps and
        ``step_callback`` is invoked as ``callback(step_index, step)``.
        """
        plan = self.plan
        _resident_output = _resolve_output(input_feed)
        input_feed = dict(input_feed or {})
        if set(input_feed) != set(plan.input_names):
            alt = [f"input_{i}" for i in range(len(plan.input_names))]
            if set(input_feed) == set(alt):
                input_feed = {plan.input_names[i]: input_feed[alt[i]] for i in range(len(alt))}
            else:
                raise ValueError(
                    f"expected inputs {sorted(plan.input_names)}, got {sorted(input_feed)}"
                )

        requested = list(output_names) if output_names else list(plan.output_names)
        fusion_plan = build_fusion_plan(plan, set(requested), self.pool_graph_names)

        input_arrays: Dict[str, np.ndarray] = {}
        for name in plan.input_names:
            value = input_feed[name]
            if hasattr(value, "detach"):
                array = value.detach().cpu().numpy()
            elif hasattr(value, "to_numpy") and not isinstance(value, np.ndarray):
                array = value.to_numpy()
            else:
                array = np.asarray(value)
            if array.ndim != plan.input_ranks[name]:
                raise ValueError(
                    f"input {name} rank {array.ndim} != model rank {plan.input_ranks[name]}"
                )
            array = np.ascontiguousarray(array.astype(NUMPY_DTYPE[plan.dtypes[name]], copy=False))
            input_arrays[name] = array

        signature = tuple(
            (name, tuple(array.shape), np.dtype(array.dtype).str)
            for name, array in input_arrays.items()
        )
        if self._run_signature == signature:
            # The previous invocation may have returned borrowed output buffers.
            # Synchronize once, then safely overwrite/reuse buffers in this session.
            if self._run_needs_sync:
                self._sync_if_device()
                self._run_needs_sync = False
            self.buffers = {}
        else:
            self._release_run_buffers(synchronize=self._run_needs_sync)
            self._run_signature = signature

        ctx = _Ctx(self)
        ctx.feeds = input_arrays
        ctx.borrowed_outputs = bool(borrowed_outputs)
        if ctx.profile:
            # Wrap the pool module once so every `module.run` site is counted without
            # touching the 105 call sites. Direct `taichi_python.*` calls are counted
            # in the lowering helpers that already exist.
            _pool = ctx.module
            _ctx_ref = ctx
            class _CountingPool:
                def run(self, name, **kwargs):
                    _ctx_ref.pool_calls += 1
                    return _pool.run(name, **kwargs)
                def __getattr__(self, attr):
                    return getattr(_pool, attr)
            ctx.module = _CountingPool()
        ctx.conv_activation_fusions = fusion_plan.conv_activation
        ctx.fused_nodes = set(fusion_plan.conv_activation_skipped)
        self._nz.clear()
        for name, array in input_arrays.items():
            ctx.buffers[name] = self.upload(name, array.reshape(-1))
            ctx.shapes[name] = tuple(int(d) for d in array.shape)

        for step_index, node in enumerate(plan.nodes):
            if step_limit is not None and step_index >= step_limit:
                break
            if step_callback is not None:
                step_callback(step_index, node)
            if node.index in ctx.fused_nodes:
                continue
            if node.op == "Constant":
                continue
            if node.outputs[0] in plan.host_int_values:
                try:
                    host_value = np.asarray(_host_eval(node, ctx))
                except Exception as exc:  # noqa: BLE001
                    input_shapes = []
                    for name in node.inputs:
                        if not name:
                            input_shapes.append(None)
                        elif name in ctx.host:
                            input_shapes.append(tuple(ctx.host[name].shape))
                        elif name in plan.constants:
                            input_shapes.append(tuple(plan.constants[name].shape))
                        else:
                            input_shapes.append(ctx.shapes.get(name))
                    raise UnsupportedStepError(
                        f"host metadata node {node.index} {node.op} "
                        f"name={node.name!r} input_shapes={input_shapes}: {exc}"
                    ) from exc
                if node.output not in ctx.host:
                    ctx.host[node.output] = (
                        np.ascontiguousarray(host_value)
                        if host_value.ndim > 0
                        else host_value
                    )
                continue
            if node.index in plan.alias_nodes:
                source = plan.alias_nodes[node.index]
                alias_shape = _alias_target(node, ctx, ctx.shape_of(source))
                ctx.shapes[node.output] = alias_shape
                if ctx.borrowed_outputs and node.output in plan.output_names:
                    # A borrowed output must be a device buffer the caller can hold, so an
                    # aliased output cannot simply be the input tensor: a fresh device copy
                    # is materialised instead. On a default run the alias stays free.
                    target = ctx.alloc(node.output, alias_shape, plan.dtypes.get(node.output, F32))
                    ctx.module.run(
                        "nu_copy_i64_candidate" if plan.dtypes.get(node.output) == I64 else "nu_copy_f32",
                        x=ctx.device(source), y=target, n=product(alias_shape),
                    )
                else:
                    ctx.buffers[node.output] = ctx.device(source)
                continue
            dispatched = False
            for dispatch in fusion_plan.dispatches.get(node.index, ()):
                if run_fused_dispatch(dispatch, ctx):
                    ctx.fused_nodes.update(dispatch.fused_nodes)
                    dispatched = True
                    break
            if dispatched:
                continue
            lowering = LOWER.get(node.op)
            if lowering is None:
                raise UnsupportedStepError(
                    f"operator {node.op} is registered but has no device lowering"
                )
            try:
                lowering(node, ctx)
                ctx.release_dead(node.index)
            except UnsupportedStepError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise type(exc)(
                    f"{exc} [node {node.index} {node.op} name={node.name!r} "
                    f"inputs={node.inputs} in_shapes="
                    f"{[ctx.shapes.get(n) or (tuple(np.asarray(ctx.value(n)).shape) if ctx.has_value(n) else None) for n in node.inputs]}]"
                ) from exc

        results: List[Any] = []
        readbacks = 0
        for name in requested:
            if name in ctx.host:
                results.append(ctx.host[name])
            elif name in ctx.buffers:
                if _resident_output or borrowed_outputs:
                    results.append(ctx.buffers[name])
                    continue
                shape = ctx.shapes[name]
                array = ctx.buffers[name].to_numpy()
                readbacks += 1
                if name in self._nz:
                    counter, rank = self._nz[name]
                    count = int(np.asarray(counter.to_numpy()).ravel()[0])
                    results.append(array.reshape(rank, -1)[:, :count].astype(np.int64))
                else:
                    # A data-dependent op (Compress, NonZero) allocates a flat
                    # buffer and records the declared shape here; reshape to it
                    # so the caller sees the ONNX shape, not the flat scratch.
                    declared = self.plan.output_shapes.get(name)
                    if declared is not None and int(product(declared)) == array.size:
                        shape = tuple(int(d) for d in declared)
                    results.append(array.reshape(shape))
            elif name in plan.constants:
                results.append(plan.constants[name])
            else:
                raise UnsupportedStepError(f"output {name} was never produced")
        # Only the *requested* outputs and the kept buffers outlive the run.
        #
        # Keeping every intermediate here is what made peak RSS grow with each
        # invocation: 451 buffers stayed cached between runs and the second run added a
        # second set (8.7 GB vs ONNX Runtime's 1.04 GB for the same input). Borrowed
        # outputs must remain valid until the next run, so those stay.
        live = {name: ctx.buffers[name] for name in requested if name in ctx.buffers}
        live.update({name: ctx.buffers[name] for name in self._kept_buffers
                     if name in ctx.buffers})
        live_ids = {id(value) for value in live.values()}
        # Anything else that is still allocated is dead weight between runs: the next
        # run asks for the same shapes, so keeping them only grows the process (measured
        # 2.9 GB after run 1, 5.2 GB after run 2). Destroy what is not a requested or
        # borrowed output.
        for name, buf in list(ctx.buffers.items()):
            if name in live or id(buf) in live_ids:
                continue
            self._live = [b for b in self._live if b is not buf]
            self._forget_slot(buf)
        # Nothing outside `live` may stay in `_live`: the list is what keeps each buffer's
        # device memory alive. Buffers allocated through a path that never registered in
        # `ctx.buffers` (fused dispatches) accumulated ~68 per run of the 256px denoiser
        # (WS 145 -> 280 MB over 15 runs) until VkAllocateMemory ran out of device memory.
        self._live = [b for b in self._live if id(b) in live_ids]
        self._run_buffer_cache = {
            key: value for key, value in self._run_buffer_cache.items()
            if id(value) in live_ids
        }
        self.buffers = live
        self._run_needs_sync = bool(ctx.buffers) and readbacks == 0
        return results

    def get_inputs(self):
        from types import SimpleNamespace

        return [SimpleNamespace(name=name, shape=plan_shape(self.plan, name))
                for name in self.plan.input_names]

    def get_outputs(self):
        from types import SimpleNamespace

        return [SimpleNamespace(name=name, shape=plan_shape(self.plan, name))
                for name in self.plan.output_names]

    def get_providers(self) -> List[str]:
        return [f"TaichiUniversal_{self.backend.upper()}ExecutionProvider"]

    # ------------------------------------------------------------ cleanup

    def close(self) -> None:
        for attr in ("_vk_exec_runners", "_cuda_exec_runners"):
            runners = getattr(self, attr, None)
            if runners:
                for runner in list(runners.values()):
                    if runner is not None:
                        try:
                            runner.close()
                        except Exception:
                            pass
                setattr(self, attr, {})
        self._drop_conv_workspaces()
        self._release_run_buffers(synchronize=self._run_needs_sync)
        try:
            self.dummy.destroy()
        except Exception:
            pass
        session = getattr(self, "buffer_session", None)
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
            self.buffer_session = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def plan_shape(plan: Plan, name: str) -> Tuple[int, ...]:
    hint = plan.shapes_hint.get(name) if hasattr(plan, "shapes_hint") else None
    if hint is not None:
        return tuple(hint)
    if name in plan.constants:
        return tuple(int(d) for d in plan.constants[name].shape)
    return ()


def _alias_target(node: GraphNode, ctx: _Ctx, source_shape: Shape) -> Shape:
    if node.op in ("Identity", "ReorderInput", "ReorderOutput"):
        return source_shape
    if node.op == "Reshape":
        target = [int(v) for v in np.asarray(ctx.const_arg(node, 1)).ravel()]
        allowzero = int(node.attrs.get("allowzero", 0))
        resolved: List[int] = []
        wildcard = -1
        for index, value in enumerate(target):
            if value == 0 and not allowzero:
                resolved.append(source_shape[index] if index < len(source_shape) else 1)
            elif value == -1:
                wildcard = index
                resolved.append(1)
            else:
                resolved.append(value)
        if wildcard >= 0:
            known = int(np.prod(resolved, dtype=np.int64))
            resolved[wildcard] = product(source_shape) // known if known else 0
        return tuple(resolved)
    return shapeinfer.infer(node.op, node.attrs, [source_shape], ctx.const_args(node),
                            [ctx.session.plan.dtypes.get(n, F32) for n in node.inputs])


def _resolve_provider_backend(providers: Sequence[str], fallback: str = "auto") -> str:
    for provider in providers:
        text = str(provider).lower()
        for name in ("cuda", "vulkan", "opengl", "cpu"):
            if name in text:
                return name
    return fallback


def _find_pool_tcm(backend: str, base_dir: Optional[Path] = None) -> Optional[Path]:
    if base_dir is None:
        override = os.environ.get("PIXEL_REFINE_NEURAL_POOL_DIR")
        base_dir = Path(override) if override else DEFAULT_POOL_DIR
    base_dir = Path(base_dir)
    subdir = BACKEND_SUBDIRS.get(backend, backend)
    filename = f"neural_{backend}.tcm"
    candidates = (
        base_dir / filename,
        base_dir / "universal" / subdir / filename,
        base_dir / subdir / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def find_universal_tcm(
    backend: str,
    base_dir: Path = DEFAULT_AOT_NEURAL_DIR,
) -> Optional[Path]:
    """Search for the pre-compiled universal operator pool TCM.

    Kept with the archived name and signature so callers written against the
    backup implementation keep working. The ``PIXEL_REFINE_NEURAL_POOL_DIR``
    override applies when no explicit directory is requested.
    """
    directory = Path(base_dir)
    if directory == DEFAULT_AOT_NEURAL_DIR:
        override = os.environ.get("PIXEL_REFINE_NEURAL_POOL_DIR")
        if override:
            directory = Path(override)
    return _find_pool_tcm(backend, directory)


#: Archived session class name.
UniversalSession = UniversalInferenceSession
