"""Runtime shape inference for the admitted operator set.

Shapes are resolved per ``run()`` so a single compiled artifact serves every
input size. Integer subgraphs that only describe shapes are evaluated by
:mod:`runtime` first; this module receives those values as ``int_args``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .errors import UnsupportedONNXOperatorError

Shape = Tuple[int, ...]


def _as_tuple(values: Sequence[int]) -> Shape:
    return tuple(int(v) for v in values)


def _axis(axis: int, rank: int) -> int:
    return axis + rank if axis < 0 else axis


def _broadcast(a: Shape, b: Shape) -> Shape:
    rank = max(len(a), len(b))
    pa = (1,) * (rank - len(a)) + tuple(a)
    pb = (1,) * (rank - len(b)) + tuple(b)
    out = []
    for da, db in zip(pa, pb):
        if da == db or db == 1:
            out.append(da)
        elif da == 1:
            out.append(db)
        else:
            raise UnsupportedONNXOperatorError(f"cannot broadcast {a} with {b}")
    return tuple(out)


def _pair(values, default):
    if values is None:
        return list(default)
    return [int(v) for v in values]


def _conv_out(size: int, k: int, s: int, p0: int, p1: int, d: int) -> int:
    return (size + p0 + p1 - d * (k - 1) - 1) // s + 1


def _pool_out(size: int, k: int, s: int, p0: int, p1: int, d: int, ceil: int) -> int:
    numerator = size + p0 + p1 - d * (k - 1) - 1
    if ceil:
        return -(-numerator // s) + 1
    return numerator // s + 1


def conv_pads(input_hw: Sequence[int], kernel_hw: Sequence[int], attrs: Dict[str, Any]) -> List[int]:
    """Resolve ONNX Conv pads in ``[top,left,bottom,right]`` order."""
    strides = _pair(attrs.get("strides"), (1, 1))
    dilations = _pair(attrs.get("dilations"), (1, 1))
    auto_pad = str(attrs.get("auto_pad", "NOTSET")).upper()
    if auto_pad == "VALID":
        return [0, 0, 0, 0]
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        resolved = []
        for size, kernel, stride, dilation in zip(input_hw, kernel_hw, strides, dilations):
            out_size = (int(size) + stride - 1) // stride
            effective_kernel = dilation * (int(kernel) - 1) + 1
            total = max((out_size - 1) * stride + effective_kernel - int(size), 0)
            before = (total + 1) // 2 if auto_pad == "SAME_LOWER" else total // 2
            resolved.append((before, total - before))
        return [resolved[0][0], resolved[1][0], resolved[0][1], resolved[1][1]]
    pads = _pair(attrs.get("pads"), (0, 0, 0, 0))
    if len(pads) == 2:
        pads = [pads[0], pads[1], pads[0], pads[1]]
    if len(pads) != 4:
        raise UnsupportedONNXOperatorError(f"Conv expects 2 or 4 pad values, got {pads}")
    return pads


def infer(
    op: str,
    attrs: Dict[str, Any],
    in_shapes: Sequence[Optional[Shape]],
    int_args: Dict[int, Optional[np.ndarray]],
    input_dtypes: Sequence[str],
    out_hint: Optional[Shape] = None,
    capture_shapes: Optional[Dict[str, Shape]] = None,
) -> Shape:
    """Return the concrete output shape of one node.

    ``out_hint`` is the shape declared in the graph's output value_info, when
    the node produces a graph output directly. Some ONNX-18+ reductions take
    their ``axes`` as an optional input that exporters (and the ORT optimizer)
    may trim from the graph; the declared output shape is then the only
    surviving record of which axes were reduced, so it overrides the
    reduce-everything fallback.

    ``capture_shapes`` maps subgraph capture names to the outer tensor's
    shape. An `If`/`Loop`/`Scan` body reads outer tensors that the node's own
    input list does not carry (the wire encoder appends them later), so
    without this dict the body's shape inference cannot see the capture's
    real shape and falls back to the first input's shape (the condition), which
    is unrelated to the value the node produces.
    """

    first = in_shapes[0] if in_shapes else None
    if op in ("SequenceEmpty", "Optional", "OptionalHasElement"):
        return ()
    if op == "SequenceLength":
        return ()
    if op in ("SequenceConstruct", "SequenceInsert", "SequenceErase", "SplitToSequence"):
        return first or ()
    if op in ("SequenceAt", "OptionalGetElement", "ConcatFromSequence", "SequenceMap"):
        if out_hint is not None:
            return tuple(out_hint)
        return first or ()
    if op in ("If", "Loop", "Scan"):
        # For these the output shape is the shape of the subgraph output, not
        # the shape of the node's first input: a `Loop`'s cond or a `Scan`'s
        # sequence axis is unrelated to the value it produces. Only use the
        # fallback when the subgraph cannot tell us a shape (e.g. the body's
        # own shape is unknown).
        if out_hint is not None:
            return tuple(out_hint)
        body = attrs.get("body")
        if body is None and op == "If":
            body = attrs.get("then_branch") or attrs.get("else_branch")
        if body is not None:
            # Shape inference on the subgraph itself: the body's declared
            # outputs are the shapes the node produces. Inherit the shape of
            # the body's first output when the node's first output has no
            # declared value_info; fall back to the first input only when the
            # body also lacks a declared shape.
            declared = []
            for out in body.output:
                t = out.type.tensor_type
                dims = [int(d.dim_value) for d in t.shape.dim]
                if dims and all(d > 0 for d in dims):
                    declared.append(tuple(dims))
                else:
                    declared.append(None)
            if declared and declared[0] is not None:
                return declared[0]
            # The body's output may be declared without a concrete shape
            # (rank unknown, dims empty). Infer it by running shapeinfer on
            # the body graph itself: every body input is either a capture
            # (an outer tensor the plan knows the shape of) or a formal input
            # the outer node carries in order.
            if declared and declared[0] is None:
                import onnx
                from onnx import helper as onnx_helper, numpy_helper

                body_shapes: dict = {}
                # Captures by name first: the outer plan knows the shape of
                # every outer tensor. For `If`, the body has no formal inputs
                # (even when an exporter lists captured tensors in `body.input`),
                # so `in_shapes[0]` (the condition) must never overwrite a
                # capture's real shape.
                if capture_shapes:
                    for name, shape in capture_shapes.items():
                        body_shapes[name] = tuple(int(d) for d in shape)
                body_consts: dict = {}
                for init in body.initializer:
                    arr = np.asarray(numpy_helper.to_array(init))
                    body_consts[init.name] = arr
                    body_shapes[init.name] = tuple(int(d) for d in arr.shape)
                if op != "If":
                    for pos, value in enumerate(body.input):
                        if pos < len(in_shapes) and in_shapes[pos] is not None:
                            body_shapes[value.name] = tuple(int(d) for d in in_shapes[pos])
                for node in body.node:
                    node_attrs = {}
                    for a in node.attribute:
                        try:
                            node_attrs[a.name] = onnx_helper.get_attribute_value(a)
                        except Exception:
                            pass
                    if node.op_type == "Constant":
                        val = node_attrs.get("value")
                        if val is not None:
                            arr = (
                                np.asarray(numpy_helper.to_array(val))
                                if isinstance(val, onnx.TensorProto)
                                else np.asarray(val)
                            )
                            for name in node.output:
                                if name:
                                    body_consts[name] = arr
                                    body_shapes[name] = tuple(int(d) for d in arr.shape)
                        continue
                    in_shapes_body = [body_shapes.get(n) if n else None for n in node.input]
                    int_args_body: dict = {}
                    for pos, name in enumerate(node.input):
                        if not name:
                            continue
                        arr = body_consts.get(name)
                        if arr is not None and arr.size <= 16:
                            int_args_body[pos] = arr
                    dtypes_body = ["" for _ in node.input]
                    try:
                        out_shape = infer(
                            node.op_type,
                            node_attrs,
                            in_shapes_body,
                            int_args_body,
                            dtypes_body,
                            capture_shapes=body_shapes,
                        )
                    except Exception:
                        continue
                    for name in node.output:
                        if name:
                            body_shapes[name] = tuple(int(d) for d in out_shape)
                first_out = body.output[0].name if body.output else None
                if first_out is not None and first_out in body_shapes:
                    return body_shapes[first_out]
        return first or ()
    if op in ("RandomNormal", "RandomUniform"):
        return tuple(int(v) for v in attrs["shape"])
    if op in ("BlackmanWindow", "HammingWindow", "HannWindow"):
        size_arr = int_args.get(0)
        if size_arr is not None:
            return (int(np.asarray(size_arr).ravel()[0]),)
        if out_hint is not None:
            return tuple(out_hint)
        raise UnsupportedONNXOperatorError(f"{op} requires constant size")
    if op == "MelWeightMatrix":
        nb = int(np.asarray(int_args[0]).ravel()[0]) if int_args.get(0) is not None else None
        dft_len = int(np.asarray(int_args[1]).ravel()[0]) if int_args.get(1) is not None else None
        if nb is not None and dft_len is not None:
            return (dft_len // 2 + 1, nb)
        if out_hint is not None:
            return tuple(out_hint)
        raise UnsupportedONNXOperatorError("MelWeightMatrix requires constant dims")
    if first is None:
        raise UnsupportedONNXOperatorError(f"{op}: first input shape is unknown")

    if op in ("Relu", "Sigmoid", "Tanh", "Gelu", "Softplus", "Abs", "Sqrt", "Neg",
              "Erf", "Exp", "Log", "Floor", "Ceil", "Sin", "Cos", "Reciprocal",
              "Sign", "LeakyRelu", "Clip", "Identity", "Softmax", "LogSoftmax",
              "InstanceNormalization", "LayerNormalization", "BatchNormalization",
              "Softmax", "Sin", "Cos", "Not", "MultiHeadAttention",
              "Acos", "Asin", "Atan", "Asinh", "Acosh", "Atanh", "Sinh", "Cosh",
              "Tan", "Round", "Elu", "Celu", "Selu", "Mish", "HardSigmoid",
              "HardSwish", "Softsign", "ThresholdedRelu", "Swish", "Shrink",
              "Hardmax", "Trilu", "BitwiseNot", "IsNaN", "IsInf", "IsInfinity",
              "IsFinite", "CastLike", "Dropout", "Scatter", "ScatterElements",
              "LpNormalization", "GroupNormalization", "MeanVarianceNormalization",
              "LRN", "ReverseSequence", "CumSum"):
        return first

    if op in ("Scatter", "ScatterElements"):
        # ONNX `ScatterElements` requires the updates shape to match the indices
        # shape exactly and the output to match the data shape. Returning `first`
        # silently would pass a wrong shape to the slot table.
        if out_hint is not None and all(int(d) > 0 for d in out_hint):
            return tuple(out_hint)
        return first or ()

    if op == "Size":
        return ()

    if op == "ReorderInput":
        # nchwc block-layout marker. The universal runtime keeps plain NCHW, so only
        # the channel count is meaningful: `channels` (when present) is the real
        # channel count, and the buffer may carry padded channels.
        channels = attrs.get("channels")
        if channels and len(first) == 4 and int(channels) != first[1]:
            return (first[0], int(channels), first[2], first[3])
        return first

    if op == "ReorderOutput":
        # `channels` is authoritative: an nchwc Conv pads its output to a multiple of
        # the block size, and this marker declares how many channels are real
        # (measured in weightnet_v3.1: 8 physical channels are declared as 1, and 40
        # as 36). Ignoring it makes downstream Mul see incompatible shapes.
        channels = attrs.get("channels")
        if channels and len(first) == 4 and int(channels) != first[1]:
            return (first[0], int(channels), first[2], first[3])
        return first

    if op == "Cast":
        return first

    if op in ("Add", "Sub", "Mul", "Div", "Pow", "Mod", "Less", "Greater", "Equal",
              "And", "Or", "Xor", "PRelu", "Max", "Min",
              "LessOrEqual", "GreaterOrEqual", "BitwiseAnd", "BitwiseOr",
              "BitwiseXor", "BitShift", "Atan2"):
        out = first
        for other in in_shapes[1:]:
            if other is None:
                raise UnsupportedONNXOperatorError(f"{op}: unknown operand shape")
            out = _broadcast(out, other)
        return out

    if op in ("Sum", "Mean"):
        out = first
        for other in in_shapes[1:]:
            out = _broadcast(out, other or first)
        return out

    if op == "Where":
        out = in_shapes[0] or first
        for other in in_shapes[1:]:
            if other is not None:
                out = _broadcast(out, other)
        return out

    if op in ("Conv", "FusedConv", "DmlFusedConv"):
        weight = in_shapes[1]
        if weight is None:
            raise UnsupportedONNXOperatorError(f"{op}: weight shape is unknown")
        n, c, h, w = first[0], first[1], first[2], first[3]
        co = weight[0]
        kh, kw = weight[2], weight[3]
        pads = conv_pads((h, w), (kh, kw), attrs)
        strides = _pair(attrs.get("strides"), (1, 1))
        dilations = _pair(attrs.get("dilations"), (1, 1))
        oh = _conv_out(h, kh, strides[0], pads[0], pads[2], dilations[0])
        ow = _conv_out(w, kw, strides[1], pads[1], pads[3], dilations[1])
        return (n, co, oh, ow)

    if op == "ConvTranspose":
        weight = in_shapes[1]
        if weight is None:
            raise UnsupportedONNXOperatorError(f"{op}: weight shape is unknown")
        n, c, h, w = first[0], first[1], first[2], first[3]
        co = weight[1] * int(attrs.get("group", 1))
        kh, kw = weight[2], weight[3]
        pads = _pair(attrs.get("pads"), (0, 0, 0, 0))
        strides = _pair(attrs.get("strides"), (1, 1))
        dilations = _pair(attrs.get("dilations"), (1, 1))
        output_padding = _pair(attrs.get("output_padding"), (0, 0))
        if len(pads) == 2:
            pads = [pads[0], pads[1], pads[0], pads[1]]
        oh = (h - 1) * strides[0] - pads[0] - pads[2] + dilations[0] * (kh - 1) + 1 + output_padding[0]
        ow = (w - 1) * strides[1] - pads[1] - pads[3] + dilations[1] * (kw - 1) + 1 + output_padding[1]
        return (n, co, oh, ow)

    if op in ("MatMul", "FusedMatMul"):
        b_shape = in_shapes[1]
        if b_shape is None:
            raise UnsupportedONNXOperatorError(f"{op}: right operand shape unknown")
        a, b = first, b_shape
        # `FusedMatMul` (com.microsoft) carries `transA`/`transB`, which swap the
        # matrix axes of its operands. `MatMul` never does. Ignoring them gave an
        # output whose last axis disagreed with the kernel's own k/n split, and the
        # executor then refused the batch stride with "60 does not divide into 36".
        trans_a = op == "FusedMatMul" and int(attrs.get("transA", 0)) != 0
        trans_b = op == "FusedMatMul" and int(attrs.get("transB", 0)) != 0
        m = a[-2] if not trans_a else a[-1]
        k = a[-1] if not trans_a else a[-2]
        n = b[-1] if not trans_b else b[-2]
        k_b = b[-2] if not trans_b else b[-1]
        if k != k_b:
            raise UnsupportedONNXOperatorError(
                f"{op}: A reduces over {k} but B expects {k_b}"
            )
        if len(a) == 2 and len(b) == 2:
            return (m, n)
        return _broadcast(a[:-2], b[:-2]) + (m, n)

    if op == "Gemm":
        m = first[0] if int(attrs.get("transA", 0)) == 0 else first[1]
        b_shape = in_shapes[1]
        if b_shape is None:
            raise UnsupportedONNXOperatorError("Gemm: right operand shape unknown")
        n = b_shape[1] if int(attrs.get("transB", 0)) == 0 else b_shape[0]
        return (m, n)

    if op in ("AveragePool", "MaxPool", "LpPool"):
        kernel = attrs.get("kernel_shape")
        if not kernel:
            raise UnsupportedONNXOperatorError(f"{op}: kernel_shape is required")
        n, c, h, w = first[0], first[1], first[2], first[3]
        strides = _pair(attrs.get("strides"), [1] * len(kernel))
        dilations = _pair(attrs.get("dilations"), [1] * len(kernel))
        pads = _pair(attrs.get("pads"), [0] * (2 * len(kernel)))
        ceil = int(attrs.get("ceil_mode", 0))
        if len(pads) == len(kernel):
            pads = pads + pads
        oh = _pool_out(h, int(kernel[0]), strides[0], pads[0], pads[2],
                       dilations[0], ceil)
        ow = _pool_out(w, int(kernel[1]), strides[1], pads[1], pads[3],
                       dilations[1], ceil)
        return (n, c, oh, ow)

    if op in ("QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"):
        return first
    if op == "ConvInteger":
        weight = in_shapes[1]
        n, _, h, w = first
        co, _, kh, kw = weight
        pads = conv_pads((h, w), (kh, kw), attrs)
        strides = _pair(attrs.get("strides"), (1, 1))
        dilations = _pair(attrs.get("dilations"), (1, 1))
        oh = _conv_out(h, kh, strides[0], pads[0], pads[2], dilations[0])
        ow = _conv_out(w, kw, strides[1], pads[1], pads[3], dilations[1])
        return (n, co, oh, ow)
    if op == "MatMulInteger":
        a, b = first, in_shapes[1]
        if len(a) == 2 and len(b) == 2:
            return (a[0], b[1])
        return _broadcast(a[:-2], b[:-2]) + (a[-2], b[-1])
    if op == "QLinearConv":
        weight = in_shapes[3]
        n, _, h, w = first
        co, _, kh, kw = weight
        pads = conv_pads((h, w), (kh, kw), attrs)
        strides = _pair(attrs.get("strides"), (1, 1))
        dilations = _pair(attrs.get("dilations"), (1, 1))
        oh = _conv_out(h, kh, strides[0], pads[0], pads[2], dilations[0])
        ow = _conv_out(w, kw, strides[1], pads[1], pads[3], dilations[1])
        return (n, co, oh, ow)
    if op == "QLinearMatMul":
        a, b = first, in_shapes[3]
        if len(a) == 2 and len(b) == 2:
            return (a[0], b[1])
        return _broadcast(a[:-2], b[:-2]) + (a[-2], b[-1])
    if op in ("RNN", "GRU", "LSTM"):
        if out_hint is not None:
            return tuple(out_hint)
        hidden = int(attrs["hidden_size"])
        direction = str(attrs.get("direction", "forward"))
        num_dir = 2 if direction == "bidirectional" else 1
        layout = int(attrs.get("layout", 0))
        if layout == 1:
            return (first[0], first[1], num_dir, hidden)
        return (first[0], num_dir, first[1], hidden)
    if op in ("RandomNormalLike", "RandomUniformLike"):
        return first
    if op == "Multinomial":
        ss = int(attrs.get("sample_size", 1))
        return (first[0], ss)
    if op == "DFT":
        if out_hint is not None:
            return tuple(out_hint)
        return first
    if op == "STFT":
        if out_hint is not None:
            return tuple(out_hint)
        return first
    if op == "Bernoulli":
        return first

    if op == "Det":
        return first[:-2]

    if op == "Einsum":
        # Derive the shape from the equation itself. The declared output
        # shape is unreliable here: torch's exporter writes unknown dims
        # that the plan records as 1, which once sized the output buffer
        # (1, 1, 1) for a (2, 8, 8) result and corrupted the heap on write.
        eq = str(attrs.get("equation", "")).replace(" ", "")
        if "->" in eq and all(s is not None for s in in_shapes):
            lhs, rhs = eq.split("->", 1)
            subs = lhs.split(",")
            dims: Dict[str, int] = {}
            ok = len(subs) <= len(in_shapes) and "..." not in eq
            if ok:
                for sub, shp in zip(subs, in_shapes):
                    if len(sub) != len(shp):
                        ok = False
                        break
                    for ch, d in zip(sub, shp):
                        if ch in dims and dims[ch] != d and dims[ch] != 1 and d != 1:
                            ok = False
                            break
                        dims[ch] = max(dims.get(ch, 0), int(d))
            if ok and all(c in dims for c in rhs):
                return tuple(dims[c] for c in rhs)
        if out_hint is not None and all(int(d) > 0 for d in out_hint):
            return tuple(out_hint)
        return first

    if op == "AffineGrid":
        size = int_args.get(1)
        if size is None:
            raise UnsupportedONNXOperatorError("AffineGrid requires constant size")
        vals = [int(v) for v in np.asarray(size).ravel()]
        n_b = vals[0]
        if len(vals) == 4:
            return (n_b, vals[2], vals[3], 2)
        return (n_b, vals[2], vals[3], vals[4], 3)

    if op == "MaxUnpool":
        out_shape = int_args.get(2)
        if out_shape is not None:
            return tuple(int(v) for v in np.asarray(out_shape).ravel())
        kernel = _pair(attrs.get("kernel_shape"), (1, 1))
        strides = _pair(attrs.get("strides"), kernel)
        pads = _pair(attrs.get("pads"), (0,) * (2 * len(kernel)))
        if len(pads) == len(kernel):
            pads = pads + pads
        n_b, c = first[0], first[1]
        spatial = []
        for i in range(len(kernel)):
            spatial.append((first[2 + i] - 1) * strides[i] - (pads[i] + pads[i + len(kernel)]) + kernel[i])
        return (n_b, c) + tuple(spatial)

    if op == "MaxRoiPool":
        rois = in_shapes[1]
        ps = _pair(attrs.get("pooled_shape"), (1, 1))
        return (rois[0], first[1], ps[0], ps[1])

    if op == "RoiAlign":
        rois = in_shapes[1]
        oh = int(attrs.get("output_height", 1))
        ow = int(attrs.get("output_width", 1))
        return (rois[0], first[1], oh, ow)

    if op == "DeformConv":
        w_shape = in_shapes[1]
        n_b, _, h, w = first
        co, _, kh, kw = w_shape
        pads = _pair(attrs.get("pads"), (0, 0, 0, 0))
        if len(pads) == 2:
            pads = [pads[0], pads[1], pads[0], pads[1]]
        strides = _pair(attrs.get("strides"), (1, 1))
        dilations = _pair(attrs.get("dilations"), (1, 1))
        oh = _conv_out(h, kh, strides[0], pads[0], pads[2], dilations[0])
        ow = _conv_out(w, kw, strides[1], pads[1], pads[3], dilations[1])
        return (n_b, co, oh, ow)

    if op == "Col2Im":
        img_shape = int_args.get(1)
        blk_shape = int_args.get(2)
        if img_shape is None or blk_shape is None:
            raise UnsupportedONNXOperatorError("Col2Im requires constant image_shape/block_shape")
        img_vals = [int(v) for v in np.asarray(img_shape).ravel()]
        blk_vals = [int(v) for v in np.asarray(blk_shape).ravel()]
        c = first[1] // int(np.prod(blk_vals))
        return (first[0], c) + tuple(img_vals)

    if op == "NonMaxSuppression":
        if out_hint is not None:
            return tuple(out_hint)
        return (1, 3)

    if op == "Unique":
        if out_hint is not None:
            return tuple(out_hint)
        return first

    if op in ("NegativeLogLikelihoodLoss", "SoftmaxCrossEntropyLoss"):
        reduction = str(attrs.get("reduction", "mean")).lower()
        if reduction == "none":
            return in_shapes[1]
        return ()

    if op in ("GlobalAveragePool", "GlobalMaxPool", "GlobalLpPool"):
        return (first[0], first[1], 1, 1)

    if op in ("ArgMax", "ArgMin"):
        # Not a reduction: it names a single `axis`, not an `axes` list, and the
        # absent-axes rule below (reduce everything) is wrong for it. Falling through
        # there collapsed every dimension to 1 and the executor refused the buffer
        # size with a shape that did not match the graph.
        rank = len(first)
        axis = _axis(int(attrs.get("axis", 0)), rank)
        keep = int(attrs.get("keepdims", 1))
        if keep:
            return tuple(1 if i == axis else d for i, d in enumerate(first))
        return tuple(d for i, d in enumerate(first) if i != axis)

    if op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceL2",
              "ReduceProd", "ReduceL1", "ReduceSumSquare",
              "ReduceLogSum", "ReduceLogSumExp"):
        axes = attrs.get("axes")
        if axes is None and int_args.get(1) is not None:
            axes = [int(v) for v in np.asarray(int_args[1]).ravel()]
        if axes is None and len(in_shapes) > 1 and in_shapes[1] is not None:
            # An axes input is present (its shape is known) but its values are
            # not resolvable here (a dynamic feed at plan time). Guessing
            # "reduce everything" would silently produce a wrong output
            # shape; fail closed instead. The runtime path resolves feed
            # values before calling infer, so this only fires where no
            # per-run values exist (static plan encoding).
            raise UnsupportedONNXOperatorError(
                f"{op}: dynamic axes input cannot be resolved at plan time"
            )
        rank = len(first)
        if axes is None or len(axes) == 0:
            # No axes attribute and no axes input: either the model genuinely
            # reduces every axis, or an exporter trimmed the axes input and the
            # declared output shape is the only evidence left. Prefer the hint
            # when it contradicts the reduce-everything result.
            everywhere = tuple(1 for _ in first)
            if out_hint is not None and tuple(out_hint) != everywhere:
                axes = [i for i, d in enumerate(first)
                        if i < len(out_hint) and out_hint[i] == 1 and d != 1]
                if not axes:
                    axes = list(range(rank))
            else:
                axes = list(range(rank))
        axes = [_axis(int(a), rank) for a in axes]
        keep = int(attrs.get("keepdims", 1))
        if keep:
            return tuple(1 if i in axes else d for i, d in enumerate(first))
        return tuple(d for i, d in enumerate(first) if i not in axes)

    if op == "Gather":
        axis = _axis(int(attrs.get("axis", 0)), len(first))
        indices = in_shapes[1]
        if indices is None:
            raise UnsupportedONNXOperatorError("Gather: indices shape unknown")
        return first[:axis] + tuple(indices) + first[axis + 1:]

    if op == "GatherElements":
        indices = in_shapes[1]
        if indices is None:
            raise UnsupportedONNXOperatorError("GatherElements: indices shape unknown")
        return tuple(indices)

    if op == "GatherND":
        # batch_dims is fixed at 0 in this profile; the output replaces the last
        # `index_rank` data axes with the indices' trailing shape.
        indices = in_shapes[1]
        if indices is None:
            raise UnsupportedONNXOperatorError("GatherND: indices shape unknown")
        index_rank = indices[-1] if indices else 0
        if index_rank is None or index_rank <= 0 or index_rank > len(first):
            raise UnsupportedONNXOperatorError(
                f"GatherND: index rank {index_rank} is outside data rank {len(first)}"
            )
        return tuple(indices[:-1]) + first[index_rank:]

    if op == "Compress":
        # The length is data-dependent; the runtime resolves it from the
        # condition tensor (or the declared output hint), so the static rule
        # only reports the rank. `None` marks the compressed axis so callers
        # that need a concrete product fall back to the condition count.
        axis = attrs.get("axis")
        if axis is None:
            # Flattened Compress: the output length is the number of surviving
            # elements, which only the runtime knows from the condition. Report a
            # rank-1 unknown length so callers fall back to the condition count
            # instead of treating the full data size as the output length.
            return (None,)
        axis = _axis(int(axis), len(first))
        if out_hint is not None and all(d is not None for d in out_hint):
            return tuple(out_hint)
        return first[:axis] + (None,) + first[axis + 1:]

    if op == "OneHot":
        depth = int_args.get(1)
        if depth is None:
            raise UnsupportedONNXOperatorError("OneHot: depth must be a constant")
        depth_value = int(np.asarray(depth).ravel()[0])
        axis = int(attrs.get("axis", -1))
        if axis < 0:
            axis += len(first) + 1
        if out_hint is not None and all(d is not None for d in out_hint):
            return tuple(out_hint)
        return first[:axis] + (depth_value,) + first[axis:]

    if op == "EyeLike":
        # Square 2-D identity; the runtime rejects a non-square input.
        return first
    if op == "Concat":
        axis = _axis(int(attrs["axis"]), len(first))
        total = 0
        for shape in in_shapes:
            if shape is None:
                raise UnsupportedONNXOperatorError("Concat: unknown input shape")
            total += shape[axis]
        out = list(first)
        out[axis] = total
        return tuple(out)

    if op == "Split":
        axis = _axis(int(attrs.get("axis", 0)), len(first))
        split = attrs.get("split")
        if split is None and int_args.get(1) is not None:
            split = [int(v) for v in np.asarray(int_args[1]).ravel()]
        if split is None:
            count = int(attrs.get("num_outputs", 2))
            base = first[axis] // count
            return tuple(base for _ in range(count))
        return tuple(int(v) for v in split)

    if op == "Slice":
        starts = int_args.get(1)
        ends = int_args.get(2)
        axes = int_args.get(3)
        steps = int_args.get(4)
        if starts is None or ends is None:
            raise UnsupportedONNXOperatorError("Slice requires constant starts/ends")
        starts = [int(v) for v in np.asarray(starts).ravel()]
        ends = [int(v) for v in np.asarray(ends).ravel()]
        axes = [int(v) for v in np.asarray(axes).ravel()] if axes is not None else list(range(len(starts)))
        steps = [int(v) for v in np.asarray(steps).ravel()] if steps is not None else [1] * len(starts)
        out = list(first)
        for start, end, axis, step in zip(starts, ends, axes, steps):
            axis = _axis(axis, len(first))
            dim = first[axis]
            if step == 0:
                raise UnsupportedONNXOperatorError("Slice step must be non-zero")
            if start < 0:
                start += dim
            if end < 0:
                end += dim
            if step > 0:
                start = max(0, min(start, dim))
                end = max(0, min(end, dim))
                out[axis] = max(0, -(-(end - start) // step))
            else:
                start = max(-1, min(start, dim - 1))
                end = max(-1, end)
                out[axis] = max(0, -(-(start - end) // (-step)))
        return tuple(out)

    if op == "Pad":
        pads = int_args.get(1)
        if pads is None:
            raise UnsupportedONNXOperatorError("Pad requires constant pads")
        pads = [int(v) for v in np.asarray(pads).ravel()]
        rank = len(first)
        half = len(pads) // 2
        return tuple(first[i] + pads[i] + pads[i + half] for i in range(rank))

    if op == "Transpose":
        perm = attrs.get("perm")
        if perm is None:
            perm = list(range(len(first)))[::-1]
        return tuple(first[int(p)] for p in perm)

    if op in ("Expand", "Tile"):
        target = int_args.get(1)
        if target is None:
            raise UnsupportedONNXOperatorError(f"{op} requires constant repeats/shape")
        values = [int(v) for v in np.asarray(target).ravel()]
        if op == "Expand":
            return _broadcast(first, tuple(values))
        rank = len(values)
        padded = (1,) * (rank - len(first)) + tuple(first)
        return tuple(padded[i] * values[i] for i in range(rank))

    if op == "SpaceToDepth":
        block = int(attrs["blocksize"])
        n, c, h, w = first[0], first[1], first[2], first[3]
        return (n, c * block * block, h // block, w // block)

    if op == "DepthToSpace":
        block = int(attrs["blocksize"])
        n, c, h, w = first[0], first[1], first[2], first[3]
        return (n, c // (block * block), h * block, w * block)

    if op in ("Resize", "Upsample"):
        sizes = int_args.get(3)
        if sizes is not None:
            return tuple(int(v) for v in np.asarray(sizes).ravel())
        scales = int_args.get(2) if op == "Resize" else int_args.get(1)
        if scales is None:
            raw = attrs.get("scales")
            scales = raw
        if scales is None and op == "Upsample":
            ws = float(attrs.get("width_scale", 1.0))
            hs = float(attrs.get("height_scale", 1.0))
            scales = [1.0, 1.0, hs, ws]
        if scales is None:
            raise UnsupportedONNXOperatorError(f"{op} requires scales or sizes")
        scales = [float(v) for v in np.asarray(scales).ravel()]
        return tuple(int(np.floor(first[i] * scales[i])) for i in range(len(first)))

    if op == "CenterCropPad":
        target = int_args.get(1)
        if target is None:
            raise UnsupportedONNXOperatorError("CenterCropPad requires constant shape")
        target_vals = [int(v) for v in np.asarray(target).ravel()]
        rank = len(first)
        axes = attrs.get("axes")
        if axes is None:
            axes = list(range(rank))
        else:
            axes = [_axis(int(a), rank) for a in axes]
        out = list(first)
        for ax, tdim in zip(axes, target_vals):
            out[ax] = tdim
        return tuple(out)

    if op == "GridSample":
        # x[N,C,H,W], grid[N,H_out,W_out,2] -> y[N,C,H_out,W_out]
        grid = in_shapes[1]
        if grid is None:
            raise UnsupportedONNXOperatorError("GridSample: grid shape unknown")
        if len(first) != 4 or len(grid) != 4:
            raise UnsupportedONNXOperatorError(
                f"GridSample admits 4D input only, got x={first} grid={grid}"
            )
        return (first[0], first[1], grid[1], grid[2])

    if op == "ScatterND":
        # int32/int64 index inputs are not read from in_shapes; only data matters.
        if len(in_shapes) < 3 or in_shapes[0] is None:
            raise UnsupportedONNXOperatorError("ScatterND: data shape unknown")
        return tuple(in_shapes[0])

    if op == "Reshape":
        target = int_args.get(1)
        if target is None:
            raise UnsupportedONNXOperatorError("Reshape requires a constant target shape")
        values = [int(v) for v in np.asarray(target).ravel()]
        total = int(np.prod(first, dtype=np.int64))
        allowzero = int(attrs.get("allowzero", 0))
        out = []
        wildcard = -1
        for index, value in enumerate(values):
            if value == 0 and allowzero == 0:
                out.append(first[index] if index < len(first) else 1)
            elif value == -1:
                wildcard = index
                out.append(1)
            else:
                out.append(value)
        if wildcard >= 0:
            known = int(np.prod(out, dtype=np.int64))
            out[wildcard] = total // known if known else 0
        return tuple(out)

    if op == "Flatten":
        axis = _axis(int(attrs.get("axis", 1)), len(first))
        head = int(np.prod(first[:axis], dtype=np.int64)) if axis else 1
        tail = int(np.prod(first[axis:], dtype=np.int64)) if axis < len(first) else 1
        return (head, tail)

    if op == "Squeeze":
        axes = attrs.get("axes")
        if axes is None and int_args.get(1) is not None:
            axes = [int(v) for v in np.asarray(int_args[1]).ravel()]
        if axes is None:
            return tuple(d for d in first if d != 1)
        axes = {
            _axis(int(a), len(first)) for a in axes
        }
        return tuple(d for i, d in enumerate(first) if i not in axes)

    if op == "Unsqueeze":
        axes = attrs.get("axes")
        if axes is None and int_args.get(1) is not None:
            axes = [int(v) for v in np.asarray(int_args[1]).ravel()]
        if axes is None:
            raise UnsupportedONNXOperatorError("Unsqueeze requires axes")
        out_rank = len(first) + len(axes)
        normalized = sorted(_axis(int(a), out_rank) for a in axes)
        out = list(first)
        for position in normalized:
            out.insert(position, 1)
        return tuple(out)

    if op == "TopK":
        k_values = int_args.get(1)
        if k_values is None:
            raise UnsupportedONNXOperatorError("TopK requires a constant k")
        k = int(np.asarray(k_values).ravel()[0])
        axis = _axis(int(attrs.get("axis", -1)), len(first))
        out = list(first)
        out[axis] = k
        return tuple(out)

    if op == "NonZero":
        return (len(first), int(np.prod(first, dtype=np.int64)))

    if op in ("Shape", "Range", "Constant"):
        raise UnsupportedONNXOperatorError(
            f"{op} must be resolved as an integer value, not a device tensor"
        )
    if op == "ConstantOfShape":
        # A float `ConstantOfShape` (e.g. `torch.zeros`/`torch.ones` whose shape
        # comes from a runtime `Shape`) is a device fill, not integer metadata:
        # the output shape is the value of the shape input, which `shapeinfer`
        # knows because the input is a `Shape` output.
        shape_in = int_args.get(0)
        if shape_in is None:
            raise UnsupportedONNXOperatorError(
                "ConstantOfShape requires a resolved shape input"
            )
        target = tuple(int(v) for v in np.asarray(shape_in).ravel())
        return target

    raise UnsupportedONNXOperatorError(f"no shape inference rule for {op}")
