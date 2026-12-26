"""Declarative operator registry for the neural universal runtime.

The registry is the single source of truth for **which operators are admitted**
and **what shape of graph node each one may describe**. Adding support for a new
ONNX operator means adding one :class:`OpSpec` here plus one lowering function in
:mod:`plan`; ``runtime`` never needs to change.

Anything not present here must be rejected during planning. That is what keeps
the runtime fail-closed instead of silently skipping nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Optional, Tuple

from .errors import UnsupportedONNXOperatorError
from .dtypes import F32, I32, I64, I8, U8

STANDARD_DOMAINS: FrozenSet[str] = frozenset({"", "ai.onnx"})
CUSTOM_DOMAINS: Dict[str, str] = {
    "Gelu": "com.microsoft",
    "FusedConv": "com.microsoft",
    "FusedMatMul": "com.microsoft",
    "MultiHeadAttention": "com.microsoft",
    "DmlFusedConv": "com.microsoft.dml",
}


@dataclass(frozen=True)
class OpSpec:
    """Admission contract for one ONNX operator."""

    name: str
    arity: Tuple[int, Optional[int]]
    allowed_attrs: FrozenSet[str] = frozenset()
    required_attrs: FrozenSet[str] = frozenset()
    #: Input positions that must resolve to compile-time constants.
    constant_inputs: FrozenSet[int] = frozenset()
    #: Input positions that must be constant integer vectors (shapes, axes...).
    integer_vector_inputs: FrozenSet[int] = frozenset()
    #: Input positions that may hold integer *data* (indices) on the device.
    index_inputs: FrozenSet[int] = frozenset()
    #: Dtypes the operator may consume. Empty means "float only".
    input_dtypes: FrozenSet[str] = frozenset({F32})
    #: Dtype of the first output when it is not F32.
    output_dtype: Optional[str] = None
    #: Set when the lowering is implemented. False keeps the op rejected.
    implemented: bool = True
    domain: str = "ai.onnx"

    def domain_expected(self) -> str:
        return CUSTOM_DOMAINS.get(self.name, "ai.onnx")


def _spec(name: str, arity, attrs=(), required=(), const=(), ivec=(), index=(),
          input_dtypes=None, output_dtype=None, implemented=True) -> OpSpec:
    return OpSpec(
        name=name,
        arity=arity,
        allowed_attrs=frozenset(attrs),
        required_attrs=frozenset(required),
        constant_inputs=frozenset(const),
        integer_vector_inputs=frozenset(ivec),
        index_inputs=frozenset(index),
        input_dtypes=frozenset(input_dtypes or {F32}),
        output_dtype=output_dtype,
        implemented=implemented,
        domain=CUSTOM_DOMAINS.get(name, "ai.onnx"),
    )


_SPEC_LIST = [
    # ------------------------------------------------------------- convolution
    # nchwc-domain Conv/ConvTranspose carry layout and fused-activation attributes.
    # The layout ones are advisory; `activation` is applied by the lowering as a
    # trailing activation, mirroring `FusedConv`.
    _spec("Conv", (2, 3), attrs=("auto_pad", "dilations", "group", "kernel_shape", "pads",
                                 "strides", "activation", "activation_params", "format"),
          index=(2,)),
    _spec("FusedConv", (2, 3), attrs=("activation", "auto_pad", "dilations", "group",
                                      "kernel_shape", "pads", "strides"),
          required=("activation",), index=(2,)),
    _spec("DmlFusedConv", (2, 3), attrs=("fused_activation", "fused_activation_domain",
                                         "fused_activation_since_version", "auto_pad",
                                         "dilations", "group", "kernel_shape", "pads",
                                         "strides"),
          required=("fused_activation",), index=(2,)),
    _spec("ConvTranspose", (2, 3), attrs=("auto_pad", "dilations", "group", "kernel_shape",
                                          "output_padding", "output_shape", "pads", "strides"),
          index=(2,)),
    # ------------------------------------------------------------- wave 3B
    _spec("Einsum", (1, None), attrs=("equation",), required=("equation",)),
    _spec("AffineGrid", (2, 2), attrs=("align_corners",), const=(1,), ivec=(1,)),
    _spec("MaxUnpool", (2, 3), attrs=("kernel_shape", "pads", "strides"),
          required=("kernel_shape",), const=(2,), ivec=(2,), index=(1,)),
    _spec("MaxRoiPool", (2, 2), attrs=("pooled_shape", "spatial_scale"),
          required=("pooled_shape",)),
    _spec("RoiAlign", (3, 3), attrs=("coordinate_transformation_mode", "mode",
                                     "output_height", "output_width",
                                     "sampling_ratio", "spatial_scale"), index=(2,)),
    _spec("DeformConv", (3, 5), attrs=("dilations", "group", "kernel_shape",
                                       "offset_group", "pads", "strides")),
    _spec("Col2Im", (3, 3), attrs=("dilations", "pads", "strides"),
          const=(1, 2), ivec=(1, 2)),
    _spec("NonMaxSuppression", (2, 5), attrs=("center_point_box",),
          const=(2, 3, 4), output_dtype=I64),
    _spec("Unique", (1, 1), attrs=("axis", "sorted")),
    _spec("Det", (1, 1)),
    _spec("NegativeLogLikelihoodLoss", (2, 3), attrs=("ignore_index", "reduction"),
          index=(1,)),
    _spec("SoftmaxCrossEntropyLoss", (2, 3), attrs=("ignore_index", "reduction"),
          index=(1,)),
    _spec("Bernoulli", (1, 1), attrs=("dtype", "seed")),
    # ------------------------------------------------------------- wave 3C
    _spec("RandomNormal", (0, 0), attrs=("dtype", "mean", "scale", "seed", "shape"),
          required=("shape",)),
    _spec("RandomNormalLike", (1, 1), attrs=("dtype", "mean", "scale", "seed")),
    _spec("RandomUniform", (0, 0), attrs=("dtype", "high", "low", "seed", "shape"),
          required=("shape",)),
    _spec("RandomUniformLike", (1, 1), attrs=("dtype", "high", "low", "seed")),
    _spec("Multinomial", (1, 1), attrs=("dtype", "sample_size", "seed"), output_dtype=I32),
    _spec("BlackmanWindow", (1, 1), attrs=("output_datatype", "periodic"),
          const=(0,), ivec=(0,)),
    _spec("HammingWindow", (1, 1), attrs=("output_datatype", "periodic"),
          const=(0,), ivec=(0,)),
    _spec("HannWindow", (1, 1), attrs=("output_datatype", "periodic"),
          const=(0,), ivec=(0,)),
    _spec("MelWeightMatrix", (5, 5), attrs=("output_datatype",),
          const=(0, 1, 2, 3, 4)),
    _spec("DFT", (1, 3), attrs=("axis", "inverse", "onesided"), const=(1, 2)),
    _spec("STFT", (2, 4), attrs=("onesided",), const=(2, 3)),
    # ------------------------------------------------------------- wave 3D
    _spec("RNN", (3, 6), attrs=("activation_alpha", "activation_beta", "activations",
                                "clip", "direction", "hidden_size", "layout"),
          required=("hidden_size",)),
    _spec("GRU", (3, 6), attrs=("activation_alpha", "activation_beta", "activations",
                                "clip", "direction", "hidden_size", "layout",
                                "linear_before_reset"),
          required=("hidden_size",)),
    _spec("LSTM", (3, 8), attrs=("activation_alpha", "activation_beta", "activations",
                                 "clip", "direction", "hidden_size", "input_forget",
                                 "layout"),
          required=("hidden_size",)),
    _spec("QuantizeLinear", (2, 3), attrs=("axis", "block_size", "output_dtype",
                                           "saturate"),
          input_dtypes=(F32, I32, I8, U8)),
    _spec("DequantizeLinear", (2, 3), attrs=("axis", "block_size"),
          input_dtypes=(I8, U8, I32, F32)),
    _spec("DynamicQuantizeLinear", (1, 1), input_dtypes=(F32,)),
    _spec("ConvInteger", (2, 4), attrs=("auto_pad", "dilations", "group",
                                        "kernel_shape", "pads", "strides"),
          input_dtypes=(I8, U8), output_dtype=I32),
    _spec("MatMulInteger", (2, 4), input_dtypes=(I8, U8), output_dtype=I32),
    _spec("QLinearConv", (8, 9), attrs=("auto_pad", "dilations", "group",
                                        "kernel_shape", "pads", "strides"),
          input_dtypes=(I8, U8, F32, I32)),
    _spec("QLinearMatMul", (8, 8), input_dtypes=(I8, U8, F32)),
    # ------------------------------------------------------------- wave 3E
    _spec("SequenceEmpty", (0, 0), attrs=("dtype",)),
    _spec("SequenceConstruct", (1, None), input_dtypes=(F32, I32, I64, I8, U8)),
    _spec("SequenceLength", (1, 1), output_dtype=I64),
    _spec("SequenceAt", (2, 2), index=(1,)),
    _spec("SequenceInsert", (2, 3), index=(2,)),
    _spec("SequenceErase", (1, 2), index=(1,)),
    _spec("SequenceMap", (1, None), attrs=("body",), required=("body",)),
    _spec("ConcatFromSequence", (1, 1), attrs=("axis", "new_axis"), required=("axis",)),
    _spec("SplitToSequence", (1, 2), attrs=("axis", "keepdims"), const=(1,)),
    _spec("Optional", (0, 1), attrs=("type",)),
    _spec("OptionalGetElement", (1, 1)),
    _spec("OptionalHasElement", (0, 1), output_dtype=I32),
    _spec("If", (1, 1), attrs=("else_branch", "then_branch"),
          required=("else_branch", "then_branch"), input_dtypes=(I32, F32, I64)),
    _spec("Loop", (2, None), attrs=("body",), required=("body",),
          input_dtypes=(I64, I32, F32, I8, U8)),
    _spec("Scan", (1, None), attrs=("body", "num_scan_inputs",
                                    "scan_input_axes", "scan_input_directions",
                                    "scan_output_axes", "scan_output_directions"),
          required=("body", "num_scan_inputs"),
          input_dtypes=(F32, I32, I64, I8, U8)),
    # ------------------------------------------------------------------ linear
    _spec("MatMul", (2, 2)),
    _spec("Gemm", (2, 3), attrs=("alpha", "beta", "transA", "transB")),
    _spec("FusedMatMul", (2, 2), attrs=("alpha", "transA", "transB", "transBatchA", "transBatchB")),
    # --------------------------------------------------------------- unary
    _spec("Relu", (1, 1)),
    _spec("Sigmoid", (1, 1)),
    _spec("Tanh", (1, 1)),
    _spec("Gelu", (1, 1), attrs=("approximate",)),
    _spec("Softplus", (1, 1)),
    _spec("Abs", (1, 1)),
    _spec("Sqrt", (1, 1)),
    _spec("Neg", (1, 1)),
    _spec("Erf", (1, 1)),
    _spec("Exp", (1, 1)),
    _spec("Log", (1, 1)),
    _spec("Floor", (1, 1)),
    _spec("Ceil", (1, 1)),
    _spec("Sin", (1, 1)),
    _spec("Cos", (1, 1)),
    _spec("Reciprocal", (1, 1)),
    _spec("Sign", (1, 1)),
    _spec("LeakyRelu", (1, 1), attrs=("alpha",)),
    _spec("Acos", (1, 1)),
    _spec("Asin", (1, 1)),
    _spec("Atan", (1, 1)),
    _spec("Asinh", (1, 1)),
    _spec("Acosh", (1, 1)),
    _spec("Atanh", (1, 1)),
    _spec("Sinh", (1, 1)),
    _spec("Cosh", (1, 1)),
    _spec("Tan", (1, 1)),
    _spec("Round", (1, 1), attrs=("decimals",)),
    _spec("Elu", (1, 1), attrs=("alpha",)),
    _spec("Celu", (1, 1), attrs=("alpha",)),
    _spec("Selu", (1, 1), attrs=("alpha", "gamma")),
    _spec("Mish", (1, 1)),
    _spec("HardSigmoid", (1, 1), attrs=("alpha", "beta")),
    _spec("HardSwish", (1, 1), attrs=("alpha",)),
    _spec("Softsign", (1, 1)),
    _spec("ThresholdedRelu", (1, 1), attrs=("alpha",)),
    _spec("Swish", (1, 1)),
    _spec("Shrink", (1, 1), attrs=("bias", "lambd")),
    _spec("Clip", (1, 3), attrs=("max", "min"), const=(1, 2)),
    _spec("PRelu", (2, 2)),
    _spec("Identity", (1, 1)),
    _spec("Cast", (1, 1), attrs=("to",), required=("to",), input_dtypes=(F32, I32, I64)),
    _spec("Not", (1, 1), input_dtypes=(I32,), output_dtype=I32),
    # -------------------------------------------------------------- binary
    _spec("Add", (2, 2)),
    _spec("Sub", (2, 2)),
    _spec("Mul", (2, 2)),
    _spec("Div", (2, 2)),
    _spec("Pow", (2, 2)),
    _spec("Mod", (2, 2), attrs=("fmod",)),
    _spec("Max", (2, None)),
    _spec("Min", (2, None)),
    _spec("Sum", (1, None)),
    _spec("Mean", (1, None)),
    _spec("BitwiseAnd", (2, 2), input_dtypes=(I32, I64), output_dtype=None),
    _spec("BitwiseOr", (2, 2), input_dtypes=(I32, I64), output_dtype=None),
    _spec("BitwiseXor", (2, 2), input_dtypes=(I32, I64), output_dtype=None),
    _spec("BitwiseNot", (1, 1), input_dtypes=(I32, I64), output_dtype=None),
    _spec("BitShift", (2, 2), attrs=("direction",), required=("direction",),
          input_dtypes=(I32, I64), output_dtype=None),
    _spec("Atan2", (2, 2)),
    _spec("IsNaN", (1, 1), output_dtype=I32),
    _spec("IsInf", (1, 1), attrs=("detect_positive", "detect_negative"),
          input_dtypes=(F32, I32, I64), output_dtype=I32),
    _spec("IsInfinity", (1, 1), attrs=("detect_positive", "detect_negative"),
          input_dtypes=(F32, I32, I64), output_dtype=I32),
    _spec("IsFinite", (1, 1), input_dtypes=(F32, I32, I64), output_dtype=I32),
    _spec("CastLike", (2, 2)),
    _spec("Less", (2, 2), input_dtypes=(F32, I32), output_dtype=I32),
    _spec("Greater", (2, 2), input_dtypes=(F32, I32), output_dtype=I32),
    _spec("LessOrEqual", (2, 2), input_dtypes=(F32, I32), output_dtype=I32),
    _spec("GreaterOrEqual", (2, 2), input_dtypes=(F32, I32), output_dtype=I32),
    _spec("Equal", (2, 2), input_dtypes=(F32, I32, I64), output_dtype=I32),
    _spec("And", (2, 2), input_dtypes=(I32,), output_dtype=I32),
    _spec("Or", (2, 2), input_dtypes=(I32,), output_dtype=I32),
    _spec("Xor", (2, 2), input_dtypes=(I32,), output_dtype=I32),
    _spec("Where", (3, 3), input_dtypes=(I32,)),
    # --------------------------------------------------------------- norm
    _spec("Dropout", (1, 3), attrs=("seed", "ratio", "is_test")),
    _spec("Scatter", (3, 3), attrs=("axis",), index=(1,)),
    _spec("Upsample", (1, 2), attrs=("mode", "scales", "width_scale", "height_scale"), const=(1,)),
    _spec("LpNormalization", (1, 1), attrs=("axis", "p")),
    _spec("GroupNormalization", (3, 3), attrs=("epsilon", "num_groups", "stash_type"), required=("num_groups",)),
    _spec("MeanVarianceNormalization", (1, 1), attrs=("axes",)),
    _spec("LRN", (1, 1), attrs=("alpha", "beta", "bias", "size"), required=("size",)),
    _spec("ReduceLogSum", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceLogSumExp", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("CenterCropPad", (2, 2), attrs=("axes",), const=(1,), ivec=(1,)),
    _spec("ReverseSequence", (2, 2), attrs=("batch_axis", "time_axis"), index=(1,)),
    _spec("CumSum", (2, 2), attrs=("exclusive", "reverse"), const=(1,), ivec=(1,)),
    _spec("InstanceNormalization", (2, 3), attrs=("epsilon",)),
    _spec("LayerNormalization", (2, 3), attrs=("axis", "epsilon", "stash_type")),
    _spec("BatchNormalization", (5, 5), attrs=("epsilon", "momentum", "training_mode"),
          ),
    _spec("Softmax", (1, 1), attrs=("axis",)),
    _spec("LogSoftmax", (1, 1), attrs=("axis",)),
    # -------------------------------------------------------------- reduce
    _spec("ReduceMean", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceSum", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceMax", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceMin", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceL2", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceProd", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceL1", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("ReduceSumSquare", (1, 2), attrs=("axes", "keepdims", "noop_with_empty_axes"), const=(1,),
          ivec=(1,)),
    _spec("Hardmax", (1, 2), attrs=("axis",), const=(1,),
          ivec=(1,)),
    # ------------------------------------------------------------- movement
    _spec("Gather", (2, 2), attrs=("axis",), index=(1,)),
    _spec("GatherElements", (2, 2), attrs=("axis",), index=(1,)),
    _spec("Concat", (1, None), attrs=("axis",), required=("axis",)),
    _spec("Split", (1, 2), attrs=("axis", "num_outputs", "split"), const=(1,), ivec=(1,)),
    _spec("Slice", (3, 5), const=(1, 2, 3, 4), ivec=(1, 2, 3, 4)),
    _spec("Pad", (2, 3), attrs=("mode",), const=(1, 2), ivec=(1,)),
    _spec("Transpose", (1, 1), attrs=("perm",)),
    _spec("Expand", (2, 2), const=(1,), ivec=(1,)),
    _spec("Tile", (2, 2), const=(1,), ivec=(1,)),
    _spec("Trilu", (1, 2), attrs=("upper",), const=(1,), ivec=(1,)),
    _spec("GatherND", (2, 2), attrs=("batch_dims",), index=(1,)),
    _spec("ScatterElements", (3, 4), attrs=("axis", "reduction"), index=(1,)),
    _spec("Compress", (2, 2), attrs=("axis",), index=(1,)),
    _spec("OneHot", (3, 3), attrs=("axis",), const=(1,), ivec=(1,)),
    _spec("SpaceToDepth", (1, 1), attrs=("blocksize", "mode"), required=("blocksize",)),
    _spec("DepthToSpace", (1, 1), attrs=("blocksize", "mode"), required=("blocksize",)),
    _spec("Resize", (1, 4), attrs=("coordinate_transformation_mode", "cubic_coeff_a",
                                   "exclude_outside", "extrapolation_value", "mode",
                                   "nearest_mode", "antialias", "keep_aspect_ratio_policy"),
          const=(1, 2, 3), ivec=(3,)),
    _spec("GridSample", (2, 2), attrs=("align_corners", "mode", "padding_mode")),
    _spec("ScatterND", (3, 3), attrs=("reduction",), index=(1,)),
    _spec("Reshape", (2, 2), attrs=("allowzero",), const=(1,), ivec=(1,)),
    _spec("Flatten", (1, 1), attrs=("axis",)),
    _spec("Squeeze", (1, 2), attrs=("axes",), const=(1,), ivec=(1,)),
    _spec("Unsqueeze", (1, 2), attrs=("axes",), const=(1,), ivec=(1,)),
    # --------------------------------------------------------------- pooling
    _spec("AveragePool", (1, 1), attrs=("auto_pad", "ceil_mode", "count_include_pad",
                                        "kernel_shape", "pads", "strides"),
          required=("kernel_shape",)),
    _spec("MaxPool", (1, 1), attrs=("auto_pad", "ceil_mode", "dilations", "kernel_shape",
                                    "pads", "storage_order", "strides"),
          required=("kernel_shape",)),
    _spec("GlobalAveragePool", (1, 1)),
    _spec("GlobalMaxPool", (1, 1)),
    _spec("GlobalLpPool", (1, 1), attrs=("p",)),
    _spec("LpPool", (1, 1), attrs=("auto_pad", "ceil_mode", "dilations", "kernel_shape",
                                   "p", "pads", "strides"), required=("kernel_shape",)),
    # ------------------------------------------------------- index / metadata
        _spec("Constant", (0, 0), attrs=("value",), required=("value",)),
        _spec("Shape", (1, 1), attrs=("start", "end"), output_dtype=I64),
    _spec("ConstantOfShape", (1, 1), attrs=("value",), const=(0,), ivec=(0,)),
    _spec("Range", (3, 3), input_dtypes=(F32, I32, I64)),
    _spec("NonZero", (1, 1), output_dtype=I64),
    _spec("TopK", (2, 2), attrs=("axis", "largest", "sorted"), const=(1,), ivec=(1,)),
    _spec("ArgMax", (1, 2), attrs=("axis", "keepdims", "select_last_index"), const=(1,), ivec=(1,)),
    _spec("ArgMin", (1, 2), attrs=("axis", "keepdims", "select_last_index"), const=(1,), ivec=(1,)),
    _spec("Size", (1, 1), output_dtype=I64),
    _spec("EyeLike", (1, 1), attrs=("dtype", "k")),
    # ------------------------------------------------------------- attention
    _spec("MultiHeadAttention", (3, 3), attrs=("num_heads", "mask_filter_value", "unidirectional"),
          required=("num_heads",)),
    # nchwc layout markers. The optimizer inserts them around fused Conv blocks to
    # describe a blocked channel layout; the universal lowering keeps NCHW, so these
    # are layout no-ops that must be admitted rather than treated as unknown ops.
    _spec("ReorderInput", (1, 1), attrs=("channels_last", "channels", "input_format")),
    _spec("ReorderOutput", (1, 1), attrs=("channels", "channels_last", "output_format")),
]

OPS: Dict[str, OpSpec] = {spec.name: spec for spec in _SPEC_LIST}

if len(OPS) != len(_SPEC_LIST):
    duplicates = len(_SPEC_LIST) - len(OPS)
    raise RuntimeError(f"duplicate operator names in registry: {duplicates}")

#: Operators the shipped model families need. Kept explicit so a regression in
#: the registry fails loudly instead of shrinking silently.
REQUIRED_FOR_SHIPPED_MODELS: FrozenSet[str] = frozenset({
    "Abs", "Add", "And", "AveragePool", "Cast", "Clip", "Concat", "ConstantOfShape",
    "Conv", "ConvTranspose", "Cos", "Div", "DmlFusedConv", "Equal", "Erf", "Exp",
    "Expand", "Flatten", "Floor", "Gather", "GatherElements", "Gelu", "Greater",
    "Identity", "InstanceNormalization", "LayerNormalization", "Less", "Log",
    "LogSoftmax", "MatMul", "MaxPool", "Mod", "Mul", "MultiHeadAttention", "Neg",
    "NonZero", "PRelu", "Pad", "Pow", "Range", "ReduceL2", "ReduceMean", "ReduceSum",
    "Relu", "Reshape", "Resize", "Shape", "Sigmoid", "Sin", "Slice", "Softmax",
    "Softplus", "SpaceToDepth", "Split", "Sqrt", "Squeeze", "Sub", "Tanh", "Tile",
    "TopK", "Transpose", "Unsqueeze", "Where", "GridSample",
})

_MISSING = REQUIRED_FOR_SHIPPED_MODELS - set(OPS)
if _MISSING:
    raise RuntimeError(f"registry is missing operators required by shipped models: {sorted(_MISSING)}")


#: Domains an op may legally appear in besides its own. The nchwc domain wraps
#: Conv/ConvTranspose in a fused layout that the universal lowering never reads:
#: the layout metadata is advisory, so admitting it as an alias keeps the v3.1
#: models (exported by the nchwc optimizer) loadable without rewriting the graph.
DOMAIN_ALIASES: Dict[str, FrozenSet[str]] = {
    "Conv": frozenset({"com.microsoft.nchwc"}),
    "ConvTranspose": frozenset({"com.microsoft.nchwc"}),
    "ReorderInput": frozenset({"com.microsoft.nchwc"}),
    "ReorderOutput": frozenset({"com.microsoft.nchwc"}),
    "Gelu": frozenset({"ai.onnx"}),
}


def require(name: str, domain: Optional[str] = None) -> OpSpec:
    """Return the spec for ``name`` or raise a diagnosable error."""
    spec = OPS.get(name)
    if spec is None:
        raise UnsupportedONNXOperatorError(
            f"Unsupported ONNX operator: {domain or 'ai.onnx'}::{name}. "
            f"Add an OpSpec to neural_universal/registry.py to admit it."
        )
    if not spec.implemented:
        raise UnsupportedONNXOperatorError(
            f"Operator {name} is registered but has no lowering implementation yet."
        )
    expected = spec.domain_expected()
    actual = domain or "ai.onnx"
    if actual != expected and actual not in DOMAIN_ALIASES.get(name, frozenset()):
        raise UnsupportedONNXOperatorError(
            f"{name} requires domain {expected}, got {actual}"
        )
    return spec


def implemented_names() -> Tuple[str, ...]:
    return tuple(sorted(name for name, spec in OPS.items() if spec.implemented))


__all__ = [
    "OpSpec",
    "OPS",
    "REQUIRED_FOR_SHIPPED_MODELS",
    "require",
    "implemented_names",
    "CUSTOM_DOMAINS",
    "STANDARD_DOMAINS",
]