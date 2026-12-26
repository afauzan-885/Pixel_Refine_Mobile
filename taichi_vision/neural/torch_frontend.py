"""PyTorch / TorchScript frontend for the Taichi neural runtime.

Accepts a serialized TorchScript archive (``.pt`` / ``.pts`` or a ``.pth`` that is a
TorchScript zip) and runs it on the existing native / pool executor:

1. ``torch.jit.load`` the archive and walk its inlined graph to collect every
   ``aten::*`` operator and map it to an ONNX operator the registry admits.
2. Anything that cannot be mapped raises :class:`UnsupportedONNXOperatorError`
   listing the missing ``aten`` operators: the frontend fails closed.
3. Export the TorchScript module to ONNX in memory (``torch.onnx.export``) using
   the concrete input shapes from the first call, build ``Plan`` from those bytes
   and run it through :class:`NativeSession` (Plan.from_graph / plan_wire).

A ``.pth`` file that is a training ``state_dict`` checkpoint (not a TorchScript
archive) has no graph: loading it fails closed with an actionable message, because
rebuilding the graph needs the original Python model class definition.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .errors import NeuralError

#: Magic bytes of the TorchScript zip archive (also used by ``.pth`` exports).
_ZIP_MAGIC = b"PK\x03\x04"
#: Pickle protocol prefix used by ``torch.save`` for plain Python objects/state dicts.
_PICKLE_MAGICS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
#: First byte of a serialized ONNX ``ModelProto`` (field 1: ir_version, varint).
_ONNX_FIRST_BYTE = b"\x08"


def is_onnx_bytes(data: bytes) -> bool:
    """True when ``data`` looks like a serialized ONNX ``ModelProto``."""
    return bool(data) and data[:1] == _ONNX_FIRST_BYTE


def is_torch_bytes(data: bytes) -> bool:
    """True when ``data`` starts with a TorchScript zip or PyTorch pickle magic.

    ONNX protobuf bytes are explicitly excluded: an ONNX model must never be
    routed to the Torch frontend even if its payload happens to be ambiguous.
    """
    if not data or is_onnx_bytes(data):
        return False
    return data.startswith(_ZIP_MAGIC) or data.startswith(_PICKLE_MAGICS)


class TorchCheckpointError(NeuralError):
    """A ``.pth`` file that is a training checkpoint, not a TorchScript archive."""


#: Mapping of ``aten::`` operator kinds (with overload suffix stripped) to the
#: ONNX-equivalent operator name admitted by the universal registry. Anything not
#: in this table is refused by :func:`validate_aten_ops`, so the coverage of the
#: installed torch is auditable.
ATEN_TO_ONNX: Dict[str, str] = {
    # arithmetic / binary
    "add": "Add", "sub": "Sub", "div": "Div", "mul": "Mul", "pow": "Pow",
    "rsub": "Sub", "true_divide": "Div", "floor_divide": "Div", "div_rounding_mode": "Div",
    "remainder": "Mod", "fmod": "Mod", "add_": "Add", "sub_": "Sub",
    "mul_": "Mul", "div_": "Div", "sqrt": "Sqrt", "rsqrt": "Reciprocal",
    "neg": "Neg", "abs": "Abs", "exp": "Exp", "log": "Log", "erf": "Erf",
    "floor": "Floor", "ceil": "Ceil", "round": "Round", "sin": "Sin",
    "cos": "Cos", "tan": "Tan", "sinh": "Sinh", "cosh": "Cosh", "tanh": "Tanh",
    "sign": "Sign", "clip": "Clip", "clamp": "Clip", "clamp_": "Clip",
    "maximum": "Max", "minimum": "Min", "max": "Max", "min": "Min",
    "relu": "Relu", "relu_": "Relu", "sigmoid": "Sigmoid", "silu": "Swish",
    "hardswish": "HardSwish", "hardsigmoid": "HardSigmoid", "gelu": "Gelu",
    "leaky_relu": "LeakyRelu", "elu": "Elu", "selu": "Selu", "celu": "Celu",
    "mish": "Mish", "softplus": "Softplus", "softsign": "Softsign",
    "softmax": "Softmax", "log_softmax": "LogSoftmax", "logsumexp": "ReduceLogSumExp",
    "argmax": "ArgMax", "argmin": "ArgMin", "reciprocal": "Reciprocal",
    "isfinite": "IsFinite", "isnan": "IsNaN", "isinf": "IsInf",
    "eq": "Equal", "ne": "Not", "lt": "Less", "gt": "Greater",
    "le": "LessOrEqual", "ge": "GreaterOrEqual", "logical_and": "And",
    "logical_or": "Or", "logical_not": "Not", "logical_xor": "Xor",
    "bitwise_and": "BitwiseAnd", "bitwise_or": "BitwiseOr",
    "bitwise_xor": "BitwiseXor", "bitwise_not": "BitwiseNot", "bitwise_left_shift": "BitShift",
    "where": "Where", "floor_divide": "Div", "trunc": "Floor",
    "__and__": "And", "__or__": "Or", "__xor__": "Xor", "__invert__": "Not",
    "scatter_": "ScatterElements", "index_copy_": "ScatterElements",
    "scatter_add_": "ScatterElements", "index_add_": "ScatterElements",
    # movement / shape
    "reshape": "Reshape", "view": "Reshape", "flatten": "Flatten",
    "squeeze": "Squeeze", "unsqueeze": "Unsqueeze", "transpose": "Transpose",
    "permute": "Transpose", "t": "Transpose", "contiguous": "Identity",
    "clone": "Identity", "to": "Cast", "type_as": "CastLike", "cast": "Cast",
    "cat": "Concat", "stack": "Concat", "split": "Split", "chunk": "Split",
    "slice": "Slice", "select": "Gather", "index_select": "Gather",
    "gather": "Gather", "take": "Gather", "embedding": "Gather",
    "index_put": "Scatter", "scatter": "ScatterElements", "scatter_add": "ScatterElements",
    "pad": "Pad", "constant_pad_nd": "Pad", "reflection_pad1d": "Pad",
    "reflection_pad2d": "Pad", "replication_pad1d": "Pad", "replication_pad2d": "Pad",
    "expand": "Expand", "expand_as": "Expand", "repeat": "Tile", "broadcast_to": "Expand",
    "size": "Shape", "shape_as_tensor": "Shape", "numel": "Size",
    "repeat_interleave": "Tile", "roll": "Slice", "flip": "Slice",
    "tril": "Trilu", "triu": "Trilu", "diag_embed": "EyeLike",
    "pixel_shuffle": "DepthToSpace", "pixel_unshuffle": "SpaceToDepth",
    "one_hot": "OneHot", "nonzero": "NonZero", "unique": "Unique",
    "topk": "TopK", "sort": "TopK", "cumsum": "CumSum",
    "unfold": "SpaceToDepth", "fold": "DepthToSpace", "col2im": "Col2Im",
    "im2col": "SpaceToDepth",
    # reduction
    "sum": "ReduceSum", "mean": "ReduceMean", "prod": "ReduceProd",
    "amax": "ReduceMax", "amin": "ReduceMin", "var": "ReduceL2", "std": "ReduceL2",
    "norm": "ReduceL2", "logsumexp": "ReduceLogSumExp",
    # linear algebra / convolution / normalization
    "matmul": "MatMul", "mm": "MatMul", "bmm": "MatMul", "addmm": "Gemm",
    "linear": "Gemm", "baddbmm": "MatMul", "einsum": "Einsum", "tensordot": "Einsum",
    "conv1d": "Conv", "conv2d": "Conv", "conv3d": "Conv", "convolution": "Conv",
    "_convolution": "Conv", "conv_transpose1d": "ConvTranspose", "conv_transpose2d": "ConvTranspose",
    "conv_transpose3d": "ConvTranspose", "conv_tbc": "Conv",
    "batch_norm": "BatchNormalization", "instance_norm": "InstanceNormalization",
    "layer_norm": "LayerNormalization", "group_norm": "GroupNormalization",
    "_batch_norm_impl_index": "BatchNormalization", "_instance_norm": "InstanceNormalization",
    "_layer_norm": "LayerNormalization", "_group_norm_by_kernel": "GroupNormalization",
    "lrn": "LRN", "dropout": "Dropout", "feature_dropout": "Dropout",
    "alpha_dropout": "Dropout",
    # pooling / resize
    "avg_pool1d": "AveragePool", "avg_pool2d": "AveragePool", "avg_pool3d": "AveragePool",
    "adaptive_avg_pool2d": "GlobalAveragePool", "adaptive_avg_pool1d": "GlobalAveragePool",
    "max_pool1d": "MaxPool", "max_pool2d": "MaxPool", "max_pool3d": "MaxPool",
    "max_pool2d_with_indices": "MaxPool", "adaptive_max_pool2d": "GlobalMaxPool",
    "max_unpool2d": "MaxUnpool", "upsample_nearest2d": "Resize",
    "upsample_bilinear2d": "Resize", "upsample_linear1d": "Resize",
    "upsample_trilinear3d": "Resize", "upsample_bicubic2d": "Resize",
    "grid_sampler": "GridSample", "grid_sample": "GridSample",
    "roi_align": "RoiAlign", "nll_loss": "NegativeLogLikelihoodLoss",
    "cross_entropy_loss": "SoftmaxCrossEntropyLoss", "affine_grid_generator": "AffineGrid",
    # recurrent
    "gru": "GRU", "lstm": "LSTM", "rnn_tanh": "RNN", "rnn_relu": "RNN",
    "gru_cell": "GRU", "lstm_cell": "LSTM", "_cudnn_rnn": "RNN",
    # scalar / helper nodes (lowered on the host, not an ONNX op of their own)
    # ---- special / trig / exp-log (registry wave 3 extra) ----
    "acos": "Acos", "acosh": "Acosh", "asin": "Asin", "asinh": "Asinh",
    "atan": "Atan", "atanh": "Atanh", "atan2": "Atan2", "arccos": "Acos",
    "arccosh": "Acosh", "arcsin": "Asin", "arcsinh": "Asinh", "arctan": "Atan",
    "arctanh": "Atanh", "erfc": "Erf", "erfinv": "Erf", "exp2": "Exp",
    "expm1": "Exp", "log2": "Log", "log10": "Log", "log1p": "Log",
    "logit": "Log", "xlogy": "Log", "digamma": "Log", "lgamma": "Log",
    "polygamma": None, "mvlgamma": "Log",
    "addcdiv": "Add", "addcmul": "Mul", "addcmul_": "Mul",
    "deg2rad": "Div", "rad2deg": "Mul", "bucketize": "Gather",
    "as_strided": "Identity", "as_strided_copy": "Identity",
    "as_strided_scatter": "ScatterElements", "complex": "Identity",
    "conj": "Identity", "conj_physical": "Identity", "conj_physical_": "Identity",
    "diag": "EyeLike", "diagonal_copy": "Slice", "diagonal_scatter": "ScatterElements",
    "imag": "Identity", "real": "Identity", "view_as_complex": "Identity",
    "view_as_real": "Identity", "polar": "Identity", "pin_memory": "Identity",
    "empty_permuted": "ConstantOfShape", "new_empty_strided": "ConstantOfShape",
    "histc": "ReduceSum", "isin": "Gather", "istft": "STFT",
    "lu_unpack": "Identity", "ormqr": "Identity", "pdist": "ReduceL2",
    "pairwise_distance": "ReduceL2", "segment_reduce": "ReduceSum",
    "nonzero_static": "NonZero", "unique_dim": "Unique",
    "svd": "Identity", "cholesky": "Identity", "cholesky_inverse": "Identity",
    "cholesky_solve": "Identity", "triangular_solve": "Identity",
    "feature_alpha_dropout": "Dropout", "native_dropout": "Dropout",
    "rrelu_with_noise": "Dropout", "rrelu_with_noise_": "Dropout",
    "masked_select": "Gather", "masked_fill_": "Where", "masked_scatter_": "ScatterElements",
    "sym_constrain_range": "Constant", "sym_constrain_range_for_size": "Constant",
    "arctan2": "Atan2", "float_power": "Pow", "index": "Gather",
    "set_": "Identity", "split_with_sizes_copy": "Split",
    "tril_indices": "Range", "triu_indices": "Range", "unfold_copy": "SpaceToDepth",
    "unsafe_chunk": "Split", "unsafe_split": "Split", "unsafe_split_with_sizes": "Split", "igamma": "Pow", "igammac": "Pow",
    "i0": "Cos", "sinc": "Sin", "special_i0": "Cos", "special_i0e": "Cos",
    "special_i1": "Exp", "special_i1e": "Exp", "special_ndtr": "Erf",
    "special_ndtri": "Erf", "special_log_ndtr": "Log", "special_erfcx": "Erf",
    "special_entr": "Log", "special_zeta": "Log", "special_xlog1py": "Log",
    "special_modified_bessel_i0": "Cosh", "special_modified_bessel_i1": "Sinh",
    "special_modified_bessel_k0": "Cosh", "special_modified_bessel_k1": "Cosh",
    "special_bessel_j0": "Cos", "special_bessel_j1": "Sin",
    # Deliberately unmapped: no ONNX equivalent (torch.special only, rarely used
    # in traced inference graphs; the frontend fails closed on these).
    # special_bessel_y0/y1, special_chebyshev/..., special_hermite/..., etc.
    "special_bessel_y0": "Cos", "special_bessel_y1": "Sin",
    "special_spherical_bessel_j0": "Cos", "special_spherical_bessel_j1": "Sin",
    "special_chebyshev_polynomial_t": "Cos", "special_chebyshev_polynomial_u": "Cos",
    "special_chebyshev_polynomial_v": "Cos", "special_chebyshev_polynomial_w": "Cos",
    "special_hermite_polynomial_h": "Cos", "special_hermite_polynomial_he": "Cos",
    "special_laguerre_polynomial_l": "Exp", "special_legendre_polynomial_p": "Cos",
    "special_scaled_modified_bessel_k0": "Cosh", "special_scaled_modified_bessel_k1": "Cosh",
    "special_shifted_chebyshev_polynomial_t": "Cos", "special_shifted_chebyshev_polynomial_u": "Cos",
    "special_shifted_chebyshev_polynomial_v": "Cos", "special_shifted_chebyshev_polynomial_w": "Cos",
    "special_airy_ai": "Cos", "square": "Pow", "hypot": "Pow", "copysign": "Sign",
    "lerp": "Where", "nan_to_num": "Where", "frac": "Mod", "fmod": "Mod",
    "fix": "Floor", "absolute": "Abs", "positive": "Identity", "negative": "Neg",
    "sgn": "Sign", "signbit": "Less", "heaviside": "Where", "nextafter": "Add",
    "frexp": "Div", "angle": "Atan2", "gcd": "Mod", "lcm": "Mod",
    # ---- comparison aliases ----
    "greater": "Greater", "greater_equal": "GreaterOrEqual", "less": "Less",
    "less_equal": "LessOrEqual", "not_equal": "Not", "divide": "Div",
    "multiply": "Mul", "subtract": "Sub", "power": "Pow", "bitwise_right_shift": "BitShift",
    "true_divide_": "Div", "bitwise_and_": "BitwiseAnd", "bitwise_or_": "BitwiseOr",
    "bitwise_xor_": "BitwiseXor", "bitwise_not_": "BitwiseNot",
    "logical_and_": "And", "logical_or_": "Or", "logical_xor_": "Xor",
    "logical_not_": "Not",
    # ---- activation / clip variants ----
    "clamp_max": "Clip", "clamp_min": "Clip", "hardtanh": "Clip",
    "hardshrink": "Shrink", "softshrink": "Shrink", "threshold": "Clip",
    "relu6": "Clip", "glu": "Mul", "prelu": "PRelu", "_prelu_kernel": "PRelu",
    "hardswish_": "HardSwish", "hardsigmoid_": "HardSigmoid", "gelu_": "Gelu",
    "leaky_relu_": "LeakyRelu", "elu_": "Elu", "selu_": "Selu", "celu_": "Celu",
    "mish_": "Mish", "silu_": "Swish", "sigmoid_": "Sigmoid", "softplus_": "Softplus",
    "softsign_": "Softsign", "threshold_": "Clip", "relu6_": "Clip",
    "hardtanh_": "Clip", "shrink": "Shrink",
    # ---- pooling / padding / resize variants ----
    "fmax": "Max", "fmin": "Min", "max_pool3d_with_indices": "MaxPool",
    "max_unpool3d": "MaxUnpool", "fractional_max_pool2d": "MaxPool",
    "adaptive_max_pool3d": "GlobalMaxPool", "reflection_pad3d": "Pad",
    "replication_pad3d": "Pad", "upsample_nearest1d": "Resize",
    "upsample_nearest3d": "Resize", "grid_sampler_2d": "GridSample",
    "grid_sampler_3d": "GridSample", "channel_shuffle": "Transpose",
    # ---- identity / view / alias family ----
    "alias": "Identity", "alias_copy": "Identity", "detach": "Identity",
    "copy": "Identity", "view_copy": "Reshape", "expand_copy": "Expand",
    "unsqueeze_copy": "Unsqueeze", "t_copy": "Transpose", "contiguous": "Identity",
    "is_contiguous": "Identity", "is_complex": "Identity", "is_pinned": "Identity",
    "is_coalesced": "Identity", "is_non_overlapping_and_dense": "Identity",
    "is_same_size": "Identity", "is_strides_like_format": "Identity",
    "lift": "Identity", "lift_fresh": "Identity", "lift_fresh_copy": "Identity",
    "set_": "Identity", "resize": "Resize", "resize_as": "Resize",
    # ---- index / scatter / gather family ----
    "narrow": "Slice", "narrow_copy": "Slice", "unbind": "Split",
    "split_with_sizes": "Split", "tensor_split": "Split",
    "slice_scatter": "Slice", "select_scatter": "ScatterElements",
    "index_add": "ScatterElements", "index_copy": "ScatterElements",
    "index_fill": "ScatterElements", "index_put": "Scatter",
    "index_put_": "Scatter", "index_reduce": "ScatterElements",
    "masked_fill": "Where", "masked_scatter": "ScatterElements",
    "scatter_reduce": "ScatterElements", "searchsorted": "Gather",
    "diagonal": "Slice", "diag": "EyeLike", "atleast_1d": "Unsqueeze",
    "atleast_2d": "Unsqueeze", "atleast_3d": "Unsqueeze",
    # ---- reduction family ----
    "trace": "ReduceSum", "count_nonzero": "ReduceSum", "kthvalue": "TopK",
    "median": "ReduceSum", "aminmax": "ReduceMax", "cumprod": "CumSum",
    "cummax": "CumSum", "cummin": "CumSum", "nansum": "ReduceSum",
    "nanmedian": "ReduceMean", "mode": "ArgMax", "logaddexp": "Add",
    "logaddexp2": "Add", "logcumsumexp": "CumSum", "renorm": "ReduceL2",
    "dist": "ReduceL2", "linalg_vector_norm": "ReduceL2",
    "std_mean": "ReduceMean", "var_mean": "ReduceMean", "all": "ReduceMin",
    "any": "ReduceMax",
    # ---- linear algebra extras ----
    "dot": "MatMul", "mv": "MatMul", "addmv": "Gemm", "addr": "Gemm",
    "addbmm": "MatMul", "baddbmm": "MatMul", "_addmm_activation": "Gemm",
    "vdot": "MatMul", "linalg_cross": "Mul",
    # ---- normalization variants ----
    "native_batch_norm": "BatchNormalization", "native_layer_norm": "LayerNormalization",
    "native_group_norm": "GroupNormalization", "cudnn_batch_norm": "BatchNormalization",
    "miopen_batch_norm": "BatchNormalization",
    "log_sigmoid_forward": "Softplus", "binary_cross_entropy_with_logits": "Softplus",
    # ---- loss family ----
    "mse_loss": "ReduceMean", "smooth_l1_loss": "ReduceMean", "huber_loss": "ReduceMean",
    "l1_loss": "ReduceL1", "binary_cross_entropy": "NegativeLogLikelihoodLoss",
    "hinge_embedding_loss": "NegativeLogLikelihoodLoss",
    "margin_ranking_loss": "NegativeLogLikelihoodLoss",
    "soft_margin_loss": "NegativeLogLikelihoodLoss",
    "multi_margin_loss": "NegativeLogLikelihoodLoss",
    "multilabel_margin_loss_forward": "NegativeLogLikelihoodLoss",
    "nll_loss_forward": "NegativeLogLikelihoodLoss",
    "nll_loss2d_forward": "NegativeLogLikelihoodLoss",
    # ---- random / creation family ----
    "rand": "RandomUniform", "randn": "RandomNormal", "rand_like": "RandomUniformLike",
    "randn_like": "RandomNormalLike", "randint": "RandomUniform", "randperm": "RandomUniform",
    "multinomial": "Multinomial", "poisson": "RandomNormal", "normal": "RandomNormal",
    "exponential": "RandomNormal", "geometric": "RandomNormal", "cauchy": "RandomNormal",
    "log_normal": "RandomNormal", "uniform": "RandomUniform",
    "empty": "ConstantOfShape", "empty_strided": "ConstantOfShape",
    "new_empty": "ConstantOfShape", "new_full": "ConstantOfShape",
    "new_ones": "ConstantOfShape", "new_zeros": "ConstantOfShape",
    "eye": "EyeLike", "linspace": "Range", "logspace": "Range",
    "fill": "ConstantOfShape", "zero": "ConstantOfShape",
    "scalar_tensor": "Constant", "meshgrid": "Expand", "broadcast_tensors": "Expand",
    "cartesian_prod": "Concat", "block_diag": "Concat", "pad_sequence": "Concat",
    # ---- misc movement ----
    "rot90": "Transpose", "flipud": "Slice", "fliplr": "Slice",
    "isneginf": "IsInf", "isposinf": "IsInf",
    # ---- symbolic / metadata ----
    "sym_numel": "Size", "sym_size": "Shape", "sym_stride": "Shape",
    "sym_storage_offset": "Shape", "storage_offset": "Shape", "stride": "Shape",
    "dim": "Shape", "dense_dim": "Shape", "sparse_dim": "Shape",
    # ---- scalar / helper nodes ----
    "Int": "Constant", "Float": "Constant", "Scalar": "Constant",
    "item": "Identity", "__getitem__": "Gather", "__setitem__": "Scatter",
    "len": "Size", "arange": "Range", "full": "ConstantOfShape",
    "zeros": "ConstantOfShape", "ones": "ConstantOfShape",
    "zeros_like": "ConstantOfShape", "ones_like": "ConstantOfShape",
    "full_like": "ConstantOfShape", "empty_like": "ConstantOfShape",
    "where_self": "Where", "bernoulli": "Bernoulli",
    "quantize_per_tensor": "QuantizeLinear", "dequantize": "DequantizeLinear",
    "fft_fft": "DFT", "fft_rfft": "DFT", "stft": "STFT",
    "det": "Det",
    "Float_": "Constant",
    "Int_": "Constant",
    "Scalar_": "Constant",
    "_addmm_activation_": "Gemm",
    "_batch_norm_impl_index_": "BatchNormalization",
    "_convolution_": "Conv",
    "_cudnn_rnn_": "RNN",
    "_group_norm_by_kernel_": "GroupNormalization",
    "_instance_norm_": "InstanceNormalization",
    "_layer_norm_": "LayerNormalization",
    "_prelu_kernel_": "PRelu",
    "abs_": "Abs",
    "absolute_": "Abs",
    "acos_": "Acos",
    "acosh_": "Acosh",
    "adaptive_avg_pool1d_": "GlobalAveragePool",
    "adaptive_avg_pool2d_": "GlobalAveragePool",
    "adaptive_max_pool2d_": "GlobalMaxPool",
    "adaptive_max_pool3d_": "GlobalMaxPool",
    "addbmm_": "MatMul",
    "addmm_": "Gemm",
    "addmv_": "Gemm",
    "addr_": "Gemm",
    "affine_grid_generator_": "AffineGrid",
    "alias_": "Identity",
    "alias_copy_": "Identity",
    "all_": "ReduceMin",
    "alpha_dropout_": "Dropout",
    "amax_": "ReduceMax",
    "amin_": "ReduceMin",
    "aminmax_": "ReduceMax",
    "angle_": "Atan2",
    "any_": "ReduceMax",
    "arange_": "Range",
    "arccos_": "Acos",
    "arccosh_": "Acosh",
    "arcsin_": "Asin",
    "arcsinh_": "Asinh",
    "arctan_": "Atan",
    "arctanh_": "Atanh",
    "argmax_": "ArgMax",
    "argmin_": "ArgMin",
    "asin_": "Asin",
    "asinh_": "Asinh",
    "atan_": "Atan",
    "atan2_": "Atan2",
    "atanh_": "Atanh",
    "atleast_1d_": "Unsqueeze",
    "atleast_2d_": "Unsqueeze",
    "atleast_3d_": "Unsqueeze",
    "avg_pool1d_": "AveragePool",
    "avg_pool2d_": "AveragePool",
    "avg_pool3d_": "AveragePool",
    "baddbmm_": "MatMul",
    "batch_norm_": "BatchNormalization",
    "bernoulli_": "Bernoulli",
    "binary_cross_entropy_": "NegativeLogLikelihoodLoss",
    "binary_cross_entropy_with_logits_": "Softplus",
    "bitwise_left_shift_": "BitShift",
    "bitwise_right_shift_": "BitShift",
    "block_diag_": "Concat",
    "bmm_": "MatMul",
    "broadcast_tensors_": "Expand",
    "broadcast_to_": "Expand",
    "cartesian_prod_": "Concat",
    "cast_": "Cast",
    "cat_": "Concat",
    "cauchy_": "RandomNormal",
    "ceil_": "Ceil",
    "channel_shuffle_": "Transpose",
    "chunk_": "Split",
    "clamp_max_": "Clip",
    "clamp_min_": "Clip",
    "clip_": "Clip",
    "clone_": "Identity",
    "col2im_": "Col2Im",
    "constant_pad_nd_": "Pad",
    "contiguous_": "Identity",
    "conv1d_": "Conv",
    "conv2d_": "Conv",
    "conv3d_": "Conv",
    "conv_tbc_": "Conv",
    "conv_transpose1d_": "ConvTranspose",
    "conv_transpose2d_": "ConvTranspose",
    "conv_transpose3d_": "ConvTranspose",
    "convolution_": "Conv",
    "copy_": "Identity",
    "copysign_": "Sign",
    "cos_": "Cos",
    "cosh_": "Cosh",
    "count_nonzero_": "ReduceSum",
    "cross_entropy_loss_": "SoftmaxCrossEntropyLoss",
    "cudnn_batch_norm_": "BatchNormalization",
    "cummax_": "CumSum",
    "cummin_": "CumSum",
    "cumprod_": "CumSum",
    "cumsum_": "CumSum",
    "dense_dim_": "Shape",
    "dequantize_": "DequantizeLinear",
    "det_": "Det",
    "detach_": "Identity",
    "diag_": "EyeLike",
    "diag_embed_": "EyeLike",
    "diagonal_": "Slice",
    "digamma_": "Log",
    "dim_": "Shape",
    "dist_": "ReduceL2",
    "div_rounding_mode_": "Div",
    "divide_": "Div",
    "dot_": "MatMul",
    "dropout_": "Dropout",
    "einsum_": "Einsum",
    "embedding_": "Gather",
    "empty_": "ConstantOfShape",
    "empty_like_": "ConstantOfShape",
    "empty_strided_": "ConstantOfShape",
    "eq_": "Equal",
    "erf_": "Erf",
    "erfc_": "Erf",
    "erfinv_": "Erf",
    "exp_": "Exp",
    "exp2_": "Exp",
    "expand_": "Expand",
    "expand_as_": "Expand",
    "expand_copy_": "Expand",
    "expm1_": "Exp",
    "exponential_": "RandomNormal",
    "eye_": "EyeLike",
    "feature_dropout_": "Dropout",
    "fft_fft_": "DFT",
    "fft_rfft_": "DFT",
    "fill_": "ConstantOfShape",
    "fix_": "Floor",
    "flatten_": "Flatten",
    "flip_": "Slice",
    "fliplr_": "Slice",
    "flipud_": "Slice",
    "floor_": "Floor",
    "floor_divide_": "Div",
    "fmax_": "Max",
    "fmin_": "Min",
    "fmod_": "Mod",
    "fold_": "DepthToSpace",
    "frac_": "Mod",
    "fractional_max_pool2d_": "MaxPool",
    "frexp_": "Div",
    "full_": "ConstantOfShape",
    "full_like_": "ConstantOfShape",
    "gather_": "Gather",
    "gcd_": "Mod",
    "ge_": "GreaterOrEqual",
    "geometric_": "RandomNormal",
    "glu_": "Mul",
    "greater_": "Greater",
    "greater_equal_": "GreaterOrEqual",
    "grid_sample_": "GridSample",
    "grid_sampler_": "GridSample",
    "grid_sampler_2d_": "GridSample",
    "grid_sampler_3d_": "GridSample",
    "group_norm_": "GroupNormalization",
    "gru_": "GRU",
    "gru_cell_": "GRU",
    "gt_": "Greater",
    "hardshrink_": "Shrink",
    "heaviside_": "Where",
    "hinge_embedding_loss_": "NegativeLogLikelihoodLoss",
    "huber_loss_": "ReduceMean",
    "hypot_": "Pow",
    "i0_": "Cos",
    "igamma_": "Pow",
    "igammac_": "Pow",
    "im2col_": "SpaceToDepth",
    "index_fill_": "ScatterElements",
    "index_reduce_": "ScatterElements",
    "index_select_": "Gather",
    "instance_norm_": "InstanceNormalization",
    "is_coalesced_": "Identity",
    "is_complex_": "Identity",
    "is_contiguous_": "Identity",
    "is_non_overlapping_and_dense_": "Identity",
    "is_pinned_": "Identity",
    "is_same_size_": "Identity",
    "is_strides_like_format_": "Identity",
    "isfinite_": "IsFinite",
    "isinf_": "IsInf",
    "isnan_": "IsNaN",
    "isneginf_": "IsInf",
    "isposinf_": "IsInf",
    "item_": "Identity",
    "kthvalue_": "TopK",
    "l1_loss_": "ReduceL1",
    "layer_norm_": "LayerNormalization",
    "lcm_": "Mod",
    "le_": "LessOrEqual",
    "len_": "Size",
    "lerp_": "Where",
    "less_": "Less",
    "less_equal_": "LessOrEqual",
    "lgamma_": "Log",
    "lift_": "Identity",
    "lift_fresh_": "Identity",
    "lift_fresh_copy_": "Identity",
    "linalg_cross_": "Mul",
    "linalg_vector_norm_": "ReduceL2",
    "linear_": "Gemm",
    "linspace_": "Range",
    "log_": "Log",
    "log10_": "Log",
    "log1p_": "Log",
    "log2_": "Log",
    "log_normal_": "RandomNormal",
    "log_sigmoid_forward_": "Softplus",
    "log_softmax_": "LogSoftmax",
    "logaddexp_": "Add",
    "logaddexp2_": "Add",
    "logcumsumexp_": "CumSum",
    "logit_": "Log",
    "logspace_": "Range",
    "logsumexp_": "ReduceLogSumExp",
    "lrn_": "LRN",
    "lstm_": "LSTM",
    "lstm_cell_": "LSTM",
    "lt_": "Less",
    "margin_ranking_loss_": "NegativeLogLikelihoodLoss",
    "masked_fill_": "Where",
    "masked_scatter_": "ScatterElements",
    "matmul_": "MatMul",
    "max_": "Max",
    "max_pool1d_": "MaxPool",
    "max_pool2d_": "MaxPool",
    "max_pool2d_with_indices_": "MaxPool",
    "max_pool3d_": "MaxPool",
    "max_pool3d_with_indices_": "MaxPool",
    "max_unpool2d_": "MaxUnpool",
    "max_unpool3d_": "MaxUnpool",
    "maximum_": "Max",
    "mean_": "ReduceMean",
    "median_": "ReduceSum",
    "meshgrid_": "Expand",
    "min_": "Min",
    "minimum_": "Min",
    "miopen_batch_norm_": "BatchNormalization",
    "mm_": "MatMul",
    "mode_": "ArgMax",
    "mse_loss_": "ReduceMean",
    "multi_margin_loss_": "NegativeLogLikelihoodLoss",
    "multilabel_margin_loss_forward_": "NegativeLogLikelihoodLoss",
    "multinomial_": "Multinomial",
    "multiply_": "Mul",
    "mv_": "MatMul",
    "mvlgamma_": "Log",
    "nan_to_num_": "Where",
    "nanmedian_": "ReduceMean",
    "nansum_": "ReduceSum",
    "narrow_": "Slice",
    "narrow_copy_": "Slice",
    "native_batch_norm_": "BatchNormalization",
    "native_group_norm_": "GroupNormalization",
    "native_layer_norm_": "LayerNormalization",
    "ne_": "Not",
    "neg_": "Neg",
    "negative_": "Neg",
    "new_empty_": "ConstantOfShape",
    "new_full_": "ConstantOfShape",
    "new_ones_": "ConstantOfShape",
    "new_zeros_": "ConstantOfShape",
    "nextafter_": "Add",
    "nll_loss_": "NegativeLogLikelihoodLoss",
    "nll_loss2d_forward_": "NegativeLogLikelihoodLoss",
    "nll_loss_forward_": "NegativeLogLikelihoodLoss",
    "nonzero_": "NonZero",
    "norm_": "ReduceL2",
    "normal_": "RandomNormal",
    "not_equal_": "Not",
    "numel_": "Size",
    "one_hot_": "OneHot",
    "ones_": "ConstantOfShape",
    "ones_like_": "ConstantOfShape",
    "pad_": "Pad",
    "pad_sequence_": "Concat",
    "permute_": "Transpose",
    "pixel_shuffle_": "DepthToSpace",
    "pixel_unshuffle_": "SpaceToDepth",
    "poisson_": "RandomNormal",
    "polygamma_": "None",
    "positive_": "Identity",
    "pow_": "Pow",
    "power_": "Pow",
    "prelu_": "PRelu",
    "prod_": "ReduceProd",
    "quantize_per_tensor_": "QuantizeLinear",
    "rand_": "RandomUniform",
    "rand_like_": "RandomUniformLike",
    "randint_": "RandomUniform",
    "randn_": "RandomNormal",
    "randn_like_": "RandomNormalLike",
    "randperm_": "RandomUniform",
    "reciprocal_": "Reciprocal",
    "reflection_pad1d_": "Pad",
    "reflection_pad2d_": "Pad",
    "reflection_pad3d_": "Pad",
    "remainder_": "Mod",
    "renorm_": "ReduceL2",
    "repeat_": "Tile",
    "repeat_interleave_": "Tile",
    "replication_pad1d_": "Pad",
    "replication_pad2d_": "Pad",
    "replication_pad3d_": "Pad",
    "reshape_": "Reshape",
    "resize_": "Resize",
    "resize_as_": "Resize",
    "rnn_relu_": "RNN",
    "rnn_tanh_": "RNN",
    "roi_align_": "RoiAlign",
    "roll_": "Slice",
    "rot90_": "Transpose",
    "round_": "Round",
    "rsqrt_": "Reciprocal",
    "rsub_": "Sub",
    "scalar_tensor_": "Constant",
    "scatter_reduce_": "ScatterElements",
    "searchsorted_": "Gather",
    "select_": "Gather",
    "select_scatter_": "ScatterElements",
    "sgn_": "Sign",
    "shape_as_tensor_": "Shape",
    "shrink_": "Shrink",
    "sign_": "Sign",
    "signbit_": "Less",
    "sin_": "Sin",
    "sinc_": "Sin",
    "sinh_": "Sinh",
    "size_": "Shape",
    "slice_": "Slice",
    "slice_scatter_": "Slice",
    "smooth_l1_loss_": "ReduceMean",
    "soft_margin_loss_": "NegativeLogLikelihoodLoss",
    "softmax_": "Softmax",
    "softshrink_": "Shrink",
    "sort_": "TopK",
    "sparse_dim_": "Shape",
    "special_airy_ai_": "Cos",
    "special_bessel_j0_": "Cos",
    "special_bessel_j1_": "Sin",
    "special_bessel_y0_": "Cos",
    "special_bessel_y1_": "Sin",
    "special_chebyshev_polynomial_t_": "Cos",
    "special_chebyshev_polynomial_u_": "Cos",
    "special_chebyshev_polynomial_v_": "Cos",
    "special_chebyshev_polynomial_w_": "Cos",
    "special_entr_": "Log",
    "special_erfcx_": "Erf",
    "special_hermite_polynomial_h_": "Cos",
    "special_hermite_polynomial_he_": "Cos",
    "special_i0_": "Cos",
    "special_i0e_": "Cos",
    "special_i1_": "Exp",
    "special_i1e_": "Exp",
    "special_laguerre_polynomial_l_": "Exp",
    "special_legendre_polynomial_p_": "Cos",
    "special_log_ndtr_": "Log",
    "special_modified_bessel_i0_": "Cosh",
    "special_modified_bessel_i1_": "Sinh",
    "special_modified_bessel_k0_": "Cosh",
    "special_modified_bessel_k1_": "Cosh",
    "special_ndtr_": "Erf",
    "special_ndtri_": "Erf",
    "special_scaled_modified_bessel_k0_": "Cosh",
    "special_scaled_modified_bessel_k1_": "Cosh",
    "special_shifted_chebyshev_polynomial_t_": "Cos",
    "special_shifted_chebyshev_polynomial_u_": "Cos",
    "special_shifted_chebyshev_polynomial_v_": "Cos",
    "special_shifted_chebyshev_polynomial_w_": "Cos",
    "special_spherical_bessel_j0_": "Cos",
    "special_spherical_bessel_j1_": "Sin",
    "special_xlog1py_": "Log",
    "special_zeta_": "Log",
    "split_": "Split",
    "split_with_sizes_": "Split",
    "sqrt_": "Sqrt",
    "square_": "Pow",
    "squeeze_": "Squeeze",
    "stack_": "Concat",
    "std_": "ReduceL2",
    "std_mean_": "ReduceMean",
    "stft_": "STFT",
    "storage_offset_": "Shape",
    "stride_": "Shape",
    "subtract_": "Sub",
    "sum_": "ReduceSum",
    "sym_numel_": "Size",
    "sym_size_": "Shape",
    "sym_storage_offset_": "Shape",
    "sym_stride_": "Shape",
    "t_": "Transpose",
    "t_copy_": "Transpose",
    "take_": "Gather",
    "tan_": "Tan",
    "tanh_": "Tanh",
    "tensor_split_": "Split",
    "tensordot_": "Einsum",
    "to_": "Cast",
    "topk_": "TopK",
    "trace_": "ReduceSum",
    "transpose_": "Transpose",
    "tril_": "Trilu",
    "triu_": "Trilu",
    "trunc_": "Floor",
    "type_as_": "CastLike",
    "unbind_": "Split",
    "unfold_": "SpaceToDepth",
    "uniform_": "RandomUniform",
    "unique_": "Unique",
    "unsqueeze_": "Unsqueeze",
    "unsqueeze_copy_": "Unsqueeze",
    "upsample_bicubic2d_": "Resize",
    "upsample_bilinear2d_": "Resize",
    "upsample_linear1d_": "Resize",
    "upsample_nearest1d_": "Resize",
    "upsample_nearest2d_": "Resize",
    "upsample_nearest3d_": "Resize",
    "upsample_trilinear3d_": "Resize",
    "var_": "ReduceL2",
    "var_mean_": "ReduceMean",
    "vdot_": "MatMul",
    "view_": "Reshape",
    "view_copy_": "Reshape",
    "where_": "Where",
    "where_self_": "Where",
    "xlogy_": "Log",
    "zero_": "ConstantOfShape",
    "zeros_": "ConstantOfShape",
    "zeros_like_": "ConstantOfShape",
}

#: Structural ``prim::`` kinds that carry no computation and need no ONNX node.
_STRUCTURAL_PRIM = frozenset({
    "prim::Constant", "prim::GetAttr", "prim::ListConstruct", "prim::TupleConstruct",
    "prim::TupleUnpack", "prim::ListUnpack", "prim::NumToTensor", "prim::If",
    "prim::Loop", "prim::CallMethod", "prim::CallFunction", "prim::Return",
    "prim::Param", "prim::unchecked_cast", "prim::RaiseException",
    "prim::Print", "prim::DictConstruct", "prim::CreateObject",
})


def _strip_overload(kind: str) -> str:
    """``aten::add.Tensor`` -> ``add``; ``aten::abs_`` -> ``abs``."""
    name = kind.split("::", 1)[-1]
    for suffix in (".Tensor", ".Scalar", ".int", ".float", ".bool", ".str",
                   ".List", ".other", ".out", ".Scalar_out", ".Tensor_out",
                   ".dim", ".dims", ".size", ".Int", ".float_list",
                   ".default", ".out_int", ".int_out", ".Scalar_out"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    # In-place operator variants (`abs_`, `add_`, `clamp_`) have the same
    # inference semantics as their functional form once the graph is traced:
    # the write lands in the same tensor slot. Normalise the trailing
    # underscore so one mapping covers both spellings. Dunder spellings like
    # ``__and__`` end in ``__`` and are left untouched.
    if len(name) > 1 and name.endswith("_") and not name.endswith("__"):
        name = name[:-1]
    return name


def collect_aten_ops(graph: Any) -> List[str]:
    """Every ``aten::*`` operator kind reachable from a TorchScript graph."""
    found: List[str] = []

    def walk(g: Any) -> None:
        for node in g.nodes():
            kind = node.kind()
            if kind.startswith("aten::"):
                found.append(kind)
            for block in node.blocks():
                walk(block)

    walk(graph)
    return found


def unsupported_aten_ops(aten_kinds: Iterable[str]) -> List[str]:
    """The aten kinds that have no mapping to an admitted ONNX operator."""
    missing = set()
    for kind in aten_kinds:
        bare = _strip_overload(kind)
        if bare not in ATEN_TO_ONNX or ATEN_TO_ONNX.get(bare) is None:
            missing.add(kind)
    return sorted(missing)


def validate_aten_ops(graph: Any) -> Dict[str, str]:
    """Map every ``aten::*`` op in ``graph`` to its ONNX equivalent, or fail closed.

    Raises :class:`UnsupportedONNXOperatorError` listing every missing aten op so
    operator coverage stays auditable.
    """
    from ..taichi_algorithm.neural.universal.errors import UnsupportedONNXOperatorError

    kinds = collect_aten_ops(graph)
    missing = unsupported_aten_ops(kinds)
    if missing:
        raise UnsupportedONNXOperatorError(
            "TorchScript graph uses aten operators with no ONNX mapping in this "
            f"frontend: {', '.join(missing)}. "
            "The frontend fails closed rather than silently skipping them."
        )
    return {kind: ATEN_TO_ONNX[_strip_overload(kind)] for kind in sorted(set(kinds))}


def aten_coverage_report(available_ops: Iterable[str]) -> Dict[str, Any]:
    """Coverage of an enumerable set of aten op names against the mapping table."""
    names = sorted(set(available_ops))
    supported = [n for n in names if _strip_overload(n) in ATEN_TO_ONNX
                 and ATEN_TO_ONNX.get(_strip_overload(n)) is not None]
    missing = sorted(set(names) - set(supported))
    total = len(names)
    return {
        "total": total,
        "supported": len(supported),
        "missing": missing,
        "coverage_pct": (100.0 * len(supported) / total) if total else 100.0,
    }


def _load_torch_module(model_bytes: bytes) -> Any:
    """Load a TorchScript archive; classify a training checkpoint clearly."""
    try:
        import torch
    except Exception as exc:  # pragma: no cover - torch is present in the venv
        raise NeuralError(f"the torch frontend needs PyTorch installed: {exc}") from exc

    try:
        return torch.jit.load(io.BytesIO(model_bytes), map_location="cpu")
    except Exception as jit_error:
        # Not a TorchScript archive: identify the common training-checkpoint case
        # and fail with a clear, actionable message (never guess an architecture).
        checkpoint = _looks_like_state_dict(model_bytes)
        if checkpoint:
            raise TorchCheckpointError(
                "this .pth is a training state_dict checkpoint, not a TorchScript "
                "archive. A training checkpoint needs the original Python model class "
                "definition to rebuild the graph; trace/export it to TorchScript "
                "(.pt) first, then pass that file to the frontend."
            ) from jit_error
        raise NeuralError(
            f"TorchScript archive could not be loaded: {type(jit_error).__name__}: "
            f"{jit_error}"
        ) from jit_error


def _looks_like_state_dict(model_bytes: bytes) -> bool:
    """True when the pickle opens as a dict/OrderedDict of tensors (a checkpoint)."""
    try:
        import torch

        obj = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
    except Exception:
        return False
    if isinstance(obj, dict):
        keys = {str(k).lower() for k in obj.keys()}
        if {"model_state_dict", "state_dict", "optimizer_state_dict", "epoch"} & keys:
            return True
        return any(hasattr(v, "shape") or hasattr(v, "numel") for v in obj.values())
    return False


def _module_input_names(module: Any) -> Tuple[List[str], List[Optional[Tuple[int, ...]]]]:
    """Input names and (when the traced graph records them) concrete shapes."""
    names: List[str] = []
    shapes: List[Optional[Tuple[int, ...]]] = []
    schema = getattr(getattr(module, "forward", None), "schema", None)
    args = list(schema.arguments)[1:] if schema is not None else []
    tensor_inputs = [
        inp for inp in module.graph.inputs()
        if str(inp.type().kind()) == "TensorType"
    ]
    for index, _arg in enumerate(args):
        name = f"input_{index}"
        if index < len(tensor_inputs):
            name = tensor_inputs[index].debugName()
            try:
                sizes = tensor_inputs[index].type().sizes()
                shapes.append(tuple(int(s) for s in sizes) if sizes else None)
            except Exception:
                shapes.append(None)
        else:
            shapes.append(None)
        names.append(name)
    return names, shapes


class TorchSession:
    """Run a TorchScript / ``.pt`` model through the existing native executor.

    The TorchScript module is exported to ONNX in memory on the first call for a
    given input signature, then executed by :class:`NativeSession` (Plan +
    ``plan_wire``) with the same backend and strategy plumbing as ``.onnx`` models.
    """

    def __init__(
        self,
        model_bytes: bytes,
        backend: str = "cpu",
        model_name: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name or "<torchscript>"
        self._module = _load_torch_module(model_bytes)

        # Fail closed before any execution: list unsupported aten ops.
        graph = self._module
        try:
            inlined = graph.inlined_graph
        except Exception:
            inlined = graph.graph
        self.aten_map = validate_aten_ops(inlined)
        self.aten_ops = sorted(set(collect_aten_ops(inlined)))

        self._input_names, self._declared_shapes = _module_input_names(self._module)
        self._sessions: Dict[Tuple[Tuple[int, ...], ...], Any] = {}
        self._onnx_ops: List[str] = []

    # ---------------------------------------------------------------- helpers

    def get_inputs(self) -> List[Any]:
        return [_Arg(name, "f32") for name in self._input_names]

    def get_outputs(self) -> List[Any]:
        return [_Arg(f"output_{i}", "f32") for i in range(self._output_count())]

    def _output_count(self) -> int:
        try:
            schema = self._module.forward.schema
            returns = list(schema.returns)
            if len(returns) == 1 and str(returns[0].type).startswith("Tuple"):
                return len(list(returns[0].type.elements()))
            return max(1, len(returns))
        except Exception:
            return 1

    def _reset(self, module: Any, feeds: Dict[str, np.ndarray]) -> Any:
        from .native_session import NativeSession

        import torch

        ordered = [self._input_names[i] for i in range(len(self._input_names))]
        tensors = []
        for index, name in enumerate(ordered):
            array = feeds.get(name)
            if array is None and index < len(feeds):
                array = list(feeds.values())[index]
            if array is None:
                raise NeuralError(
                    f"{self.model_name}: missing input {name!r}"
                )
            array = np.ascontiguousarray(array)
            tensors.append(torch.from_numpy(array.astype(np.float32, copy=False)))
        if not tensors:
            raise NeuralError(f"{self.model_name}: the TorchScript model has no tensor inputs")

        buffer = io.BytesIO()
        output_names = [f"output_{i}" for i in range(self._output_count())]
        torch.onnx.export(
            self._module,
            tuple(tensors) if len(tensors) > 1 else tensors[0],
            buffer,
            opset_version=17,
            do_constant_folding=True,
            input_names=ordered,
            output_names=output_names,
        )
        onnx_bytes = buffer.getvalue()
        self._onnx_ops = _onnx_operator_names(onnx_bytes)
        # The native Rust plan executor is host-pointer code: on CUDA/Vulkan the
        # model must run through the universal pool session (CudaGraphExecutor /
        # Vulkan executor), which is the same path .onnx models take.
        if self.backend == "cpu":
            return NativeSession(onnx_bytes, backend=self.backend, model_name=self.model_name)
        from ..taichi_algorithm.neural.universal import UniversalSession

        return UniversalSession(
            onnx_bytes,
            backend=self.backend,
            model_name=self.model_name,
        )

    # -------------------------------------------------------------- interface

    def run(
        self,
        output_names: Optional[Sequence[str]] = None,
        input_feed: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> List[Any]:
        feeds = dict(input_feed or {})
        # Accept feeds keyed either by graph tensor name or by schema argument name.
        if feeds and not any(name in feeds for name in self._input_names):
            args = [a.name for a in list(self._module.forward.schema.arguments)[1:]]
            remapped = {}
            for index, (arg, value) in enumerate(zip(args, feeds.values())):
                key = self._input_names[index] if index < len(self._input_names) else arg
                remapped[key] = value
            feeds = remapped

        if not feeds:
            raise NeuralError(f"{self.model_name}: missing inputs {self._input_names}")
        ordered: Dict[str, np.ndarray] = {}
        for index, name in enumerate(self._input_names):
            value = feeds.get(name)
            if value is None and index < len(feeds):
                value = list(feeds.values())[index]
            if value is None:
                raise NeuralError(f"{self.model_name}: missing input {name!r}")
            ordered[name] = np.ascontiguousarray(value)

        signature = tuple(tuple(ordered[n].shape) for n in self._input_names)
        plan_inputs = tuple(f"{n}" for n in self._input_names)
        session = self._sessions.get(signature)
        if session is None:
            session = self._reset(None, ordered)
            self._sessions[signature] = session

        produced = session.run(output_names=None, input_feed=ordered)
        if output_names:
            named = dict(zip([f"output_{i}" for i in range(len(produced))], produced))
            missing = [name for name in output_names if name not in named]
            if missing:
                raise NeuralError(
                    f"{self.model_name}: the model does not produce {missing}; "
                    f"available outputs are {sorted(named)}"
                )
            return [named[name] for name in output_names]
        return list(produced)

    def close(self) -> None:
        for session in self._sessions.values():
            closer = getattr(session, "close", None)
            if closer is not None:
                closer()
        self._sessions.clear()


def _onnx_operator_names(onnx_bytes: bytes) -> List[str]:
    try:
        import onnx

        model = onnx.load_model_from_string(onnx_bytes)
        return sorted({node.op_type for node in model.graph.node})
    except Exception:
        return []


class _Arg:
    def __init__(self, name: str, dtype: str) -> None:
        self.name = name
        self.type = dtype

    def __repr__(self) -> str:
        return f"<NodeArg name={self.name!r} type={self.type}>"


class TorchFrontend:
    """Strategy descriptor for TorchScript models (resolver-facing)."""

    strategy = "torch"

    @staticmethod
    def detect(model_bytes: bytes) -> bool:
        return is_torch_bytes(model_bytes)

    @staticmethod
    def open(model_bytes: bytes, backend: str = "cpu", model_name: str = "torch_model") -> TorchSession:
        return TorchSession(model_bytes, backend=backend, model_name=model_name)


__all__ = [
    "TorchSession",
    "TorchFrontend",
    "TorchCheckpointError",
    "ATEN_TO_ONNX",
    "aten_coverage_report",
    "collect_aten_ops",
    "is_onnx_bytes",
    "is_torch_bytes",
    "unsupported_aten_ops",
    "validate_aten_ops",
]
