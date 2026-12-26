---
sidebar_position: 2
---

# Dense Tensor Operators

`ti.tensor` provides Python-scope operators for scalar-element `ti.ndarray`
objects. Operators launch Taichi kernels and keep their inputs and outputs on
the active Taichi device. Convert data explicitly with `from_numpy`,
`to_numpy`, or the supported interop APIs; tensor operators do not perform
implicit host transfers.

```python
import taichi as ti

ti.init()
x = ti.ndarray(ti.f32, shape=(1024, 64))
y = ti.tensor.softmax(x, axis=-1)
column_sums = ti.tensor.sum(y, axis=0)
```

The initial API includes elementwise arithmetic, comparisons and selection;
unary math and explicit casts; reductions and softmax; L1/L2 norms and
normalization; copy-based transpose, permutation and reshape; gather, scatter,
concatenate and constant padding; rank-2 matrix multiplication; and float32
N-dimensional convolution. `out=` can reuse a correctly shaped output buffer
where supported. Broadcasting currently requires equal rank and singleton
dimensions.

### Katalog operator

Semua fungsi di bawah dipanggil sebagai `ti.tensor.<nama>(...)` dan menerima
`ti.ndarray` scalar-element. `out=None` berarti output baru; parameter `out`
tersedia pada operasi elemen, reduksi, softmax/log-softmax, cast, operasi bentuk,
dan matmul sesuai validasi dtype/shape implementasi.

| Kelompok | Fungsi |
| --- | --- |
| Aritmetika | `add`, `subtract`, `multiply`, `divide`, `power`, `minimum`, `maximum` |
| Perbandingan dan seleksi | `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, `where` |
| Unary | `abs`, `sqrt`, `exp`, `log`, `log1p`, `sin`, `cos`, `tanh`, `sigmoid`, `softplus` |
| Cast | `cast` |
| Reduksi | `sum`, `mean`, `min`, `max` |
| Probabilitas dan norma | `softmax`, `log_softmax`, `l1_norm`, `l2_norm`, `normalize_l1`, `normalize_l2` |
| Bentuk dan penyalinan | `transpose`, `permute`, `reshape`, `pad`, `concatenate` |
| Pengindeksan | `gather`, `scatter` |
| Aljabar linear | `matmul` |
| Konvolusi | `conv` |

### Convolution

`ti.tensor.conv(x, weights, bias=None, strides=None, pads=None, dilations=None,
group=1, auto_pad="NOTSET", out=None)` supports float32 scalar-element
`ti.ndarray` inputs with one, two, or three spatial dimensions. Input layout is
`[N, C, spatial...]`; weight layout is `[M, C/group, kernel_spatial...]`;
optional bias has shape `[M]`. Output layout is `[N, M, output_spatial...]`.
The operation supports grouped convolution, including depthwise convolution
when the channel and group dimensions satisfy the usual ONNX Conv constraints.

`strides` and `dilations` accept a positive integer or one positive integer per
spatial dimension. `pads` follows ONNX order: all beginning-side values,
followed by all ending-side values. `auto_pad` accepts `NOTSET`, `VALID`,
`SAME_UPPER`, or `SAME_LOWER`; explicit `pads` cannot be combined with a
non-`NOTSET` mode. For `SAME_UPPER`, an odd extra pad goes to the end side; for
`SAME_LOWER`, it goes to the beginning side. `out` may reuse a caller-owned
float32 output with the exact computed shape and must not alias an input.

The kernel traverses input channels and kernel coordinates in order and uses
float32 fused multiply-add accumulation, then stores float32 output. This
defines the Taichi operator's current reduction behavior; it does not promise
bitwise parity with ONNX Runtime providers, whose reduction and fusion details
can differ. Autodiff is not currently supported by `ti.tensor.conv`.

`ti.tensor.log1p(x, out=None)` applies Taichi's native float32 `log1p` primitive
elementwise, preserving floating input dtype and producing float32 for integer
input. It can be used in stable expressions such as Softplus, but its rounding
is backend/runtime-specific and does not by itself promise bitwise parity with
another provider's Softplus implementation.

`axis` pada reduksi menerima integer, tuple/list integer, atau `None`; indeks
negatif dinormalisasi dan `keepdims` mempertahankan dimensi yang direduksi.
`softmax` dan `log_softmax` hanya menerima satu axis. `transpose`, `permute`,
dan `reshape` menyalin data—ndarray view tidak dibuat. `matmul` menerima rank-2
float saja; pasangan `f16 @ f16` menghasilkan `f16` dengan akumulasi `f32`,
sedangkan pasangan floating lainnya menghasilkan `f32`.

Operator elemen mendukung broadcasting singleton-dimension **dengan rank sama**;
operasi in-place melalui `out=` tidak mendukung broadcasting. `out` harus
memiliki dtype/shape hasil yang tepat dan, jika gradien diperlukan, harus dibuat
dengan `needs_grad=True`. Hanya operator yang secara eksplisit mengizinkan alias
yang boleh memakai input sebagai `out`.

Accepted input storage types are `f16`, `f32`, `i8`, `u8`, `u16`, `i32`, and
`u32`. Integer cast **targets** are narrower: only `i8`, `u8`, and `u16` are
available alongside `f16`/`f32`. Arithmetic widens `i8` to `i32` and `u8` or
`u16` to `u32`; mixed signed/unsigned arithmetic may require an explicit cast.
Comparisons produce `u1`; `mean` of integer input produces `f32`, while
`min`/`max` preserve the input type. `sqrt`, `exp`, `log`, `sin`, `cos`,
`tanh`, `sigmoid`, and `softplus` produce `f32` from integer input. Floating
casts preserve the requested floating type. Integer casts require an explicit
`rounding="truncate"` or `rounding="nearest_even"` and `saturate=True`;
integer-to-integer casts also require these explicit policies. Integer tensors
do not support autodiff. Although the implementation propagates `needs_grad`
for floating outputs, gradient behavior of `ti.tensor` operators has not been
validated by the checked-in tensor tests; treat it as unverified. Backend and
operator coverage depends on the selected Taichi backend and must be validated
for the target device; unavailable kernel features should report a backend
error.

Gather indices must be in bounds. Scatter indices must be in bounds and unique
along the selected axis; these are caller preconditions because checking
device-resident indices on the host would synchronize. Shape dimensions must be
positive. Empty tensors are not supported by the current ndarray allocator.

In the current build, tensor operators are enabled on CPU and CUDA. OpenGL and
Vulkan are rejected with a clear runtime error while their tensor-kernel
code-generation path is being validated. This restriction applies to
`ti.tensor`, not to other Taichi math kernels; the scalar and Matrix math
primitive tests also cover OpenGL and Vulkan.

This API is a growing Taichi operator library. It does not claim full NumPy,
PyTorch, TensorFlow, or ONNX compatibility. Batched matrix multiplication,
pooling, scans, sorting and FFT are outside this initial set.
