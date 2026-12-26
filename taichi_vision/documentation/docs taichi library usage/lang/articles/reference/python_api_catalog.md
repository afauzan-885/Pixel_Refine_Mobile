---
sidebar_position: 6
---

# Peta API Python Taichi

Halaman ini memetakan API Python yang diekspor oleh paket `taichi` pada source
checkout ini. Gunakan halaman-halaman rinci yang ditautkan untuk aturan dan
contoh tiap subsistem. Peta ini bukan janji bahwa setiap API tersedia pada semua
backend, perangkat, atau versi runtime.

## API tingkat atas

`python/taichi/__init__.py` mengekspos API bahasa dan tipe primitif, lalu
namespace berikut: `ti.ad`, `ti.algorithms`, `ti.aot`, `ti.experimental`,
`ti.graph`, `ti.linalg`, `ti.math`, `ti.sparse`, `ti.tensor`, `ti.tools`,
`ti.types`, dan `ti.ui`. `ti.cfg` membaca konfigurasi runtime yang sedang aktif.
Nama dalam `ti.experimental` atau namespace internal tidak otomatis menjadi
kontrak stabil.

| Area | Titik masuk umum | Panduan di repositori |
| --- | --- | --- |
| Inisialisasi dan backend | `ti.init`, `ti.reset`, `ti.sync`, `ti.cpu`, `ti.cuda`, `ti.vulkan`, dan selector arch lainnya | [Pengaturan global](global_settings.md), [FAQ](../faqs/faq.md) |
| JIT dan bahasa kernel | `@ti.kernel`, `@ti.func`, `@ti.real_func`, `@ti.data_oriented`, `ti.static`, `ti.ndrange`, `ti.grouped` | [Fungsi kernel](../kernels/kernel_function.md), [Referensi bahasa](language_reference.md), [Perbedaan dari Python](differences_between_taichi_and_python_programs.md) |
| Field dan struktur sparse | `ti.field`, `ti.Vector.field`, `ti.Matrix.field`, SNode, layout dan sparse data structure | [Field](../basic/field.md), [Layout](../basic/layout.md), [Sparse data structures](../basic/sparse.md) |
| Array dan data eksternal | `ti.ndarray`, `ti.types.ndarray`, `from_numpy`, `to_numpy`, serta konversi framework yang didukung | [Ndarray](../basic/ndarray.md), [Data eksternal dan interop](../basic/external.md) |
| Matrix dan tipe | `ti.Matrix`, `ti.Vector`, `ti.types`, tipe primitif dan anotasi kernel | [Sistem tipe](../type_system/type.md), [Referensi operator](operator.md) |
| Matematika scalar dan vector kecil | `ti.math` / `ti` math primitives, vector/matrix kecil, fungsi GLSL dan kompleks | [Math Module](../math/math_module.md) |
| Operator dense ndarray | `ti.tensor` (elementwise, reductions, `matmul`, `conv`) | [Dense Tensor Operators](../math/tensor_module.md) |
| Aljabar linear dan sparse solver | `ti.linalg` | [Linear solver](../math/linear_solver.md), [Sparse matrix](../math/sparse_matrix.md) |
| Differentiable programming | `ti.ad.Tape`, `kernel.grad()`, `ti.ad.grad_replaced`, `ti.ad.no_grad` | [Differentiable programming](../differentiable/differentiable_programming.md) |
| Graph dan AOT | `ti.graph.GraphBuilder`, `ti.aot.Module` | [Deployment dan AOT](../deployment/tutorial.md) |
| GUI dan rendering | `ti.GUI`, `ti.ui` (GGUI) | [GUI](../visualization/gui_system.md), [GGUI](../visualization/ggui.md), [Ekspor hasil](../visualization/export_results.md) |
| Profiling dan performa | `ti.profiler`, kernel/memory profiler | [Profiler](../performance_tuning/profiler.md), [Performance tuning](../performance_tuning/performance.md) |
| Debugging dan konfigurasi | `ti.init` options, logging, assertion dan debug facilities | [Debugging](../debug/debugging.md), [Pengaturan global](global_settings.md) |
| C API dan runtime native | header/API C serta runtime Vulkan | [Taichi Core C API](../c-api/taichi_core.md), [Taichi Vulkan C API](../c-api/taichi_vulkan.md) |

### Memilih jenis data

- `ti.field(...)` membuat variabel global yang layout-nya dibangun dari SNode
  (`ti.root.dense(...)`, `pointer(...)`, `dynamic(...)`, dan builder lainnya).
  Gunakan untuk data terstruktur/sparse yang diakses kernel.
- `ti.ndarray(dtype, shape, ...)` mengalokasikan array kontigu milik runtime;
  `ti.types.ndarray(...)` adalah anotasi tipe untuk menerima array pada argumen
  kernel, bukan allocator.
- `ti.Matrix`/`ti.Vector` adalah nilai kecil berukuran tetap yang operasi
  elemennya umumnya di-unroll saat kompilasi. Untuk buffer dense besar dan
  operasi dari Python, gunakan `ti.ndarray` bersama `ti.tensor`.
- `field.from_numpy`/`to_numpy`, `ndarray.from_numpy`/`to_numpy`, serta jalur
  PyTorch/Paddle yang didukung adalah API pertukaran data eksplisit. Jangan
  menganggapnya sebagai shared-memory atau zero-copy pada semua device.

### Dekorator dan primitive yang sering dipakai

`@ti.kernel` adalah entrypoint Python-ke-kernel; `@ti.func` adalah helper dalam
Taichi scope; `@ti.real_func` memiliki model kompilasi berbeda dan dukungan
backend terbatas. `@ti.data_oriented` mengaktifkan method kernel/function pada
class. Helper kontrol dan metaprogramming antara lain `ti.static`,
`ti.static_assert`, `ti.static_print`, `ti.ndrange`, `ti.grouped`,
`ti.loop_config`, `ti.template`, `ti.block_local`, `ti.cache_read_only`, dan
`ti.assume_in_range`. `ti.simt` menyediakan operasi warp/subgroup yang
bergantung pada fitur backend.

Primitive `ti` yang dipakai di kernel meliputi aritmetika dan cast, operasi
trigonometri/logaritma, perbandingan dan logika, bitwise, `ti.select`,
`ti.atomic_*`, `ti.min`/`ti.max`, `ti.random`, `ti.stop_grad`, serta primitive
baru pada tabel berikutnya. Semantik bahasa dan keterbatasan kernel dijelaskan
di [Language Reference](language_reference.md), [Operators](operator.md), dan
[Kernel functions](../kernels/kernel_function.md).

Namespace `ti.ad` menyediakan `Tape`, `grad_replaced`, `grad_for`, dan
`no_grad`; gradien tetap bergantung pada pola program dan dukungan operasi.
`ti.graph` merakit dispatch menjadi graph runtime, sedangkan `ti.aot.Module`
mengekspor kernel/graph untuk arsitektur target tertentu. `ti.GUI` adalah API
GUI lama; `ti.ui` adalah antarmuka GGUI. `ti.profiler` memiliki profiler kernel,
memory, scoped, dan metrik backend tertentu. Perbedaan cakupan API ini tidak
berarti semua fungsi dapat dikombinasikan atau berjalan di tiap backend.

API tersedia pada source bukan bukti bahwa API itu aktif pada semua backend.
`ti.init()` secara default dapat memilih CPU jika backend yang diminta tidak
tersedia; untuk menguji backend tertentu, nonaktifkan fallback dengan
`enable_fallback=False` dan periksa `ti.cfg.arch` setelah inisialisasi.
`ti.gpu` adalah selector, bukan identitas perangkat tertentu. Beberapa fitur
seperti `ti.real_func`, metrik CUPTI, Graph append, dan ekspor AOT mempunyai
batasan backend atau implementasi tersendiri.

## Tambahan matematika di dev3

Primitive baru berikut tersedia melalui `ti` dan sebagai alias melalui
`ti.math`:

| API | Tujuan | Batas kontrak saat ini |
| --- | --- | --- |
| `ti.fma(a, b, c)` | Fused multiply-add float32 dengan satu pembulatan akhir | Host scalar/array dan ekspresi kernel; Matrix di kernel harus memiliki bentuk sama |
| `ti.log1p(x)` | Menghitung `log(1 + x)` dengan akurasi lebih baik dekat nol | Input float32; host scalar/array, Matrix dan ekspresi kernel |
| `ti.expm1(x)` | Menghitung `exp(x) - 1` dengan akurasi lebih baik dekat nol | Input float32; host scalar/array, Matrix dan ekspresi kernel |
| `ti.sigmoid(x)` | Sigmoid logistik dengan bentuk stabil terhadap overflow | Input float32; host scalar/array, Matrix dan ekspresi kernel |
| `ti.softplus(x)` | Softplus dengan bentuk stabil terhadap overflow | Input float32; host scalar/array, Matrix dan ekspresi kernel |

Untuk operasi host berbasis NumPy dan ekspresi kernel hasil numerik dapat berbeda
antar backend. Primitive ini tidak menjanjikan parity bit-identik pada seluruh
perangkat. `ti.math.softmax(x)` dan `ti.math.log_softmax(x)` yang telah ada
bekerja pada vector Taichi kecil di kernel; keduanya berbeda dari reduksi
ndarray umum di `ti.tensor`.

## Pustaka operator dense `ti.tensor` di dev3

`ti.tensor` menjalankan operator dari Python pada scalar-element `ti.ndarray`;
komposisi operator tidak memanggil `to_numpy()` secara tersembunyi. Katalog
operator, bentuk argumen, promosi dtype, batas shape, aturan `out=`, dan batasan
backend tercantum di [Dense Tensor Operators](../math/tensor_module.md).
Implementasi gelombang ini mencakup operasi elemen, reduksi, normalisasi,
perubahan bentuk/pengindeksan, serta `matmul` rank-2. Ini bukan kompatibilitas
drop-in NumPy, PyTorch, TensorFlow, atau ONNX.

## Catatan bukti wheel dev3

Catatan build di [LLVM20_SOURCE_CHANGES.md](../../../LLVM20_SOURCE_CHANGES.md)
mencatat wheel CPython 3.12 x64 yang berhasil dibangun dan dipasang, serta 59
tes math/tensor yang lulus pada konfigurasi yang disebutkan di sana. Bukti itu
terbatas pada backend dan tes yang benar-benar dijalankan: math diuji di CPU,
CUDA, Vulkan, dan OpenGL; `ti.tensor` diuji di CPU dan CUDA. Jalur tensor Vulkan
dan OpenGL ditolak eksplisit saat ini. Catatan ABI menyatakan nama 46 ekspor C
`ti_*` dan 903 nama ekspor baseline Python tetap tersedia, tetapi ordinal PE
berubah; kompatibilitas pemanggil berbasis ordinal tidak dibuktikan. Lihat
catatan build tersebut untuk perangkat, perintah, hash wheel, dan rincian
validasi. Hasil ini tidak membuktikan dukungan universal atau parity untuk semua
backend dan API Taichi.
