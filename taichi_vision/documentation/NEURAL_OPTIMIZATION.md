# Neural Universal — Optimasi Memori & Dispatch

Status: 2026-11-14. Dokumen ini mencatat **apa yang diukur**, **apa yang
diubah**, dan **apa yang belum**. Angka performa di sini tidak boleh dipakai
sebagai klaim tanpa menyebut kondisi mesin.

## 1. Profil: ke mana waktu `run()` pergi

Alat: `test_algorithm/profile_neural_universal_dispatch.py` (WeightNet 512, CPU).

| Iterasi | total | dispatch | allocate | upload | write_into |
|---|---|---|---|---|---|
| 0 (warm) | 1047.8 ms | 96 call / 1028.8 ms | 116 call / 9.2 ms | 29 / 5.2 ms | 0 |
| 1 (steady) | 728.2 ms | 96 call / 717.9 ms | **0** | **0** | 29 / 3.1 ms |
| 2 (steady) | 713.4 ms | 96 call / 703.3 ms | 0 | 0 | 29 / 3.0 ms |
| 3 (steady) | 725.8 ms | 96 call / 715.6 ms | 0 | 0 | 29 / 3.0 ms |

Kesimpulan terukur:
- **Alokasi GPU = 0 pada steady state.** Slot sudah dipakai ulang oleh
  `_run_buffer_cache`; ini bukan sumber biaya.
- **Biaya ABI per dispatch ≈ 101.6 µs** (diukur dengan kernel `nu_fill_f32`
  1 elemen, 2000 pengulangan). Untuk 96 dispatch = **9.75 ms (≈2.3%)** dari
  ~424 ms per run.
- **Compute kernel yang dominan.** Breakdown per keluarga op:

| Keluarga | 512² | 1024² |
|---|---|---|
| conv | **375.1 ms (88.4%)** | **2739.0 ms (87.5%)** |
| movement | 22.5 ms (5.3%) | 146.1 ms (4.7%) |
| elementwise | 25.0 ms (5.9%) | 154.7 ms (4.9%) |
| norm/pool/reduce | 13.4 ms (3.2%) | 91.6 ms (2.9%) |

- Waktu per panggilan naik **~7×** saat pixel naik 4× → **compute-bound**, bukan
  overhead. Satu `nu_conv2d` generik (ci=23, co=20, 256², k=4, s=1) memakan
  **240 ms** dari 471 ms satu run.

## 2. Perubahan yang dikerjakan

### 2.1 `BufferSession` sebagai pemilik memori (opt-in, default aktif)

`UniversalSession` sekarang membuat satu `taichi.BufferSession` bertag
`neural_universal_<backend>`:

- alokasi slot tetap lewat `engine.allocate` (identik dengan baseline yang
  diukur), lalu buffer **diadopsi** oleh session (`session.own`) sehingga ada
  satu pemilik lifecycle;
- upload input lewat `session.upload_if_needed(tag=...)` (identitas cache);
- output pinjaman (`borrowed_outputs=True`) lewat
  `session.view(tag="output::<nama>")`;
- `close()` menutup session; `_release_run_buffers()` melepas lewat session agar
  tidak terjadi double-free;
- parameter baru: `ring_slots` (default 2) dan `use_buffer_session` (default
  `True`, dapat dimatikan untuk membandingkan atau bila build Taichi tidak
  mengekspos `BufferSession`).

**Batas kontrak tidak berubah:** default `run()` tetap mengembalikan host array
seperti onnxruntime. Hanya `borrowed_outputs=True` (atau `_resident_output`)
yang membuat hasil tetap device-resident, dan buffer itu valid sampai `run()`
berikutnya.

### 2.2 Kernel conv 4×4 stride-1 (belum aktif di pool)

`kernels/conv.py` mendapat `nu_conv2d_4x4_s1`: satu thread per output dengan 16
tap di-*unroll* pada compile time, mengikuti pola `nu_conv2d_3x3_s1p1`.
`_lower_conv` memilihnya hanya bila manifest artefak memuat graph tersebut.

Kernel ini **belum** masuk `ALL_CONV_KERNELS`; ia terdaftar di
`PENDING_POOL_KERNELS` karena artefak pool yang di-stage belum memuatnya.
Menambahkannya lebih awal membuat `KERNEL_NAMES` lebih ketat daripada artefak
dan **menggagalkan seluruh model** (guard manifest membandingkan kedua set).
Aktif setelah pool dikompilasi ulang (blocker B1b).

## 3. Hasil verifikasi (kebenaran, bukan kecepatan)

`taichi_vision/tests/test_neural_universal_buffer_reuse.py` (7 test) plus
`test_algorithm/check_neural_buffer_session.py`:

- sesi tersedia dan menjadi pemilik (`owned_count > 0` setelah run);
- dua run berturut-turut identik byte-per-byte (`max_abs = 0.0`);
- default tetap mengembalikan `np.ndarray`;
- `borrowed_outputs` mengembalikan `TaichiGPUBuffer` dengan handle valid dan
  `to_numpy()` cocok persis dengan hasil host;
- mengubah signature input lalu kembali: hasil identik (`max_abs = 0.0`);
- `close()` → `owned_count = 0`, `buffer_session is None`;
- jalur `use_buffer_session=False` menghasilkan output identik;
- paritas head-to-head WeightNet tetap `7.44e-19` (512) dan `1.19e-21` (1024).

## 4. Kenapa belum ada angka kecepatan yang diklaim

A/B interleaved (session on vs off, satu proses, 15 run per sisi) memberi
median 3214.8 → 3069.0 ms untuk 512² dan 5178.4 → 7151.4 ms untuk 1024²,
dengan rentang per-run 1477–32397 ms. Rentang itu menunjukkan mesin ini
contended, sehingga **tidak ada klaim perbaikan/regresi** yang dapat
dibenarkan dari data ini.

Yang bisa dikatakan dengan aman: alokasi bukan bottleneck (0 ms), dan biaya
dispatch bukan bottleneck (2.3%). Perbaikan latensi harus datang dari kernel
compute (conv), bukan dari manajemen buffer.

## 5. Langkah berikutnya

1. **B1b** — pulihkan kompilasi pool 1.8.0, lalu sertakan
   `nu_conv2d_4x4_s1` (dan candidate INT64) sehingga jalur cepat conv aktif dan
   LightGlue/RAFT/SDU bisa berjalan.
2. Ukur ulang di mesin yang tenang (tidak ada proses paralel), protokol
   interleaved, sebelum menyatakan angka performa.
3. Setelah conv cepat aktif: evaluasi arena berbasis `liveness.py` untuk memori.

## 6. Jalur conv Rust (im2col + GEMM) — disiapkan, belum aktif

Temuan yang mengubah rencana: fork Taichi **tidak punya GEMM/BLAS device**;
satu-satunya `matmul` di venv adalah `np.matmul` di Python. Karena itu conv
panas dipindahkan ke Rust, bukan diperbaiki di bahasa kernel Taichi.

### 6.1 Kode

- `fork_taichi_rust/rust/crates/taichi-python/src/nn.rs` (BARU):
  `conv2d_f32` dan `gemm_f32` menerima **pointer buffer** (`usize`) — nol
  salinan, data tetap di buffer Taichi. Workspace im2col disediakan pemanggil
  (BufferSession), jadi tidak ada alokasi di Rust.
- `Cargo.toml` crate: `gemm = { version = "0.18", features = ["rayon"] }`
  (multithread) + `rayon`.
- `lib.rs`: registrasi `nn::conv2d_f32`, `nn::gemm_f32`, `nn::nn_capabilities`.
- `runtime.py`: `_try_rust_conv` — probe capability sekali per sesi, alokasi
  workspace via `acquire_slot`, dispatch hanya untuk `group==1`,
  `dilation==1`, f32, 4D NCHW. Gagal → jalur Taichi lama, tanpa fallback senyap
  (kegagalan dicatat dan jalur Rust dimatikan untuk sesi itu).
- Parameter sesi: `use_rust_conv` (default True, otomatis tidak aktif bila
  ekstensi belum dibangun ulang).

### 6.2 Census bentuk conv (4 model)

`tools/conv_shape_census.py` → **331/393 node (84.2%)** masuk cakupan Rust.
Sisa 62 node: grouped/dilated/depthwise (SDU depthwise g=256, WeightNet g=44)
dan ConvTranspose — tetap jalur Taichi.

Bentuk teratas: `1x1 g=1` ×169, `3x3 s1p1` ×70, `1x5`/`5x1` depthwise ×60,
`3x3 g=128/256` ×34, `4x4 s1` ×4.

### 6.3 Plafon (referensi, bukan target)

`tools/bench_conv_ceiling.py`, host OpenBLAS (SkylakeX, 24 thread):

- `4x4 s1` (23→20, 256²): im2col **657.9 ms** + GEMM **23.9 ms** = 681.8 ms
  vs kernel Taichi 916.6 ms → plafon 1.34×.
- `1x1` (23→44): 80.4 + 21.2 = 101.6 ms vs 637.9 ms → 6.28×.
- `1x1` (96→96, 512²): 742.1 + 142.9 = 884.9 ms vs 23583 ms → 26.65×.

Pelajaran penting: **im2col sendiri yang mahal** untuk kernel kecil, bukan
GEMM-nya. Jalur Rust tetap benar, tetapi keuntungan terbesar ada pada bentuk
`1x1`/pointwise, bukan 4×4.

### 6.4 Unit test Rust (lulus, 7/7)

`cargo test -p taichi-python --lib nn` — `4x4 s1` dan `1x1` im2col+tuned-GEMM
setara direct convolution (`≤1e-4`), validasi workspace/alignment/pointer, dan
aktivasi.

Dua bug nyata ditemukan lewat test ini (bukan ditebak):
1. **Stride tertukar**: crate memakai `cs` = langkah kolom, `rs` = langkah
   baris. Urutan terbalik menyebabkan `STATUS_HEAP_CORRUPTION`.
2. **`gemm` 0.18.2 menskalakan akumulasi dengan `beta` sebelum `read_dst`**;
   `beta = 0.0` menghasilkan output semua nol meski `read_dst = false`.
   Nilai yang benar: `beta = 1.0` (galat terukur 6e-8).

### 6.5 Status & batas

- **Belum aktif di runtime**: `_rust_conv_available()` = `False` karena
  `taichi_python.pyd` belum dibangun ulang. Diperlukan
  `rust/build_msvc.bat` (B1b). Sampai itu jalur Taichi dipakai dan seluruh
  paritas tidak berubah (`repeat_max_abs = 0.0`).
- **Belum ada angka performa** untuk jalur Rust — menunggu build.
- Gate ukuran `.pyd` belum terukur (juga menunggu build).

