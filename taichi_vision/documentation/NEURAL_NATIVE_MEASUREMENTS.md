# Hasil Ukur: Operator Native Rust (i64 + conv/gemm) — Akurasi, Kecepatan, Memori

- **Tanggal**: 2026-11-15
- **Status**: terukur; **jalur native belum dapat dipakai runtime pool** (lihat §5)
- **Level bukti**: (2) statis + (3) eksekusi device CPU (akurasi & benchmark)
- **Batas klaim**: CPU saja, satu mesin, tidak ada klaim GPU

## 1. Build

| Item | Nilai |
|---|---|
| Perintah | `rust\build_msvc.bat` (vcvars64 + cargo release, `--features extension-module`) |
| Artefak | `taichi_python.dll` → 12,477,952 byte |
| Delta vs `.pyd` lama | **+0.22 MB (+1.9%)** — di bawah anggaran +2 MB |
| Backup | `venv/.../taichi/taichi_python.pyd.backup_20261114_pre_i64` |
| Test Rust | `cargo test -p taichi-python --lib` → **35 passed** |
| Kapabilitas | `i64_capabilities()` = 15 fungsi, `nn_capabilities()` = 2 |

Catatan: `.pyd` di venv **tidak bisa ditimpa** saat pengukuran karena aplikasi
`main_desktop.py` sedang berjalan dan memegang file. Pengukuran dilakukan dengan
paket `taichi` yang di-mirror ke `E:\APP Developer\Eel-Dance\taichi_native_probe`
dan dipakai lewat `PYTHONPATH` — paket terpasang tidak diubah.

## 2. Akurasi operator (vs NumPy)

Alat: `test_algorithm/measure_native_accuracy.py` → **34/34 lulus**.

- `i64_binary` add/sub/mul/mod(floor)/div(trunc)/mod(fmod): **max_abs 0**
  (257 elemen, nilai acak termasuk negatif).
- `i64_cmp` less/greater/equal: exact; `i64_where`: exact.
- `cast` f32→i64 / i64→f32 / i64→i32: exact (semantik truncation).
- `fill`, `range_i64`: exact.
- `gather_i64` (indeks 1-D dibagi antar-outer, negatif didukung): exact;
  out-of-range → status bit 4 (tidak crash).
- `gather_elements_i64` (satu indeks per elemen, axis index boleh lebih pendek):
  exact.
- `transpose4_i64`: 5 permutasi termasuk yang memindah leading axis: exact.
- `slice_axis_i64`, `concat_axis_i64`: exact.
- `topk_last_i64` f32 dan i64: nilai exact, indeks konsisten.
- `conv2d_f32` 3 bentuk (3×3 s1p1, 4×4 s1, 1×1): **max_abs 1.2e-07…9.5e-07**
  (galat pembulatan f32, urutan GEMM berbeda).
- `gemm_f32` (7×11×13): max_abs 9.5e-07.

## 3. Kecepatan & memori — conv (Rust vs kernel Taichi)

Alat: `test_algorithm/measure_native_speed_memory.py`, 2 warmup + 7 run, CPU.

**[4×4 s1, 23→20, 256²]**
- Rust: median **`29.1 ms`** (min 27.8), peak RSS 223.6 MiB
- Taichi `nu_conv2d`: median `213.9 ms` (min 203.2), peak RSS 247.2 MiB
- Rasio: **7.35×** lebih cepat

**[1×1, 23→44, 256²]**
- Rust: median **`4.76 ms`** (min 4.57), peak RSS 169.3 MiB
- Taichi: median `124.8 ms` (min 111.2), peak RSS 186.1 MiB
- Rasio: **26.23×** lebih cepat

**[3×3 s1p1, 64→64, 128²]**
- Rust: median **`56.3 ms`** (min 53.8), peak RSS 208.3 MiB
- Taichi: median `327.9 ms` (min 315.1), peak RSS 216.4 MiB
- Rasio: **5.82×** lebih cepat

Memori: jalur Rust konsisten lebih rendah 8–24 MiB (tidak mengalokasikan
workspace berulang di sesi yang sama).

## 4. Kecepatan & memori — operator INT64 (Rust vs NumPy)

1,048,576 elemen, 2 warmup + 7 run:

**[i64_add]** Rust `1.72 ms` vs NumPy `1.79 ms` → **1.04×** (setara)
**[i64_mul]** Rust `2.02 ms` vs NumPy `1.54 ms` → NumPy **0.76×** (NumPy lebih cepat; Rust kalah karena loop scalar)
**[i64_cmp_less]** Rust `1.32 ms` vs NumPy `1.61 ms` → **1.22×** (Rust lebih cepat)
**[cast_f32_to_i64]** Rust `0.66 ms` vs NumPy `2.09 ms` → **3.15×** (Rust lebih cepat)

Kesimpulan jujur: untuk operasi INT64, Rust kira-kira setara NumPy — kadang
menang (cast, compare), kadang kalah (mul). Keuntungan nyata INT64 bukan
kecepatan, melainkan **kemampuan menjalankan model yang sebelumnya ditolak**
tanpa artefak candidate.

## 5. Temuan penentu: jalur native belum bisa dipakai runtime pool

Pengukuran model nyata (`measure_native_models.py`) mengungkap dua hal:

1. **WeightNet tetap berjalan** (jalur Taichi): median `872.4 ms` vs ORT `52.3 ms`
   (16.7×), paritas `max_abs 7.44e-19` dan `7.99e-23` — akurasi tidak berubah.
2. **LightGlue/RAFT/SDU gagal** dengan pesan fail-closed yang jelas, **bukan**
   crash.

Penyebabnya ditemukan lewat probe terisolasi
(`test_algorithm/probe_native_gather.py`):

```
data:    handle=1  addr=0x22e82c7dd40  shape=(30,)
indices: handle=2  addr=0x22e82ebee50  shape=(4,)
out:     handle=3  addr=0x22ef02be3d0  shape=(24,)
status: [0]
match: False        # output semuanya nol
```

Dua fakta:

- `buffer.handle` adalah **indeks slot** (`1`, `2`, `3`), bukan alamat memori.
- `buffer.__array_interface__` memberikan alamat **salinan host** yang dibuat
  untuk NumPy (cache readback), bukan memori device. Menulis lewat alamat itu
  memodifikasi salinan, dan bridge dapat membebaskannya — inilah sumber
  `0xC0000005` (access violation) yang sempat muncul di LightGlue.

Karena itu `native_i64.handle_of()` sekarang **hanya** menerima alamat dari
`data_ptr()`. Tipe buffer bridge (`taichi.aot_engine.TaichiGPUBuffer`) tidak
memiliki `data_ptr`, jadi:

- `native_i64.usable()` → `False`
- `_rust_conv_available()` → `False`
- resolver **tidak** lagi mengklaim "resolved" palsu (sebelumnya klaim resolved
  lalu gagal saat eksekusi — inkonsistensi yang kini diperbaiki)

Ini keputusan fail-closed, bukan kemunduran: sebelumnya jalur native menghasilkan
crash atau hasil nol, sekarang jatuh ke kernel Taichi dengan pesan jelas.

## 6. Ringkasan untuk pengambil keputusan

- **Operator native-nya sendiri benar dan cepat**: 34/34 akurasi lulus, conv
  5.8–26× lebih cepat, delta ukuran +1.9%. Kodenya layak.
- **Tetapi belum tersambung ke runtime**: hambatannya bukan kernel, melainkan
  **tidak adanya pointer device** pada tipe buffer bridge.
- Untuk mengaktifkannya, salah satu dari ini diperlukan:
  1. ekspos `data_ptr()` pada `TaichiGPUBuffer` (perubahan kecil di
     `taichi/aot_engine.py` atau di Rust `buffer.rs`), atau
  2. jalur native yang menerima handle bridge dan memetakan sendiri di sisi
     Rust (bukan pointer mentah), atau
  3. pakai `RustBuffer`/`RustAOTEngine` (yang memang punya `data_ptr`) untuk
     jalur neural, bukan bridge TCM.

Opsi (1) paling kecil dan tidak mengubah arsitektur.

## 7. Artefak

- `test_algorithm/accuracy_native.json` — 34 hasil akurasi
- `test_algorithm/bench_native.json` — conv & i64, median/min/p95/RSS
- `test_algorithm/models_native.json` — WeightNet + status 3 model lain
- `test_algorithm/measure_native_accuracy.py`, `measure_native_speed_memory.py`,
  `measure_native_models.py`, `probe_native_gather.py`,
  `probe_buffer_pointer.py`, `probe_handle_type.py`, `bisect_lightglue_crash.py`
