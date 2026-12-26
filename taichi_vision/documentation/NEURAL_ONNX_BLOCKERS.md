# Neural ONNX — Blocker Inventory

Status: 2026-11-14. Dokumentasi ini adalah **daftar kerja implementasi**, bukan
klaim kemampuan. Sumber otoritatif tetap source dan hasil eksekusi terbaru.

Arsitektur publik: `import taichi_vision.neural as neural` (lihat
`API_USAGE.md`). Kernel pool, operator lowering, fusion planning, TCM, dan
dispatch seluruhnya internal di `taichi_vision/taichi_algorithm/neural/`.

## 1. Bukti empiris (benchmark, backend=cpu, 3 run + 1 warmup)

| Model | Status jalur Taichi | Error pertama (fail-closed) | Op pemicu |
|---|---|---|---|
| `weightnet_512_cpu_fp32` | **Jalan** (parity max_abs 7.4e-19) | — | — |
| `disk_lightglue_pipeline.ort.onnx` | Blocked | `ONNX TopK INT64 indices require the isolated CPU candidate graph` | `TopK` |
| `optical_flow_estimation_raft_2023aug.onnx` | Blocked | `INT64 GatherElements requires supported data dtype and CPU candidate graph` | `GatherElements` |
| `sdu_net_512_fp32.onnx` | Blocked | `INT64 Transpose requires the isolated CPU candidate pool` | `Transpose` |

Ketiga kegagalan berakar pada satu capability absen: `session.int64_candidate`.

Verifikasi ulang:

```powershell
venv\Scripts\python.exe -c "import taichi_vision.neural as n; print(n.capabilities('cpu'))"
venv\Scripts\python.exe test_algorithm\qualify_neural_universal_vs_ort.py run --models raft
```

## 2. Komponen yang dibutuhkan

### B1 — Pool INT64 candidate aktif (`int64_candidate=True`) · blocker utama

~~Runtime mengaktifkan tensor INT64 device hanya bila `candidate_manifest.json`
di samping pool TCM lolos `_validate_candidate_manifest_v2`.~~

**DIGANTIKAN 2026-11-14 oleh jalur native.** Operator INT64 kini diimplementasikan
di Rust (`rust/crates/taichi-python/src/i64_native.rs`) dan dipanggil lewat
`taichi_vision/taichi_algorithm/neural/universal/native_i64.py`, sehingga artefak
candidate tidak lagi diperlukan. Syarat manifest di bawah tetap berlaku bila
seseorang memilih jalur pool.

- Syarat lama (tetap valid untuk jalur pool):
  `kind ∈ {neural_universal_int64_cpu_candidate_v17, …v18}`, `backend == "cpu"`,
  `schema_version == 2`, `compile_options == {"fast_math": false}`,
  `runtime_abi == taichi.tcm_contract.RUNTIME_ABI_VERSION` (kini 1),
  `target_identity == _target_identity("cpu")`,
  `kernel_sources_sha256 == _kernel_source_fingerprint()`,
  `tcm_sha256 == sha256(file TCM aktual)`, seluruh `graphs` ada di `cgraph:`.
- Alat lama: `tools/attach_int64_candidate_manifest.py` (dry-run default).

**Status 2026-11-14: FAIL-CLOSED by decision.** Dry-run menunjukkan artefak v18
dibangun dari source lain (`kernel_sources_sha256` `90f1ce…` vs sidik jari
sekarang `f4bf42…`) dan pada `taichi 1.7.4`, bukan 1.8.0. Manifest bisa dibuat
lolos validator, tetapi hanya dengan **menulis ulang provenance** — label itu
tidak dapat dibuktikan artefaknya. Keputusan: tetap fail-closed sampai pool
dikompilasi ulang (B1b).

### B1b — Kapabilitas kompilasi pool · wajib bila B1 tidak tersedia

Venv `taichi` 1.8.0 tidak menyediakan `ti.graph.GraphBuilder`, `ti.aot.Module`,
`add_graph`, atau `archive_module`; seluruh script compiler dihapus pada commit
`7ea248a9`. Yang harus disediakan:

1. Jalur build TCM (sisi Rust `fork_taichi_rust` atau pipeline C++)
   yang target-qualified: `cpu_x86_64_windows`, `cuda_…_nvidia`,
   `vulkan_…`, `opengl_…`.
2. Entry point `compile.py` setara `ALL_KERNELS → cgraph` yang memakai
   `taichi.graph.GraphBuilder` di build environment.
3. Manifest writer berbasis `taichi.tcm_contract.attach_manifest`
   (sudah tersedia di venv) + gate `validate_tcm`.
4. Toolchain MSVC/cargo — pekerjaan build, bukan pekerjaan runtime Python.

### B2 — Kernel kandidat INT64 untuk op yang dipakai model

**SELESAI 2026-11-14.** Diimplementasikan native di Rust, bukan sebagai kernel
pool. `taichi_python.i64_capabilities()` melaporkan 12 fungsi:

| Fungsi native | Menggantikan kernel pool |
|---|---|
| `i64_binary` | `nu_i64_binary_flat`, `…_scalar_rhs`, `…_broadcast_candidate` |
| `i64_cmp` | `nu_i64_cmp_flat`, `…_broadcast_candidate` |
| `i64_where` | `nu_where_i64_flat`, `…_broadcast_candidate` |
| `cast` | `nu_cast_f32_i64`, `nu_cast_i64_i32`, `nu_cast_i32_i64`, … |
| `fill` | `nu_fill_i64`, `nu_fill_i32` |
| `range_i64` | `nu_range_i64` |
| `gather_i64` | `nu_gather_i64_candidate`, `…_indices_f32/i64_candidate` |
| `gather_elements_i64` | `nu_gather_elements_i64_*_candidate` |
| `transpose4_i64` | `nu_transpose_general_i64_candidate` |
| `slice_axis_i64` | `nu_slice_axis_i64_candidate` |
| `concat_axis_i64` | `nu_concat2_i64_candidate`, `nu_copy_concat_axis_i64_candidate` |
| `topk_last_i64` | `nu_topk_last_i64_indices_candidate` |

Aktif otomatis begitu `taichi_python.pyd` dibangun ulang dari source fork;
`native_i64.available()` mendeteksinya tanpa menebak.

Cakupan yang **ditolak** secara sadar (tetap jalur pool): broadcast INT64
(binary/cmp), `Split`, `Expand`, `NonZero`, `ArgMax`, `ReduceX` INT64, dan
`Conv`/`Norm`/`Pool` INT64.

### B3 — Provenance/ABI konsisten

`taichi 1.7.4` (arsip) vs `1.8.0` (venv). Setiap build baru harus menulis
`taichi_version`, `target_identity`, dan `kernel_sources_sha256` dari
environment yang benar-benar membangunnya. Bila bridge 1.8.0 mengubah kontrak,
revisi `tcm_contract.RUNTIME_ABI_VERSION` bersama seluruh artefak.

### B4 — Pool GPU (cuda / vulkan / opengl)

Tidak ada artefak pool GPU di tree (hanya arsip 79-kernel era 2026-10-20 yang
tidak kompatibel dengan registry sekarang). Perlu B1b per backend + gate ABI per
target. Sampai itu `backend != "cpu"` tetap `BackendUnavailable` eksplisit.

### B5 — Verifikasi cakupan operator sisanya

Setelah B1 aktif, ulangi inventaris model. Operator yang belum terbukti di jalur
pool: `Resize` (`half_pixel`), `MultiHeadAttention` (`num_heads=4`), `NonZero`
(data-dependent), `Mod`, `LogSoftmax`, `PRelu` broadcast. Butir ini verifikasi,
bukan asumsi.

### B6 — Kinerja dispatch

`weightnet_512_cpu_fp32` pada 512×512: ORT 57.1 ms vs Taichi 908.4 ms (rasio
15.9×, baseline pertama). Bukan blocker fungsional, tetapi prasyarat gate
performa ≤1.05×. Komponen: batch dispatch, kurangi `module.run` per node, arena
buffer, dan hilangkan alokasi scratch per panggilan.

## 3. Urutan penutupan

1. **B1b** (toolchain) → kompilasi pool + candidate INT64 dari source sekarang.
2. **B1** → aktifkan candidate, lalu ukur ulang LightGlue/RAFT/SDU.
3. **B5** → tutup operator sisa bila masih ada penolakan.
4. **B4** → backend GPU, satu per satu dengan gate ABI.
5. **B6** → optimasi dispatch setelah fungsional stabil.

## 4. Batas klaim

- Semua status di atas adalah hasil eksekusi CPU pada mesin pengembangan ini.
  Backend GPU **belum dikualifikasi**.
- Rasio performa adalah baseline pertama, bukan angka final.
- Model yang blocked tidak "hampir jalan": mereka ditolak secara eksplisit oleh
  guard capability, dan `taichi_vision.neural` melaporkan alasannya lewat
  `describe()` / `capabilities()`.
