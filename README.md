# Pixel Refine Mobile

Aplikasi fotografi komputasional **Pixel Refine Mobile** yang dibangun ulang dari nol menggunakan **Rust + Slint UI**, dengan port 1:1 **`enhance_stack_core`** (tanpa C++/LLVM) dan dukungan target **Android 10 (API 29) → Android 17 (API 37)** (`arm64-v8a`) serta preview desktop Windows (`390×844`).

## Arsitektur

- **`ui/`** — Antarmuka Slint murni (tanpa logika bisnis, SQL, atau matematika di file `.slint`).
- **`src/`** — State navigasi, controller proses background (`std::thread` + `AtomicBool` cancel token + `slint::invoke_from_event_loop`), dan integrasi ke `enhance_stack_core`.
- **`crates/enhance_stack_core/`** — Port Rust 1:1 dari `enhance_stack/core` (51 file, `snake_case`):
  - Alignment: `No Alignment`, `Lucas Kanade` (piramidal optical flow).
  - Denoising: `Average` (weighted/unweighted accumulator dengan tile L1 `≤ 24 KB`).
  - Kernel CPU ARM64 (`cpuArm`): `algorithm::neon_kernels` dengan runtime dispatch (`std::arch::is_aarch64_feature_detected!`) untuk NEON/`FP16`/`DotProd` dan fallback skalar parity 100%.
  - Strict Android Vulkan bridge (`taichi_bridge.rs`): menargetkan `vulkan_arm64_android` tanpa fallback diam-diam ke CPU/CUDA.
- **`taichi_vision/`** — Salinan terbaru aset dan algoritma dari `Pixel-Refine/taichi_vision` (tanpa `venv`/`__pycache__`/`.pytest_cache`).
- **`libs/`** — Runtime Taichi Android ARM64 (`vulkan_arm64_android`, `gles_arm64_android`).
- **`.cargo/config.toml`** — Konfigurasi linker ELF **16 KB page alignment** (`-Wl,-z,max-page-size=16384`, `-Wl,-z,common-page-size=16384`) untuk kepatuhan Android 15/16/17.

## Alur Layar

1. **`LoadingScreen`** (`ui/loading_screen.slint`) — Logo bundar `PIXEL REFINE`, strip judul, subtitle `Computational Photography Tools`, dan progress bar kesiapan komponen (4 tahap real timer untuk halaman 2–5).
2. **`ProjectHubScreen`** (`ui/project_hub.slint`) — Batch / Project Menu:
   - Jika belum ada project (`0 batch`), menampilkan **tombol `+` besar di tengah layar**.
   - Bagian **`RECENT PROJECT`** (dengan kartu `+ New Project`) dan **`OTHER PROJECT`** (otomatis terisi jika total batch `> 3` dan tidak dibuka selama `>= 3` hari).
   - **Long-press `450ms`** pada kartu batch untuk mode pilih banyak (hapus bulk dengan modal konfirmasi atau export ke `Batch Process`).
3. **`EditorScreen`** (`ui/editor_screen.slint`) — Strip batch horizontal atas, viewer mint dengan dropdown kustom (`Average`, `No Alignment`, `Lucas Kanade`, pemilihan gambar referensi), status pill proses, navigasi bawah (`MF-Denoise`, `MF-Super resolution`, `HDR`), dan tombol bulat hijau **`START`**.
4. **`ExportScreen` (`Batch Process`)** (`ui/export_screen.slint`) — Antrean export batch dengan pilihan folder tujuan, progress keseluruhan + ETA, tombol **`Edit Algorithm`** (overlay reusable `ui/edit_algorithm.slint`), long-press untuk hapus kartu dari antrean, dan toggle **`▶ Start Process` ↔ `× Cancel Process`**.

## Menjalankan & Pengujian

```powershell
# Unit test aplikasi mobile
cargo test --offline

# Unit test core pipeline & kernel NEON/skalar
cargo test --offline --manifest-path crates/enhance_stack_core/Cargo.toml

# Verifikasi kompilasi target Android ARM64 (API 29+)
cargo check --offline --manifest-path crates/enhance_stack_core/Cargo.toml --target aarch64-linux-android

# Jalankan preview mobile (390x844)
cargo run

# Render snapshot PNG
cargo run -- --snapshot out_dir
```

## Lisensi

Lihat [LICENSE](LICENSE) (LGPL-3.0).
