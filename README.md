<p align="center"><img src="resources/assets/images/Logo_Pixel_Refine.png" width="180" alt="Logo Pixel Refine Mobile"></p>

<h2 align="center"> Pixel Refine Mobile </h2>
<p align="center">
A computational photography tool for Android & Cross-Platform (Rust + Slint).
</p>

---

## 👋 Introduction

**Pixel Refine Mobile** is the official mobile version of Pixel Refine, designed to reduce noise and enhance image details through multi-frame fusion and computational photography algorithms directly on mobile devices.

This project aims to **bridge the gap** between professional cameras (DSLR/Mirrorless) and computational photography features on smartphones using **Rust**, **Slint UI**, and **`enhance_stack_core`** (with pure-Rust **`taichi_api`** / **`taichi_vision`** backend).

---

## 📸 Supported Image Formats

| Image Format | Mobile Status |
|--------------|---------------|
| **JPG / JPEG** | ✅ Supported |
| **PNG** | ✅ Supported |
| **RAW (DNG)** | ✅ Supported (Lossless JPEG / LJ92, linear Bayer `u16` pipeline + half-res demosaic & gamma 2.2) |
| **TIFF** | ✅ Supported |

---

## 🛠️ Algorithms & Features

### **1. Alignment (Multi-Frame Plugin)**
- **Optical Flow (`Lucas Kanade`)** → Pyramidal optical flow executed natively via compiled TCM v3 (`lucas_kanade` + zero-copy `remap`).
- **No Alignment** → Direct pass-through mode for tripod/static shots.

### **2. Multi-Frame Denoising (`MD`)**
- **Average Stacking** → Multi-frame averaging with 2-stage async CPU-decode prefetch (`sync_channel(2)`).
- **Spatial Fusion** *(replaces Similarity)* → Ghost-reduced spatial fusion executed natively via compiled Android `.tcm` (`spatial_weight_vulkan_arm64_android.tcm`) with per-burst GPU module/buffer caching (`SpatialWeightBurstCache`).

### **3. Single Enhance / Single Denoising (`SD` — `DenoisingDL V1`)**
- **`DenoisingDL V1`** → Pure-Rust native neural inference via **`taichi-neural`** (`ti_neural_*` inside `libtaichi_api.so`, zero Python / zero `libonnxruntime.so`).
  - **RAW (DNG)**: runs `raw_denoising_v2_256.nplnp` directly on the **linear Bayer sensor buffer** (`u16` → `[0.0, 1.0]` `f32`) **before** demosaic & gamma 2.2, preserving even `2×2` CFA phase per tile.
  - **RGB (JPG / PNG / TIFF)**: runs `rgb_denoising_v2_256.nplnp` in memory-safe `256×256` tiles.
- **Horizontal `ThumbnailFilmstrip`** → Fast lazy-loaded filmstrip with format badges (`DNG` / `TIFF` / `JPG` / `PNG`) and shared per-batch thumbnails across Project Hub & Editor.

### **4. Super Resolution & HDR**
- **MF-Super Resolution (`MSR`)** → Splash SR pipeline integration.
- **HDR Stacking (`HDR`)** → Noise-aware multi-frame exposure fusion.

### **5. Mobile UX & Reliability**
- **Zero-Drop Atomic Import Queue (`picked_queue/`)** + zero-copy `READ_MEDIA_IMAGES` direct paths (no cache duplication / no `ENOSPC` purges).
- **Persistent SQLite** storing paths, `batch_id`, `image_id`, and `process_mode` (`MD` / `SD` / `MSR` / `HDR`).
- **Before / After Compare Slider** → Left = Original, Right = Result, local drag updates (zero ANR), background-thread JPEG export.
- **System Back / Swipe-Back** navigation across modals, Settings, Export, Editor, and Project Hub.

---

## ⚙️ Specifications & Tech Stack

| Component | Specification |
|-----------|---------------|
| **Language** | Rust (pure Rust, no C++/LLVM runtime) |
| **UI Framework** | Slint |
| **Core Pipeline** | `enhance_stack_core` (1:1 port) + `taichi_vision` |
| **GPU Backend** | Vulkan 1.1 → 1.4 (`ti.vulkan`, strict Android targeting) |
| **CPU Backend** | `cpuArm` (`aarch64` NEON / `FP16` / `DotProd` runtime dispatch) |
| **Min Android SDK** | Android 10 (API 29) |
| **Target Android SDK** | Android 17 (API 37, 16 KB ELF page alignment) |
| **Desktop Preview** | Windows (`390×844`) |
| **License** | GNU Lesser General Public License v3.0 (LGPL-3.0) |

---

## 🚀 How to Run & Build

### Development Run (Desktop Preview):
```powershell
cargo run
```

### Run Tests:
```powershell
cargo test --offline
cargo test --offline --manifest-path crates/enhance_stack_core/Cargo.toml
```

### Check Android ARM64 Target:
```powershell
cargo check --offline --manifest-path crates/enhance_stack_core/Cargo.toml --target aarch64-linux-android
```

### Render PNG Snapshot:
```powershell
cargo run -- --snapshot out_dir
```

---

## 📄 License

This project is licensed under the **GNU Lesser General Public License v3 (LGPL-3.0)** - see the [LICENSE](LICENSE) file for details.

UI made with [Slint](https://slint.dev) under the Royalty-Free License.

## ⚠️ Status
This application is **actively under development** and synchronized with the Pixel Refine core algorithms ecosystem.
