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
| **RAW (DNG)** | 🚧 In Progress |
| **TIFF** | 🚧 In Progress |

---

## 🛠️ Algorithms & Features

### **1. Alignment**
- **Optical Flow (`Lucas Kanade`)** → Pyramidal optical flow motion compensation for mobile bursts.
- **No Alignment** → Direct pass-through mode for tripod/static shots.

### **2. Denoising & Stacking**
- **Average Stacking** → Multi-frame averaging for clean low-light shots (`cpuArm` NEON runtime-dispatched tiles with scalar parity fallback).
- **Median / Similarity Denoising** → 🚧 Planned (synced with Pixel Refine ecosystem).

### **3. Super Resolution & Enhancement**
- **MF-Super Resolution** → 🚧 Planned.
- **HDR Stacking** → 🚧 Planned.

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
