<p align="center"><img src="resources/assets/images/Logo_Pixel_Refine.png" width="180" alt="Logo Pixel Refine Mobile"></p>

<h2 align="center"> Pixel Refine Mobile </h2>
<p align="center">
A computational photography tool for Android & Cross-Platform (Compose Multiplatform).
</p>

---

## 👋 Introduction

**Pixel Refine Mobile** is the official mobile version of Pixel Refine, designed to reduce noise and enhance image details through multi-frame fusion and computational photography algorithms directly on mobile devices.

This project aims to **bridge the gap** between professional cameras (DSLR/Mirrorless) and computational photography features on smartphones using **Kotlin Multiplatform** and **Compose Multiplatform**.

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
- **Optical Flow / Block Matching** → Fast and accurate motion vector compensation for mobile bursts.
- **Feature Matching (AKAZE / ORB)** → Robust alignment against larger hand-shake and perspective drift.

### **2. Denoising & Stacking**
- **Average Stacking** → Multi-frame averaging for clean low-light shots.
- **Median Stacking** → Removes unwanted moving elements/ghosting artifacts while reducing noise.
- **Similarity Denoising** → Detail-preserving denoising based on pixel similarity.

### **3. Super Resolution & Enhancement**
- **Sub-pixel Fusion** → Reconstruct micro-details from multi-frame bursts.
- **HDR Stacking** → Extended dynamic range processing for high-contrast scenes.

---

## ⚙️ Specifications & Tech Stack

| Component | Specification |
|-----------|---------------|
| **Language** | Kotlin 2.1.0 |
| **Framework** | Compose Multiplatform (1.7.3) + GenericUI Kotlin |
| **Min Android SDK** | Android 7.0 (API 24) |
| **Target Android SDK** | Android 15 (API 35) |
| **Desktop Preview** | JVM 17+ (Windows, macOS, Linux) |
| **License** | GNU Lesser General Public License v3.0 (LGPL-3.0) |

---

## 🚀 How to Run & Build

### Development Run (Desktop Mode):
```powershell
./gradlew :composeApp:run
```

### Build Android APK:
```powershell
./gradlew :composeApp:assembleDebug
```
> APK location: `composeApp/build/outputs/apk/debug/composeApp-debug.apk`

---

## 📄 License

This project is licensed under the **GNU Lesser General Public License v3 (LGPL-3.0)** - see the [LICENSE](LICENSE) file for details.

## ⚠️ Status
This application is **actively under development** and synchronized with the Pixel Refine core algorithms ecosystem.
