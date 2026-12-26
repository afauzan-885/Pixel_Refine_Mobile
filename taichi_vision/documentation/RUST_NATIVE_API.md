# Spesifikasi API Native Rust (`taichi` Library)

Dokumen ini menjelaskan antarmuka pemrograman aplikasi (API) yang diekspos oleh ekstensi native Rust (`taichi_python.pyd`) dan modul inti `taichi` di lingkungan virtual environment.

---

## 1. Zero-Copy Buffer Engine (PEP 3118)

### `ti.allocate_buffer(size_bytes: int) -> RustBuffer`
Mengalokasikan memori beraliansi 64-byte untuk komputasi SIMD dan GPU interop.

- **Parameter**:
  - `size_bytes`: Ukuran buffer dalam bytes (`int`).
- **Return**: Objek `RustBuffer` yang mengimplementasikan Python Buffer Protocol (`memoryview`, `np.asarray`).
- **Contoh Penggunaan**:
  ```python
  import taichi as ti
  import numpy as np

  # Alokasi buffer 4K float32
  buf = ti.allocate_buffer(3840 * 2160 * 4 * 4)
  arr = np.asarray(buf).view(np.float32).reshape(2160, 3840, 4)
  ```

### `ti.BufferSession(engine=None, sync_on_exit=True, tag=None, ring_slots=2)` (`RustBufferSession`)
Manajer kepemilikan dan cache buffer VRAM berbasis Rust (tanpa bergantung pada GC Python) dengan **3 API inti**:
- **`view(source_or_shape, *, dtype=..., is_vector=..., tag=None, host=False)`**: Mengambil handle residen tanpa copy (menggunakan tagged scratch cache jika `tag` diisi, ring pool jika tanpa `tag`, atau upload in-place jika diberi array host).
- **`borrow(resource, *, from_session=None)`**: Meminjam & menge-pin resource secara atomik dan mengembalikan `BorrowedScope` (RAII `Drop` otomatis menurunkan `borrow_count` saat scope berakhir).
- **`release(resource=None, *, to=None, retain=False, keep=())`**: Melepas resource (ditunda sampai `borrow_count == 0`), memindah kepemilikan antar session (`to=`), atau melepas dari session tanpa membebaskan VRAM (`retain=True`).
- **`own(resource, *, releaser=None)`**: Mengadopsi buffer yang sudah dialokasikan ke dalam kepemilikan session.

### `DeviceArray` (`Send + Sync`, Residen Lintas Thread)
Buffer GPU eksplisit di CUDA (`CUdeviceptr`) dan Vulkan (`VkBuffer` + persistent staging) yang aman diakses/di-drop lintas worker thread:
- `device_ptr() -> int`: Mengembalikan raw `CUdeviceptr` (CUDA) untuk interop zero-copy (mis. ONNX Runtime IO-binding via `run_onnx_resident`).
- `copy_from(src: DeviceArray)`: Salinan Device-to-Device (`cuMemcpyDtoDAsync_v2` / `vkCmdCopyBuffer`) tanpa lewat host RAM.
- `download_into(out: np.ndarray)`: Readback langsung ke array host C-contiguous yang sudah dialokasikan (zero-alloc).
- `to_numpy() -> np.ndarray`: Readback ke array NumPy baru.

---

## 2. Multi-Tile Planner & Halo Slicer

### `ti.plan_tiles(image_width: int, image_height: int, tile_size: int, halo: int) -> TilePlan`
Menghitung pembagian blok gambar adaptif dengan border halo untuk mencegah artefak jahitan (boundary seam artifacts).

- **Parameter**:
  - `image_width`: Lebar gambar sumber.
  - `image_height`: Tinggi gambar sumber.
  - `tile_size`: Ukuran blok maksimum (misal: 1024 atau 2048).
  - `halo`: Lebar overlap/halo (misal: 16 atau 32 pixel).
- **Return**: Objek `TilePlan` yang berisi list `TileBox`.
- **Atribut `TileBox`**:
  - `x`, `y`, `width`, `height`: Koordinat inti (core) tanpa halo.
  - `halo_x`, `halo_y`, `halo_width`, `halo_height`: Koordinat termasuk halo pelindung.

---

## 3. Cranelift JIT Expression Compiler

### `ti.box_blur(src_array: np.ndarray, radius: int) -> np.ndarray`
Menjalankan box blur berkecepatan tinggi yang dikompilasi secara instan oleh JIT compiler Cranelift Rust.

- **Parameter**:
  - `src_array`: Array 2D grayscale (`float32` atau `uint8`).
  - `radius`: Radius box filter dalam pixel.
- **Return**: Array hasil blur dengan shape dan dtype yang sesuai.

### `ti.box_blur_into(src_array: np.ndarray, dst_array: np.ndarray, radius: int)`
Varian in-place tanpa alokasi memori tambahan.

---

## 4. Native DNG Decoder

### `ti.read_dng(file_path: str) -> dict`
Membaca file DNG/RAW secara langsung dari disk menggunakan engine parser Rust TIFF/DNG tanpa spawn child process eksternal.

- **Parameter**:
  - `file_path`: Path lengkap ke file `.dng`.
- **Return**: Dictionary berisi:
  - `"cfa_pattern"`: Pola Bayer (misal: `"RGGB"`, `"BGGR"`).
  - `"black_level"`: Level hitam sensor.
  - `"white_level"`: Level saturasi sensor.
  - `"raw_data"`: Array 2D data sensor mentah (raw sensor array).

---

## 5. SIMD Normalized Cast Engine

### `ti.cast(src: np.ndarray, target_dtype: type) -> np.ndarray`
Konversi tipe data dengan pemetaan rentang matematis standar fotografi komputasional:
- `float32 [0.0, 1.0] -> uint8 [0, 255]`
- `float32 [0.0, 1.0] -> uint16 [0, 65535]`
- `uint8 [0, 255] -> float32 [0.0, 1.0]`
- `uint16 [0, 65535] -> float32 [0.0, 1.0]`

---

## 6. Hardware Backend & Seleksi Perangkat

| Simbol | Deskripsi |
| :--- | :--- |
| `ti.CANONICAL_BACKENDS` | Tuple nama backend resmi: `('cpu', 'cuda', 'vulkan', 'opengl', 'gles')` |
| `ti.normalize_backend(name)` | Membersihkan dan menormalisasi string backend |
| `ti.normalize_vendor(name)` | Mengidentifikasi vendor GPU (`nvidia`, `intel`, `amd`, `apple`) |
| `ti.make_device_selector(record)` | Membentuk metadata selector adapter stabil untuk konfigurasi |
| `ti.scan_vulkan_device_records()` | Memindai adapter Vulkan fisik yang tersedia |
| `ti.scan_cuda_device_records()` | Memindai perangkat NVIDIA CUDA aktif |
