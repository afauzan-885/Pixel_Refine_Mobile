# `Pixel_Refine_Mobile` Python Backend Bridge

Jembatan langsung ke **`Pixel-Refine/pixel_refine_desktop/enhance_stack/core`** tanpa menyalin atau mengubah gaya penulisan/nama fungsi aslinya.

## Perintah CLI / IPC (JSON)

```powershell
# Cek koneksi ke enhance_stack/core
python python/backend_bridge.py ping

# Baca catalog algoritma asli dari enhance_stack/core/algorithm/catalog.py
python python/backend_bridge.py catalog

# Jalankan AverageDenoisingAlgorithm asli
python python/backend_bridge.py average --input frame1.png frame2.png --output out.png --alignment "No Alignment"
```

## Pembagian Peran
- **Slint UI (`ui/*.slint`)** — tampilan mobile `390×844` (touch-first).
- **Rust (`src/` + `slint_framework`)** — window, SQLite WAL, preview gambar, file handling, threading.
- **Python (`python/backend_bridge.py`)** — memanggil langsung `pixel_refine_desktop/enhance_stack/core/` dengan nama & logika 100% asli.
