# RAW Bracket Fusion (`hdr_merge_raw`)

Port fusi bracketing gaya HDRMerge untuk raw pre-demosaic, **tanpa** black/white
level, **tanpa** alignment, **tanpa** demosaic, dan **tanpa** white balance.

## Apa yang dilakukan

1. Urutkan frame dari paling gelap ke paling terang (otomatis dari persentil
   95 nilai non-saturasi, atau dipaksa lewat `assume_ordered=True`).
2. Estimasi response function per pasangan frame bertetangga, per plane CFA:
   bagian bawah linear (gain), bagian atas fit Whittaker smoothing
   (second-difference penalty) yang dipaksa monoton.
3. Pilih per piksel frame paling terang yang belum saturasi di area 3x3-nya.
4. Feathering: dilasi mask + box blur menghasilkan bobot transisi kontinu.
5. Compose linear di ruang respons: `v = lower*(1-p) + upper*p`.

Output tetap mosaic raw (float32) pada skala DN frame paling gelap.

## Batasan

- **Level handling diabaikan**: tidak ada pengurangan black level dan tidak ada
  pembagian white level. Metadata level pada `RawMosaicFrame` tidak memengaruhi
  hasil (lihat `test_level_metadata_ignored`).
- **Saturasi default**: integer frame dianggap saturasi pada nilai max dtype
  (uint16 -> 65535). Frame float tidak auto-saturasi; gunakan
  `saturation_masks` eksplisit.
- **Alignment diabaikan**: frame diasumsikan sudah sejajar piksel.
- **Tidak ada AOT/TCM** pada fase ini; backend Taichi memakai JIT.

## Pemakaian

```python
from taichi_vision.taichi_algorithm.hdr_merge_raw import (
    RawFusionConfig,
    hdr_merge_raw,
)

result = hdr_merge_raw(
    [frame_dark, frame_mid, frame_bright],
    config=RawFusionConfig(feather_radius=2),
    backend="numpy",   # atau "taichi"
)
print(result.mosaic.shape)        # (H, W) float32 DN
print(result.report.order)        # urutan gelap ke terang
print(result.report.source_counts)  # piksel per frame sumber
print(result.report.unresolved_pixels)  # semua frame saturasi
```

## API Publik

- `hdr_merge_raw(frames, saturation_masks=None, config=None, backend="numpy")`
- `estimate_response_function(dark, bright, ...)` untuk satu pasang frame
- `RawFusionConfig(feather_radius, assume_ordered, response)`
- `ResponseConfig(smoothing_lambda=200, top_scale=0.9, min_samples=64, max_bins=256)`
- `RawFusionResult(mosaic, saturation_mask, source_map, report)`

## Perbedaan dari keluarga `hdr_*.py`

`image_processing/hdr_fusion.py` dan kerabatnya bekerja di RGB post-demosaic
dengan bobot Mertens (noise/exposure/detail) dan Laplacian pyramid. Package ini
bekerja sebelum demosaic, pada nilai DN mentah, dan mengganti piksel antar-frame
berdasarkan saturasi, bukan menjumlahkan eksposur berbobot.

## Bukti pengujian

`taichi_vision/tests/test_raw_fusion.py`: 12 tes, semuanya lulus dengan venv
proyek, mencakup validasi input, pemulihan ground truth linear, urutan otomatis,
prioritas frame terang non-saturasi, paritas NumPy vs Taichi, determinisme, dan
keabaidan metadata black/white level.

## Catatan implementasi

- Backend `taichi` menginisialisasi CUDA sekali per proses (fallback Vulkan lalu
  CPU); kernel `_fused_lookup_kernel` menggabungkan lookup respons + seleksi
  frame + compose. Feathering memakai `cv2.filter2D` separable + normalisasi
  NumPy vektor (terbukti lebih cepat daripada versi Taichi pada GPU ini).
- Taichi 1.8.0 CUDA memiliki bug: indeks `x` dari loop 2D ke ndarray 1D memicu
  `CUresult 700`. Lookup per-pixel karena itu dijalankan lewat kernel dengan
  `plane = planes[y]` (plane per baris, valid untuk pola Bayer standar).
