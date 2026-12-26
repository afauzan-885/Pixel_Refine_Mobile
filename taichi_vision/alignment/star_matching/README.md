# star_matching

Deteksi bintang, pencocokan geometris, dan estimasi homografi untuk align
citra langit. API publik:

```python
import taichi_vision
result = taichi_vision.find_and_match_star(frame, reference)
# atau: taichi_vision.findAndMatchStar(src, dst, config=StarMatchConfig())

result.status        # OK | NOT_ENOUGH_STARS | NO_MATCH | DEGENERATE
result.num_src_stars # jumlah bintang terdeteksi di frame
result.num_dst_stars # jumlah bintang terdeteksi di reference
result.num_matches   # jumlah pasangan hasil voting
result.num_inliers   # pasangan inlier setelah RANSAC
result.src_pts       # (N, 2) float64, keypoint bintang frame sumber
result.dst_pts       # (M, 2) float64, keypoint bintang referensi
result.matches       # (K, 2) int64, indeks (src, dst)
result.inlier_mask   # (K,) bool
result.transform     # (3, 3) float64, dst = H @ src (H[2,2] = 1)
result.rms_px        # RMS residual inlier dalam piksel
result.reason        # alasan status
result.to_cv_keypoints()  # (list[KeyPoint], list[KeyPoint], list[DMatch])
```

Pemakaian dengan OpenCV:

```python
H = result.transform
warped = cv2.warpPerspective(frame, H, (reference.shape[1], reference.shape[0]))
```

## Pipeline

1. **Deteksi** (`detect.py`): luminans, latar median + MAD, puncak lokal,
   centroid sub-piksel, momen kedua untuk FWHM/roundness, tolak bintang
   jenuh/lonjong/terlalu kecil-besar, NMS jarak.
2. **Deskriptor segitiga** (`triangles.py`): tiap triplet bintang jadi
   signature rasio sisi terurut `(s2/s1, s3/s1)` plus chiralitas. Segitiga
   pipih/terlalu kecil dibuang; jumlah dibatasi `max_triangles`.
3. **Pencocokan** (`matcher.py`): spatial hash di ruang rasio, kandidat
   terdekat dengan toleransi `triangle_ratio_tolerance`, cek rentang skala
   dan chiralitas. Tiap pasangan segitiga memberi suara ke 3 pasangan
   bintangnya. Pasangan dipertahankan bila suaranya >= `vote_ratio` dari
   suara maksimum (dan >= `min_votes`). Deterministik, tanpa RNG.
4. **Estimasi** (`estimate.py`): RANSAC homografi (MSAC + refinemen LM)
   dari `taichi_vision.taichi_algorithm.alignment.quality`, lalu gerbang
   kualitas (jumlah/rasio inlier, residual median/p95, coverage spasial,
   condition number, det non-mirror). Gagal -> `NO_MATCH` (masalah residual)
   atau `DEGENERATE` (matriks tidak valid), `transform=None`.

## Konvensi

- Koordinat: `x = kolom`, `y = baris`, pusat piksel di bilangan bulat.
- `H` memetakan frame sumber ke referensi (`dst = H @ src`).
- Input: NumPy 2-D grayscale atau (H, W, 1|3|4), int/float, tanpa NaN/Inf.
- Mirror tidak didukung secara default (`allow_mirror=False`).

## Parameter utama (`StarMatchConfig`)

- Deteksi: `detection_sigma`, `peak_min_separation`, `max_stars`,
  `min_fwhm_px`/`max_fwhm_px`, `min_roundness`, `max_saturated_fraction`.
- Segitiga: `max_triangles`, `min_side_px`, `min_side_ratio`.
- Matching: `triangle_ratio_tolerance`, `scale_min`/`scale_max`,
  `vote_ratio`, `min_votes`, `max_matches`, `allow_mirror`.
- Estimasi: `ransac_threshold_px`, `ransac_iterations`, `seed`,
  `min_inliers`, `min_inlier_ratio`, `min_spatial_coverage`,
  `max_condition_number`.

## Provenance

Ide metode (triangle matching / geometric hashing) berasal dari literatur
publik: Valdes et al., PASP 107, 1119 (1995); Lang et al. 2010
(Astrometry.net). Implementasi ditulis dari nol untuk proyek ini; tidak ada
kode, identifier, komentar, struktur, atau konstanta yang disalin dari
proyek lain (termasuk Siril, GPL). Semua ambang dikalibrasi lewat uji
sintetis di `taichi_vision/tests/test_star_matching.py`.

## Performa

Pengukuran pada 4K (3840×2160, 20 bintang, noise sedang, CPU
i7-8565U, Taichi 1.8.0, jalur cepat aktif), command:
`venv\Scripts\python.exe` dengan script timing inline:

- Baseline (implementasi awal): ~9400 ms per pasangan.
- Setelah optimasi: ~445 ms median (input float64), ~356 ms (input float32).
- Breakdown per frame 4K: deteksi ~105–130 ms, segitiga ~10–25 ms,
  matching ~15–40 ms, estimasi homografi ~10–30 ms.

Optimasi yang diterapkan: cv2.sepFilter2D untuk Gaussian; local-max
per-kandidat (bukan dilate full-image); statistik latar terstridi
(`flat[::64]`); pembangunan segitiga tervektorisasi NumPy; pencocokan
cKDTree (`query_ball_point`) untuk pasangan lintas-set; RANSAC homografi
AOT + refinemen host float64; jalur float32 zero-copy di batas API.

Yang dicoba dan gagal: OpenCL UMat chain (79–109 ms termasuk download,
lebih lambat dari CPU 61 ms); Taichi Vulkan untuk filter stencil
(init menggantung pada proses berumur panjang); iterasi dilate 3×3
(87 ms vs 27 ms); rantai mask uint8 cv2 (40 ms vs 19 ms NumPy).

Target 150 ms CPU belum tercapai pada CPU kelas ini — pipeline 8 juta
piksel per frame terikat bandwidth memori. Jalur GPU via Taichi AOT
(jembatan sudah ada di `taichi_algorithm/alignment/homography_aot.py`)
adalah langkah berikutnya yang tersisa.
