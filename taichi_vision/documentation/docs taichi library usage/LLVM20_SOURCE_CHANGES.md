# Taichi LLVM20 source changes and build evidence

This file is the change manifest for the `afauzan-885/fork_taichi` Windows
LLVM20 work. It is intentionally factual: a change is marked **fixed** only
when it is present in the fork and covered by the build/smoke evidence below.

## Fixed source changes

| Area | Change | Status / commit |
| --- | --- | --- |
| LLVM CMake export | Redirect the stale VS2019 DIA export to the installed VS2022 BuildTools SDK. | Fixed in `ec752c5` |
| Windows CRT | Pin clang-cl/CMake targets to static `/MT` so core, RHI, Python, C API and UI do not mix CRT modes. | Fixed in `ec752c5` |
| clang-cl flags | Do not pass cl.exe-only `/MP` to clang-cl; retain compatible `/bigobj`. | Fixed in `ec752c5` |
| Windows linking | Restrict `/Gy` and stripping (`-s`) to compatible toolchains/platforms. | Fixed in `ec752c5` |
| CUDA AOT generation | Use `clang++.exe` for CUDA LLVM bitcode generation while the host build uses `clang-cl.exe`. | Fixed in `ec752c5` |
| LLVM20 AOT metadata | Stop calling `.str()` on LLVM20 APIs that already return `std::string` in `llvm_aot_module_loader.cpp` and `llvm_aot_module_builder.cpp`. | Fixed in `ec46514` |
| Build reproducibility | Replace stale LLVM15/clang14 defaults with LLVM20/clang-cl, current Vulkan cache, driver-native CUDA, and explicit backend switches. | Fixed in `5418c48` |
| Python packaging | Add Python 3.12 wheel classifier and update the fork/unit-test documentation paths. | Fixed in `5418c48` |

The corresponding implementation files are kept in the source tree; this
table is the human-readable marker for reviewers and future AI agents.

## Reproducible Windows build

- Source: `5418c48` (build started from `ec4651490c65211e8119c95ab2df3db281c89200`)
- Python: 3.12.9 (`E:/APP Developer/Workspace/venv`)
- LLVM: 20.1.5 (`D:/development_build/LLVM20/clang+llvm-20.1.5-x86_64-pc-windows-msvc`)
- MSVC environment: VS2022 BuildTools, MSVC 14.44
- CMake: 3.31.10; Ninja: 1.13.0
- Vulkan SDK: `C:/Users/BelutGoyang/AppData/Local/ti-build-cache/vulkan-1.3.296.0`
- CUDA: `TI_WITH_CUDA=ON`, `TI_WITH_CUDA_TOOLKIT=OFF` (driver-native mode)
- Target switches: LLVM, C API, CUDA, OpenGL and Vulkan enabled; Release; tests off

Artifacts (kept outside Git):

| Artifact | Location | SHA-256 |
| --- | --- | --- |
| CPython wheel | `D:/development_build/taichi_runtime_llvm20_dist_20260819/taichi-1.7.4-cp312-cp312-win_amd64.whl` | `4FF502166837E40566C973FB8DB3797A97CD2AB57593CAFD15B4A2A2335CEF79` |
| Runtime-only archive (original filename sanitized) | `D:/development_build/taichi_runtime_llvm20/[runtime-only archive].zip` | `5EC1A51C6E3F94A29A03D4FC0DBF70F839448F829363075123B163D20433E3FC` |

Full compiler output: `D:/development_build/taichi_runtime_llvm20_build_20260819.log`.

## Actual validation

The clean staged runtime passed import/version checks (`1.7.4`, LLVM 20.1.5),
reported CUDA and Vulkan support, and initialized `cpu`, `cuda`, `vulkan`,
and `opengl` on the current Windows machine. This proves build and local
initialization only; it is **not** a claim of algorithm parity on every GPU.

## Open GitHub issues

These are intentionally open and should be tracked as issues rather than
hidden in build notes:

1. **Desktop backend CI matrix**: run CPU/CUDA/OpenGL/Vulkan smoke, graph, and
   NumPy/OpenCV parity tests on real target devices and publish artifacts and
   hashes. Driver-native CUDA compilation does not emulate CUDA execution.
2. **Android ARM64 toolchain**: add an Android NDK cross-build and validate
   CPU ARM64, GLES and Vulkan ARM64. The NDK was not installed for this build,
   so mobile artifacts are not included.

The current source tree also emits a non-blocking `SyntaxWarning` in
`taichi/tools/image.py` for an invalid escape sequence; it should be cleaned
up separately without mixing it into the LLVM20 build fix.

## Agent hand-off rule

When changing this fork, update this manifest with the source commit, exact
toolchain, command, artifact hashes, and evidence. Never report a backend as
production-ready from artifact presence alone.

The detailed failure-to-success build transcript is retained in
`docs/build_logs/`. Intermediate compiler caches and packaged binaries remain
outside Git.

## Penyapuan konkurensi sebelum build — 2026-10-10

Status bagian ini: **patch sumber dan pemeriksaan statis**, belum mencakup
build, eksekusi perangkat, parity, sanitizer, atau benchmark. Bukti build
historis di atas tidak memvalidasi patch baru ini. Audit berjalan dengan dua
agent paralel dan integrasi oleh koordinator; perubahan lokal yang sudah ada
dipertahankan.

### Perubahan sumber

| Area | Perbaikan |
| --- | --- |
| Vulkan | Sinkronisasi queue/stream, registry lifetime, cache descriptor/renderpass/pipeline dan freelist command buffer; penanganan kegagalan alokasi; predicate device-address menggunakan usage buffer. Query profiler dipasangkan dengan command buffer pemilik dan query belum siap tidak ditunggu secara global. |
| Interop | Lease melindungi pembuatan, copy, invalidasi dan pelepasan mapping Vulkan–CUDA. Invalidator kedua menunggu pelepasan pertama. Mapped CUDA buffer dilepas sebelum external memory; import memakai ukuran blok dan flag dedicated VMA. CPU–Vulkan menjaga lease sumber dan bounds selama copy. |
| CUDA/AMDGPU | Context current pada thread pemanggil, registry allocation, cleanup mapped staging/async allocations dan cache sesuai device pemilik. Trace–launch–stop profiler dilindungi bersama. HIP guard memakai native context dan ukuran packed arguments memakai `size_t`. Pengisian AMDGPU memakai pola 32-bit serta jumlah elemen yang benar. |
| CPU/pool | Iterator cache disimpan sebelum erase; cache dan raw-memory ownership dipisahkan per device. Registry CPU dilindungi selama copy; mapped allocation tidak dilepas sebelum unmap dan imported memory tetap milik caller. |
| Kompilasi | Compiled data tetap hidup setelah dump cache; metadata dipersist tanpa memindahkan pemilik reference. Lazy initialization manager/launcher dan state kompilasi bersama disinkronkan. |
| Runtime | Program dan LLVM executor melindungi dispatch, registrasi, alokasi, sinkronisasi dan finalisasi yang memakai state bersama. Registrasi kernel inline (dipanggil setelah binding Python melepas GIL), counter ID, dan registry texture memakai lock lifecycle Program. Launcher AOT langsung memakai guard executor yang sama. Worker CPU tetap paralel dalam dispatch. Runtime selesai sebelum backing memory dilepas; resource milik Program dihancurkan sebelum reset pool. Akses runtime yang sudah finalized ditolak. |
| DX11/OpenGL | DX11 memperbaiki offset/range, staging map/upload, padding constant data, pelepasan shader dan completion wait. OpenGL menegakkan thread pemilik context, memvalidasi range/mapped state, membersihkan alokasi gagal, serta menunda penghapusan program GL ke thread pemilik saat destructor berjalan di thread lain. |
| Gfx | Bounds root-buffer diperiksa sebelum indexing; tracking argpack dibersihkan setelah sinkronisasi selesai. |

Submit Vulkan mereclaim referensi dari fence yang telah selesai pada submit
berikutnya. Referensi semaphore dimiliki per submission, sehingga reuse
command list tidak menambah semaphore ke reference recording permanennya.
Ini perbaikan lifetime/retensi; penghematan ms/MB belum diukur. Completion
wait tambahan untuk interop dan pelepasan tertentu dapat menambah latency.

### Kontrak dan bukti

- Tidak ada field objek, virtual slot, signature API publik, export annotation,
  graph/target AOT atau format/payload TCM yang diubah pada pass ini. Helper
  sinkronisasi memakai state internal di luar layout objek. Inventaris simbol
  dan ABI biner masih wajib dibandingkan sesudah build.
- `unit_test/`, seluruh `.tcm`, serta runtime aplikasi `engine.py` tetap di luar
  scope. Overlay Farneback lama dan perubahan manifest TCM merupakan pekerjaan
  terpisah. Prefiks branding lawas tidak ditemukan pada scan teks terpelihara
  di `taichi`, `python`, `docs`, dan konfigurasi root yang diperiksa.
- Perintah pemeriksaan: `git -c safe.directory='E:/APP Developer/Eel-Dance/fork_taichi'
  diff --check -- taichi/rhi taichi/runtime taichi/program taichi/compilation_manager
  python/taichi docs/LLVM20_SOURCE_CHANGES.md`. Hasil: lulus pemeriksaan whitespace;
  Git memberi warning konversi LF/CRLF. Caller, declaration dan urutan lock juga
  ditinjau dari source.
- Backend yang ditinjau: CPU, CUDA, Vulkan, OpenGL, AMDGPU dan DX11. Perangkat
  aktual, shape dan dtype: **belum dijalankan**. Tidak ada bukti parity atau
  angka performa untuk patch ini.
- CMake 4.4.4 dan Ninja 1.13.2 tersedia di
  `E:\APP Developer\Eel-Dance\builder-tools\cmake` dan `...\ninja`.
  Cache build lama masih merujuk drive/path lama dan perlu konfigurasi ulang.

### Batas yang masih harus divalidasi

Handle yang sudah freed tetap invalid; recycled allocation ID belum memiliki
jaminan terhadap stale handle/ABA. Recording command pool mengikuti kontrak
thread pemilik. Caller interop wajib mengurutkan producer Vulkan atau CUDA
custom stream sebelum copy; API ini belum membawa semaphore lintas backend.
Lease pool kini mencakup `Program`, executor LLVM, dan `CpuDevice`; pemakai
`HostMemoryPool` langsung di luar jalur tersebut tetap wajib mengatur lifetime
sendiri. Raw mapped/imported pointer juga memerlukan penjagaan lifetime oleh
caller. Kombinasi usage/shape DX11 tertentu dan pending resource OpenGL tetap
memerlukan uji perangkat. Tidak ada klaim bahwa seluruh bug telah hilang atau
semua hardware sudah mencapai potensi realtime maksimal.

Tahap berikutnya adalah build bersih, pemeriksaan ABI/simbol dan digest TCM,
stress konkurensi, regresi/parity, lalu pengukuran latency serta peak/resident
memory pada workload sebelum/sesudah yang sama. Catat backend, perangkat,
shape, dtype, perintah dan hasil untuk setiap tingkat bukti. Laporan agent dan
memori kerja sementara dibersihkan setelah integrasi; tidak ada skrip uji atau
artefak verifikasi baru yang ditinggalkan di checkout.

### Tindak lanjut implementasi — 2026-10-10

- Descriptor Vulkan kini memakai set baru saat set lama masih direferensikan
  command buffer; perubahan binding dan finalisasi diserialkan per resource set.
- Query profiler yang tidak pernah disubmit dibuang setelah command buffer
  pemiliknya hilang. Pointer profiler CUDA/AMDGPU sekarang mengikuti pemilik
  runtime dan runtime tanpa profiling tidak menghapus profiler milik runtime lain.
- Reset `HostMemoryPool` ditunda sampai seluruh `Program` dan executor LLVM
  melepaskan lease internalnya; runtime yang masih hidup tidak kehilangan
  result buffer akibat finalisasi runtime lain.
- Destructor `CpuDevice` menghapus state map registry dan melepas alokasi
  eksklusif yang masih dimiliki device sebelum melepaskan lease pool.
- Registrasi alokasi CUDA/AMDGPU membersihkan alokasi GPU bila zero-fill atau
  penyimpanan ke registry gagal. Dump cache kompilasi menulis ulang file yang
  hilang atau terpotong.
- Konfigurasi CUDA stream diserialkan terhadap satu transaksi upload/launch/
  readback utuh, sehingga `ti_set_cuda_stream` tidak dapat menyisipkan stream
  baru di antara snapshot stream dan submit kernel.
- Probe OpenGL/GLES kedua ditolak bila akan mengganti profile atau thread
  pemilik context global. Jalur buffer OpenGL hasil import tetap dapat
  diunggah/dibaca dan pelepasannya tidak menghapus buffer milik pemanggil.
  C API runtime import mempertahankan context dan loader milik pemanggil.
  Penghapusan program tertunda menyimpan generasi context agar ID GL lama tidak
  menghapus program berbeda setelah reset.
- DX11 `buffer_fill` menyalin raw buffer yang sama setelah clear ke salinan
  kanonik; helper refresh tidak dipanggil setelah clear sehingga hasil
  subrange/full-fill tidak tertimpa data lama.
- Transisi layout Vulkan kini memakai pemetaan `switch` lokal; dua peta statis
  yang sebelumnya dimutasi pada setiap pemanggilan telah dihilangkan sehingga
  tidak lagi berbagi state mutable antar-thread.
- Getter waktu kompilasi `Program` dipertahankan inline seperti kontrak awal;
  helper pemasangan alamat OpenGL ditempatkan di header internal, bukan header
  API umum.
- Registrasi kernel inline kini mengambil mutex lifecycle `Program` yang sama;
  binding Python melepas GIL pada pemanggilan tersebut.
- Pengulangan headless pada checkout ini: 70 test Python lulus untuk allocator
  lifecycle, buffer session cache, memory contract, Gfx capability, backend
  dispatch metadata, AOT warmup batch, TCM ABI, dan TCM preflight. Ini bukti
  Python/kontrak, bukan eksekusi native RHI atau validasi perangkat.
- Unit test headless: 82 lulus dari suite allocator lifecycle, buffer session,
  memory contract, Gfx capability, backend dispatch, warmup batch, TCM ABI,
  TCM preflight, dan subset watchdog. Pengulangan berikutnya menghasilkan 81
  lulus dan satu timeout pada probe subprocess watchdog (batas internal 10 detik);
  test yang sama lulus saat dijalankan terpisah (1 lulus dalam 18,84 detik).
  Lima test watchdog tambahan belum dijalankan karena dikecualikan oleh filter.
  Semua pengujian dijalankan headless, tanpa GUI.
- Rerun headless suite kontrak/lifecycle tanpa watchdog: **70 lulus** dalam 3,72
  detik. Suite memakai kontrak Python dan objek tiruan; ia tidak mengompilasi
  atau mengeksekusi perubahan RHI C++.
- Scan istilah branding pada file teks terpelihara di luar `unit_test/` dan
  `.git/` menghasilkan nol temuan. Istilah modul pada catatan sebelumnya
  dinetralkan.
- Build native, test konkurensi RHI, device backend, parity, dan benchmark masih
  belum dijalankan. Sesi tidak menemukan `cl.exe`, Visual Studio Build Tools,
  atau Windows SDK. Wheel yang dituju untuk rilis berikutnya adalah
  `taichi-1.7.4-dev3-cpp312-winamd64.whl`, berbasis paket release dev2; belum
  dibuat atau divalidasi.

Rujukan API resmi: [CUDA external memory](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXTRES__INTEROP.html),
[CUDA synchronization](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html),
[HIP memory management](https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___memory.html),
dan [HIP launch buffer size](https://github.com/ROCm/clr/blob/develop/hipamd/src/hip_platform.cpp).

### Pembaruan verifikasi headless — 2026-10-11

- `test_tcm_abi.py`, `test_tcm_preflight.py`, `test_buffer_session_cache.py`,
  dan `test_allocator_lifecycle.py`: **41 lulus**. Tes ABI TCM ini memvalidasi
  kontainer/manifest/checksum; hasilnya bukan perbandingan ABI native DLL.
- `test_memory_contract.py` dan `test_gfx_capabilities.py`: **23 lulus**.
- Pemeriksaan tambahan terhadap `test_legacy_exports.py` dan
  `test_llvm20_runtime_paths.py` menghasilkan **29 lulus, 3 gagal**. Satu
  kegagalan ekspor mengharapkan `BufferSession`, `bgr2gray`, dan
  `remap_with_flow`; dua kegagalan runtime-path masih mengatur
  variabel root runtime bermerek lama, sementara source terpelihara telah
  menggunakan konfigurasi netral. File test berada di overlay `unit_test/` dan
  tidak diubah.
- Perangkat yang terdeteksi lewat enumerasi headless: Intel UHD Graphics 620
  (Vulkan integrated GPU) dan NVIDIA GeForce MX150 (CUDA dan Vulkan discrete
  GPU). Ini hanya bukti enumerasi driver, belum bukti eksekusi backend Taichi.
- CMake 4.4.4, Ninja 1.13.2, dan `clang-cl` 20.1.5 tersedia di
  `builder-tools/`; `cl.exe`, `rc.exe`, `link.exe`, serta Windows SDK headers
  tidak ditemukan. Karena itu build native, pemeriksaan ekspor/layout ABI,
  stress test RHI, parity, dan benchmark belum dapat dijalankan.
- Seluruh tes pada pembaruan ini berjalan lewat CLI tanpa membuka aplikasi.
  Tidak ada skrip atau artefak test baru yang disimpan ke repository.
- Perubahan native lanjutan setelah suite tersebut: locking saat binding
  descriptor Vulkan, pencegahan context override pada OpenGL runtime import,
  pelacakan generasi untuk penghapusan program OpenGL, cleanup lengkap
  `CpuDevice`, dan copy-back DX11 memakai raw pointer yang sama. Belum ada
  build atau eksekusi native yang memvalidasi perubahan lanjutan ini.
- Penanganan tambahan OpenGL: setiap bind command mempertahankan program lewat
  token lifetime internal. Penghapusan pipeline ditunda sampai command list
  melepas lease; replay command dari generasi context lama ditolak sebelum
  `glUseProgram`. Token memisahkan lifetime ketika alamat object dipakai ulang.
  Reset juga menghapus program backend yang masih dilacak sebelum registry
  generasi dibersihkan, termasuk saat context host diimpor. Perubahan ini belum
  dikompilasi atau diuji dengan runtime OpenGL native.
- Finalisasi CPU kini mengembalikan alokasi runtime yang tersisa ke
  `HostMemoryPool` melalui `CpuDevice::clear()`, tanpa mereset pool global saat
  runtime lain masih hidup. Perubahan ini belum diuji dengan native CPU runtime.

### Build wheel dev3 dan verifikasi operator — 2026-10-12

- Wheel dibangun untuk CPython 3.12.9 x64 dengan LLVM 20.1.5, CMake 3.31.10,
  Ninja 1.13.2, VS 2022 Build Tools, dan Windows SDK 10.0.26100. Build memakai
  direktori `_skbuild/w-dev3-cp312-3.12` terpisah dan menghasilkan wheel:
  `taichi-1.7.4.dev3-cp312-cp312-win_amd64.whl`. Salinan rilis dengan nama
  `taichi-1.7.4-dev3-cpp312-winamd64.whl` identik byte-per-byte. SHA-256:
  `7BBE2DC083260B870E2ADD38D647D88529FBAE75FE2C994A2AA82855A02A51DC`.
- Wheel dipasang ke direktori eksternal terisolasi dan diuji dari sana, bukan
  melalui paket Python di source checkout. Gabungan
  `tests/python/test_native_math_ops.py` dan `tests/python/test_tensor_ops.py`
  menghasilkan **59 lulus**. Math scalar/Matrix/host diuji pada CPU x64,
  CUDA (NVIDIA GeForce MX150), Vulkan (perangkat terdeteksi: Intel UHD Graphics
  620 dan NVIDIA GeForce MX150; adapter yang dipilih oleh test harness tidak
  dicatat), serta OpenGL (adapter yang dipilih tidak dicatat). Operator tensor
  menghasilkan **12 lulus** pada CPU dan CUDA. Jalur tensor Vulkan/OpenGL
  ditolak eksplisit karena codegen-nya belum tervalidasi; tidak ada fallback
  CPU.
- `dumpbin /exports` dibandingkan dengan baseline ekspor lokal tersimpan:
  seluruh **46/46** nama
  fungsi C `ti_*` tetap tersedia tanpa penambahan atau penghilangan nama; seluruh
  **903** nama ekspor baseline pada modul Python tetap ada, dengan 10 ekspor
  tambahan. Overload C++ lama `DeviceMemoryPool(bool)` dipertahankan. Header C
  publik tidak berubah. Linker menyusun ulang ordinal PE: ordinal berubah pada
  46 ekspor C dan 839 ekspor modul Python yang tetap bernama sama. Klien yang
  mengimpor berdasarkan nama terjaga; kompatibilitas klien yang mengimpor
  langsung berdasarkan ordinal tidak dibuktikan.
- Wheel final memuat tag `cp312-cp312-win_amd64`, berhasil dipasang, diimpor dari
  lokasi eksternal, dan arsip ZIP lulus pemeriksaan. Python 3.14 tidak dibangun.
- Peringatan tes yang tersisa berasal dari oracle NumPy (`log1p` pada nilai di
  luar domain) dan deprecation `ast.Str`; tidak ada tes gagal. Tes ini tidak
  mengukur performa atau membuktikan parity/performa universal backend.
