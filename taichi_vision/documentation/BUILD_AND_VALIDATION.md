# Build and Validation

## Build

Run commands from the maintained `taichi_vision` package namespace. The
standalone hardware test is maintained beside Performance Settings.

Family compiler scripts live beside their kernels. Shared orchestration lives
in `taichi_algorithm/aot_py/`; target artifacts live in
`taichi_algorithm/aot_tcm/<target>/`.

```powershell
python -m taichi_vision.taichi_algorithm.aot_py.compile_aot_backend_suite --help
python pixel_refine_desktop/ui/views/settings/Perfomance/test_comprehensif.py --run-logic --fast
```

Use the project venv. Never mix bridge, C API, or TCM artifacts from different
LLVM/Taichi builds.

The canonical desktop artifact layout is target-qualified:

```text
taichi_algorithm/aot_tcm/cpu_x86_64_windows/
taichi_algorithm/aot_tcm/cuda_x86_64_windows_nvidia/
taichi_algorithm/aot_tcm/opengl_x86_64_windows/
taichi_algorithm/aot_tcm/vulkan_x86_64_windows/
```

Do not copy a generic or legacy TCM into a target directory by renaming it.
The target, bridge, C API, OS, architecture, vendor, and ABI must be produced
from the same LLVM/Taichi profile.

## Minimum gates

1. Run `py_compile` on changed source/compiler files.
2. Run TCM/bridge preflight and target/ABI checks.
3. Run a graph smoke test on the actual backend/device.
4. Compare against NumPy/OpenCV references for relevant shapes and dtypes.
5. For block mode, compare full-frame vs block, cache hit/miss, memory
   telemetry, and recovery when the budget is insufficient.
6. Run `git diff --check` before committing.

For Vulkan portability and ABI checks, use the validators that match the
artifact profile:

```powershell
python taichi_vision/taichi_algorithm/aot_py/validate_tcm_abi.py --help
python taichi_vision/taichi_algorithm/aot_py/validate_vulkan_spirv.py
python -m pytest taichi_vision/taichi_aot/tests/test_spirv_compatibility_tools.py
python -m pytest taichi_vision/taichi_aot/tests/test_watchdog_lifecycle.py
```

`spirv-val` and `spirv-dis` may be resolved from explicit environment paths,
the bundled Vulkan tool directory, `PATH`, or `VULKAN_SDK`. The last two test
commands are lifecycle/policy regression tests; they do not replace a real
backend/device smoke test.

Artifacts, caches, reports, and compiler intermediates must follow the target
manifest. Do not remove DLLs/TCMs still referenced by the resolver or packaging.

## Evidence format

```text
backend=<cpu|cuda|vulkan|opengl|gles>
device=<renderer/vendor>
shape=<H,W[,C]>
dtype=<dtype>
command=<exact command>
result=<pass/fail + metric>
```

See `AOT_BACKEND_MATRIX.md` for detailed backend and safety gates.

## Build & Validation Evidence (2026-12-16)

- **Rust Extension (`taichi_python.pyd`)**: Built with VS 2026 BuildTools (`vcvars64.bat`, `cargo build --release -p taichi-python`) from `fork_taichi_rust` (`migration_rust`, tag `experimental`).
- **`common` TCMs**: Compiled via `venv\Scripts\python.exe taichi_vision/taichi_algorithm/compile_common_tcm.py` and installed to target paths (`cuda_x86_64_windows_nvidia`, `vulkan_x86_64_windows`, `cpu_x86_64_windows`).
- **12 MP (`3000x4000`, `48 MB` `float32`) Resident GPU Benchmarks (NVIDIA GeForce MX150)**:
  - `common.absdiff_f32_2d`: CUDA `3.99 ms` (vs `233.95 ms` pre-residency), Vulkan `4.44 ms`, CPU `13.32 ms` (faster than `cv2.absdiff` `15.44 ms`).
  - `common.copy_f32_2d`: CUDA `0.02 ms` enqueue, Vulkan `2.97 ms`, CPU `9.91 ms`.
  - `normalize_accumulator CFA`: CUDA `6.58 ms`, Vulkan `8.89 ms`, CPU `47.59 ms` (vs NumPy `46.51 ms`).
  - `mean_division`: CUDA `6.85 ms`, Vulkan `10.03 ms`, CPU `51.77 ms`.
  - `accumulate CFA homography`: CUDA `17.78 ms`, Vulkan `23.26 ms` (vs OpenCV+NumPy CPU `101.17 ms`).
  - `accumulate CFA flow`: CUDA `25.12 ms`, Vulkan `26.13 ms`.
  - `RawPipelineProvider._upload_cfa_planes` (`uint16 -> float32` 4 planes): CUDA `27.47 ms`, Vulkan `26.85 ms` (`max_err = 0.0`, vs `49.35 ms` CPU SIMD).
  - `load_frame_to_gpu` RGB (`3000x4000x3` `uint8`): CUDA `41.08 ms`, Vulkan `42.98 ms` (vs `162.92 ms` CPU norm + upload).
- **Headless & Regression Gates**:
  - `import main_desktop`: `IMPORT_OK`.
  - `pytest pixel_refine_desktop/tests/test_buffer_session_modern.py test_alignator.py test_algorithm_catalog.py test_base_algorithm_worker.py`: `92 passed`.
  - Headless pipeline matrix (`run_headless_matrix.py`, CUDA, `prefetch_depth=1`): `15/15 PASS` across RAW (`lucas_kanade`, `optical_flow`, `farneback`, `orb`, `akaze`, `No Alignment` x `average`, `spatial_fusion`, `fusionet`, `niskala`) and Non-RAW RGB (`lucas_kanade`, `farneback`, `orb` x `average`, `spatial_fusion`).
  - Measured shift alignment (`256x256`, shift `(4, -6)` px, CUDA): `LucasKanadeResidentAligner` MSE `0.2034 -> 0.0000`, `FarnebackResidentAligner` MSE `0.2034 -> 0.0217`.
