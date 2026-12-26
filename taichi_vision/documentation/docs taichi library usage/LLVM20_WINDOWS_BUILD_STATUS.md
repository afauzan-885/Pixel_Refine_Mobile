# LLVM20 Windows runtime build record

This file records the reproducible desktop build used for the Taichi fork. It
intentionally separates the Windows desktop target from the
future Android/ARM target.

## Target and toolchain

- Target: `win_amd64`, Python 3.12.9, desktop CPU + CUDA + OpenGL + Vulkan.
- Python: `E:/APP Developer/Workspace/venv/Scripts/python.exe`.
- LLVM: `D:/development_build/LLVM20/clang+llvm-20.1.5-x86_64-pc-windows-msvc`
  (LLVM 20.1.5).
- Host compiler: LLVM `clang-cl.exe`, with `lld-link.exe` and `llvm-rc.exe`.
- CUDA: driver-native mode (`TI_WITH_CUDA_TOOLKIT=OFF`); no CUDA toolkit
  runtime is copied into the wheel.
- Vulkan SDK: `C:/Users/BelutGoyang/AppData/Local/ti-build-cache/vulkan-1.3.296.0`.
- Generator: Ninja via the project Python environment and CMake from that
  environment.

The build uses `clang++.exe` only for CUDA LLVM bitcode generation through
`CLANG_EXECUTABLE`; host C/C++ and linking use `clang-cl.exe`.

## Fixed in this build

1. **LLVM export path** — the packaged LLVM CMake export referenced a VS2019
   DIA library. The local LLVM20 SDK export was redirected to the installed
   VS2022 BuildTools DIA SDK.
2. **CRT mismatch** — `taichi_core`, RHI archives, the Python extension and
   C API could be compiled with different `RuntimeLibrary` values. Windows
   clang-cl builds now pin `/MT` and explicitly set the CMake runtime property
   on core/Python/UI/C API targets.
3. **clang-cl `/MP` warning-as-error** — SPIR-V targets rejected `/MP` as an
   unused cl.exe-only option. `/MP` is now retained only for non-Clang MSVC;
   clang-cl keeps `/bigobj`.
4. **Windows linker flags** — `/Gy` and `-s` were being passed as invalid
   lld-link inputs. Function-level link options are now restricted to the
   compatible linker, and stripping is restricted to non-Windows targets.
5. **CUDA generator selection** — CUDA runtime module generation uses
   `clang++.exe`, while the host build remains clang-cl.

## Build invocation

From the fork root, after loading the VS2022 x64 environment:

```powershell
$env:LLVM_ROOT = 'D:/development_build/LLVM20/clang+llvm-20.1.5-x86_64-pc-windows-msvc'
$env:LLVM_DIR = "$env:LLVM_ROOT/lib/cmake/llvm"
$env:VULKAN_SDK = 'C:/Users/BelutGoyang/AppData/Local/ti-build-cache/vulkan-1.3.296.0'
$env:PATH = "$env:LLVM_ROOT/bin;$env:PATH"
$env:TAICHI_CMAKE_ARGS = '-DTI_WITH_LLVM=ON -DTI_REQUIRE_LLVM20=ON -DTI_WITH_C_API=ON -DTI_WITH_CUDA=ON -DTI_WITH_CUDA_TOOLKIT=OFF -DTI_WITH_OPENGL=ON -DTI_WITH_VULKAN=ON -DTI_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release -DLLVM_DIR=D:/development_build/LLVM20/clang+llvm-20.1.5-x86_64-pc-windows-msvc/lib/cmake/llvm -DCMAKE_C_COMPILER=D:/development_build/LLVM20/clang+llvm-20.1.5-x86_64-pc-windows-msvc/bin/clang-cl.exe -DCMAKE_CXX_COMPILER=D:/development_build/LLVM20/clang+llvm-20.1.5-x86_64-pc-windows-msvc/bin/clang-cl.exe -DCLANG_EXECUTABLE=D:/development_build/LLVM20/clang+llvm-20.1.5-x86_64-pc-windows-msvc/bin/clang++.exe -DCMAKE_CXX_FLAGS=/EHsc -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded'
$env:BUILD_NUM_THREADS = '8'
python setup.py bdist_wheel --dist-dir D:/development_build/taichi_runtime_llvm20_dist
```

The successful wheel produced by this run is
`taichi-1.7.4-cp312-cp312-win_amd64.whl` (85,158,534 bytes at the time of
writing), SHA-256
`4FF502166837E40566C973FB8DB3797A97CD2AB57593CAFD15B4A2A2335CEF79`.
The runtime-only archive generated from that wheel (original filename
sanitized) has SHA-256
`5EC1A51C6E3F94A29A03D4FC0DBF70F839448F829363075123B163D20433E3FC`.
The full compiler output is retained outside the repository at
`D:/development_build/taichi_runtime_llvm20_build_clangcl.log`.

## Validation status

- Build and wheel packaging: **passed** (source commit at build start:
  `ec4651490c65211e8119c95ab2df3db281c89200`).
- Clean staged-runtime smoke tests: `import taichi`, `with_cuda()` and
  `with_vulkan()` passed; `ti.init(arch=ti.cpu)`, `ti.init(arch=ti.cuda)`,
  `ti.init(arch=ti.vulkan)`, and `ti.init(arch=ti.opengl)` all passed on the
  current Windows machine.
- CPU, CUDA, OpenGL and Vulkan feature compilation: **compiled into the
  wheel**; runtime initialization and algorithm parity still require the
  target-GPU matrix before production claims.
- ARM64 CPU, GLES and Vulkan Android: **open**, requiring an Android NDK and
  a separate cross-compilation job. They are not part of this Windows wheel.
- Native CUDA execution in CI: **open** unless a CUDA-capable runner is
  available; driver-native compilation does not emulate GPU execution.

## Reproducibility and issue tracking

Every source fix above is versioned with this document. Curated build logs are
committed under `docs/build_logs/` so the exact failure-to-success progression
is searchable by future maintainers and AI agents. Large compiler caches and
intermediate artifacts remain outside Git. A future CI job should record
compiler versions, source commit, CMake arguments, wheel SHA-256, and
per-backend smoke-test results in the same format.

### LLVM20 compatibility fix in the current build

The current `ec4651490c65211e8119c95ab2df3db281c89200` build also fixes the
upstream LLVM AOT metadata loader/builder, which called `.str()` on values that
LLVM20 exposes as `std::string`. The calls now use the returned strings
directly. This was required for the current fork source and is included in
the rebuilt wheel above.
