//! Taichi 1.8.0 Android Vulkan C-API dynamic bridge and strict TCM asset resolver.
//!
//! Always targets `vulkan_arm64_android` (`libtaichi_api.so` + `taichi_aot_engine.so`)
//! inside `Pixel_Refine_Mobile/libs/` and `.tcm` archives inside
//! `Pixel_Refine_Mobile/taichi_vision/taichi_algorithm/aot_tcm/vulkan_arm64_android/`.
//! Never silently falls back to CPU or CUDA — missing binaries or target `.tcm`
//! archives are surfaced as explicit errors via [`TaichiRuntimeInfo::error_message`]
//! and [`TaichiEngine::try_resolve_aot_asset`].

use libloading::Library;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Supported Taichi compute backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Vulkan,
    CpuArm,
    Cpu,
    OpenGl,
    Gles,
    Cuda,
}

impl ComputeBackend {
    /// Lowercase backend identifier used in `.tcm` filenames and target directories.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::CpuArm => "cpu",
            Self::Cpu => "cpu",
            Self::OpenGl => "opengl",
            Self::Gles => "gles",
            Self::Cuda => "cuda",
        }
    }

    /// Android-only `.so` subdirectory under `Pixel_Refine_Mobile/libs/`.
    pub fn aot_dll_subdir(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan_arm64_android",
            Self::CpuArm => "cpu_arm64_android",
            Self::Gles => "gles_arm64_android",
            Self::OpenGl => "gles_arm64_android",
            Self::Cpu | Self::Cuda => "unsupported_backend_no_cpu_cuda_fallback",
        }
    }

    /// Android-only TCM target subdirectory name (never falls back to Windows/CPU/CUDA).
    pub fn target_dir_name(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan_arm64_android",
            Self::CpuArm => "cpu_arm64_android",
            Self::Gles => "gles_arm64_android",
            Self::OpenGl => "gles_arm64_android",
            Self::Cpu | Self::Cuda => "unsupported_backend_no_cpu_cuda_fallback",
        }
    }
}

/// Active Taichi runtime metadata returned by [`TaichiEngine::runtime_info`].
#[derive(Debug, Clone)]
pub struct TaichiRuntimeInfo {
    pub backend: ComputeBackend,
    pub library_path: Option<PathBuf>,
    pub engine_path: Option<PathBuf>,
    pub available: bool,
    pub is_fallback: bool,
    pub gpu_name: String,
    pub error_message: Option<String>,
}

/// Host/device tensor buffer mirroring Python's `TaichiGPUBuffer`.
#[derive(Debug, Clone)]
pub struct ComputeBuffer {
    pub shape: Vec<usize>,
    pub is_vector: bool,
    pub vector_dim: usize,
    pub data: Vec<f32>,
}

impl ComputeBuffer {
    /// Allocate a zero-initialized buffer matching `shape` and vector layout.
    pub fn new(shape: Vec<usize>, is_vector: bool, vector_dim: usize) -> Self {
        let total = compute_element_count(&shape, is_vector, vector_dim);
        Self {
            shape,
            is_vector,
            vector_dim,
            data: vec![0.0f32; total],
        }
    }

    pub fn height(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    pub fn width(&self) -> usize {
        if self.shape.len() >= 2 {
            self.shape[1]
        } else if self.shape.len() == 1 {
            1
        } else {
            0
        }
    }

    pub fn channels(&self) -> usize {
        if self.shape.len() >= 3 {
            self.shape[2]
        } else if self.is_vector && self.vector_dim > 0 {
            self.vector_dim
        } else {
            1
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Overwrite buffer contents from `data`. Panics if lengths differ.
    pub fn write(&mut self, data: &[f32]) {
        assert_eq!(
            self.data.len(),
            data.len(),
            "ComputeBuffer::write length mismatch: expected {}, got {}",
            self.data.len(),
            data.len()
        );
        self.data.copy_from_slice(data);
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Release backing storage eagerly (mirrors `buf.destroy()` in Python).
    pub fn destroy(&mut self) {
        self.data.clear();
        self.data.shrink_to_fit();
    }
}

fn compute_element_count(shape: &[usize], is_vector: bool, vector_dim: usize) -> usize {
    if shape.is_empty() {
        return 0;
    }
    let base: usize = shape.iter().copied().fold(1usize, usize::saturating_mul);
    if shape.len() == 2 && is_vector && vector_dim > 1 {
        base.saturating_mul(vector_dim)
    } else {
        base
    }
}

/// Core Taichi 1.8.0 C-API symbols probed when a shared library is loaded.
const STANDARD_TI_SYMBOLS: &[&str] = &[
    "ti_create_runtime",
    "ti_destroy_runtime",
    "ti_create_aot_module",
    "ti_destroy_aot_module",
    "ti_allocate_memory",
    "ti_free_memory",
    "ti_allocate_image",
    "ti_map_memory",
    "ti_unmap_memory",
    "ti_flush",
    "ti_wait",
    "ti_create_vulkan_runtime_ext",
];

const STANDARD_ENGINE_SYMBOLS: &[&str] = &[
    "init_aot_engine",
    "destroy_aot_engine",
    "load_aot_module",
    "destroy_aot_module",
    "allocate_gpu_buffer",
    "free_gpu_buffer",
    "map_gpu_buffer",
    "unmap_gpu_buffer",
    "get_runtime_context_backend",
    "get_runtime_device_name",
    "ti_cast_buffer",
    "ti_imread_to_gpu",
    "ti_imwrite_from_gpu",
];

static GLOBAL_ENGINE: OnceLock<Arc<TaichiEngine>> = OnceLock::new();

/// Thread-safe handle to the Taichi 1.8.0 runtime bridge.
pub struct TaichiEngine {
    info: TaichiRuntimeInfo,
    exported_symbols: Vec<String>,
    buffer_pool: crate::memory_pool::ReusableBufferPool<Vec<f32>>,
    _c_api_lib: Option<Library>,
    _engine_lib: Option<Library>,
}

// `libloading::Library` is `Send + Sync` on Windows and Unix; enforce explicitly.
unsafe impl Send for TaichiEngine {}
unsafe impl Sync for TaichiEngine {}

impl TaichiEngine {
    /// Return the process-wide singleton engine instance.
    pub fn global() -> Arc<TaichiEngine> {
        Arc::clone(GLOBAL_ENGINE.get_or_init(|| Arc::new(Self::new_auto())))
    }

    /// Strictly load the Android Vulkan Taichi 1.8.0 runtime (`vulkan_arm64_android`).
    /// Never falls back to CPU or CUDA.
    pub fn try_new_android_vulkan() -> Result<Self, String> {
        let engine = Self::new_auto();
        if engine.info.available {
            Ok(engine)
        } else {
            Err(engine
                .info
                .error_message
                .clone()
                .unwrap_or_else(|| "Taichi Android Vulkan runtime unavailable".to_string()))
        }
    }

    /// Always targets Android Vulkan (`vulkan_arm64_android`). Reports honest errors
    /// if the `.so` runtime is missing or cannot be loaded on the current host.
    /// Never falls back to CPU or CUDA.
    pub fn new_auto() -> Self {
        let backend = ComputeBackend::Vulkan;
        let mut last_error: Option<String> = None;

        if let Some((c_api_path, engine_path)) = find_taichi_libraries(backend) {
            let c_api_res = unsafe { open_shared_library(&c_api_path) };
            let engine_res = engine_path
                .as_deref()
                .map(|p| unsafe { open_shared_library(p) });

            let c_api_lib = match c_api_res {
                Ok(lib) => Some(lib),
                Err(err) => {
                    last_error = Some(format!(
                        "Failed to load Android Vulkan runtime '{}': {err}",
                        c_api_path.display()
                    ));
                    None
                }
            };
            let engine_lib = match engine_res {
                Some(Ok(lib)) => Some(lib),
                Some(Err(err)) => {
                    if last_error.is_none() {
                        last_error = Some(format!(
                            "Failed to load Android Vulkan engine '{}': {err}",
                            engine_path.as_deref().unwrap_or(&c_api_path).display()
                        ));
                    }
                    None
                }
                None => None,
            };

            if c_api_lib.is_some() || engine_lib.is_some() {
                let mut symbols = Vec::new();
                symbols.extend(inspect_library_symbols(
                    &c_api_path,
                    c_api_lib.as_ref(),
                    STANDARD_TI_SYMBOLS,
                ));
                if let Some(ref ep) = engine_path {
                    for sym in
                        inspect_library_symbols(ep, engine_lib.as_ref(), STANDARD_ENGINE_SYMBOLS)
                    {
                        if !symbols.contains(&sym) {
                            symbols.push(sym);
                        }
                    }
                }

                return Self {
                    info: TaichiRuntimeInfo {
                        backend,
                        library_path: Some(c_api_path),
                        engine_path,
                        available: true,
                        is_fallback: false,
                        gpu_name: "Taichi 1.8.0 Vulkan Android ARM64".to_string(),
                        error_message: None,
                    },
                    exported_symbols: symbols,
                    buffer_pool: crate::memory_pool::ReusableBufferPool::new(
                        crate::memory_pool::BufferPoolConfig::default(),
                    ),
                    _c_api_lib: c_api_lib,
                    _engine_lib: engine_lib,
                };
            }

            return Self {
                info: TaichiRuntimeInfo {
                    backend,
                    library_path: Some(c_api_path),
                    engine_path,
                    available: false,
                    is_fallback: false,
                    gpu_name: "Android Vulkan Unavailable (No CPU/CUDA fallback)".to_string(),
                    error_message: last_error,
                },
                exported_symbols: Vec::new(),
                buffer_pool: crate::memory_pool::ReusableBufferPool::new(
                    crate::memory_pool::BufferPoolConfig::low_memory(),
                ),
                _c_api_lib: None,
                _engine_lib: None,
            };
        }

        Self {
            info: TaichiRuntimeInfo {
                backend,
                library_path: None,
                engine_path: None,
                available: false,
                is_fallback: false,
                gpu_name: "Android Vulkan Unavailable (No CPU/CUDA fallback)".to_string(),
                error_message: Some(format!(
                    "Android Vulkan runtime ({}/libtaichi_api.so) not found in Pixel_Refine_Mobile/libs/",
                    backend.aot_dll_subdir()
                )),
            },
            exported_symbols: Vec::new(),
            buffer_pool: crate::memory_pool::ReusableBufferPool::new(
                crate::memory_pool::BufferPoolConfig::low_memory(),
            ),
            _c_api_lib: None,
            _engine_lib: None,
        }
    }

    pub fn runtime_info(&self) -> &TaichiRuntimeInfo {
        &self.info
    }

    pub fn backend(&self) -> ComputeBackend {
        self.info.backend
    }

    pub fn exported_symbols(&self) -> &[String] {
        &self.exported_symbols
    }

    /// Acquire a 16 KB-bucketed reusable `f32` tensor lease backed by the engine pool.
    pub fn acquire_pooled_buffer(
        &self,
        elem_count: usize,
    ) -> crate::memory_pool::PoolLease<Vec<f32>> {
        let req_bytes = elem_count.saturating_mul(core::mem::size_of::<f32>());
        self.buffer_pool
            .acquire(req_bytes, |bucket_bytes| {
                let elems = (bucket_bytes / core::mem::size_of::<f32>()).max(elem_count);
                Ok::<Vec<f32>, core::convert::Infallible>(vec![0.0f32; elems])
            })
            .expect("infallible Vec<f32> pool allocation")
    }

    /// Return current pool hit/miss/eviction telemetry.
    pub fn pool_stats(&self) -> crate::memory_pool::PoolStats {
        self.buffer_pool.stats()
    }

    /// Release all idle pooled buffers immediately (e.g., on Android memory pressure).
    pub fn trim_memory(&self) {
        self.buffer_pool.trim();
    }

    /// Plan memory-bounded horizontal tile strips with halo overlap for 4K/burst processing.
    pub fn plan_tiles(
        &self,
        width: usize,
        height: usize,
        bytes_per_pixel: usize,
        halo_rows: usize,
        max_scratch_bytes: usize,
    ) -> Vec<crate::memory_pool::TileStrip> {
        crate::memory_pool::compute_tile_plan(
            width,
            height,
            bytes_per_pixel,
            halo_rows,
            max_scratch_bytes,
        )
    }

    /// Allocate a zero-copy Android `AHardwareBuffer` (`DMA-BUF`) blob on Android targets.
    pub fn allocate_ahb_blob(
        &self,
        size_bytes: usize,
    ) -> Result<crate::memory_pool::AndroidAhbBlob, String> {
        crate::memory_pool::AndroidAhbBlob::allocate(size_bytes)
    }

    /// Allocate a zero-filled [`ComputeBuffer`].
    pub fn allocate(&self, shape: &[usize], is_vector: bool, vector_dim: usize) -> ComputeBuffer {
        ComputeBuffer::new(shape.to_vec(), is_vector, vector_dim)
    }

    /// Allocate a [`ComputeBuffer`] and populate it with `data`.
    pub fn upload(
        &self,
        shape: &[usize],
        data: &[f32],
        is_vector: bool,
        vector_dim: usize,
    ) -> ComputeBuffer {
        let mut buf = ComputeBuffer::new(shape.to_vec(), is_vector, vector_dim);
        buf.write(data);
        buf
    }

    /// Resolve an Android `.tcm` archive for a specific Android target directory
    /// (`vulkan_arm64_android` or `cpu_arm64_android`). Never falls back to desktop x86_64/CUDA.
    pub fn try_resolve_android_tcm_for_target(
        stem: &str,
        target_dir: &str,
    ) -> Result<PathBuf, String> {
        let candidate_names = [
            format!("{stem}_{target_dir}.tcm"),
            format!("{stem}.tcm"),
        ];
        let roots = aot_tcm_search_roots();
        for root in &roots {
            let dir = root.join(target_dir);
            if !dir.is_dir() {
                continue;
            }
            for cand in &candidate_names {
                let full = dir.join(cand);
                if full.is_file() {
                    return Ok(full);
                }
            }
        }
        Err(format!(
            "Android TCM asset '{stem}' not found under '{target_dir}' (searched: {:?}). No desktop CPU/CUDA fallback is permitted.",
            roots
        ))
    }

    /// Resolve available Android `.tcm` archives (`vulkan_arm64_android` and/or `cpu_arm64_android`).
    pub fn resolve_android_tcm_variants(stem: &str) -> Vec<(ComputeBackend, PathBuf)> {
        let mut found = Vec::new();
        for (backend, target) in [
            (ComputeBackend::Vulkan, "vulkan_arm64_android"),
            (ComputeBackend::CpuArm, "cpu_arm64_android"),
        ] {
            if let Ok(path) = Self::try_resolve_android_tcm_for_target(stem, target) {
                found.push((backend, path));
            }
        }
        found
    }

    /// Strictly resolve an Android Vulkan `.tcm` archive (`vulkan_arm64_android`).
    /// Never falls back to Windows, CPU, or CUDA `.tcm` archives.
    pub fn try_resolve_aot_asset(&self, name: &str) -> Result<PathBuf, String> {
        let stem = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(name);
        let target_dir = self.info.backend.target_dir_name();
        let backend_str = self.info.backend.as_str();

        let candidate_names = [
            name.to_string(),
            format!("{stem}_{target_dir}.tcm"),
            format!("{stem}_{backend_str}_arm64_android.tcm"),
        ];

        let roots = aot_tcm_search_roots();
        for root in &roots {
            let android_dir = root.join(target_dir);
            if !android_dir.is_dir() {
                continue;
            }
            for cand in &candidate_names {
                let full = android_dir.join(cand);
                if full.is_file() {
                    return Ok(full);
                }
            }
        }

        Err(format!(
            "Android TCM asset '{stem}' not found under '{target_dir}' (searched: {:?}). No CPU/CUDA/desktop fallback is permitted.",
            roots
        ))
    }

    /// Option wrapper around [`Self::try_resolve_aot_asset`] (Android target only).
    pub fn resolve_aot_asset(&self, name: &str) -> Option<PathBuf> {
        self.try_resolve_aot_asset(name).ok()
    }

    /// Return true if a `.tcm` archive matching `stem` is resolvable on disk.
    pub fn has_tcm_graph(&self, stem: &str) -> bool {
        self.resolve_aot_asset(stem).is_some()
    }

    /// Normalize image values by multiplying with `inv_scale`.
    ///
    /// Mirrors `normalize_image_gpu` in `taichi_bridge.py`: single-channel inputs
    /// are broadcast to 3-channel RGB `[H, W, 3]`, while vector/RGB inputs preserve
    /// their channel count.
    pub fn normalize_image(&self, src: &ComputeBuffer, inv_scale: f32) -> ComputeBuffer {
        let h = src.height();
        let w = src.width();
        let ch = src.channels();

        if src.is_vector || ch == 3 {
            let mut out = self.allocate(&[h, w, ch], true, ch);
            for (d, &s) in out.data.iter_mut().zip(src.data.iter()) {
                *d = s * inv_scale;
            }
            out
        } else if ch == 1 {
            let mut out = self.allocate(&[h, w, 3], true, 3);
            for i in 0..(h * w) {
                let v = src.data[i] * inv_scale;
                let base = i * 3;
                out.data[base] = v;
                out.data[base + 1] = v;
                out.data[base + 2] = v;
            }
            out
        } else {
            let mut out = self.allocate(&src.shape, src.is_vector, src.vector_dim);
            for (d, &s) in out.data.iter_mut().zip(src.data.iter()) {
                *d = s * inv_scale;
            }
            out
        }
    }

    /// Apply piecewise linear-to-gamma proxy encoding matching `gamma_proxy.tcm`.
    ///
    /// For each sample `x = max(src * scale, 0.0)`:
    /// - if `x <= cutoff`: `slope * x`
    /// - else: `1.055 * x.powf(1.0 / gamma_pow) - 0.055` (clamped to `[0.0, 1.0]`)
    pub fn to_gamma_proxy(
        &self,
        src: &ComputeBuffer,
        scale: f32,
        gamma_pow: f32,
        slope: f32,
        cutoff: f32,
    ) -> ComputeBuffer {
        let mut out = self.allocate(&src.shape, src.is_vector, src.vector_dim);
        let inv_gamma = if gamma_pow.abs() > 1e-6 {
            1.0 / gamma_pow
        } else {
            1.0
        };
        for (d, &s) in out.data.iter_mut().zip(src.data.iter()) {
            let x = (s * scale).max(0.0);
            let mapped = if x <= cutoff {
                slope * x
            } else {
                1.055 * x.powf(inv_gamma) - 0.055
            };
            *d = mapped.clamp(0.0, 1.0);
        }
        out
    }

    /// Convert an RGB `[0, 1]` (or `[0, 255]`) buffer to single-channel grayscale
    /// in `[0, 255]` using BT.601 luma coefficients (`0.299 R + 0.587 G + 0.114 B`).
    pub fn rgb_to_gray_255(&self, src: &ComputeBuffer) -> ComputeBuffer {
        let h = src.height();
        let w = src.width();
        let ch = src.channels();
        let mut out = self.allocate(&[h, w], false, 1);

        let max_val = src
            .data
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f32, f32::max);
        let scale = if max_val <= 1.5 { 255.0 } else { 1.0 };

        if ch >= 3 {
            for i in 0..(h * w) {
                let base = i * ch;
                let r = src.data[base];
                let g = src.data[base + 1];
                let b = src.data[base + 2];
                out.data[i] = (0.299 * r + 0.587 * g + 0.114 * b) * scale;
            }
        } else if ch == 1 {
            for i in 0..(h * w).min(src.data.len()) {
                out.data[i] = src.data[i] * scale;
            }
        }
        out
    }
}

fn taichi_aot_dll_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(override_dir) = env::var("PIXEL_REFINE_TAICHI_DLL_ROOT") {
        let p = PathBuf::from(override_dir.trim());
        if !p.as_os_str().is_empty() {
            roots.push(p);
        }
    }

    // Android native library directory (inside APK) + local staged libs in Pixel_Refine_Mobile.
    if let Ok(native_dir) = env::var("ANDROID_NATIVE_LIB_DIR") {
        let p = PathBuf::from(native_dir.trim());
        if !p.as_os_str().is_empty() {
            roots.push(p);
        }
    }
    roots.push(PathBuf::from("/data/data/com.pixelrefine.mobile/lib"));
    roots.push(PathBuf::from("/data/app/lib/arm64"));
    roots.push(PathBuf::from(
        r"E:\APP Developer\Eel-Dance\Pixel_Refine_Mobile\libs",
    ));
    roots
}

fn find_taichi_libraries(backend: ComputeBackend) -> Option<(PathBuf, Option<PathBuf>)> {
    // Strictly Android `.so` binaries only — never desktop `.dll` CPU/CUDA.
    let (c_api_name, engine_name) = ("libtaichi_api.so", "taichi_aot_engine.so");
    let subdir = backend.aot_dll_subdir();

    for root in taichi_aot_dll_roots() {
        let candidates = [root.join(subdir), root.clone()];
        for dir in candidates {
            let c_api = dir.join(c_api_name);
            let engine = dir.join(engine_name);
            if c_api.is_file() {
                let engine_opt = if engine.is_file() { Some(engine) } else { None };
                return Some((c_api, engine_opt));
            }
            if engine.is_file() {
                return Some((engine, None));
            }
        }
    }
    None
}

static ANDROID_AOT_TCM_ROOT: OnceLock<PathBuf> = OnceLock::new();

/// Register the extracted Android `aot_tcm` directory (e.g., `<filesDir>/aot_tcm`)
/// so `.tcm` resolution works on Android without hardcoded host paths.
pub fn set_android_aot_tcm_root(path: PathBuf) {
    let _ = ANDROID_AOT_TCM_ROOT.set(path);
}

fn aot_tcm_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(override_root) = env::var("PIXEL_REFINE_AOT_TCM_ROOT") {
        let trimmed = override_root.trim();
        if !trimmed.is_empty() {
            roots.push(PathBuf::from(trimmed));
        }
    }

    if let Some(android_root) = ANDROID_AOT_TCM_ROOT.get() {
        roots.push(android_root.clone());
    }

    // Prioritize copied local `Pixel_Refine_Mobile/taichi_vision` first.
    roots.push(PathBuf::from(
        r"E:\APP Developer\Eel-Dance\Pixel_Refine_Mobile\taichi_vision\taichi_algorithm\aot_tcm",
    ));
    roots.push(PathBuf::from(
        r"E:\APP Developer\Eel-Dance\taichi_vision\taichi_algorithm\aot_tcm",
    ));
    roots
}

/// Open a shared library while ensuring sibling runtime DLLs resolve on Windows.
unsafe fn open_shared_library(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(target_os = "windows")]
    {
        use libloading::os::windows::{Library as WinLibrary, LOAD_WITH_ALTERED_SEARCH_PATH};
        match WinLibrary::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH) {
            Ok(lib) => return Ok(lib.into()),
            Err(_) => return Library::new(path),
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        Library::new(path)
    }
}

/// Collect exported C-API symbol names using a safe PE export parser on Windows,
/// supplemented by `libloading` symbol probes.
fn inspect_library_symbols(
    path: &Path,
    lib: Option<&Library>,
    probe_names: &[&str],
) -> Vec<String> {
    let mut found = Vec::new();

    #[cfg(target_os = "windows")]
    {
        if let Ok(bytes) = fs::read(path) {
            for sym in parse_pe_export_names(&bytes) {
                if !sym.starts_with('?') && !sym.starts_with("_") {
                    found.push(sym);
                }
            }
        }
    }

    if let Some(loaded) = lib {
        for &name in probe_names {
            let mut nul_name = name.as_bytes().to_vec();
            nul_name.push(0);
            let exists = unsafe { loaded.get::<*const std::ffi::c_void>(&nul_name).is_ok() };
            if exists && !found.iter().any(|s| s == name) {
                found.push(name.to_string());
            }
        }
    }

    found.sort();
    found.dedup();
    found
}

/// Safe pure-Rust PE32 / PE32+ export directory name reader (no unsafe pointer casts).
#[cfg(any(target_os = "windows", test))]
fn parse_pe_export_names(data: &[u8]) -> Vec<String> {
    let read_u16 = |off: usize| -> Option<u16> {
        let s = data.get(off..off + 2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let s = data.get(off..off + 4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };

    if data.len() < 0x40 || &data[0..2] != b"MZ" {
        return Vec::new();
    }
    let e_lfanew = match read_u32(0x3C) {
        Some(v) => v as usize,
        None => return Vec::new(),
    };
    if data.get(e_lfanew..e_lfanew + 4) != Some(b"PE\0\0") {
        return Vec::new();
    }

    let num_sections = match read_u16(e_lfanew + 6) {
        Some(v) => v as usize,
        None => return Vec::new(),
    };
    let opt_header_size = match read_u16(e_lfanew + 20) {
        Some(v) => v as usize,
        None => return Vec::new(),
    };
    let opt_off = e_lfanew + 24;
    let magic = match read_u16(opt_off) {
        Some(v) => v,
        None => return Vec::new(),
    };
    let export_dir_off = match magic {
        0x20B => opt_off + 112, // PE32+
        0x10B => opt_off + 96,  // PE32
        _ => return Vec::new(),
    };
    let export_rva = match read_u32(export_dir_off) {
        Some(v) if v != 0 => v as usize,
        _ => return Vec::new(),
    };

    let sec_table_off = opt_off + opt_header_size;
    let mut sections: Vec<(usize, usize, usize)> = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let s = sec_table_off + i * 40;
        let (Some(vsize), Some(vaddr), Some(rsize), Some(rptr)) = (
            read_u32(s + 8),
            read_u32(s + 12),
            read_u32(s + 16),
            read_u32(s + 20),
        ) else {
            break;
        };
        sections.push((vaddr as usize, vsize.max(rsize) as usize, rptr as usize));
    }

    let rva_to_off = |rva: usize| -> Option<usize> {
        for &(va, sz, rp) in &sections {
            if rva >= va && rva < va.saturating_add(sz) {
                return Some(rp + (rva - va));
            }
        }
        None
    };

    let Some(exp_off) = rva_to_off(export_rva) else {
        return Vec::new();
    };
    let (Some(num_names), Some(names_rva)) = (read_u32(exp_off + 24), read_u32(exp_off + 32))
    else {
        return Vec::new();
    };
    let Some(names_off) = rva_to_off(names_rva as usize) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for i in 0..num_names as usize {
        let Some(name_rva) = read_u32(names_off + i * 4) else {
            break;
        };
        let Some(str_off) = rva_to_off(name_rva as usize) else {
            continue;
        };
        let Some(tail) = data.get(str_off..) else {
            continue;
        };
        if let Some(end) = tail.iter().position(|&b| b == 0) {
            if let Ok(name) = std::str::from_utf8(&tail[..end]) {
                out.push(name.to_string());
            }
        }
    }
    out
}

// =============================================================================
// Generic TCM v3 C-API runtime wrapper (loads `libtaichi_api.so` on Android)
// =============================================================================

pub const TI_ARCH_VULKAN: u32 = 1;
pub const TI_ARGUMENT_TYPE_I32: u32 = 0;
pub const TI_ARGUMENT_TYPE_F32: u32 = 1;
pub const TI_ARGUMENT_TYPE_NDARRAY: u32 = 2;
pub const TI_DATA_TYPE_F32: u32 = 1;
pub const TI_MEMORY_USAGE_STORAGE_BIT: u32 = 1 << 0;

#[repr(C)]
#[derive(Copy, Clone)]
struct TiRuntimeRaw(*mut std::ffi::c_void);

#[repr(C)]
#[derive(Copy, Clone)]
struct TiAotModuleRaw(*mut std::ffi::c_void);

#[repr(C)]
#[derive(Copy, Clone)]
struct TiComputeGraphRaw(*mut std::ffi::c_void);

#[repr(C)]
#[derive(Copy, Clone)]
struct TiMemoryRaw(*mut std::ffi::c_void);

#[repr(C)]
#[derive(Copy, Clone)]
struct TiMemoryAllocateInfoRaw {
    size: u64,
    host_write: u32,
    host_read: u32,
    export_sharing: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiNdShapeRaw {
    dim_count: u32,
    dims: [u32; 16],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiNdArrayRaw {
    memory: TiMemoryRaw,
    shape: TiNdShapeRaw,
    elem_shape: TiNdShapeRaw,
    elem_type: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiScalarRaw {
    r#type: u32,
    value: TiScalarValueRaw,
}

#[repr(C)]
#[derive(Copy, Clone)]
union TiScalarValueRaw {
    x8: u8,
    x16: u16,
    x32: u32,
    x64: u64,
}

#[repr(C)]
#[derive(Copy, Clone)]
union TiTensorValueRaw {
    x8: [u8; 128],
    x16: [u16; 64],
    x32: [u32; 32],
    x64: [u64; 16],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiTensorValueWithLengthRaw {
    length: u32,
    data: TiTensorValueRaw,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiTensorRaw {
    r#type: u32,
    contents: TiTensorValueWithLengthRaw,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiTextureRaw {
    image: *mut std::ffi::c_void,
    sampler: *mut std::ffi::c_void,
    dimension: u32,
    extent: [u32; 3],
    format: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
union TiArgumentValueRaw {
    i32: i32,
    f32: f32,
    ndarray: TiNdArrayRaw,
    texture: TiTextureRaw,
    scalar: TiScalarRaw,
    tensor: TiTensorRaw,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiArgumentRaw {
    r#type: u32,
    value: TiArgumentValueRaw,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TiNamedArgumentRaw {
    name: *const std::ffi::c_char,
    argument: TiArgumentRaw,
}

type FnCreateRuntime = unsafe extern "C" fn(u32, u32) -> TiRuntimeRaw;
type FnDestroyRuntime = unsafe extern "C" fn(TiRuntimeRaw);
type FnAllocateMemory = unsafe extern "C" fn(TiRuntimeRaw, *const TiMemoryAllocateInfoRaw) -> TiMemoryRaw;
type FnFreeMemory = unsafe extern "C" fn(TiRuntimeRaw, TiMemoryRaw);
type FnMapMemory = unsafe extern "C" fn(TiRuntimeRaw, TiMemoryRaw) -> *mut std::ffi::c_void;
type FnUnmapMemory = unsafe extern "C" fn(TiRuntimeRaw, TiMemoryRaw);
type FnLoadAotModule = unsafe extern "C" fn(TiRuntimeRaw, *const std::ffi::c_char) -> TiAotModuleRaw;
type FnDestroyAotModule = unsafe extern "C" fn(TiAotModuleRaw);
type FnGetAotModuleComputeGraph =
    unsafe extern "C" fn(TiAotModuleRaw, *const std::ffi::c_char) -> TiComputeGraphRaw;
type FnLaunchComputeGraph =
    unsafe extern "C" fn(TiRuntimeRaw, TiComputeGraphRaw, u32, *const TiNamedArgumentRaw);
type FnWait = unsafe extern "C" fn(TiRuntimeRaw);
type FnGetLastError = unsafe extern "C" fn(*mut u64, *mut std::ffi::c_char) -> i32;

struct TcmSymbols {
    create_runtime: FnCreateRuntime,
    destroy_runtime: FnDestroyRuntime,
    allocate_memory: FnAllocateMemory,
    free_memory: FnFreeMemory,
    map_memory: FnMapMemory,
    unmap_memory: FnUnmapMemory,
    load_aot_module: FnLoadAotModule,
    destroy_aot_module: FnDestroyAotModule,
    get_aot_module_compute_graph: FnGetAotModuleComputeGraph,
    launch_compute_graph: FnLaunchComputeGraph,
    wait: FnWait,
    get_last_error: FnGetLastError,
}

/// GPU/host tensor buffer allocated through [`TcmRuntime`].
pub struct TcmBuffer {
    memory: TiMemoryRaw,
    shape: Vec<u32>,
    elem_count: usize,
}

impl TcmBuffer {
    pub fn shape(&self) -> &[u32] {
        &self.shape
    }

    pub fn elem_count(&self) -> usize {
        self.elem_count
    }

    fn as_ndarray(&self) -> TiNdArrayRaw {
        let mut dims = [0u32; 16];
        let count = self.shape.len().min(16);
        dims[..count].copy_from_slice(&self.shape[..count]);
        TiNdArrayRaw {
            memory: self.memory,
            shape: TiNdShapeRaw {
                dim_count: count as u32,
                dims,
            },
            elem_shape: TiNdShapeRaw {
                dim_count: 0,
                dims: [0u32; 16],
            },
            elem_type: TI_DATA_TYPE_F32,
        }
    }
}

/// Loaded `.tcm` AOT module handle managed by [`TcmRuntime`].
pub struct TcmModule {
    handle: TiAotModuleRaw,
}

unsafe impl Send for TcmModule {}

/// Named argument passed to [`TcmRuntime::launch_graph`].
pub enum TcmNamedArg<'a> {
    NdArray(&'static str, &'a TcmBuffer),
    I32(&'static str, i32),
    F32(&'static str, f32),
}

impl<'a> TcmNamedArg<'a> {
    pub fn ndarray(name: &'static str, buf: &'a TcmBuffer) -> Self {
        Self::NdArray(name, buf)
    }

    pub fn i32(name: &'static str, val: i32) -> Self {
        Self::I32(name, val)
    }

    pub fn f32(name: &'static str, val: f32) -> Self {
        Self::F32(name, val)
    }
}

/// Process-wide cached `libtaichi_api.so` handle and resolved C-API symbols.
/// Keeping the `Library` alive for the lifetime of the process prevents `dlclose()`
/// from unmapping `.so` code while worker-thread TLS destructors (`pthread_key_clean_all`)
/// still reference it on Android.
struct TcmLibCache {
    _lib: Library,
    syms: TcmSymbols,
}

unsafe impl Send for TcmLibCache {}
unsafe impl Sync for TcmLibCache {}

static TCM_LIB_CACHE: OnceLock<Result<TcmLibCache, String>> = OnceLock::new();

/// Algorithm-agnostic Taichi C-API runtime wrapper for executing any TCM v3
/// (`TCMR`) archive on Android (`libtaichi_api.so`) or desktop when configured.
pub struct TcmRuntime {
    syms: &'static TcmSymbols,
    runtime: TiRuntimeRaw,
}

unsafe impl Send for TcmRuntime {}

impl TcmRuntime {
    fn cached_symbols() -> Result<&'static TcmSymbols, String> {
        let entry = TCM_LIB_CACHE.get_or_init(|| {
            let lib = Self::open_library()?;
            let syms = unsafe {
                let load_sym = |name: &[u8]| -> Result<*const std::ffi::c_void, String> {
                    lib.get::<*const std::ffi::c_void>(name)
                        .map(|s| *s)
                        .map_err(|e| {
                            format!(
                                "missing symbol '{}' in libtaichi_api: {e}",
                                String::from_utf8_lossy(name).trim_end_matches('\0')
                            )
                        })
                };
                TcmSymbols {
                    create_runtime: std::mem::transmute(load_sym(b"ti_create_runtime\0")?),
                    destroy_runtime: std::mem::transmute(load_sym(b"ti_destroy_runtime\0")?),
                    allocate_memory: std::mem::transmute(load_sym(b"ti_allocate_memory\0")?),
                    free_memory: std::mem::transmute(load_sym(b"ti_free_memory\0")?),
                    map_memory: std::mem::transmute(load_sym(b"ti_map_memory\0")?),
                    unmap_memory: std::mem::transmute(load_sym(b"ti_unmap_memory\0")?),
                    load_aot_module: std::mem::transmute(load_sym(b"ti_load_aot_module\0")?),
                    destroy_aot_module: std::mem::transmute(load_sym(b"ti_destroy_aot_module\0")?),
                    get_aot_module_compute_graph: std::mem::transmute(load_sym(
                        b"ti_get_aot_module_compute_graph\0",
                    )?),
                    launch_compute_graph: std::mem::transmute(load_sym(
                        b"ti_launch_compute_graph\0",
                    )?),
                    wait: std::mem::transmute(load_sym(b"ti_wait\0")?),
                    get_last_error: std::mem::transmute(load_sym(b"ti_get_last_error\0")?),
                }
            };
            Ok(TcmLibCache { _lib: lib, syms })
        });
        match entry {
            Ok(cache) => Ok(&cache.syms),
            Err(err) => Err(err.clone()),
        }
    }

    /// Open `libtaichi_api.so` (or `taichi_api.dll` on Windows) once per process and
    /// create a Vulkan compute runtime (`TI_ARCH_VULKAN = 1`).
    pub fn vulkan() -> Result<Self, String> {
        let syms = Self::cached_symbols()?;
        let runtime = unsafe { (syms.create_runtime)(TI_ARCH_VULKAN, 0) };
        if runtime.0.is_null() {
            let err = unsafe { Self::read_last_error(syms) };
            return Err(format!("ti_create_runtime(TI_ARCH_VULKAN) failed: {err}"));
        }
        Ok(Self { syms, runtime })
    }

    fn open_library() -> Result<Library, String> {
        #[cfg(target_os = "android")]
        {
            if let Ok(lib) = unsafe { Library::new("libtaichi_api.so") } {
                return Ok(lib);
            }
        }
        if let Some((path, _)) = find_taichi_libraries(ComputeBackend::Vulkan) {
            return unsafe { open_shared_library(&path) }
                .map_err(|e| format!("failed to load '{}': {e}", path.display()));
        }
        #[cfg(target_os = "windows")]
        if let Ok(override_dir) = env::var("PIXEL_REFINE_TAICHI_DLL_ROOT") {
            let dll = PathBuf::from(override_dir.trim()).join("taichi_api.dll");
            if dll.is_file() {
                return unsafe { open_shared_library(&dll) }
                    .map_err(|e| format!("failed to load '{}': {e}", dll.display()));
            }
        }
        Err("libtaichi_api.so is not bundled or loadable on this runtime".to_string())
    }

    unsafe fn read_last_error(syms: &TcmSymbols) -> String {
        let mut size: u64 = 0;
        let code = (syms.get_last_error)(&mut size, std::ptr::null_mut());
        if code == 0 {
            return String::new();
        }
        let cap = (size as usize).max(1) + 1;
        let mut buf = vec![0u8; cap];
        let mut written = cap as u64;
        let _ = (syms.get_last_error)(&mut written, buf.as_mut_ptr() as *mut std::ffi::c_char);
        let len = (written as usize).min(buf.len());
        let msg = String::from_utf8_lossy(&buf[..len])
            .trim_end_matches('\0')
            .to_string();
        if msg.is_empty() {
            format!("Taichi error code {code}")
        } else {
            msg
        }
    }

    fn check_error(&self, context: &str) -> Result<(), String> {
        let msg = unsafe { Self::read_last_error(self.syms) };
        if msg.is_empty() {
            Ok(())
        } else {
            Err(format!("{context}: {msg}"))
        }
    }

    /// Load a `.tcm` archive file from disk into this runtime.
    pub fn load_module(&self, path: &Path) -> Result<TcmModule, String> {
        let c_path = std::ffi::CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| format!("invalid TCM path '{}': {e}", path.display()))?;
        let handle = unsafe { (self.syms.load_aot_module)(self.runtime, c_path.as_ptr()) };
        if handle.0.is_null() {
            let err = unsafe { Self::read_last_error(self.syms) };
            return Err(format!("ti_load_aot_module('{}') failed: {err}", path.display()));
        }
        Ok(TcmModule { handle })
    }

    /// Destroy a loaded module handle.
    pub fn destroy_module(&self, module: TcmModule) {
        if !module.handle.0.is_null() {
            unsafe { (self.syms.destroy_aot_module)(module.handle) };
        }
    }

    /// Allocate an `f32` storage ndarray buffer, optionally uploading `initial`.
    pub fn alloc_f32_ndarray(
        &self,
        shape: &[u32],
        initial: Option<&[f32]>,
    ) -> Result<TcmBuffer, String> {
        let elem_count = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d.max(1) as usize))
            .ok_or_else(|| format!("ndarray shape overflow: {shape:?}"))?;
        let byte_len = elem_count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "ndarray byte size overflow".to_string())?;
        let info = TiMemoryAllocateInfoRaw {
            size: byte_len as u64,
            host_write: 1,
            host_read: 1,
            export_sharing: 0,
            usage: TI_MEMORY_USAGE_STORAGE_BIT,
        };
        let memory = unsafe { (self.syms.allocate_memory)(self.runtime, &info) };
        if memory.0.is_null() {
            let err = unsafe { Self::read_last_error(self.syms) };
            return Err(format!("ti_allocate_memory({byte_len}) failed: {err}"));
        }
        let buf = TcmBuffer {
            memory,
            shape: shape.to_vec(),
            elem_count,
        };
        if let Some(data) = initial {
            if let Err(err) = self.write_f32_ndarray(&buf, data) {
                self.free_buffer(buf);
                return Err(err);
            }
        }
        Ok(buf)
    }

    /// Upload `f32` values into an allocated [`TcmBuffer`].
    pub fn write_f32_ndarray(&self, buf: &TcmBuffer, data: &[f32]) -> Result<(), String> {
        let count = data.len().min(buf.elem_count);
        let mapped = unsafe { (self.syms.map_memory)(self.runtime, buf.memory) } as *mut f32;
        if mapped.is_null() {
            let err = unsafe { Self::read_last_error(self.syms) };
            return Err(format!("ti_map_memory (write) failed: {err}"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped, count);
            (self.syms.unmap_memory)(self.runtime, buf.memory);
        }
        Ok(())
    }

    /// Read back all `f32` values from an allocated [`TcmBuffer`].
    pub fn read_f32_ndarray(&self, buf: &TcmBuffer) -> Result<Vec<f32>, String> {
        let mapped = unsafe { (self.syms.map_memory)(self.runtime, buf.memory) } as *const f32;
        if mapped.is_null() {
            let err = unsafe { Self::read_last_error(self.syms) };
            return Err(format!("ti_map_memory (read) failed: {err}"));
        }
        let mut out = vec![0.0f32; buf.elem_count];
        unsafe {
            std::ptr::copy_nonoverlapping(mapped, out.as_mut_ptr(), buf.elem_count);
            (self.syms.unmap_memory)(self.runtime, buf.memory);
        }
        Ok(out)
    }

    /// Free an allocated [`TcmBuffer`].
    pub fn free_buffer(&self, buf: TcmBuffer) {
        if !buf.memory.0.is_null() {
            unsafe { (self.syms.free_memory)(self.runtime, buf.memory) };
        }
    }

    /// Resolve a named compute graph inside `module`, dispatch it with `args`, and wait.
    pub fn launch_graph(
        &self,
        module: &TcmModule,
        graph_name: &str,
        args: &[TcmNamedArg<'_>],
    ) -> Result<(), String> {
        let c_graph = std::ffi::CString::new(graph_name)
            .map_err(|e| format!("invalid graph name '{graph_name}': {e}"))?;
        let graph = unsafe { (self.syms.get_aot_module_compute_graph)(module.handle, c_graph.as_ptr()) };
        if graph.0.is_null() {
            let err = unsafe { Self::read_last_error(self.syms) };
            return Err(format!(
                "ti_get_aot_module_compute_graph('{graph_name}') failed: {err}"
            ));
        }

        let mut c_names = Vec::with_capacity(args.len());
        let mut raw_args = Vec::with_capacity(args.len());
        for arg in args {
            let (name, ti_arg) = match arg {
                TcmNamedArg::NdArray(name, buf) => (
                    *name,
                    TiArgumentRaw {
                        r#type: TI_ARGUMENT_TYPE_NDARRAY,
                        value: TiArgumentValueRaw {
                            ndarray: buf.as_ndarray(),
                        },
                    },
                ),
                TcmNamedArg::I32(name, val) => (
                    *name,
                    TiArgumentRaw {
                        r#type: TI_ARGUMENT_TYPE_I32,
                        value: TiArgumentValueRaw { i32: *val },
                    },
                ),
                TcmNamedArg::F32(name, val) => (
                    *name,
                    TiArgumentRaw {
                        r#type: TI_ARGUMENT_TYPE_F32,
                        value: TiArgumentValueRaw { f32: *val },
                    },
                ),
            };
            let cname = std::ffi::CString::new(name)
                .map_err(|e| format!("invalid argument name '{name}': {e}"))?;
            c_names.push(cname);
            raw_args.push(TiNamedArgumentRaw {
                name: c_names.last().expect("pushed").as_ptr(),
                argument: ti_arg,
            });
        }

        // Clear any stale error before launching.
        let _ = unsafe { Self::read_last_error(self.syms) };
        unsafe {
            (self.syms.launch_compute_graph)(
                self.runtime,
                graph,
                raw_args.len() as u32,
                raw_args.as_ptr(),
            );
        }
        self.check_error(&format!("ti_launch_compute_graph('{graph_name}')"))?;
        unsafe { (self.syms.wait)(self.runtime) };
        self.check_error(&format!("ti_wait('{graph_name}')"))
    }
}

impl Drop for TcmRuntime {
    fn drop(&mut self) {
        if !self.runtime.0.is_null() {
            unsafe { (self.syms.destroy_runtime)(self.runtime) };
            self.runtime = TiRuntimeRaw(std::ptr::null_mut());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_buffer_layout_and_destroy() {
        let mut buf = ComputeBuffer::new(vec![2, 3, 3], true, 3);
        assert_eq!(buf.height(), 2);
        assert_eq!(buf.width(), 3);
        assert_eq!(buf.channels(), 3);
        assert_eq!(buf.len(), 18);
        assert!(!buf.is_empty());

        let vals: Vec<f32> = (0..18).map(|i| i as f32).collect();
        buf.write(&vals);
        assert_eq!(buf.as_slice(), vals.as_slice());
        buf.as_mut_slice()[0] = 42.0;
        assert_eq!(buf.as_slice()[0], 42.0);

        buf.destroy();
        assert!(buf.is_empty());
    }

    #[test]
    fn compute_buffer_2d_vector_layout() {
        let buf = ComputeBuffer::new(vec![4, 5], true, 3);
        assert_eq!(buf.height(), 4);
        assert_eq!(buf.width(), 5);
        assert_eq!(buf.channels(), 3);
        assert_eq!(buf.len(), 60);
    }

    #[test]
    fn taichi_engine_strictly_targets_android_vulkan_without_cpu_cuda_fallback() {
        let engine = TaichiEngine::global();
        let info = engine.runtime_info();
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TaichiEngine>();

        assert_eq!(info.backend, ComputeBackend::Vulkan);
        assert!(!info.is_fallback, "CPU/CUDA fallback must be disabled");
        assert_eq!(info.backend.aot_dll_subdir(), "vulkan_arm64_android");
        assert_eq!(info.backend.target_dir_name(), "vulkan_arm64_android");

        if !info.available {
            let err = info
                .error_message
                .as_deref()
                .expect("unavailable Android Vulkan runtime must report an honest error");
            assert!(
                err.contains("Android Vulkan"),
                "unexpected error message: {err}"
            );
        }
    }

    #[test]
    fn resolve_aot_asset_strictly_requires_vulkan_arm64_android_tcm() {
        let engine = TaichiEngine::global();
        let android_tcm_dir = Path::new(
            r"E:\APP Developer\Eel-Dance\Pixel_Refine_Mobile\taichi_vision\taichi_algorithm\aot_tcm\vulkan_arm64_android",
        );
        if !android_tcm_dir.is_dir() {
            // Must honestly fail rather than falling back to desktop/CPU/CUDA `.tcm`
            let err = engine
                .try_resolve_aot_asset("akaze")
                .expect_err("must reject desktop-only TCM when vulkan_arm64_android is missing");
            assert!(err.contains("vulkan_arm64_android"));
            assert!(err.contains("No CPU/CUDA/desktop fallback"));
            assert!(!engine.has_tcm_graph("akaze"));
        }
    }

    #[test]
    fn normalize_gamma_and_gray_parity_kernels() {
        let engine = TaichiEngine::new_auto();

        // Single-channel 2x1 u8-range -> normalized RGB [H, W, 3]
        let gray = engine.upload(&[2, 1], &[0.0, 255.0], false, 1);
        let norm = engine.normalize_image(&gray, 1.0 / 255.0);
        assert_eq!(norm.shape, vec![2, 1, 3]);
        assert_eq!(norm.as_slice(), &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);

        // Gamma proxy: low linear segment (<= 0.018) uses slope=4.5, high uses power curve
        let lin = engine.upload(&[1, 3], &[0.0, 0.01, 1.0], false, 1);
        let gamma = engine.to_gamma_proxy(&lin, 1.0, 2.22, 4.5, 0.018);
        assert!((gamma.data[0] - 0.0).abs() < 1e-6);
        assert!((gamma.data[1] - 0.045).abs() < 1e-6);
        assert!((gamma.data[2] - 1.0).abs() < 1e-5);

        // RGB -> Gray 255 (BT.601)
        let rgb = engine.upload(&[1, 2, 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], true, 3);
        let luma = engine.rgb_to_gray_255(&rgb);
        assert_eq!(luma.shape, vec![1, 2]);
        assert!((luma.data[0] - 0.299 * 255.0).abs() < 1e-3);
        assert!((luma.data[1] - 0.587 * 255.0).abs() < 1e-3);
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Taichi Neural Session (`ti_neural_*` inside `libtaichi_api.so`).
// Executes pre-encoded `NPLN` v2 plans (`.nplnp` = plan + constants) with
// zero Python, zero C++, and zero `libonnxruntime.so`.
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct TiNeuralInputRaw {
    name: *const std::ffi::c_char,
    dtype: *const std::ffi::c_char,
    data: *const u8,
    data_len: usize,
    shape: *const usize,
    rank: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TiNeuralOutputInfoRaw {
    name: *const u8,
    name_len: usize,
    dtype: *const u8,
    dtype_len: usize,
    shape: *const usize,
    rank: usize,
    data_len: usize,
}

struct NeuralSymbols {
    supported_ops: unsafe extern "C" fn() -> u32,
    create_session: unsafe extern "C" fn(*const u8, usize) -> *mut std::ffi::c_void,
    destroy_session: unsafe extern "C" fn(*mut std::ffi::c_void),
    set_constant: unsafe extern "C" fn(
        *mut std::ffi::c_void,
        *const std::ffi::c_char,
        *const u8,
        usize,
    ) -> i32,
    run: unsafe extern "C" fn(*mut std::ffi::c_void, *const TiNeuralInputRaw, usize) -> i32,
    output_count: unsafe extern "C" fn(*const std::ffi::c_void) -> usize,
    output_info: unsafe extern "C" fn(
        *const std::ffi::c_void,
        usize,
        *mut TiNeuralOutputInfoRaw,
    ) -> i32,
    read_output: unsafe extern "C" fn(*const std::ffi::c_void, usize, *mut u8, usize) -> i32,
}

unsafe impl Send for NeuralSymbols {}
unsafe impl Sync for NeuralSymbols {}

static NEURAL_SYMS: OnceLock<Result<NeuralSymbols, String>> = OnceLock::new();

/// Handle to a live pure-Rust `taichi_neural::Session` inside `libtaichi_api.so`.
pub struct NeuralSession {
    syms: &'static NeuralSymbols,
    handle: *mut std::ffi::c_void,
}

unsafe impl Send for NeuralSession {}

impl NeuralSession {
    fn symbols() -> Result<&'static NeuralSymbols, String> {
        let entry = NEURAL_SYMS.get_or_init(|| {
            // Ensure the process-wide `libtaichi_api.so` handle is loaded and pinned.
            let _ = TcmRuntime::cached_symbols()?;
            let cache = TCM_LIB_CACHE
                .get()
                .and_then(|r| r.as_ref().ok())
                .ok_or_else(|| "TCM_LIB_CACHE not initialized".to_string())?;
            unsafe {
                let load_sym = |name: &[u8]| -> Result<*const std::ffi::c_void, String> {
                    cache
                        ._lib
                        .get::<*const std::ffi::c_void>(name)
                        .map(|s| *s)
                        .map_err(|e| {
                            format!(
                                "missing neural symbol '{}' in libtaichi_api: {e}",
                                String::from_utf8_lossy(name).trim_end_matches('\0')
                            )
                        })
                };
                Ok(NeuralSymbols {
                    supported_ops: std::mem::transmute(load_sym(b"ti_neural_supported_ops\0")?),
                    create_session: std::mem::transmute(load_sym(b"ti_neural_create_session\0")?),
                    destroy_session: std::mem::transmute(load_sym(b"ti_neural_destroy_session\0")?),
                    set_constant: std::mem::transmute(load_sym(b"ti_neural_set_constant\0")?),
                    run: std::mem::transmute(load_sym(b"ti_neural_run\0")?),
                    output_count: std::mem::transmute(load_sym(b"ti_neural_output_count\0")?),
                    output_info: std::mem::transmute(load_sym(b"ti_neural_output_info\0")?),
                    read_output: std::mem::transmute(load_sym(b"ti_neural_read_output\0")?),
                })
            }
        });
        match entry {
            Ok(s) => Ok(s),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn supported_ops() -> Result<u32, String> {
        let syms = Self::symbols()?;
        Ok(unsafe { (syms.supported_ops)() })
    }

    /// Resolve a packaged `.nplnp` neural model file from `<android_aot_tcm_root>/neural_models/`.
    pub fn resolve_model_path(file_name: &str) -> Result<PathBuf, String> {
        if let Some(root) = ANDROID_AOT_TCM_ROOT.get() {
            let p = root.join("neural_models").join(file_name);
            if p.is_file() {
                return Ok(p);
            }
        }
        let dev_p = PathBuf::from("assets/models").join(file_name);
        if dev_p.is_file() {
            return Ok(dev_p);
        }
        Err(format!(
            "Neural model '{file_name}' not found under neural_models/ or assets/models/"
        ))
    }

    /// Load a packed `NPLP` archive (`NPLN` plan + constants) into `taichi_neural`.
    pub fn from_nplnp_file(path: &Path) -> Result<Self, String> {
        let syms = Self::symbols()?;
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        if bytes.len() < 12 || &bytes[0..4] != b"NPLP" {
            return Err(format!("invalid NPLP magic in '{}'", path.display()));
        }
        let read_u32 = |off: usize| -> Result<usize, String> {
            let slice = bytes
                .get(off..off + 4)
                .ok_or_else(|| "truncated NPLP header".to_string())?;
            Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize)
        };
        let plan_len = read_u32(4)?;
        let const_count = read_u32(8)?;
        let plan_end = 12usize
            .checked_add(plan_len)
            .ok_or_else(|| "NPLP plan_len overflow".to_string())?;
        let plan_bytes = bytes
            .get(12..plan_end)
            .ok_or_else(|| "truncated NPLP plan payload".to_string())?;

        let handle = unsafe { (syms.create_session)(plan_bytes.as_ptr(), plan_bytes.len()) };
        if handle.is_null() {
            return Err(format!(
                "ti_neural_create_session failed for '{}'",
                path.display()
            ));
        }

        let mut off = plan_end;
        for idx in 0..const_count {
            let name_len = match read_u32(off) {
                Ok(v) => v,
                Err(e) => {
                    unsafe { (syms.destroy_session)(handle) };
                    return Err(e);
                }
            };
            off += 4;
            let name_bytes = match bytes.get(off..off + name_len) {
                Some(s) => s,
                None => {
                    unsafe { (syms.destroy_session)(handle) };
                    return Err(format!("truncated constant name at #{idx}"));
                }
            };
            off += name_len;
            let data_len = match read_u32(off) {
                Ok(v) => v,
                Err(e) => {
                    unsafe { (syms.destroy_session)(handle) };
                    return Err(e);
                }
            };
            off += 4;
            let data_bytes = match bytes.get(off..off + data_len) {
                Some(s) => s,
                None => {
                    unsafe { (syms.destroy_session)(handle) };
                    return Err(format!("truncated constant data at #{idx}"));
                }
            };
            off += data_len;

            let name_c = match std::ffi::CString::new(name_bytes) {
                Ok(c) => c,
                Err(_) => {
                    unsafe { (syms.destroy_session)(handle) };
                    return Err(format!("interior NUL in constant name at #{idx}"));
                }
            };
            let rc = unsafe {
                (syms.set_constant)(handle, name_c.as_ptr(), data_bytes.as_ptr(), data_bytes.len())
            };
            if rc != 0 {
                unsafe { (syms.destroy_session)(handle) };
                return Err(format!(
                    "ti_neural_set_constant failed (code {rc}) for '{}'",
                    String::from_utf8_lossy(name_bytes)
                ));
            }
        }

        Ok(Self { syms, handle })
    }

    /// Run one forward pass with a single contiguous `f32` input tensor and return the
    /// named output (falling back to the largest output if `output_name` is `None`).
    pub fn run_single_f32_named(
        &mut self,
        input_name: &str,
        data: &[f32],
        shape: &[usize],
        output_name: Option<&str>,
    ) -> Result<(Vec<usize>, Vec<f32>), String> {
        let name_c = std::ffi::CString::new(input_name)
            .map_err(|_| "invalid input tensor name".to_string())?;
        let dtype_c = std::ffi::CString::new("f32").unwrap();
        let raw_bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        let desc = TiNeuralInputRaw {
            name: name_c.as_ptr(),
            dtype: dtype_c.as_ptr(),
            data: raw_bytes.as_ptr(),
            data_len: raw_bytes.len(),
            shape: shape.as_ptr(),
            rank: shape.len(),
        };
        let rc = unsafe { (self.syms.run)(self.handle, &desc, 1) };
        if rc != 0 {
            return Err(format!("ti_neural_run failed (code {rc})"));
        }

        let count = unsafe { (self.syms.output_count)(self.handle) };
        if count == 0 {
            return Err("ti_neural_run produced 0 outputs".to_string());
        }

        let mut chosen_idx = 0usize;
        let mut chosen_info = TiNeuralOutputInfoRaw {
            name: std::ptr::null(),
            name_len: 0,
            dtype: std::ptr::null(),
            dtype_len: 0,
            shape: std::ptr::null(),
            rank: 0,
            data_len: 0,
        };
        let mut matched_name = false;
        let mut largest_bytes = 0usize;

        for idx in 0..count {
            let mut info = TiNeuralOutputInfoRaw {
                name: std::ptr::null(),
                name_len: 0,
                dtype: std::ptr::null(),
                dtype_len: 0,
                shape: std::ptr::null(),
                rank: 0,
                data_len: 0,
            };
            let rc = unsafe { (self.syms.output_info)(self.handle, idx, &mut info) };
            if rc != 0 {
                return Err(format!("ti_neural_output_info({idx}) failed (code {rc})"));
            }
            if let Some(target) = output_name {
                if !info.name.is_null() && info.name_len > 0 {
                    let s = unsafe {
                        std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                            info.name,
                            info.name_len,
                        ))
                    };
                    if s == target {
                        chosen_idx = idx;
                        chosen_info = info;
                        matched_name = true;
                        break;
                    }
                }
            }
            if info.data_len >= largest_bytes {
                largest_bytes = info.data_len;
                chosen_idx = idx;
                chosen_info = info;
            }
        }
        let _ = matched_name;

        let out_shape = if chosen_info.rank == 0 || chosen_info.shape.is_null() {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(chosen_info.shape, chosen_info.rank).to_vec() }
        };
        let mut out_bytes = vec![0u8; chosen_info.data_len];
        let rc = unsafe {
            (self.syms.read_output)(
                self.handle,
                chosen_idx,
                out_bytes.as_mut_ptr(),
                out_bytes.len(),
            )
        };
        if rc != 0 {
            return Err(format!("ti_neural_read_output failed (code {rc})"));
        }
        let out_f32: Vec<f32> = out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((out_shape, out_f32))
    }

    /// Run one forward pass with a single contiguous `f32` input tensor and return the
    /// largest output tensor.
    pub fn run_single_f32(
        &mut self,
        input_name: &str,
        data: &[f32],
        shape: &[usize],
    ) -> Result<(Vec<usize>, Vec<f32>), String> {
        self.run_single_f32_named(input_name, data, shape, None)
    }
}

impl Drop for NeuralSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.syms.destroy_session)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
