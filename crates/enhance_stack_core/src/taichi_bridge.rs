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
            Self::Gles => "gles_arm64_android",
            Self::OpenGl => "gles_arm64_android",
            Self::Cpu | Self::Cuda => "unsupported_backend_no_cpu_cuda_fallback",
        }
    }

    /// Android-only TCM target subdirectory name (never falls back to Windows/CPU/CUDA).
    pub fn target_dir_name(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan_arm64_android",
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

fn aot_tcm_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(override_root) = env::var("PIXEL_REFINE_AOT_TCM_ROOT") {
        let trimmed = override_root.trim();
        if !trimmed.is_empty() {
            roots.push(PathBuf::from(trimmed));
        }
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
