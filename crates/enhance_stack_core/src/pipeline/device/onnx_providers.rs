//! ONNX execution provider contract stub for future neural phases (WeightNet/FlowNet).
//!
//! Mirror of Python `enhance_stack/core/pipeline/device/onnx_providers.py`.
//! No ONNX Runtime dependency is linked in Phase 1; callers receive a deterministic
//! contract describing preferred execution providers and a graceful unavailable status.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::taichi_bridge::ComputeBuffer;

/// Desired execution provider configuration for future ONNX sessions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxProviderConfig {
    pub preferred_providers: Vec<String>,
    pub device_id: usize,
    pub allow_cpu_fallback: bool,
}

impl Default for OnnxProviderConfig {
    fn default() -> Self {
        #[cfg(target_os = "android")]
        let preferred_providers = vec![
            "NnapiExecutionProvider".to_string(),
            "CPUExecutionProvider".to_string(),
        ];
        #[cfg(not(target_os = "android"))]
        let preferred_providers = vec![
            "CUDAExecutionProvider".to_string(),
            "DmlExecutionProvider".to_string(),
            "CPUExecutionProvider".to_string(),
        ];
        Self {
            preferred_providers,
            device_id: 0,
            allow_cpu_fallback: true,
        }
    }
}

/// Resolution outcome for an ONNX runtime provider probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxProviderStatus {
    pub available: bool,
    pub active_provider: String,
    pub selected_vendor: String,
    pub zero_copy_cuda_io: bool,
    pub reason: Option<String>,
}

/// Placeholder handle representing a future ONNX Runtime session.
#[derive(Debug, Clone)]
pub struct OnnxSessionHandle {
    pub model_name: String,
    pub status: OnnxProviderStatus,
}

/// Return the selected GPU vendor hint from environment or platform default.
pub fn get_selected_gpu_vendor() -> String {
    std::env::var("PIXEL_REFINE_GPU_VENDOR")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "auto".to_string())
}

/// Probe DirectML adapters (empty stub on non-DML / Phase 1 builds).
pub fn scan_directml_adapters() -> Vec<String> {
    Vec::new()
}

/// Resolve ONNX runtime availability and provider priority order.
pub fn resolve_onnx_runtime_and_providers(config: &OnnxProviderConfig) -> OnnxProviderStatus {
    let active_provider = config
        .preferred_providers
        .last()
        .cloned()
        .unwrap_or_else(|| "CPUExecutionProvider".to_string());
    OnnxProviderStatus {
        available: false,
        active_provider,
        selected_vendor: get_selected_gpu_vendor(),
        zero_copy_cuda_io: false,
        reason: Some(
            "ONNX Runtime is not linked in the Phase 1 enhance_stack_core build".to_string(),
        ),
    }
}

/// Execute an ONNX session with zero-copy IO-binding when supported.
///
/// Phase 1 stub: always returns a descriptive `Err` indicating ONNX is deferred.
pub fn run_onnx_resident(
    session: &OnnxSessionHandle,
    _inputs: &BTreeMap<String, ComputeBuffer>,
    _output_names: Option<&[&str]>,
) -> Result<Vec<ComputeBuffer>, String> {
    Err(format!(
        "ONNX session '{}' cannot run: {}",
        session.model_name,
        session
            .status
            .reason
            .as_deref()
            .unwrap_or("ONNX Runtime unavailable")
    ))
}
