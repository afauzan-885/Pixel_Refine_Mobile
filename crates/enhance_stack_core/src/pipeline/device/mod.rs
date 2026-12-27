//! Device provider adapters for pipeline execution.
//!
//! Mirror of Python `enhance_stack/core/pipeline/device/`.

pub mod onnx_providers;
pub mod thermal_scheduler;

pub use onnx_providers::{
    get_selected_gpu_vendor, resolve_onnx_runtime_and_providers, run_onnx_resident,
    scan_directml_adapters, OnnxProviderConfig, OnnxProviderStatus, OnnxSessionHandle,
};
