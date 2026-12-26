//! Hardware execution provider resolver.
//!
//! 1:1 port of `pixel_refine_desktop/shared_common/runtime/device_providers.py`.
//! Prioritizes GPU execution providers (NVIDIA CUDA / DirectML, Intel DirectML,
//! AMD DirectML) with an explicit CPU fallback.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::env;

/// Discovered DirectML-compatible hardware adapter metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectMlAdapter {
    pub device_id: usize,
    pub name: String,
    pub vendor: String,
    pub vendor_id: String,
}

/// Resolved ONNX execution provider entry with optional adapter device index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxProviderEntry {
    pub name: String,
    pub device_id: Option<usize>,
}

impl OnnxProviderEntry {
    pub fn bare(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            device_id: None,
        }
    }

    pub fn with_device(name: impl Into<String>, device_id: usize) -> Self {
        Self {
            name: name.into(),
            device_id: Some(device_id),
        }
    }
}

/// Classify a GPU vendor string or PCI vendor ID into `"intel"`, `"nvidia"`,
/// `"amd"`, `"cpu"`, or `"unknown"`.
pub fn classify_vendor(vendor_id: u32, description: &str) -> &'static str {
    let lower = description.to_ascii_lowercase();
    if vendor_id == 0x8086
        || lower.contains("intel")
        || lower.contains("uhd")
        || lower.contains("iris")
    {
        "intel"
    } else if vendor_id == 0x10DE
        || lower.contains("nvidia")
        || lower.contains("geforce")
        || lower.contains("rtx")
        || lower.contains("cuda")
    {
        "nvidia"
    } else if vendor_id == 0x1002 || lower.contains("amd") || lower.contains("radeon") {
        "amd"
    } else if lower.contains("cpu") {
        "cpu"
    } else {
        "unknown"
    }
}

/// Enumerate hardware DirectX adapters for DirectML provider targeting.
///
/// Pure-safe fallback returns an empty list on non-Windows hosts or when no
/// DXGI probe crate is linked; callers may pass discovered adapters directly
/// to [`resolve_onnx_runtime_with_adapters`].
pub fn scan_directml_adapters() -> Vec<DirectMlAdapter> {
    Vec::new()
}

/// Identify user-selected GPU Acceleration vendor (`"intel"`, `"nvidia"`,
/// `"amd"`, `"cpu"`, or `"unknown"`).
pub fn get_selected_gpu_vendor(override_vendor: Option<&str>, backend_text: Option<&str>) -> String {
    if let Some(v) = override_vendor {
        let trimmed = v.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }

    for env_key in ["PIXEL_REFINE_DEVICE_VENDOR", "TARGET_VENDOR", "ONNX_TARGET_VENDOR"] {
        if let Ok(val) = env::var(env_key) {
            let trimmed = val.trim().to_ascii_lowercase();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
    }

    if let Some(text) = backend_text {
        let classified = classify_vendor(0, text);
        if classified != "unknown" {
            return classified.to_string();
        }
    }

    "unknown".to_string()
}

/// Resolve execution providers prioritized by the active GPU vendor using an
/// explicit list of available providers and DirectML adapters.
pub fn resolve_onnx_runtime_with_adapters(
    runtime: &str,
    available_providers: &[&str],
    dml_adapters: &[DirectMlAdapter],
    target_vendor: &str,
) -> (String, Vec<OnnxProviderEntry>) {
    let mut rt = runtime.trim().to_ascii_lowercase();
    if rt != "auto" && rt != "dml" && rt != "cpu" {
        rt = "auto".to_string();
    }
    let vendor = target_vendor.trim().to_ascii_lowercase();

    if rt == "cpu" || (rt == "auto" && vendor == "cpu") {
        return (
            "cpu".to_string(),
            vec![OnnxProviderEntry::bare("CPUExecutionProvider")],
        );
    }

    let available: HashSet<&str> = available_providers.iter().copied().collect();

    let mut matching_adapter = dml_adapters.iter().find(|a| a.vendor == vendor);
    if matching_adapter.is_none() && vendor != "intel" && vendor != "cpu" && !dml_adapters.is_empty()
    {
        matching_adapter = dml_adapters
            .iter()
            .find(|a| a.vendor == "nvidia" || a.vendor == "amd")
            .or_else(|| dml_adapters.first());
    }

    let mut providers: Vec<OnnxProviderEntry> = Vec::new();
    let mut has_gpu_ep = false;

    let push_dml = |out: &mut Vec<OnnxProviderEntry>, flag: &mut bool| {
        if available.contains("DmlExecutionProvider") {
            if let Some(adapter) = matching_adapter {
                out.push(OnnxProviderEntry::with_device(
                    "DmlExecutionProvider",
                    adapter.device_id,
                ));
            } else {
                out.push(OnnxProviderEntry::bare("DmlExecutionProvider"));
            }
            *flag = true;
        }
    };

    match vendor.as_str() {
        "nvidia" => {
            if available.contains("CUDAExecutionProvider") {
                providers.push(OnnxProviderEntry::bare("CUDAExecutionProvider"));
                has_gpu_ep = true;
            }
            push_dml(&mut providers, &mut has_gpu_ep);
        }
        "intel" | "amd" => {
            push_dml(&mut providers, &mut has_gpu_ep);
        }
        _ => {
            if available.contains("CUDAExecutionProvider") {
                providers.push(OnnxProviderEntry::bare("CUDAExecutionProvider"));
                has_gpu_ep = true;
            }
            push_dml(&mut providers, &mut has_gpu_ep);
        }
    }

    providers.push(OnnxProviderEntry::bare("CPUExecutionProvider"));

    // Deduplicate provider names while preserving the first (most specific) entry.
    let mut unique: Vec<OnnxProviderEntry> = Vec::with_capacity(providers.len());
    let mut seen: HashSet<String> = HashSet::new();
    for entry in providers {
        if seen.insert(entry.name.clone()) {
            unique.push(entry);
        }
    }

    if !has_gpu_ep {
        return (
            "cpu".to_string(),
            vec![OnnxProviderEntry::bare("CPUExecutionProvider")],
        );
    }

    let resolved = match unique.first().map(|e| e.name.as_str()) {
        Some("DmlExecutionProvider") => "dml",
        Some("CUDAExecutionProvider") => "cuda",
        _ => "cpu",
    };

    (resolved.to_string(), unique)
}

/// Convenience wrapper matching Python's `resolve_onnx_runtime_and_providers`.
pub fn resolve_onnx_runtime_and_providers(
    runtime: &str,
    override_vendor: Option<&str>,
) -> (String, Vec<OnnxProviderEntry>) {
    let adapters = scan_directml_adapters();
    let vendor = get_selected_gpu_vendor(override_vendor, None);
    let default_available = ["CPUExecutionProvider"];
    resolve_onnx_runtime_with_adapters(runtime, &default_available, &adapters, &vendor)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_adapters() -> Vec<DirectMlAdapter> {
        vec![
            DirectMlAdapter {
                device_id: 0,
                name: "Intel(R) UHD Graphics 770".to_string(),
                vendor: "intel".to_string(),
                vendor_id: "0x8086".to_string(),
            },
            DirectMlAdapter {
                device_id: 1,
                name: "NVIDIA GeForce RTX 4060".to_string(),
                vendor: "nvidia".to_string(),
                vendor_id: "0x10de".to_string(),
            },
        ]
    }

    #[test]
    fn classify_vendor_matches_pci_ids_and_names() {
        assert_eq!(classify_vendor(0x8086, "Unknown"), "intel");
        assert_eq!(classify_vendor(0x10DE, "Unknown"), "nvidia");
        assert_eq!(classify_vendor(0x1002, "Unknown"), "amd");
        assert_eq!(classify_vendor(0, "NVIDIA GeForce RTX 3080"), "nvidia");
        assert_eq!(classify_vendor(0, "AMD Radeon RX 7800"), "amd");
        assert_eq!(classify_vendor(0, "Intel Iris Xe"), "intel");
        assert_eq!(classify_vendor(0, "CPU fallback"), "cpu");
        assert_eq!(classify_vendor(0, "Generic Accelerator"), "unknown");
    }

    #[test]
    fn resolve_prioritizes_nvidia_cuda_then_dml_with_cpu_fallback() {
        let adapters = sample_adapters();
        let avail = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"];
        let (rt, eps) = resolve_onnx_runtime_with_adapters("auto", &avail, &adapters, "nvidia");
        assert_eq!(rt, "cuda");
        assert_eq!(eps.len(), 3);
        assert_eq!(eps[0], OnnxProviderEntry::bare("CUDAExecutionProvider"));
        assert_eq!(eps[1], OnnxProviderEntry::with_device("DmlExecutionProvider", 1));
        assert_eq!(eps[2], OnnxProviderEntry::bare("CPUExecutionProvider"));
    }

    #[test]
    fn resolve_intel_picks_matching_dml_adapter() {
        let adapters = sample_adapters();
        let avail = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"];
        let (rt, eps) = resolve_onnx_runtime_with_adapters("dml", &avail, &adapters, "intel");
        assert_eq!(rt, "dml");
        assert_eq!(eps[0], OnnxProviderEntry::with_device("DmlExecutionProvider", 0));
        assert_eq!(eps[1], OnnxProviderEntry::bare("CPUExecutionProvider"));
        assert_eq!(eps.len(), 2);
    }

    #[test]
    fn resolve_cpu_mode_returns_cpu_only() {
        let adapters = sample_adapters();
        let avail = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"];
        let (rt, eps) = resolve_onnx_runtime_with_adapters("cpu", &avail, &adapters, "nvidia");
        assert_eq!(rt, "cpu");
        assert_eq!(eps, vec![OnnxProviderEntry::bare("CPUExecutionProvider")]);

        let (rt2, eps2) = resolve_onnx_runtime_with_adapters("auto", &avail, &adapters, "cpu");
        assert_eq!(rt2, "cpu");
        assert_eq!(eps2, vec![OnnxProviderEntry::bare("CPUExecutionProvider")]);
    }

    #[test]
    fn resolve_falls_back_to_cpu_when_no_gpu_provider_available() {
        let (rt, eps) = resolve_onnx_runtime_and_providers("auto", Some("nvidia"));
        assert_eq!(rt, "cpu");
        assert_eq!(eps, vec![OnnxProviderEntry::bare("CPUExecutionProvider")]);
    }
}
