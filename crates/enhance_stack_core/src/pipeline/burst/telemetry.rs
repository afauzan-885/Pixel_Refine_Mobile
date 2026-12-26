//! Optional resident-pipeline memory telemetry.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/telemetry.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::taichi_bridge::TaichiEngine;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub label: String,
    pub live_bytes: u64,
    pub pooled_bytes: u64,
    pub retired_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct PipelineTelemetry {
    pub enabled: bool,
    pub samples: Vec<MemorySnapshot>,
}

impl PipelineTelemetry {
    pub fn new(enabled: Option<bool>) -> Self {
        let resolved = enabled.unwrap_or_else(|| {
            std::env::var("PIXEL_REFINE_PIPELINE_TELEMETRY")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
                .unwrap_or(false)
        });
        Self {
            enabled: resolved,
            samples: Vec::new(),
        }
    }

    pub fn snapshot(&mut self, label: impl Into<String>, live_bytes: u64) -> Option<MemorySnapshot> {
        if !self.enabled {
            return None;
        }
        let sample = MemorySnapshot {
            label: label.into(),
            live_bytes,
            pooled_bytes: 0,
            retired_bytes: 0,
        };
        self.samples.push(sample.clone());
        Some(sample)
    }

    pub fn emit(&mut self, label: impl Into<String>, live_bytes: u64) {
        if let Some(sample) = self.snapshot(label, live_bytes) {
            eprintln!(
                "[PipelineTelemetry] stage={} live_bytes={} pooled_bytes={} retired_bytes={}",
                sample.label, sample.live_bytes, sample.pooled_bytes, sample.retired_bytes
            );
        }
    }

    pub fn report(&self) -> BTreeMap<String, serde_json::Value> {
        let mut out = BTreeMap::new();
        if self.samples.is_empty() {
            out.insert("enabled".to_string(), serde_json::Value::Bool(false));
            out.insert("samples".to_string(), serde_json::Value::Array(Vec::new()));
            return out;
        }
        let peak_live = self.samples.iter().map(|s| s.live_bytes).max().unwrap_or(0);
        let peak_pooled = self.samples.iter().map(|s| s.pooled_bytes).max().unwrap_or(0);
        let peak_retired = self.samples.iter().map(|s| s.retired_bytes).max().unwrap_or(0);
        out.insert("enabled".to_string(), serde_json::Value::Bool(true));
        out.insert(
            "samples".to_string(),
            serde_json::to_value(&self.samples).unwrap_or(serde_json::Value::Array(Vec::new())),
        );
        out.insert("peak_live_bytes".to_string(), serde_json::json!(peak_live));
        out.insert("peak_pooled_bytes".to_string(), serde_json::json!(peak_pooled));
        out.insert("peak_retired_bytes".to_string(), serde_json::json!(peak_retired));
        out
    }
}

/// Format active compute backend and memory telemetry string.
pub fn get_memory_telemetry_str() -> String {
    let engine = TaichiEngine::global();
    let info = engine.runtime_info();
    format!(
        "Backend={:?} | Fallback={} | GPU={}",
        info.backend, info.is_fallback, info.gpu_name
    )
}
