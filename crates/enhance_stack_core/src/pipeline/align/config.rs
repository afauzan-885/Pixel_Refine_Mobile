//! Construction-time settings for [`Alignator`](super::Alignator).
//!
//! Mirror of Python `enhance_stack/core/pipeline/align/config.py`.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Settings fixed for the lifetime of one `Alignator` / resident aligner.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AlignConfig {
    pub work_scale: f32,
    pub full_shape: Option<(usize, usize)>,
    pub params: Option<BTreeMap<String, serde_json::Value>>,
    pub noise_score: Option<f32>,
    #[serde(skip)]
    pub stop_flag: Option<Arc<AtomicBool>>,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            work_scale: 0.50,
            full_shape: None,
            params: None,
            noise_score: None,
            stop_flag: None,
        }
    }
}

impl AlignConfig {
    pub fn with_work_scale(mut self, work_scale: f32) -> Self {
        self.work_scale = work_scale;
        self
    }

    pub fn with_full_shape(mut self, height: usize, width: usize) -> Self {
        self.full_shape = Some((height, width));
        self
    }

    pub fn with_param(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.params
            .get_or_insert_with(BTreeMap::new)
            .insert(key.into(), value);
        self
    }

    pub fn param_str(&self, key: &str) -> Option<&str> {
        self.params
            .as_ref()
            .and_then(|m| m.get(key))
            .and_then(|v| v.as_str())
    }

    pub fn param_f32(&self, key: &str) -> Option<f32> {
        self.params
            .as_ref()
            .and_then(|m| m.get(key))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
    }

    pub fn param_bool(&self, key: &str) -> Option<bool> {
        let val = self.params.as_ref()?.get(key)?;
        if let Some(b) = val.as_bool() {
            return Some(b);
        }
        if let Some(n) = val.as_i64() {
            return Some(n != 0);
        }
        if let Some(s) = val.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => Some(true),
                "false" | "0" | "no" | "off" | "none" | "" => Some(false),
                _ => None,
            };
        }
        None
    }
}
