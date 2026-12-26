//! Construction-time settings for [`WeightProvider`](super::WeightProvider).
//!
//! Mirror of Python `enhance_stack/core/pipeline/weight/config.py`.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Settings fixed for the lifetime of one `WeightProvider`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightConfig {
    pub work_scale: f32,
    pub full_shape: Option<(usize, usize)>,
    pub params: Option<BTreeMap<String, serde_json::Value>>,
    pub noise_score: Option<f32>,
    #[serde(skip)]
    pub stop_flag: Option<Arc<AtomicBool>>,
}

impl Default for WeightConfig {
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
