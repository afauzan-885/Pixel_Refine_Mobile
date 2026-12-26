//! Base worker contract mirroring Python `algorithm/base_worker.py`.
//!
//! In desktop Python this lazily re-exported the Qt `BaseAlgorithmWorker`.
//! In Rust it exposes a lightweight, UI-framework-independent worker trait
//! and cancellation/progress callback contract.

use std::sync::atomic::{AtomicBool, Ordering};

/// Progress reporting callback `(percent_0_to_100, message)`.
pub type ProgressFn<'a> = &'a mut dyn FnMut(f32, &str);

/// Execution context shared across algorithm adapters.
pub struct WorkerContext<'a> {
    pub stop_flag: Option<&'a AtomicBool>,
    pub batch_id: Option<String>,
    pub backend: String,
}

impl<'a> WorkerContext<'a> {
    pub fn new(backend: impl Into<String>) -> Self {
        Self {
            stop_flag: None,
            batch_id: None,
            backend: backend.into(),
        }
    }

    pub fn with_stop_flag(mut self, flag: &'a AtomicBool) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    pub fn with_batch_id(mut self, batch_id: impl Into<String>) -> Self {
        self.batch_id = Some(batch_id.into());
        self
    }

    pub fn is_stop_requested(&self) -> bool {
        self.stop_flag
            .map(|flag| flag.load(Ordering::Relaxed))
            .unwrap_or(false)
    }
}

/// Trait implemented by runnable algorithm workers.
pub trait BaseAlgorithmWorker: Send {
    fn name(&self) -> &str;
    fn category(&self) -> &str;
    fn run_worker(
        &mut self,
        ctx: &WorkerContext<'_>,
        on_progress: ProgressFn<'_>,
    ) -> Result<(), String>;
}
