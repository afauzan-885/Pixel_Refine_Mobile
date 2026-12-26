//! Bounded, ordered frame streaming and per-job resource lifecycle.
//!
//! Mirror of Python `enhance_stack/core/pipeline/runtime/runtime.py`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::contracts::{PipelineCancelledError, PipelineOptions, PipelineSourceDescriptor};

pub const PREFETCH_SETTING_KEY: &str = "pipeline_prefetch_depth";
pub const PREFETCH_MIN: usize = 0;
pub const PREFETCH_MAX: usize = 4;

pub const IN_PROCESSING_SETTING_KEY: &str = "pipeline_in_processing_depth";
pub const IN_PROCESSING_MIN: usize = 1;
pub const IN_PROCESSING_MAX: usize = 4;

/// Return a valid `0..=4` prefetch depth; invalid values safely disable it.
pub fn normalize_prefetch_depth(value: Option<i64>) -> usize {
    match value {
        Some(v) if v >= PREFETCH_MIN as i64 && v <= PREFETCH_MAX as i64 => v as usize,
        _ => PREFETCH_MIN,
    }
}

/// Return a valid `1..=4` in-processing capacity; invalid values use `1`.
pub fn normalize_in_processing_depth(value: Option<i64>) -> usize {
    match value {
        Some(v) if v >= IN_PROCESSING_MIN as i64 && v <= IN_PROCESSING_MAX as i64 => v as usize,
        _ => IN_PROCESSING_MIN,
    }
}

/// Snapshot the prefetch depth setting, falling back safely outside desktop settings.
pub fn resolve_prefetch_depth(requested: Option<i64>, legacy_fallback: Option<i64>) -> usize {
    if requested.is_some() {
        return normalize_prefetch_depth(requested);
    }
    if let Ok(raw) = std::env::var("PIXEL_REFINE_PREFETCH_DEPTH") {
        if let Ok(parsed) = raw.trim().parse::<i64>() {
            return normalize_prefetch_depth(Some(parsed));
        }
    }
    normalize_prefetch_depth(legacy_fallback)
}

/// Read the in-processing capacity, falling back to one frame.
pub fn resolve_in_processing_depth(requested: Option<i64>) -> usize {
    if requested.is_some() {
        return normalize_in_processing_depth(requested);
    }
    if let Ok(raw) = std::env::var("PIXEL_REFINE_IN_PROCESSING_DEPTH") {
        if let Ok(parsed) = raw.trim().parse::<i64>() {
            return normalize_in_processing_depth(Some(parsed));
        }
    }
    IN_PROCESSING_MIN
}

/// Idempotent ownership token for one admitted in-processing frame.
#[derive(Debug)]
pub struct InProcessingLease {
    released: bool,
}

impl InProcessingLease {
    pub fn acquire() -> Self {
        Self { released: false }
    }

    pub fn is_released(&self) -> bool {
        self.released
    }

    pub fn release(&mut self) {
        self.released = true;
    }
}

impl Drop for InProcessingLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// Prepared payload whose admission and buffer ownership transfer together.
#[derive(Debug)]
pub struct PipelineSupportLease<T> {
    pub index: usize,
    value: Option<T>,
    lease: InProcessingLease,
}

impl<T> PipelineSupportLease<T> {
    pub fn new(index: usize, value: T, lease: InProcessingLease) -> Self {
        Self {
            index,
            value: Some(value),
            lease,
        }
    }

    pub fn value(&self) -> Option<&T> {
        self.value.as_ref()
    }

    pub fn take_value(&mut self) -> Option<T> {
        self.value.take()
    }

    pub fn release(&mut self) {
        self.value = None;
        self.lease.release();
    }
}

/// Runtime state for a single burst pipeline execution.
#[derive(Debug, Clone)]
pub struct PipelineRuntime {
    pub prefetch_depth: usize,
    pub in_processing_depth: usize,
    pub options: PipelineOptions,
    pub source_descriptor: Option<PipelineSourceDescriptor>,
    stop_flag: Option<Arc<AtomicBool>>,
}

impl PipelineRuntime {
    pub fn new(
        prefetch_depth: Option<i64>,
        in_processing_depth: Option<i64>,
        source_descriptor: Option<PipelineSourceDescriptor>,
        stop_flag: Option<Arc<AtomicBool>>,
    ) -> Self {
        let resolved_prefetch = resolve_prefetch_depth(prefetch_depth, None);
        let resolved_in_processing = resolve_in_processing_depth(in_processing_depth);
        let options = PipelineOptions {
            prefetch_depth: resolved_prefetch,
            in_processing_depth: resolved_in_processing,
            values: Default::default(),
        };
        Self {
            prefetch_depth: resolved_prefetch,
            in_processing_depth: resolved_in_processing,
            options,
            source_descriptor,
            stop_flag,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.stop_flag
            .as_ref()
            .map(|f| f.load(Ordering::SeqCst))
            .unwrap_or(false)
    }

    pub fn check_cancelled(&self) -> Result<(), PipelineCancelledError> {
        if self.is_cancelled() {
            return Err(PipelineCancelledError::default());
        }
        Ok(())
    }

    pub fn acquire_lease(&self) -> InProcessingLease {
        InProcessingLease::acquire()
    }
}

impl Default for PipelineRuntime {
    fn default() -> Self {
        Self::new(None, None, None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_normalization_and_resolution() {
        assert_eq!(normalize_prefetch_depth(None), 0);
        assert_eq!(normalize_prefetch_depth(Some(-1)), 0);
        assert_eq!(normalize_prefetch_depth(Some(3)), 3);
        assert_eq!(normalize_prefetch_depth(Some(9)), 0);

        assert_eq!(normalize_in_processing_depth(None), 1);
        assert_eq!(normalize_in_processing_depth(Some(0)), 1);
        assert_eq!(normalize_in_processing_depth(Some(4)), 4);
        assert_eq!(normalize_in_processing_depth(Some(5)), 1);

        assert_eq!(resolve_prefetch_depth(Some(2), Some(4)), 2);
        assert_eq!(resolve_in_processing_depth(Some(3)), 3);
    }
}
