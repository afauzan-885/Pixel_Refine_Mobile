//! Backend-neutral contracts for frame-streaming algorithm pipelines.
//!
//! Mirror of Python `enhance_stack/core/pipeline/runtime/contracts.py`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Opaque input classification forwarded unchanged to a domain recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineSourceDescriptor {
    pub kind: String,
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl PipelineSourceDescriptor {
    pub fn new(kind: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            metadata: BTreeMap::new(),
        }
    }
}

/// Error returned when a pipeline execution is explicitly cancelled.
#[derive(Debug, Clone)]
pub struct PipelineCancelledError(pub String);

impl Default for PipelineCancelledError {
    fn default() -> Self {
        Self("Pipeline execution cancelled".to_string())
    }
}

impl fmt::Display for PipelineCancelledError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PipelineCancelledError {}

/// Execution settings shared by algorithms without imposing their schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineOptions {
    pub prefetch_depth: usize,
    pub in_processing_depth: usize,
    pub values: BTreeMap<String, serde_json::Value>,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            prefetch_depth: 0,
            in_processing_depth: 1,
            values: BTreeMap::new(),
        }
    }
}

/// Completion payload emitted for one support frame.
#[derive(Debug, Clone)]
pub struct PipelineSupportCompletion<T> {
    pub index: usize,
    pub value: T,
}

/// Per-job services passed to a domain recipe.
pub struct PipelineExecutionContext<'a> {
    pub options: PipelineOptions,
    pub stop_flag: Option<Arc<AtomicBool>>,
    pub source_descriptor: Option<PipelineSourceDescriptor>,
    progress_callback: Option<&'a mut dyn FnMut(f32, &str)>,
}

impl<'a> PipelineExecutionContext<'a> {
    pub fn new(
        options: PipelineOptions,
        stop_flag: Option<Arc<AtomicBool>>,
        source_descriptor: Option<PipelineSourceDescriptor>,
        progress_callback: Option<&'a mut dyn FnMut(f32, &str)>,
    ) -> Self {
        Self {
            options,
            stop_flag,
            source_descriptor,
            progress_callback,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.stop_flag
            .as_ref()
            .map(|flag| flag.load(Ordering::SeqCst))
            .unwrap_or(false)
    }

    pub fn check_cancelled(&self) -> Result<(), PipelineCancelledError> {
        if self.is_cancelled() {
            return Err(PipelineCancelledError::default());
        }
        Ok(())
    }

    pub fn report(&mut self, percent: f32, message: &str) {
        if let Some(cb) = self.progress_callback.as_deref_mut() {
            cb(percent, message);
        }
    }
}

/// Lazy source of one reference and indexed support frames.
pub trait PipelineSource<TRef, TFrame> {
    fn descriptor(&self) -> Option<&PipelineSourceDescriptor> {
        None
    }

    fn load_reference(&mut self) -> Result<TRef, String>;
    fn load_support(&mut self, index: usize) -> Result<TFrame, String>;
}

/// Domain-specific operations executed by the generic frame runtime.
pub trait PipelineRecipe<TRef, TFrame, TState, TResult> {
    fn prepare(
        &mut self,
        ctx: &mut PipelineExecutionContext<'_>,
        reference: TRef,
    ) -> Result<TState, String>;

    fn process_support(
        &mut self,
        ctx: &mut PipelineExecutionContext<'_>,
        state: &mut TState,
        index: usize,
        frame: TFrame,
    ) -> Result<(), String>;

    fn finalize(
        &mut self,
        ctx: &mut PipelineExecutionContext<'_>,
        state: TState,
    ) -> Result<TResult, String>;
}
