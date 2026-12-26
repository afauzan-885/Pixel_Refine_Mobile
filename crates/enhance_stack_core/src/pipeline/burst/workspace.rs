//! Reusable buffer session / scratch workspace for the resident pipeline.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/workspace.py`.

use std::collections::HashMap;

use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Lightweight session owning reusable scratch buffers for one pipeline run.
pub struct PipelineBufferSession {
    buffers: HashMap<String, ComputeBuffer>,
    total_allocated_bytes: u64,
}

impl Default for PipelineBufferSession {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineBufferSession {
    pub fn new() -> Self {
        Self {
            buffers: HashMap::new(),
            total_allocated_bytes: 0,
        }
    }

    /// Acquire or reuse a tagged buffer with the given shape.
    pub fn acquire_tagged(
        &mut self,
        tag: &str,
        shape: &[usize],
        is_vector: bool,
        vector_dim: usize,
    ) -> &mut ComputeBuffer {
        let needs_alloc = match self.buffers.get(tag) {
            Some(buf) => {
                buf.shape.as_slice() != shape
                    || buf.is_vector != is_vector
                    || buf.vector_dim != vector_dim
            }
            None => true,
        };
        if needs_alloc {
            let buf = TaichiEngine::global().allocate(shape, is_vector, vector_dim);
            self.total_allocated_bytes += (buf.len() * std::mem::size_of::<f32>()) as u64;
            self.buffers.insert(tag.to_string(), buf);
        }
        self.buffers.get_mut(tag).expect("tagged buffer inserted")
    }

    /// Remove and destroy all cached scratch buffers.
    pub fn clear(&mut self) {
        for (_, mut buf) in self.buffers.drain() {
            buf.destroy();
        }
        self.total_allocated_bytes = 0;
    }

    pub fn live_bytes(&self) -> u64 {
        self.buffers
            .values()
            .map(|b| (b.len() * std::mem::size_of::<f32>()) as u64)
            .sum()
    }

    pub fn total_allocated_bytes(&self) -> u64 {
        self.total_allocated_bytes
    }

    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }
}

impl Drop for PipelineBufferSession {
    fn drop(&mut self) {
        self.clear();
    }
}
