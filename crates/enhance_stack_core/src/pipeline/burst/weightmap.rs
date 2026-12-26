//! Weight map helpers for the resident pipeline (uniform weights for Average).
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/weightmap.py` and
//! `enhance_stack/core/pipeline/burst/weights/uniform.py`.

use crate::taichi_bridge::{ComputeBuffer, TaichiEngine};

/// Allocate a uniform scalar weight map filled with `1.0` of shape `[height, width]`.
pub fn make_uniform_weight_map(height: usize, width: usize) -> Result<ComputeBuffer, String> {
    if height == 0 || width == 0 {
        return Err(format!("weight_shape must be positive, got ({height}, {width})"));
    }
    let data = vec![1.0_f32; height * width];
    Ok(TaichiEngine::global().upload(&[height, width], &data, false, 1))
}

/// Resident uniform weight provider backing the `Average` denoising strategy.
pub struct UniformWeightProvider {
    pub work_shape: (usize, usize),
    weight_buf: Option<ComputeBuffer>,
    closed: bool,
}

impl UniformWeightProvider {
    pub fn new(height: usize, width: usize) -> Result<Self, String> {
        if height == 0 || width == 0 {
            return Err(format!("work_shape must be positive, got ({height}, {width})"));
        }
        Ok(Self {
            work_shape: (height, width),
            weight_buf: None,
            closed: false,
        })
    }

    pub fn begin_burst(&mut self) -> Result<(), String> {
        if self.closed {
            return Err("UniformWeightProvider is already closed".to_string());
        }
        if self.weight_buf.is_none() {
            self.weight_buf = Some(make_uniform_weight_map(self.work_shape.0, self.work_shape.1)?);
        }
        Ok(())
    }

    pub fn weight_frame(&mut self) -> Result<&ComputeBuffer, String> {
        self.begin_burst()?;
        self.weight_buf
            .as_ref()
            .ok_or_else(|| "Uniform weight buffer unavailable".to_string())
    }

    pub fn close(&mut self) {
        if let Some(mut buf) = self.weight_buf.take() {
            buf.destroy();
        }
        self.closed = true;
    }
}

impl Drop for UniformWeightProvider {
    fn drop(&mut self) {
        self.close();
    }
}
