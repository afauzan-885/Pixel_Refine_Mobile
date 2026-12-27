//! Uniform weight backend (Average denoising strategy).
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/weights/uniform.py`.
//! Holds a single resident work-resolution buffer contract reused across frames.

/// Metadata handle for a reusable uniform weight slot (no per-frame upload).
#[derive(Debug, Clone)]
pub struct UniformWeightProvider {
    pub work_shape: (usize, usize),
}

impl UniformWeightProvider {
    pub fn new(work_shape: (usize, usize)) -> Result<Self, String> {
        if work_shape.0 == 0 || work_shape.1 == 0 {
            return Err(format!("work_shape must be positive, got {work_shape:?}"));
        }
        Ok(Self { work_shape })
    }

    pub fn name(&self) -> &'static str {
        "uniform"
    }
}
