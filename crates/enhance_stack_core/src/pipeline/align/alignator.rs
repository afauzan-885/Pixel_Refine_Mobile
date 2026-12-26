//! Single alignment entry point for every algorithm family.
//!
//! Mirror of Python `enhance_stack/core/pipeline/align/alignator.py`.
//! Exposes the four verbs (`align`, `align_pair`, `measure`, `align_measured`)
//! plus `close`.

use crate::taichi_bridge::ComputeBuffer;

use super::config::AlignConfig;
use super::transform::Transform;

/// Backend trait implemented by resident aligners consumed by [`Alignator`].
pub trait AlignatorBackend: Send {
    /// Align `frame` onto the reference. Optionally returns a transform when
    /// `return_transform` is true.
    fn align_frame_buffer(
        &mut self,
        frame: &ComputeBuffer,
        analysis: Option<&ComputeBuffer>,
        secondary: Option<&ComputeBuffer>,
        return_transform: bool,
    ) -> Result<(ComputeBuffer, Option<ComputeBuffer>, Option<Transform>), String>;

    /// Release resident backend buffers (idempotent).
    fn close(&mut self) {}
}

/// One alignment plan, one resident backend, one normalized result type.
pub struct Alignator {
    pub plan: String,
    pub route: String,
    pub config: AlignConfig,
    backend: Box<dyn AlignatorBackend>,
    closed: bool,
}

impl Alignator {
    pub fn new(
        plan: impl Into<String>,
        route: impl Into<String>,
        backend: Box<dyn AlignatorBackend>,
        config: AlignConfig,
    ) -> Self {
        let plan_str = plan.into();
        let route_str = route.into();
        Self {
            plan: if plan_str.is_empty() {
                "none".to_string()
            } else {
                plan_str
            },
            route: if route_str.is_empty() {
                "none".to_string()
            } else {
                route_str
            },
            config,
            backend,
            closed: false,
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    fn check_open(&self) -> Result<(), String> {
        if self.closed {
            return Err(format!("Alignator for plan '{}' is already closed", self.plan));
        }
        Ok(())
    }

    /// Warp one frame onto the reference; return the warped frame.
    pub fn align(
        &mut self,
        frame: &ComputeBuffer,
        analysis: Option<&ComputeBuffer>,
    ) -> Result<ComputeBuffer, String> {
        self.check_open()?;
        if self.route == "none" {
            return Ok(frame.clone());
        }
        let (warped, _, _) = self
            .backend
            .align_frame_buffer(frame, analysis, None, false)?;
        Ok(warped)
    }

    /// Warp a primary and secondary frame together in one pass.
    pub fn align_pair(
        &mut self,
        primary: &ComputeBuffer,
        secondary: &ComputeBuffer,
        analysis: Option<&ComputeBuffer>,
    ) -> Result<(ComputeBuffer, ComputeBuffer), String> {
        self.check_open()?;
        if self.route == "none" {
            return Ok((primary.clone(), secondary.clone()));
        }
        let (warped_primary, warped_secondary, _) = self
            .backend
            .align_frame_buffer(primary, analysis, Some(secondary), false)?;
        let sec = warped_secondary.unwrap_or_else(|| secondary.clone());
        Ok((warped_primary, sec))
    }

    /// Return the alignment transform alone; discard the warped frame.
    pub fn measure(
        &mut self,
        frame: &ComputeBuffer,
        analysis: Option<&ComputeBuffer>,
    ) -> Result<Transform, String> {
        self.check_open()?;
        if self.route == "none" {
            return Ok(Transform::identity(None));
        }
        let (_, _, transform) = self
            .backend
            .align_frame_buffer(frame, analysis, None, true)?;
        transform.ok_or_else(|| {
            format!(
                "aligner route '{}' produced no transform to report",
                self.route
            )
        })
    }

    /// Warp one frame and return `(warped, Option<Transform>)`.
    pub fn align_measured(
        &mut self,
        frame: &ComputeBuffer,
        analysis: Option<&ComputeBuffer>,
    ) -> Result<(ComputeBuffer, Option<Transform>), String> {
        self.check_open()?;
        if self.route == "none" {
            return Ok((frame.clone(), None));
        }
        let (warped, _, transform) = self
            .backend
            .align_frame_buffer(frame, analysis, None, true)?;
        Ok((warped, transform))
    }

    /// Release the backend's resident buffers exactly once.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        self.backend.close();
    }
}

impl Drop for Alignator {
    fn drop(&mut self) {
        self.close();
    }
}
