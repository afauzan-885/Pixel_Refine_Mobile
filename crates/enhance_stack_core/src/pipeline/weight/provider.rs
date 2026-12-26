//! Single weight entry point for every denoising strategy.
//!
//! Mirror of Python `enhance_stack/core/pipeline/weight/provider.py`.

use crate::taichi_bridge::ComputeBuffer;

use super::config::WeightConfig;

/// Backend trait implemented by resident weight providers.
pub trait WeightProviderBackend: Send {
    fn begin_burst(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn weight_frame(&mut self, aligned: &ComputeBuffer) -> Result<ComputeBuffer, String>;

    fn close(&mut self) {}
}

/// One weight strategy, one resident backend, one normalized result type.
pub struct WeightProvider {
    pub route: String,
    pub config: WeightConfig,
    backend: Box<dyn WeightProviderBackend>,
    closed: bool,
    burst_started: bool,
}

impl WeightProvider {
    pub fn new(
        route: impl Into<String>,
        backend: Box<dyn WeightProviderBackend>,
        config: WeightConfig,
    ) -> Self {
        let route_str = route.into();
        Self {
            route: if route_str.is_empty() {
                "uniform".to_string()
            } else {
                route_str
            },
            config,
            backend,
            closed: false,
            burst_started: false,
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    fn check_open(&self) -> Result<(), String> {
        if self.closed {
            return Err(format!(
                "WeightProvider for route '{}' is already closed",
                self.route
            ));
        }
        Ok(())
    }

    /// Allocate per-run scratch exactly once; stateless routes no-op.
    pub fn begin_burst(&mut self) -> Result<(), String> {
        self.check_open()?;
        if self.burst_started {
            return Ok(());
        }
        self.backend.begin_burst()?;
        self.burst_started = true;
        Ok(())
    }

    /// Return the resident weight map for one aligned support frame.
    pub fn weight_frame(&mut self, aligned: &ComputeBuffer) -> Result<ComputeBuffer, String> {
        self.check_open()?;
        self.begin_burst()?;
        self.backend.weight_frame(aligned)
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

impl Drop for WeightProvider {
    fn drop(&mut self) {
        self.close();
    }
}
