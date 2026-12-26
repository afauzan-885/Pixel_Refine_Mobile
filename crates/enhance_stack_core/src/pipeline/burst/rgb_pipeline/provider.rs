//! RGB carrier provider for the shared resident lifecycle.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/rgb_pipeline/provider.py`.

use std::path::{Path, PathBuf};

use crate::taichi_bridge::ComputeBuffer;

use super::super::contracts::{CarrierKind, FrameMetadata, ProviderFrame, SourceMode};
use super::super::frames::{is_raw_path, load_frame_to_gpu};

/// Load already-RGB carriers and manage frame accumulation metadata.
pub struct RGBFrameProvider {
    pub image_paths: Vec<PathBuf>,
    pub source_mode: SourceMode,
    pub carrier_kind: CarrierKind,
}

impl RGBFrameProvider {
    pub fn new<P: AsRef<Path>>(paths: &[P]) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("RGBFrameProvider requires at least one source frame".to_string());
        }
        let image_paths: Vec<PathBuf> = paths.iter().map(|p| p.as_ref().to_path_buf()).collect();
        if let Some(raw) = image_paths.iter().find(|p| is_raw_path(p)) {
            return Err(format!(
                "RGBFrameProvider accepts already-RGB inputs only; RAW source rejected: {}",
                raw.display()
            ));
        }
        Ok(Self {
            image_paths,
            source_mode: SourceMode::Rgb,
            carrier_kind: CarrierKind::Rgb,
        })
    }

    pub fn metadata(&self, index: usize, shape: Vec<usize>) -> FrameMetadata {
        let source_id = self
            .image_paths
            .get(index)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        FrameMetadata::rgb(source_id, shape)
    }

    pub fn load_reference_gpu(&self) -> Result<ComputeBuffer, String> {
        load_frame_to_gpu(&self.image_paths[0])
    }

    pub fn load_reference(&self) -> Result<ProviderFrame, String> {
        let carrier = self.load_reference_gpu()?;
        let metadata = self.metadata(0, carrier.shape.clone());
        Ok(ProviderFrame {
            carrier,
            metadata,
            analysis_proxy: None,
        })
    }

    pub fn load_support(&self, index: usize) -> Result<ProviderFrame, String> {
        let path = self
            .image_paths
            .get(index)
            .ok_or_else(|| format!("Support frame index {index} out of bounds"))?;
        let carrier = load_frame_to_gpu(path)?;
        let metadata = self.metadata(index, carrier.shape.clone());
        Ok(ProviderFrame {
            carrier,
            metadata,
            analysis_proxy: None,
        })
    }

    pub fn source_path(&self, index: usize) -> Option<&Path> {
        self.image_paths.get(index).map(|p| p.as_path())
    }

    pub fn len(&self) -> usize {
        self.image_paths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.image_paths.is_empty()
    }
}
