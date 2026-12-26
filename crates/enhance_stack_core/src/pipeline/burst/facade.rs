//! Late-bound namespace facade mirroring Python `enhance_stack/core/pipeline/burst/facade.py`.
//!
//! In Rust, cross-module wiring is resolved statically at compile time via
//! `resident_pipeline`; this module exposes metadata and a compatibility marker.

pub const FACADE_MODULE_NAME: &str = "enhance_stack_core::pipeline::burst::resident_pipeline";

/// Return the canonical resident facade module identifier.
pub fn api_name() -> &'static str {
    FACADE_MODULE_NAME
}
