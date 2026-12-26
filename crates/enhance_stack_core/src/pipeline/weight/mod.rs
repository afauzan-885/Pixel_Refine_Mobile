//! Weight trunk.
//!
//! Mirror of Python `enhance_stack/core/pipeline/weight/`.

pub mod config;
pub mod provider;

pub use config::WeightConfig;
pub use provider::{WeightProvider, WeightProviderBackend};
