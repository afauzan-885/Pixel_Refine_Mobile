//! Trunk layer: device, decode, geometry, alignment, memory, reporting.
//!
//! Mirror of Python `enhance_stack/core/pipeline/`.
//! Dependency direction is `algorithm -> pipeline -> engines`; anything that
//! needs to know which algorithm is running passes it in as data.

pub mod align;
pub mod burst;
pub mod device;
pub mod runtime;
pub mod weight;
