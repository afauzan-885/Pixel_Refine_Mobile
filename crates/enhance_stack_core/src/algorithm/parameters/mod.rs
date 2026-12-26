//! Algorithm parameter schemas and JSON persistence helpers.

pub mod _sections;
pub mod lucas_kanade;

pub use lucas_kanade::{
    load_lucas_kanade_config, load_lucas_kanade_config_from, save_lucas_kanade_config,
    save_lucas_kanade_config_to, LucasKanadeConfig, ParameterField, LUCAS_KANADE_DEFAULTS,
    PARAMETER_SCHEMA,
};
