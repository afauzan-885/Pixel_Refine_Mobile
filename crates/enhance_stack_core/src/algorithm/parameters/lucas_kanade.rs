//! Lucas Kanade parameter schema and JSON config helpers.
//!
//! Ported 1:1 from Python `enhance_stack/core/algorithm/parameters/lucas_kanade.py`.

use super::_sections::{default_settings_path, load_section, save_section};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Section key inside `Parameter_Stack_Enhance.json`.
pub const SECTION_NAME: &str = "LucasKanade";

/// User-facing Lucas Kanade parameters matching Python `LUCAS_KANADE_DEFAULTS`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LucasKanadeConfig {
    pub mode: String,
    pub smooth: bool,
}

impl Default for LucasKanadeConfig {
    fn default() -> Self {
        Self {
            mode: LUCAS_KANADE_DEFAULTS.mode.to_string(),
            smooth: LUCAS_KANADE_DEFAULTS.smooth,
        }
    }
}

/// Static defaults descriptor matching Python `LUCAS_KANADE_DEFAULTS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LucasKanadeDefaults {
    pub mode: &'static str,
    pub smooth: bool,
}

pub const LUCAS_KANADE_DEFAULTS: LucasKanadeDefaults = LucasKanadeDefaults {
    mode: "fast",
    smooth: true,
};

/// Declarative parameter UI schema descriptor matching Python `PARAMETER_SCHEMA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterField {
    pub key: &'static str,
    pub label: &'static str,
    pub field_type: &'static str,
    pub options: &'static [&'static str],
    pub default_value: &'static str,
    pub value_type: &'static str,
    pub tooltip_key: &'static str,
}

pub const PARAMETER_SCHEMA: &[ParameterField] = &[
    ParameterField {
        key: "mode",
        label: "Preset",
        field_type: "dropdown",
        options: &["fast", "balance", "high"],
        default_value: "fast",
        value_type: "str",
        tooltip_key: "LUCAS_KANADE_GRID_STEP_TOOLTIP",
    },
    ParameterField {
        key: "smooth",
        label: "Smooth Blending",
        field_type: "checkbox",
        options: &[],
        default_value: "true",
        value_type: "bool",
        tooltip_key: "",
    },
];

/// Load Lucas Kanade config from the default settings JSON path.
pub fn load_lucas_kanade_config() -> LucasKanadeConfig {
    load_lucas_kanade_config_from(&default_settings_path())
}

/// Load Lucas Kanade config from an explicit JSON settings path.
pub fn load_lucas_kanade_config_from(path: &Path) -> LucasKanadeConfig {
    load_section(path, SECTION_NAME, &LucasKanadeConfig::default())
}

/// Save Lucas Kanade config to the default settings JSON path.
pub fn save_lucas_kanade_config(config: &LucasKanadeConfig) -> Result<(), String> {
    save_lucas_kanade_config_to(&default_settings_path(), config)
}

/// Save Lucas Kanade config to an explicit JSON settings path.
pub fn save_lucas_kanade_config_to(path: &Path, config: &LucasKanadeConfig) -> Result<(), String> {
    save_section(path, SECTION_NAME, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn defaults_and_schema_match_python() {
        let cfg = LucasKanadeConfig::default();
        assert_eq!(cfg.mode, "fast");
        assert!(cfg.smooth);
        assert_eq!(LUCAS_KANADE_DEFAULTS.mode, "fast");
        assert!(LUCAS_KANADE_DEFAULTS.smooth);

        assert_eq!(PARAMETER_SCHEMA.len(), 2);
        assert_eq!(PARAMETER_SCHEMA[0].key, "mode");
        assert_eq!(PARAMETER_SCHEMA[0].options, &["fast", "balance", "high"]);
        assert_eq!(PARAMETER_SCHEMA[1].key, "smooth");
        assert_eq!(PARAMETER_SCHEMA[1].field_type, "checkbox");
    }

    #[test]
    fn json_roundtrip_preserves_other_sections() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("pr_lk_cfg_test_{nonce}"));
        let path = dir.join("Parameter_Stack_Enhance.json");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&path, r#"{"OtherAlgo": {"strength": 42}}"#).unwrap();

        let cfg = LucasKanadeConfig {
            mode: "high".to_string(),
            smooth: false,
        };
        save_lucas_kanade_config_to(&path, &cfg).unwrap();

        let loaded = load_lucas_kanade_config_from(&path);
        assert_eq!(loaded, cfg);

        let raw: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["OtherAlgo"]["strength"], 42);
        assert_eq!(raw["LucasKanade"]["mode"], "high");
        assert_eq!(raw["LucasKanade"]["smooth"], false);

        let _ = fs::remove_dir_all(&dir);
    }
}
