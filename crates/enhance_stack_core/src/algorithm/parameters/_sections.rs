//! Read/write one named section of the shared algorithm settings JSON file.
//!
//! Ported 1:1 from Python `enhance_stack/core/algorithm/parameters/_sections.py`.

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Default settings filename mirroring desktop `Parameter_Stack_Enhance.json`.
pub const DEFAULT_SETTINGS_FILENAME: &str = "Parameter_Stack_Enhance.json";

/// Resolve the active settings file path from `PIXEL_REFINE_PARAMS_FILE`
/// environment variable, falling back to `./Parameter_Stack_Enhance.json`.
pub fn default_settings_path() -> PathBuf {
    if let Ok(path) = std::env::var("PIXEL_REFINE_PARAMS_FILE") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from(DEFAULT_SETTINGS_FILENAME)
}

/// Load a named JSON section from `path`, merging over `defaults`.
///
/// Missing file, parse error, or missing section returns a clone of `defaults`.
pub fn load_section<T>(path: &Path, section_name: &str, defaults: &T) -> T
where
    T: Serialize + DeserializeOwned + Clone,
{
    let content = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(_) => return defaults.clone(),
    };
    let root: Value = match serde_json::from_str(&content) {
        Ok(val) => val,
        Err(_) => return defaults.clone(),
    };
    let Some(section_obj) = root.get(section_name).and_then(Value::as_object) else {
        return defaults.clone();
    };
    let mut merged = match serde_json::to_value(defaults) {
        Ok(Value::Object(map)) => map,
        _ => return defaults.clone(),
    };
    for (k, v) in section_obj {
        merged.insert(k.clone(), v.clone());
    }
    serde_json::from_value(Value::Object(merged)).unwrap_or_else(|_| defaults.clone())
}

/// Save a named JSON section into `path`, preserving unrelated sections.
///
/// Uses atomic write (temp file + rename) when possible so concurrent readers
/// never observe a truncated JSON file.
pub fn save_section<T: Serialize>(path: &Path, section_name: &str, config: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create config dir '{}': {e}", parent.display()))?;
        }
    }

    let mut root_map: Map<String, Value> = fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let payload = serde_json::to_value(config)
        .map_err(|e| format!("failed to serialize section '{section_name}': {e}"))?;
    root_map.insert(section_name.to_string(), payload);

    let json = serde_json::to_string_pretty(&Value::Object(root_map))
        .map_err(|e| format!("failed to format JSON for '{section_name}': {e}"))?;

    let tmp_path = path.with_extension("json.tmp");
    fs::write(&tmp_path, json.as_bytes())
        .map_err(|e| format!("failed to write temp config '{}': {e}", tmp_path.display()))?;
    if path.exists() {
        // On Windows `rename` can fail if destination exists on older filesystems;
        // remove after temp write is complete or rename directly.
        if fs::rename(&tmp_path, path).is_err() {
            let _ = fs::remove_file(path);
            fs::rename(&tmp_path, path).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                format!("failed to replace config '{}': {e}", path.display())
            })?;
        }
    } else {
        fs::rename(&tmp_path, path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("failed to write config '{}': {e}", path.display())
        })?;
    }
    Ok(())
}
