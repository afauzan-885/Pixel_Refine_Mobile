//! Algorithm identities, aliases and process availability shared by UI and runtime.
//!
//! Ported 1:1 from Python `enhance_stack/core/algorithm/catalog.py`.
//! Scoped to the active mobile stack:
//! - `alignment`: `none` ("No Alignment"), `lucas_kanade` ("Lucas Kanade")
//! - `denoising`: `none` ("No Denoising"), `average` ("Average")

/// Ordered algorithm categories matching desktop `catalog.CATEGORIES`.
pub const CATEGORIES: &[&str] = &["alignment", "denoising", "super_resolution", "hdr"];

const PUBLIC_CONTEXTS: &[&str] = &["batch", "bulk_edit", "standalone"];
const RESIDENT_CONTEXTS: &[&str] = &["batch", "bulk_edit", "standalone", "resident"];

/// Metadata linking an algorithm to its parameter schema and config section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterBinding {
    pub module: &'static str,
    pub stem: &'static str,
    pub schema: &'static str,
}

/// Static specification for one algorithm entry in the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlgorithmSpec {
    pub category: &'static str,
    pub key: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub aliases: &'static [&'static str],
    pub runtime_name: &'static str,
    pub contexts: &'static [&'static str],
    pub resident_route: &'static str,
    pub parameter_keys: &'static [&'static str],
    pub parameters: Option<ParameterBinding>,
    pub owns_alignment: bool,
    pub weight_source: &'static str,
    pub disabled: bool,
    pub processes: &'static [&'static str],
    pub output_suffix: Option<&'static str>,
}

impl AlgorithmSpec {
    /// Returns `runtime_name` if non-empty, otherwise `name`.
    pub fn implementation_name(&self) -> &'static str {
        if self.runtime_name.is_empty() {
            self.name
        } else {
            self.runtime_name
        }
    }

    /// True when this algorithm ships its own parameter schema.
    pub fn has_parameter_panel(&self) -> bool {
        self.parameters.is_some()
    }

    /// Output filename suffix, if the algorithm produces a named stack result.
    pub fn result_suffix(&self) -> Option<&'static str> {
        self.output_suffix
    }

    /// Check whether this algorithm is available in the given context / process.
    pub fn available_in(&self, context: Option<&str>, process: Option<&str>) -> bool {
        let context_ok = match context {
            None => true,
            Some(ctx) => self.contexts.contains(&ctx),
        };
        let process_ok = match process {
            None => true,
            Some(proc_name) => self.processes.is_empty() || self.processes.contains(&proc_name),
        };
        context_ok && process_ok
    }
}

/// Active mobile algorithm catalog entries (1:1 metadata with Python `catalog.py`).
pub const SPECS: &[AlgorithmSpec] = &[
    AlgorithmSpec {
        category: "alignment",
        key: "none",
        name: "No Alignment",
        description: "Skip alignment.",
        aliases: &["None", "off"],
        runtime_name: "",
        contexts: RESIDENT_CONTEXTS,
        resident_route: "none",
        parameter_keys: &[],
        parameters: None,
        owns_alignment: false,
        weight_source: "",
        disabled: true,
        processes: &[],
        output_suffix: None,
    },
    AlgorithmSpec {
        category: "alignment",
        key: "lucas_kanade",
        name: "Lucas Kanade",
        description: "Native Lucas-Kanade optical flow alignment.",
        aliases: &[
            "Lucas Kanade GPU",
            "Lucas Kanade GPU Optical Flow",
            "Lucas Kanade CPU",
            "LK",
        ],
        runtime_name: "Lucas Kanade Optical Flow",
        contexts: RESIDENT_CONTEXTS,
        resident_route: "lucas_kanade",
        parameter_keys: &["lucas_kanade_params"],
        parameters: Some(ParameterBinding {
            module: "algorithm.parameters.lucas_kanade",
            stem: "lucas_kanade",
            schema: "PARAMETER_SCHEMA",
        }),
        owns_alignment: false,
        weight_source: "",
        disabled: false,
        processes: &[],
        output_suffix: None,
    },
    AlgorithmSpec {
        category: "denoising",
        key: "none",
        name: "No Denoising",
        description: "Return the reference frame unchanged.",
        aliases: &["None"],
        runtime_name: "",
        contexts: PUBLIC_CONTEXTS,
        resident_route: "",
        parameter_keys: &[],
        parameters: None,
        owns_alignment: false,
        weight_source: "",
        disabled: true,
        processes: &[],
        output_suffix: None,
    },
    AlgorithmSpec {
        category: "denoising",
        key: "average",
        name: "Average",
        description: "Average all aligned frames.",
        aliases: &["Average Denoising"],
        runtime_name: "",
        contexts: PUBLIC_CONTEXTS,
        resident_route: "",
        parameter_keys: &[],
        parameters: None,
        owns_alignment: true,
        weight_source: "uniform",
        disabled: false,
        processes: &[],
        output_suffix: Some("average"),
    },
    AlgorithmSpec {
        category: "denoising",
        key: "spatial_fusion",
        name: "Spatial Fusion",
        description: "Ghost-reduced spatial similarity fusion (TCM).",
        aliases: &["SpatialFusion", "Spatial", "Similarity"],
        runtime_name: "",
        contexts: PUBLIC_CONTEXTS,
        resident_route: "spatial_fusion",
        parameter_keys: &[],
        parameters: None,
        owns_alignment: true,
        weight_source: "similarity",
        disabled: false,
        processes: &[],
        output_suffix: Some("spatial_fusion"),
    },
];

fn token(value: &str) -> String {
    value.trim().to_lowercase()
}

fn spec_matches(spec: &AlgorithmSpec, normalized_query: &str) -> bool {
    if token(spec.key) == normalized_query
        || token(spec.name) == normalized_query
        || token(spec.implementation_name()) == normalized_query
    {
        return true;
    }
    spec.aliases.iter().any(|alias| token(alias) == normalized_query)
}

/// Resolve a stable key, display name, implementation name, or old alias.
pub fn get_spec(category: &str, name: &str) -> Result<&'static AlgorithmSpec, String> {
    get_spec_for(category, name, None, None)
}

/// Resolve a spec with optional context and process availability checks.
pub fn get_spec_for(
    category: &str,
    name: &str,
    context: Option<&str>,
    process: Option<&str>,
) -> Result<&'static AlgorithmSpec, String> {
    let q = token(name);
    let cat = token(category);
    let found = SPECS
        .iter()
        .find(|spec| token(spec.category) == cat && spec_matches(spec, &q))
        .ok_or_else(|| format!("Unknown {category} algorithm '{name}'"))?;

    if !found.available_in(context, process) {
        return Err(format!(
            "{category} algorithm '{}' is unavailable for '{:?}' / '{:?}'",
            found.name, context, process
        ));
    }
    Ok(found)
}

/// Normalize known aliases to canonical display name; preserve unknown values.
pub fn normalize_name(category: &str, name: &str, default: Option<&str>) -> String {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return default.unwrap_or("").to_string();
    }
    match get_spec(category, trimmed) {
        Ok(spec) => spec.name.to_string(),
        Err(_) => trimmed.to_string(),
    }
}

/// Return all matching specs in a category.
pub fn get_specs(
    category: &str,
    context: Option<&str>,
    process: Option<&str>,
    include_disabled: bool,
) -> Vec<&'static AlgorithmSpec> {
    let cat = token(category);
    SPECS
        .iter()
        .filter(|spec| {
            token(spec.category) == cat
                && spec.available_in(context, process)
                && (include_disabled || !spec.disabled)
        })
        .collect()
}

/// Return `(name, description)` option pairs for UI dropdowns.
pub fn get_options(
    category: &str,
    context: Option<&str>,
    process: Option<&str>,
    include_disabled: bool,
) -> Vec<(&'static str, &'static str)> {
    let resolved_ctx = context.or(Some("batch"));
    get_specs(category, resolved_ctx, process, include_disabled)
        .into_iter()
        .map(|spec| (spec.name, spec.description))
        .collect()
}

/// Return display names for UI dropdowns.
pub fn get_names(
    category: &str,
    context: Option<&str>,
    process: Option<&str>,
    include_disabled: bool,
) -> Vec<&'static str> {
    get_options(category, context, process, include_disabled)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// Does `name` ship its own parameter panel?
pub fn has_panel(category: &str, name: &str) -> bool {
    get_spec(category, name)
        .map(|spec| spec.has_parameter_panel())
        .unwrap_or(false)
}

/// Output suffix for `name`, or `None` when it produces no named stack result.
pub fn result_suffix(category: &str, name: &str) -> Option<&'static str> {
    get_spec(category, name).ok().and_then(|spec| spec.result_suffix())
}

/// Order stages and let internal pipelines own their alignment pass.
pub fn plan_stages(
    alignment: Option<&str>,
    denoising: Option<&str>,
) -> Result<Vec<&'static AlgorithmSpec>, String> {
    let align_spec = get_spec("alignment", alignment.unwrap_or("none"))?;
    let denoise_spec = get_spec("denoising", denoising.unwrap_or("none"))?;
    let mut stages = Vec::new();
    if denoise_spec.owns_alignment {
        if !denoise_spec.disabled {
            stages.push(denoise_spec);
        }
    } else {
        if !align_spec.disabled {
            stages.push(align_spec);
        }
        if !denoise_spec.disabled {
            stages.push(denoise_spec);
        }
    }
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_alignment_and_denoising_specs() {
        let none_align = get_spec("alignment", "none").unwrap();
        assert_eq!(none_align.name, "No Alignment");
        assert!(none_align.disabled);
        assert!(!none_align.has_parameter_panel());

        let lk = get_spec("alignment", "LK").unwrap();
        assert_eq!(lk.key, "lucas_kanade");
        assert_eq!(lk.name, "Lucas Kanade");
        assert_eq!(lk.implementation_name(), "Lucas Kanade Optical Flow");
        assert!(lk.has_parameter_panel());
        assert_eq!(lk.resident_route, "lucas_kanade");

        let lk_gpu = get_spec("alignment", "Lucas Kanade GPU").unwrap();
        assert_eq!(lk_gpu.key, "lucas_kanade");

        let avg = get_spec("denoising", "average").unwrap();
        assert_eq!(avg.name, "Average");
        assert!(avg.owns_alignment);
        assert_eq!(avg.weight_source, "uniform");
        assert_eq!(avg.result_suffix(), Some("average"));
        assert!(!avg.has_parameter_panel());

        assert!(get_spec("alignment", "does_not_exist").is_err());
    }

    #[test]
    fn options_and_helpers_work() {
        let align_opts = get_options("alignment", None, None, true);
        assert_eq!(align_opts.len(), 2);
        assert_eq!(align_opts[0].0, "No Alignment");
        assert_eq!(align_opts[1].0, "Lucas Kanade");

        let align_enabled = get_names("alignment", Some("resident"), None, false);
        assert_eq!(align_enabled, vec!["Lucas Kanade"]);

        let denoise_opts = get_options("denoising", None, None, true);
        assert_eq!(denoise_opts.len(), 3);
        assert_eq!(denoise_opts[0].0, "No Denoising");
        assert_eq!(denoise_opts[1].0, "Average");
        assert_eq!(denoise_opts[2].0, "Spatial Fusion");

        assert!(has_panel("alignment", "lucas_kanade"));
        assert!(!has_panel("denoising", "average"));
        assert!(!has_panel("denoising", "unknown"));
        assert_eq!(result_suffix("denoising", "Average"), Some("average"));
        assert_eq!(result_suffix("denoising", "Spatial Fusion"), Some("spatial_fusion"));
        assert_eq!(result_suffix("alignment", "Lucas Kanade"), None);
        assert_eq!(normalize_name("alignment", "lk", None), "Lucas Kanade");

        let planned = plan_stages(Some("lucas_kanade"), Some("average")).unwrap();
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].key, "average");
    }
}
