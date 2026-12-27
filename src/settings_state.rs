//! Settings state & validation rules for the mobile Settings screen.
//!
//! Ported from the desktop settings/parameter panels:
//! - `workspace_display_panel.py` (theme / grid display toggles, defaults)
//! - `batch_page_v2/parameter_denoising/MFDenoiser_parameter_settings.py`
//!   (slider 1..=100 clamp semantics, ON/OFF toggle rows, algorithm dropdowns)
//!
//! Pure Rust only: no Slint types, no SQL, no business pipeline logic.

/// Desktop display default: dark theme off (`theme_dark: false`).
pub const DEFAULT_THEME_DARK: bool = false;
/// Desktop display default: grid overlay hidden (`show_grid: false`).
pub const DEFAULT_SHOW_GRID: bool = false;
/// Desktop default JPEG quality (`ImagePreviewHandler.jpeg_quality = 95`).
pub const DEFAULT_JPEG_QUALITY: u8 = 95;
/// Desktop default max parallel export workers (reasonable mobile default; 1..=16).
pub const DEFAULT_MAX_EXPORT_WORKERS: usize = 4;
/// Shared staleness rule (matches `project_state::DEFAULT_STALE_DAYS`).
pub const DEFAULT_STALE_DAYS: u64 = 3;
/// Default bounded raw-bytes RAM queue depth (`1..=4`).
pub const DEFAULT_RAM_QUEUE: usize = 2;
/// Default bounded in-processing frame queue depth (`1..=4`).
pub const DEFAULT_IN_PROCESSING_QUEUE: usize = 2;
/// Desktop default denoising algorithm label.
pub const DEFAULT_DENOISING: &str = "Average";
/// Desktop default alignment algorithm label (matches mobile runtime default).
pub const DEFAULT_ALIGNMENT: &str = "No Alignment";

/// All user-configurable settings shown on the mobile Settings screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsState {
    pub theme_dark: bool,
    pub show_grid: bool,
    pub jpeg_quality: u8,
    pub max_export_workers: usize,
    pub ram_queue: usize,
    pub in_processing_queue: usize,
    pub stale_days: u64,
    pub default_denoising: String,
    pub default_alignment: String,
}

impl Default for SettingsState {
    fn default() -> Self {
        Self {
            theme_dark: DEFAULT_THEME_DARK,
            show_grid: DEFAULT_SHOW_GRID,
            jpeg_quality: DEFAULT_JPEG_QUALITY,
            max_export_workers: DEFAULT_MAX_EXPORT_WORKERS,
            ram_queue: DEFAULT_RAM_QUEUE,
            in_processing_queue: DEFAULT_IN_PROCESSING_QUEUE,
            stale_days: DEFAULT_STALE_DAYS,
            default_denoising: DEFAULT_DENOISING.to_string(),
            default_alignment: DEFAULT_ALIGNMENT.to_string(),
        }
    }
}

/// Clamps a JPEG quality value into `1..=100` (desktop uses `max(0, min(100, q))`;
/// mobile uses 1 as the lower bound so quality 0 can never be committed).
pub fn clamp_jpeg_quality(q: u8) -> u8 {
    q.clamp(1, 100)
}

/// Clamps a parallel export worker count into `1..=16`.
pub fn clamp_workers(n: usize) -> usize {
    n.clamp(1, 16)
}

/// Clamps bounded streaming queue depth (`RAM Queue` / `In-Processing Queue`) into `1..=4`.
pub fn clamp_queue_depth(n: usize) -> usize {
    n.clamp(1, 4)
}

/// Clamps the Recent/Other project staleness threshold into `3..=5` days
/// (same rule as `bucket_projects` in `project_state.rs`).
pub fn validate_stale_days(d: u64) -> u64 {
    d.clamp(3, 5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_desktop() {
        let s = SettingsState::default();
        assert!(!s.theme_dark);
        assert!(!s.show_grid);
        assert_eq!(s.jpeg_quality, 95);
        assert_eq!(s.max_export_workers, 4);
        assert_eq!(s.stale_days, 3);
        assert_eq!(s.default_denoising, "Average");
        assert_eq!(s.default_alignment, "No Alignment");
    }

    #[test]
    fn jpeg_quality_clamped_into_1_to_100() {
        assert_eq!(clamp_jpeg_quality(0), 1);
        assert_eq!(clamp_jpeg_quality(1), 1);
        assert_eq!(clamp_jpeg_quality(95), 95);
        assert_eq!(clamp_jpeg_quality(100), 100);
        assert_eq!(clamp_jpeg_quality(255), 100);
    }

    #[test]
    fn workers_clamped_into_1_to_16() {
        assert_eq!(clamp_workers(0), 1);
        assert_eq!(clamp_workers(1), 1);
        assert_eq!(clamp_workers(4), 4);
        assert_eq!(clamp_workers(16), 16);
        assert_eq!(clamp_workers(usize::MAX), 16);
    }

    #[test]
    fn stale_days_clamped_into_3_to_5() {
        assert_eq!(validate_stale_days(0), 3);
        assert_eq!(validate_stale_days(2), 3);
        assert_eq!(validate_stale_days(3), 3);
        assert_eq!(validate_stale_days(4), 4);
        assert_eq!(validate_stale_days(5), 5);
        assert_eq!(validate_stale_days(30), 5);
        assert_eq!(validate_stale_days(u64::MAX), 5);
    }

    #[test]
    fn settings_state_is_clonable_and_comparable() {
        let s = SettingsState::default();
        let mut c = s.clone();
        assert_eq!(s, c);
        c.theme_dark = true;
        assert_ne!(s, c);
    }
}
