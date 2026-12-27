//! Navigation, UI readiness progress, and Recent/Other project bucketing logic.
//!
//! Exact rules:
//! 1. App starts on [`MobileScreen::Loading`] with component-readiness progress (`0.0..=1.0`).
//! 2. Once ready, navigates to [`MobileScreen::ProjectHub`] (Batch Menu).
//! 3. If there are **0 batches**, the UI displays a large centered `+` button.
//!    Tapping it creates `"Batch 1"` and navigates directly to [`MobileScreen::Editor`].
//! 4. Tapping `Back` in [`MobileScreen::Editor`] updates `last_opened_secs` and returns
//!    to [`MobileScreen::ProjectHub`].
//! 5. Bucketing rule for `Recent Project` vs `Other Project`:
//!    - If total batches `<= 3` → **all** batches stay in `Recent Project`.
//!    - If total batches `> 3`  → batches opened within `stale_days` (3–5 days, default 3)
//!      appear in `Recent Project`; older ones move to `Other Project`.

use slint_framework_domain::{
    next_batch_name, AlgorithmCategory, DatabaseManager, ExecutionState, ViewerCoordinator,
};

use crate::settings_state::SettingsState;

pub const SECS_PER_DAY: u64 = 86_400;
pub const DEFAULT_STALE_DAYS: u64 = 3;
pub const LOADING_STAGE_SECS: f32 = 1.5;

/// Computes `(progress_0_to_1, status_label, is_done)` for the 4-stage component loader.
/// Each stage runs for [`LOADING_STAGE_SECS`] (1.5s), totaling 6.0s across Pages 2–5.
pub fn readiness_stage(elapsed_secs: f32) -> (f32, &'static str, bool) {
    let total = LOADING_STAGE_SECS * 4.0;
    let clamped = elapsed_secs.clamp(0.0, total);
    let progress = clamped / total;
    if elapsed_secs < LOADING_STAGE_SECS {
        (progress, "Loading Project Hub (Page 2)...", false)
    } else if elapsed_secs < LOADING_STAGE_SECS * 2.0 {
        (progress, "Loading Editor & Viewer (Page 3)...", false)
    } else if elapsed_secs < LOADING_STAGE_SECS * 3.0 {
        (progress, "Loading Export Queue (Page 4)...", false)
    } else if elapsed_secs < total {
        (progress, "Loading Edit Algorithm (Page 5)...", false)
    } else {
        (1.0, "Ready", true)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MobileScreen {
    Loading,
    ProjectHub,
    Editor,
    Export,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectEntry {
    pub id: i64,
    pub name: String,
    pub algo_badge: String,
    pub algo_summary: String,
    pub image_count: usize,
    pub selected: bool,
    pub export_status: String,
    pub last_opened_secs: u64,
}

/// Splits projects into `(recent, other)` using the 3-day staleness rule and `<= 3` total rule.
pub fn bucket_projects(
    projects: &[ProjectEntry],
    now_secs: u64,
    stale_days: u64,
) -> (Vec<ProjectEntry>, Vec<ProjectEntry>) {
    let mut sorted = projects.to_vec();
    sorted.sort_by(|a, b| {
        b.last_opened_secs
            .cmp(&a.last_opened_secs)
            .then_with(|| a.id.cmp(&b.id))
    });

    if sorted.len() <= 3 {
        return (sorted, Vec::new());
    }

    let stale_threshold_secs = stale_days.clamp(3, 5) * SECS_PER_DAY;
    let mut recent = Vec::new();
    let mut other = Vec::new();

    for entry in sorted {
        let age_secs = now_secs.saturating_sub(entry.last_opened_secs);
        if age_secs >= stale_threshold_secs {
            other.push(entry);
        } else {
            recent.push(entry);
        }
    }

    (recent, other)
}

pub struct MobileState {
    pub db: DatabaseManager,
    pub screen: MobileScreen,
    pub loading_progress: f32,
    pub loading_label: String,
    pub stale_days: u64,
    pub projects: Vec<ProjectEntry>,
    pub active_batch_id: Option<i64>,
    pub active_filename: String,
    pub denoising_label: String,
    pub alignment_label: String,
    pub active_bottom_tab: usize,
    pub execution: ExecutionState,
    pub viewer: ViewerCoordinator,
    pub settings: SettingsState,
    pub export_folder: String,
    pub export_queue_ids: Vec<i64>,
    pub export_marked_remove_ids: Vec<i64>,
    pub export_is_processing: bool,
    pub export_progress_percent: i32,
    pub export_status_text: String,
    pub export_eta_text: String,
}

impl MobileState {
    /// Open a persistent SQLite database on disk (survives app close & reboot;
    /// only cleared on uninstall or app data reset) and restore saved batches,
    /// image counts, and process modes (`MD`/`SD`/`MSR`/`HDR`).
    pub fn open_persistent(db_path: &std::path::Path, now_secs: u64) -> Self {
        let db = match DatabaseManager::open(db_path) {
            Ok(db) => db,
            Err(_) => return Self::open_in_memory(),
        };
        let mut projects = Vec::new();
        if let Ok(batches) = db.list_batches() {
            for b in batches {
                let mode = db
                    .get_batch_process_mode(b.id)
                    .unwrap_or_else(|_| "MD".to_string());
                projects.push(ProjectEntry {
                    id: b.id,
                    name: b.name,
                    algo_badge: mode,
                    algo_summary: String::new(),
                    image_count: b.image_count,
                    selected: false,
                    export_status: "Queued".to_string(),
                    last_opened_secs: now_secs,
                });
            }
        }
        Self {
            db,
            screen: MobileScreen::Loading,
            loading_progress: 0.0,
            loading_label: "Loading".to_string(),
            stale_days: DEFAULT_STALE_DAYS,
            projects,
            active_batch_id: None,
            active_filename: String::new(),
            denoising_label: "Average".to_string(),
            alignment_label: "No Alignment".to_string(),
            active_bottom_tab: 0,
            execution: ExecutionState::Idle,
            viewer: ViewerCoordinator::default(),
            settings: SettingsState::default(),
            export_folder: "/DCIM/PixelRefine/Export".to_string(),
            export_queue_ids: Vec::new(),
            export_marked_remove_ids: Vec::new(),
            export_is_processing: false,
            export_progress_percent: 0,
            export_status_text: "Ready to process".to_string(),
            export_eta_text: "--:--".to_string(),
        }
    }

    pub fn open_in_memory() -> Self {
        Self {
            db: DatabaseManager::open_in_memory().expect("in-memory SQLite failed"),
            screen: MobileScreen::Loading,
            loading_progress: 0.0,
            loading_label: "Loading".to_string(),
            stale_days: DEFAULT_STALE_DAYS,
            projects: Vec::new(),
            active_batch_id: None,
            active_filename: "IMG_001".to_string(),
            denoising_label: "Average".to_string(),
            alignment_label: "AKAZE".to_string(),
            active_bottom_tab: 0,
            execution: ExecutionState::Idle,
            viewer: ViewerCoordinator::default(),
            settings: SettingsState::default(),
            export_folder: "/DCIM/PixelRefine/Export".to_string(),
            export_queue_ids: Vec::new(),
            export_marked_remove_ids: Vec::new(),
            export_is_processing: false,
            export_progress_percent: 0,
            export_status_text: "Ready to process".to_string(),
            export_eta_text: "--:--".to_string(),
        }
    }

    /// Advances UI component readiness indicator during startup (`Loading` -> `ProjectHub`).
    pub fn advance_readiness(&mut self, progress: f32, label: impl Into<String>) {
        self.loading_progress = progress.clamp(0.0, 1.0);
        self.loading_label = label.into();
        if self.loading_progress >= 1.0 {
            self.screen = MobileScreen::ProjectHub;
        }
    }

    pub fn has_projects(&self) -> bool {
        !self.projects.is_empty()
    }

    /// Creates a new batch in SQLite and opens the Editor screen immediately.
    pub fn create_and_open_project(&mut self, now_secs: u64, algo_badge: &str) -> i64 {
        let existing_names: Vec<String> = self.projects.iter().map(|p| p.name.clone()).collect();
        let name = next_batch_name(&existing_names);
        let id = self.db.create_batch(&name).expect("failed to create batch");
        self.projects.push(ProjectEntry {
            id,
            name,
            algo_badge: algo_badge.to_string(),
            algo_summary: String::new(),
            image_count: 0,
            selected: false,
            export_status: "Waiting".to_string(),
            last_opened_secs: now_secs,
        });
        self.active_batch_id = Some(id);
        self.screen = MobileScreen::Editor;
        id
    }

    pub fn open_project(&mut self, batch_id: i64, now_secs: u64) -> bool {
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == batch_id) {
            p.last_opened_secs = now_secs;
            self.active_batch_id = Some(batch_id);
            self.screen = MobileScreen::Editor;
            return true;
        }
        false
    }

    pub fn toggle_project_selected(&mut self, batch_id: i64) {
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == batch_id) {
            p.selected = !p.selected;
        }
    }

    pub fn selected_count(&self) -> usize {
        self.projects.iter().filter(|p| p.selected).count()
    }

    pub fn clear_selection(&mut self) {
        for p in &mut self.projects {
            p.selected = false;
        }
    }

    /// Opens the Export (Batch Process) screen populated with currently selected batches.
    pub fn open_export_page(&mut self) {
        self.export_queue_ids = self
            .projects
            .iter()
            .filter(|p| p.selected)
            .map(|p| p.id)
            .collect();
        self.export_marked_remove_ids.clear();
        self.export_is_processing = false;
        for p in &mut self.projects {
            if self.export_queue_ids.contains(&p.id) {
                p.export_status = "Waiting".to_string();
            }
        }
        self.export_progress_percent = 0;
        self.export_status_text = if self.export_queue_ids.is_empty() {
            "Select batches first".to_string()
        } else {
            "Ready to process".to_string()
        };
        self.export_eta_text = "--:--".to_string();
        self.screen = MobileScreen::Export;
    }

    pub fn close_export_page(&mut self) {
        self.export_marked_remove_ids.clear();
        self.screen = MobileScreen::ProjectHub;
    }

    pub fn remove_from_export_queue(&mut self, batch_id: i64) {
        self.export_queue_ids.retain(|id| *id != batch_id);
        self.export_marked_remove_ids.retain(|id| *id != batch_id);
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == batch_id) {
            p.selected = false;
        }
    }

    pub fn toggle_export_mark_remove(&mut self, batch_id: i64) {
        if let Some(pos) = self.export_marked_remove_ids.iter().position(|id| *id == batch_id) {
            self.export_marked_remove_ids.remove(pos);
        } else if self.export_queue_ids.contains(&batch_id) {
            self.export_marked_remove_ids.push(batch_id);
        }
    }

    pub fn remove_marked_from_export_queue(&mut self) -> usize {
        let to_remove = std::mem::take(&mut self.export_marked_remove_ids);
        let count = to_remove.len();
        self.export_queue_ids.retain(|id| !to_remove.contains(id));
        for p in &mut self.projects {
            if to_remove.contains(&p.id) {
                p.selected = false;
            }
        }
        count
    }

    pub fn export_checked_count(&self) -> usize {
        self.export_queue_ids
            .iter()
            .filter(|id| self.projects.iter().any(|p| p.id == **id && p.selected))
            .count()
    }

    pub fn export_queue_projects(&self) -> Vec<&ProjectEntry> {
        self.export_queue_ids
            .iter()
            .filter_map(|id| self.projects.iter().find(|p| p.id == *id))
            .collect()
    }

    /// Cancels all running/queued batch exports at once.
    pub fn cancel_all_exports(&mut self) {
        for p in &mut self.projects {
            if self.export_queue_ids.contains(&p.id) && p.export_status != "Done" {
                p.export_status = "Waiting".to_string();
            }
        }
        self.export_is_processing = false;
        self.export_progress_percent = 0;
        self.export_status_text = "Cancelled".to_string();
        self.export_eta_text = "--:--".to_string();
        self.execution = ExecutionState::Completed { cancelled: true };
    }

    /// Applies bulk algorithm edits to export queue items within `from_idx..=to_idx` (1-indexed).
    pub fn apply_bulk_edit_algorithm(
        &mut self,
        from_idx: usize,
        to_idx: usize,
        alignment: Option<&str>,
        super_resolution: Option<&str>,
        denoising: Option<&str>,
    ) -> usize {
        let mut parts: Vec<&str> = Vec::new();
        if let Some(a) = alignment.filter(|v| !v.is_empty() && *v != "Unchanged") {
            parts.push(a);
        }
        if let Some(s) = super_resolution.filter(|v| !v.is_empty() && *v != "Unchanged") {
            parts.push(s);
        }
        if let Some(d) = denoising.filter(|v| !v.is_empty() && *v != "Unchanged") {
            parts.push(d);
        }
        if parts.is_empty() {
            return 0;
        }
        let summary = parts.join(", ");
        let badge = parts[0].to_string();

        let len = self.export_queue_ids.len();
        if len == 0 {
            return 0;
        }
        let start = from_idx.clamp(1, len) - 1;
        let end = to_idx.clamp(1, len).max(start + 1);
        let mut updated = 0;

        for bid in &self.export_queue_ids[start..end] {
            if let Some(p) = self.projects.iter_mut().find(|p| p.id == *bid) {
                p.algo_summary = summary.clone();
                p.algo_badge = badge.clone();
                updated += 1;
            }
        }
        updated
    }

    /// Deletes all checked batches from both memory and SQLite.
    pub fn delete_selected_projects(&mut self) -> usize {
        let ids: Vec<i64> = self
            .projects
            .iter()
            .filter(|p| p.selected)
            .map(|p| p.id)
            .collect();
        for id in &ids {
            let _ = self.db.delete_batch(*id);
        }
        self.projects.retain(|p| !ids.contains(&p.id));
        if let Some(active) = self.active_batch_id {
            if ids.contains(&active) {
                self.active_batch_id = self.projects.first().map(|p| p.id);
            }
        }
        ids.len()
    }

    /// Deletes a single batch (by ID) from both memory and SQLite.
    /// Returns `true` when a batch was actually removed.
    pub fn delete_batch(&mut self, batch_id: i64) -> bool {
        if !self.projects.iter().any(|p| p.id == batch_id) {
            return false;
        }
        let _ = self.db.delete_batch(batch_id);
        self.projects.retain(|p| p.id != batch_id);
        if self.active_batch_id == Some(batch_id) {
            self.active_batch_id = self.projects.first().map(|p| p.id);
        }
        true
    }

    /// Deletes several batches (de-duplicated) from both memory and SQLite.
    /// Returns the number of batches actually removed.
    pub fn delete_batches(&mut self, batch_ids: &[i64]) -> usize {
        let mut removed = 0;
        for id in batch_ids {
            if self.delete_batch(*id) {
                removed += 1;
            }
        }
        removed
    }

    /// Appends one image (by name) to a batch, mirroring the change into SQLite
    /// and keeping the in-memory image-count in sync. The first image added to
    /// an empty batch automatically becomes its reference image.
    /// Returns the inserted image name.
    pub fn add_images_to_batch(&mut self, batch_id: i64, names: &[String]) -> String {
        let name = names
            .iter()
            .find(|n| !n.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| "IMG_001".to_string());
        let is_first = self
            .db
            .get_batch_images(batch_id)
            .map(|rows| rows.is_empty())
            .unwrap_or(true);
        if let Ok(img_id) = self.db.add_image(&name, is_first) {
            let _ = self.db.attach_image_to_batch(batch_id, img_id, is_first);
        }
        if let Some(p) = self.projects.iter_mut().find(|p| p.id == batch_id) {
            p.image_count += 1;
        }
        if self.active_batch_id == Some(batch_id) && self.active_filename.trim().is_empty() {
            self.active_filename = name.clone();
        }
        name
    }

    pub fn back_to_hub(&mut self, now_secs: u64) {
        if let Some(active_id) = self.active_batch_id {
            if let Some(p) = self.projects.iter_mut().find(|p| p.id == active_id) {
                p.last_opened_secs = now_secs;
            }
        }
        self.screen = MobileScreen::ProjectHub;
    }

    /// Placeholder hook for starting the algorithm pipeline from the green `START` button.
    pub fn trigger_start_process(&mut self, _category: AlgorithmCategory) {
        if self.execution.is_busy() {
            self.execution = ExecutionState::Cancelling;
        } else {
            self.execution = ExecutionState::from_progress(87.0, "Removing Noise... || ready");
        }
    }

    pub fn active_project(&self) -> Option<&ProjectEntry> {
        let id = self.active_batch_id?;
        self.projects.iter().find(|p| p.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_transitions_to_hub_at_100_percent() {
        let mut s = MobileState::open_in_memory();
        assert_eq!(s.screen, MobileScreen::Loading);
        s.advance_readiness(0.5, "Loading UI...");
        assert_eq!(s.screen, MobileScreen::Loading);
        s.advance_readiness(1.0, "Ready");
        assert_eq!(s.screen, MobileScreen::ProjectHub);
    }

    #[test]
    fn empty_create_opens_editor_and_back_returns_to_recent() {
        let mut s = MobileState::open_in_memory();
        assert!(!s.has_projects());
        let id = s.create_and_open_project(1000, "FusionNet");
        assert_eq!(s.screen, MobileScreen::Editor);
        assert_eq!(s.active_project().unwrap().name, "Batch 1");

        s.back_to_hub(1200);
        assert_eq!(s.screen, MobileScreen::ProjectHub);
        assert_eq!(s.projects.iter().find(|p| p.id == id).unwrap().last_opened_secs, 1200);
    }

    #[test]
    fn bucketing_keeps_all_in_recent_when_three_or_fewer() {
        let now = 10 * SECS_PER_DAY;
        let items = vec![
            ProjectEntry {
                id: 1,
                name: "Batch 1".into(),
                algo_badge: "FusionNet".into(),
                algo_summary: String::new(),
                image_count: 5,
                selected: true,
                export_status: "Waiting".into(),
                last_opened_secs: now - 9 * SECS_PER_DAY, // very old, but total <= 3!
            },
            ProjectEntry {
                id: 2,
                name: "Batch 2".into(),
                algo_badge: "Similarity".into(),
                algo_summary: String::new(),
                image_count: 4,
                selected: false,
                export_status: "Waiting".into(),
                last_opened_secs: now - 8 * SECS_PER_DAY,
            },
            ProjectEntry {
                id: 3,
                name: "Batch 3".into(),
                algo_badge: "FusionNet".into(),
                algo_summary: String::new(),
                image_count: 7,
                selected: false,
                export_status: "Waiting".into(),
                last_opened_secs: now,
            },
        ];
        let (recent, other) = bucket_projects(&items, now, 3);
        assert_eq!(recent.len(), 3);
        assert!(other.is_empty());
    }

    #[test]
    fn bucketing_moves_stale_projects_to_other_when_more_than_three() {
        let now = 10 * SECS_PER_DAY;
        let items = vec![
            ProjectEntry {
                id: 1,
                name: "Batch 1".into(),
                algo_badge: "FusionNet".into(),
                algo_summary: String::new(),
                image_count: 19,
                selected: true,
                export_status: "Waiting".into(),
                last_opened_secs: now - 1 * SECS_PER_DAY,
            },
            ProjectEntry {
                id: 2,
                name: "Batch 2".into(),
                algo_badge: "Similarity".into(),
                algo_summary: String::new(),
                image_count: 8,
                selected: false,
                export_status: "Waiting".into(),
                last_opened_secs: now - 2 * SECS_PER_DAY,
            },
            ProjectEntry {
                id: 3,
                name: "Batch 3".into(),
                algo_badge: "FusionNet".into(),
                algo_summary: String::new(),
                image_count: 6,
                selected: true,
                export_status: "Waiting".into(),
                last_opened_secs: now - 4 * SECS_PER_DAY, // stale (>= 3 days)
            },
            ProjectEntry {
                id: 4,
                name: "Batch 4".into(),
                algo_badge: "FusionNet".into(),
                algo_summary: String::new(),
                image_count: 3,
                selected: false,
                export_status: "Waiting".into(),
                last_opened_secs: now - 6 * SECS_PER_DAY, // stale (>= 3 days)
            },
        ];
        let (recent, other) = bucket_projects(&items, now, 3);
        assert_eq!(recent.len(), 2);
        assert_eq!(other.len(), 2);
        assert_eq!(recent[0].name, "Batch 1");
        assert_eq!(other[0].name, "Batch 3");
    }

    #[test]
    fn export_page_queue_follows_selection_and_remove_updates_state() {
        let mut s = MobileState::open_in_memory();
        s.advance_readiness(1.0, "Ready");
        let b1 = s.create_and_open_project(100, "Average");
        let b2 = s.create_and_open_project(200, "Average");
        s.back_to_hub(300);

        s.toggle_project_selected(b1);
        s.toggle_project_selected(b2);
        s.open_export_page();
        assert_eq!(s.screen, MobileScreen::Export);
        assert_eq!(s.export_queue_ids, vec![b1, b2]);
        assert_eq!(s.export_checked_count(), 2);

        s.remove_from_export_queue(b1);
        assert_eq!(s.export_queue_ids, vec![b2]);
        assert!(!s.projects.iter().find(|p| p.id == b1).unwrap().selected);

        s.close_export_page();
        assert_eq!(s.screen, MobileScreen::ProjectHub);
    }

    #[test]
    fn bulk_edit_algorithm_and_cancel_all_update_queue() {
        let mut s = MobileState::open_in_memory();
        s.advance_readiness(1.0, "Ready");
        let b1 = s.create_and_open_project(100, "Average");
        let b2 = s.create_and_open_project(200, "Average");
        let b3 = s.create_and_open_project(300, "Average");
        s.back_to_hub(400);

        s.toggle_project_selected(b1);
        s.toggle_project_selected(b2);
        s.toggle_project_selected(b3);
        s.open_export_page();

        let updated = s.apply_bulk_edit_algorithm(
            1,
            2,
            Some("Lucas Kanade"),
            Some("Niskala"),
            Some("Unchanged"),
        );
        assert_eq!(updated, 2);
        assert_eq!(s.projects.iter().find(|p| p.id == b1).unwrap().algo_summary, "Lucas Kanade, Niskala");
        assert_eq!(s.projects.iter().find(|p| p.id == b2).unwrap().algo_summary, "Lucas Kanade, Niskala");
        assert!(s.projects.iter().find(|p| p.id == b3).unwrap().algo_summary.is_empty());

        s.export_is_processing = true;
        s.export_progress_percent = 50;
        s.cancel_all_exports();
        assert!(!s.export_is_processing);
        assert_eq!(s.export_progress_percent, 0);
        assert_eq!(s.export_status_text, "Cancelled");

        s.toggle_export_mark_remove(b1);
        s.toggle_export_mark_remove(b3);
        assert_eq!(s.export_marked_remove_ids.len(), 2);
        let removed = s.remove_marked_from_export_queue();
        assert_eq!(removed, 2);
        assert_eq!(s.export_queue_ids, vec![b2]);
        assert!(s.export_marked_remove_ids.is_empty());
    }

    #[test]
    fn delete_batch_and_delete_batches_remove_targets() {
        let mut s = MobileState::open_in_memory();
        s.advance_readiness(1.0, "Ready");
        let b1 = s.create_and_open_project(100, "Average");
        let b2 = s.create_and_open_project(200, "Average");
        let b3 = s.create_and_open_project(300, "Average");

        // Single delete of the active batch re-points active_batch_id.
        assert!(s.delete_batch(b3));
        assert!(!s.projects.iter().any(|p| p.id == b3));
        assert_eq!(s.active_batch_id, Some(b1));
        // Double delete is a safe no-op.
        assert!(!s.delete_batch(b3));

        // Multi delete removes only the given IDs and reports the count.
        assert_eq!(s.delete_batches(&[b1, b2, b2]), 2);
        assert!(s.projects.is_empty());
        assert_eq!(s.active_batch_id, None);
    }

    #[test]
    fn add_images_to_batch_syncs_db_and_counts() {
        let mut s = MobileState::open_in_memory();
        s.advance_readiness(1.0, "Ready");
        let id = s.create_and_open_project(100, "Average");

        let n1 = s.add_images_to_batch(id, &["IMG_001".to_string()]);
        let n2 = s.add_images_to_batch(id, &["IMG_002".to_string(), String::new()]);
        assert_eq!(n1, "IMG_001");
        assert_eq!(n2, "IMG_002");

        let rows = s.db.get_batch_images(id).unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows[0].is_reference, "first image becomes reference");
        assert_eq!(
            s.projects.iter().find(|p| p.id == id).unwrap().image_count,
            2
        );
        assert_eq!(s.active_filename, "IMG_001");

        // Unknown batch: DB insert is skipped, no panic, name still returned.
        let ghost = s.add_images_to_batch(999, &["IMG_009".to_string()]);
        assert_eq!(ghost, "IMG_009");
    }

    #[test]
    fn settings_field_defaults_and_updates() {
        let mut s = MobileState::open_in_memory();
        assert!(!s.settings.theme_dark);
        s.settings.theme_dark = true;
        s.settings.jpeg_quality = crate::settings_state::clamp_jpeg_quality(250);
        assert_eq!(s.settings.jpeg_quality, 100);
    }

    #[test]
    fn readiness_stage_progresses_across_four_pages() {
        let (p0, l0, d0) = readiness_stage(0.0);
        assert_eq!(p0, 0.0);
        assert!(l0.contains("Page 2"));
        assert!(!d0);

        let (p1, l1, d1) = readiness_stage(1.6);
        assert!(p1 > 0.25 && p1 < 0.5);
        assert!(l1.contains("Page 3"));
        assert!(!d1);

        let (_, l2, d2) = readiness_stage(3.1);
        assert!(l2.contains("Page 4"));
        assert!(!d2);

        let (_, l3, d3) = readiness_stage(4.6);
        assert!(l3.contains("Page 5"));
        assert!(!d3);

        let (p4, l4, d4) = readiness_stage(6.0);
        assert_eq!(p4, 1.0);
        assert_eq!(l4, "Ready");
        assert!(d4);
    }
}
