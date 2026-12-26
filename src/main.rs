use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use enhance_stack_core::algorithm::catalog::get_options;
use image::RgbaImage;
use pixel_refine_mobile::{
    bucket_projects, generate_synthetic_textured_frames, readiness_stage,
    run_average_frames_with_cancel, run_average_paths_with_cancel, MobileScreen, MobileState,
    ProjectEntry, SECS_PER_DAY,
};
use slint::platform::software_renderer::{MinimalSoftwareWindow, PremultipliedRgbaColor, RepaintBufferType};
use slint::platform::Platform;
use slint::{Image, ModelRc, SharedPixelBuffer, Timer, TimerMode, VecModel, Weak};
use slint_framework_domain::ExecutionState;

slint::include_modules!();

struct UiRuntimeCtx {
    ui: Weak<PixelRefineMobileApp>,
    state: Rc<RefCell<MobileState>>,
    images: Rc<RefCell<HashMap<i64, Vec<String>>>>,
    now_secs: u64,
    active_job_id: u64,
}

thread_local! {
    static UI_CTX: RefCell<Option<UiRuntimeCtx>> = const { RefCell::new(None) };
}

fn with_ui_ctx<F: FnOnce(&mut UiRuntimeCtx)>(f: F) {
    UI_CTX.with(|cell| {
        if let Some(ctx) = cell.borrow_mut().as_mut() {
            f(ctx);
        }
    });
}

fn next_job_id() -> u64 {
    let mut id = 0;
    with_ui_ctx(|ctx| {
        ctx.active_job_id += 1;
        id = ctx.active_job_id;
    });
    id
}

fn format_eta(elapsed_secs: f32, fraction: f32) -> String {
    if !fraction.is_finite() || fraction <= 0.01 {
        return "--:--".to_string();
    }
    let total_est = elapsed_secs / fraction;
    let remaining = (total_est - elapsed_secs).max(0.0).round() as u64;
    let mins = remaining / 60;
    let secs = remaining % 60;
    format!("{mins:02}:{secs:02}")
}

fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "batch".to_string()
    } else {
        trimmed.to_string()
    }
}

fn resolve_alignment_for_batch(algo_summary: &str, default_align: &str) -> String {
    let lower = algo_summary.to_ascii_lowercase();
    if lower.contains("lucas kanade") || lower.contains("lucas_kanade") {
        "Lucas Kanade".to_string()
    } else if lower.contains("no alignment") || lower.contains("no_alignment") {
        "No Alignment".to_string()
    } else if default_align.trim().is_empty() {
        "No Alignment".to_string()
    } else {
        default_align.to_string()
    }
}

fn all_paths_exist(paths: &[String]) -> bool {
    !paths.is_empty() && paths.iter().all(|p| Path::new(p).is_file())
}

fn build_output_png_path(export_folder: &str, batch_name: &str) -> Option<PathBuf> {
    let dir = Path::new(export_folder);
    if !dir.is_dir() {
        return None;
    }
    Some(dir.join(format!("{}_average.png", sanitize_filename(batch_name))))
}

struct HeadlessPlatform {
    window: Rc<MinimalSoftwareWindow>,
}

impl Platform for HeadlessPlatform {
    fn create_window_adapter(
        &self,
    ) -> Result<Rc<dyn slint::platform::WindowAdapter>, slint::PlatformError> {
        Ok(self.window.clone())
    }
}

fn rgba_to_slint_image(rgba: &RgbaImage) -> Image {
    let buffer = SharedPixelBuffer::clone_from_slice(rgba.as_raw(), rgba.width(), rgba.height());
    Image::from_rgba8(buffer)
}

fn render_to_png(window: &MinimalSoftwareWindow, path: &str, width: u32, height: u32) {
    window.set_size(slint::PhysicalSize::new(width, height));
    let mut buffer = vec![PremultipliedRgbaColor::default(); (width * height) as usize];
    window.request_redraw();
    window.draw_if_needed(|renderer| {
        renderer.render(&mut buffer, width as usize);
    });
    let mut img = image::RgbaImage::new(width, height);
    for (i, px) in buffer.iter().enumerate() {
        img.put_pixel(
            (i as u32) % width,
            (i as u32) / width,
            image::Rgba([px.red, px.green, px.blue, px.alpha]),
        );
    }
    img.save(path).expect("failed to save png");
}

fn sync_dropdown_models(
    ui: &PixelRefineMobileApp,
    batch_images: &[String],
    selected_ref: &str,
    selected_denoising: &str,
    selected_alignment: &str,
) {
    let img_opts: Vec<DropdownOption> = batch_images
        .iter()
        .map(|name| DropdownOption {
            id: name.clone().into(),
            label: name.clone().into(),
            enabled: true,
            selected: name == selected_ref,
        })
        .collect();
    ui.set_image_options(ModelRc::new(VecModel::from(img_opts)));

    let denoise_opts: Vec<DropdownOption> = get_options("denoising", Some("batch"), None, false)
        .into_iter()
        .map(|(name, _)| DropdownOption {
            id: name.into(),
            label: name.into(),
            enabled: true,
            selected: selected_denoising == name,
        })
        .collect();
    ui.set_denoising_options(ModelRc::new(VecModel::from(denoise_opts)));

    let align_opts: Vec<DropdownOption> = get_options("alignment", Some("resident"), None, true)
        .into_iter()
        .map(|(name, _)| DropdownOption {
            id: name.into(),
            label: name.into(),
            // Both "No Alignment" and "Lucas Kanade" are fully enabled in mobile runtime.
            enabled: true,
            selected: selected_alignment == name,
        })
        .collect();
    ui.set_alignment_options(ModelRc::new(VecModel::from(align_opts)));
}

fn sync_ui(ui: &PixelRefineMobileApp, state: &MobileState, now_secs: u64, batch_images: &[String]) {
    let screen_idx = match state.screen {
        MobileScreen::Loading => 0,
        MobileScreen::ProjectHub => 1,
        MobileScreen::Editor => 2,
        MobileScreen::Export => 3,
    };
    ui.set_active_screen(screen_idx);
    ui.set_loading_progress(state.loading_progress);
    ui.set_loading_label(state.loading_label.clone().into());
    ui.set_hub_is_empty(!state.has_projects());
    ui.set_hub_selected_count(state.selected_count() as i32);

    // Export Page (Batch Process) sync
    ui.set_export_folder_path(state.export_folder.clone().into());
    ui.set_export_selected_count(state.export_checked_count() as i32);
    ui.set_export_marked_remove_count(state.export_marked_remove_ids.len() as i32);
    ui.set_export_is_processing(state.export_is_processing);
    ui.set_export_progress_percent(state.export_progress_percent);
    ui.set_export_status_text(state.export_status_text.clone().into());
    ui.set_export_eta_text(state.export_eta_text.clone().into());
    let queue_items: Vec<ExportQueueItem> = state
        .export_queue_projects()
        .into_iter()
        .map(|p| ExportQueueItem {
            id: p.id as i32,
            name: p.name.clone().into(),
            image_count: p.image_count as i32,
            algorithm_text: p.algo_summary.clone().into(),
            has_algorithm: !p.algo_summary.is_empty(),
            status: p.export_status.clone().into(),
            checked: p.selected,
            marked_for_remove: state.export_marked_remove_ids.contains(&p.id),
        })
        .collect();
    ui.set_export_queue_items(ModelRc::new(VecModel::from(queue_items)));

    let (recent, other) = bucket_projects(&state.projects, now_secs, state.stale_days);
    let to_hub_card = |p: &ProjectEntry| MobileProjectCard {
        id: p.id as i32,
        name: p.name.clone().into(),
        algo_badge: p.algo_badge.clone().into(),
        image_count: p.image_count as i32,
        selected: p.selected,
    };
    ui.set_recent_projects(ModelRc::new(VecModel::from(
        recent.iter().map(to_hub_card).collect::<Vec<_>>(),
    )));
    ui.set_other_projects(ModelRc::new(VecModel::from(
        other.iter().map(to_hub_card).collect::<Vec<_>>(),
    )));

    let active_id = state.active_batch_id;
    let editor_cards: Vec<EditorBatchCard> = recent
        .iter()
        .chain(other.iter())
        .map(|p| EditorBatchCard {
            id: p.id as i32,
            name: p.name.clone().into(),
            algo_badge: p.algo_badge.clone().into(),
            selected: p.selected,
            active: active_id == Some(p.id),
        })
        .collect();
    ui.set_editor_batches(ModelRc::new(VecModel::from(editor_cards)));

    ui.set_editor_has_images(!batch_images.is_empty());
    ui.set_image_count_label(format!("{} Images", batch_images.len()).into());
    ui.set_active_filename(state.active_filename.clone().into());
    ui.set_denoising_label(state.denoising_label.clone().into());
    ui.set_alignment_label(state.alignment_label.clone().into());
    sync_dropdown_models(
        ui,
        batch_images,
        &state.active_filename,
        &state.denoising_label,
        &state.alignment_label,
    );

    match &state.execution {
        ExecutionState::Running {
            percent,
            ui_message,
            ..
        } => {
            ui.set_process_status_text(ui_message.clone().into());
            ui.set_process_progress_percent(percent.round() as i32);
        }
        ExecutionState::Completed { cancelled } => {
            ui.set_process_status_text(if *cancelled { "Cancelled" } else { "Average Done" }.into());
            ui.set_process_progress_percent(if *cancelled { 0 } else { 100 });
        }
        _ => {
            ui.set_process_status_text("Ready".into());
            ui.set_process_progress_percent(0);
        }
    }
}

fn main() -> Result<(), slint::PlatformError> {
    let args: Vec<String> = std::env::args().collect();
    let snapshot_dir = args
        .windows(2)
        .find(|w| w[0] == "--snapshot")
        .map(|w| w[1].clone());

    let headless = snapshot_dir.as_ref().map(|_| {
        let w = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
        slint::platform::set_platform(Box::new(HeadlessPlatform { window: w.clone() })).unwrap();
        w
    });

    let ui = PixelRefineMobileApp::new()?;
    let now_secs = 30 * SECS_PER_DAY;
    let state = Rc::new(RefCell::new(MobileState::open_in_memory()));
    state.borrow_mut().alignment_label = "No Alignment".to_string();
    let images: Rc<RefCell<HashMap<i64, Vec<String>>>> =
        Rc::new(RefCell::new(HashMap::new()));
    let active_cancel: Rc<RefCell<Arc<AtomicBool>>> =
        Rc::new(RefCell::new(Arc::new(AtomicBool::new(false))));

    UI_CTX.with(|cell| {
        *cell.borrow_mut() = Some(UiRuntimeCtx {
            ui: ui.as_weak(),
            state: Rc::clone(&state),
            images: Rc::clone(&images),
            now_secs,
            active_job_id: 0,
        });
    });

    if let (Some(dir), Some(win)) = (snapshot_dir, headless) {
        std::fs::create_dir_all(&dir).ok();
        let (w, h) = (390u32, 844u32);

        {
            let mut s = state.borrow_mut();
            s.advance_readiness(1.0, "Ready");
            let configs = [
                ("", 1usize, now_secs),
                ("", 2usize, now_secs - SECS_PER_DAY),
                ("Lucas Kanade, Niskala", 3usize, now_secs - 2 * SECS_PER_DAY),
                ("Niskala", 4usize, now_secs - 4 * SECS_PER_DAY),
                ("Lucas Kanade, Niskala", 5usize, now_secs - 5 * SECS_PER_DAY),
                ("", 6usize, now_secs - 6 * SECS_PER_DAY),
            ];
            for (algo, count, ts) in configs {
                let id = s.create_and_open_project(ts, if algo.is_empty() { "Average" } else { "FusionNet" });
                if let Some(p) = s.projects.iter_mut().find(|p| p.id == id) {
                    p.algo_summary = algo.to_string();
                    p.image_count = count;
                    p.selected = true;
                }
            }
            s.open_export_page();
            // Demo 2 cards long-press marked for removal + processing active for visual check
            let ids = s.export_queue_ids.clone();
            if ids.len() >= 2 {
                s.toggle_export_mark_remove(ids[0]);
                s.toggle_export_mark_remove(ids[1]);
            }
            s.export_is_processing = true;
            sync_ui(&ui, &s, now_secs, &[]);
        }
        // Snapshot 1: Export Page with long-press selection (top-bar Delete) + Cancel Process active
        ui.set_show_edit_algorithm(false);
        render_to_png(&win, &format!("{dir}/mobile_export_v2.png"), w, h);

        // Snapshot 2: edit_algorithm overlay without top-right X button
        ui.set_edit_from_index(1);
        ui.set_edit_to_index(6);
        ui.set_show_edit_algorithm(true);
        render_to_png(&win, &format!("{dir}/mobile_edit_algorithm.png"), w, h);

        let gap = 16u32;
        let mut collage = image::RgbaImage::new(w * 2 + gap * 3, h + gap * 2);
        for px in collage.pixels_mut() {
            *px = image::Rgba([240, 242, 245, 255]);
        }
        for (i, file) in ["mobile_export_v2.png", "mobile_edit_algorithm.png"]
            .iter()
            .enumerate()
        {
            let sub = image::open(format!("{dir}/{file}")).unwrap().to_rgba8();
            image::imageops::overlay(&mut collage, &sub, (gap + i as u32 * (w + gap)) as i64, gap as i64);
        }
        let out = format!("{dir}/mobile_edit_algo_collage.png");
        collage.save(&out).expect("failed to save edit algo collage");
        println!("Saved collage to {out}");
        return Ok(());
    }

    // Interactive mode: start on LoadingScreen (Page 1) and initialize Pages 2–5 sequentially (1.5s each).
    let (init_p, init_label, _) = readiness_stage(0.0);
    state.borrow_mut().advance_readiness(init_p, init_label);
    sync_ui(&ui, &state.borrow(), now_secs, &[]);

    let loading_timer = Rc::new(Timer::default());
    let loading_timer_stop = Rc::clone(&loading_timer);
    let elapsed_ms = Rc::new(RefCell::new(0u32));
    {
        let state = Rc::clone(&state);
        let elapsed_ms = Rc::clone(&elapsed_ms);
        let ui_h = ui.as_weak();
        let last_stage = Rc::new(RefCell::new(0u8));
        loading_timer.start(TimerMode::Repeated, std::time::Duration::from_millis(50), move || {
            let mut ms = elapsed_ms.borrow_mut();
            *ms += 50;
            let elapsed_secs = *ms as f32 / 1000.0;
            let (progress, label, done) = readiness_stage(elapsed_secs);

            let stage_idx = (elapsed_secs / 1.5).floor() as u8 + 1;
            if stage_idx != *last_stage.borrow() {
                *last_stage.borrow_mut() = stage_idx;
                let mut s = state.borrow_mut();
                match stage_idx {
                    // Real lightweight initialization hooks for each page
                    2 => { let _ = s.db.list_batches(); }
                    3 => { s.alignment_label = "No Alignment".to_string(); }
                    4 => { s.export_folder = "/DCIM/PixelRefine/Export".to_string(); }
                    5 => { s.export_status_text = "Ready to process".to_string(); }
                    _ => {}
                }
            }

            let mut s = state.borrow_mut();
            s.advance_readiness(progress, label);
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &[]);
            }
            if done {
                loading_timer_stop.stop();
            }
        });
    }

    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_new_project_clicked(move || {
            let mut s = state.borrow_mut();
            let id = s.create_and_open_project(now_secs, "Average");
            let list = images.borrow().get(&id).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                ui.set_preview_image(Image::default());
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_open_project_clicked(move |id| {
            let mut s = state.borrow_mut();
            s.open_project(id as i64, now_secs);
            let list = images.borrow().get(&(id as i64)).cloned().unwrap_or_default();
            if let Some(first) = list.first() {
                s.active_filename = first.clone();
            }
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_toggle_project_select(move |id| {
            let mut s = state.borrow_mut();
            s.toggle_project_selected(id as i64);
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_delete_selected_clicked(move || {
            let mut s = state.borrow_mut();
            s.delete_selected_projects();
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_clear_selection_clicked(move || {
            let mut s = state.borrow_mut();
            s.clear_selection();
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_add_images_clicked(move || {
            // Android: triggers system gallery / app chooser (ACTION_OPEN_DOCUMENT).
            // Windows preview: persists sample image into 100%-parity SQLite schema.
            let mut s = state.borrow_mut();
            let Some(batch_id) = s.active_batch_id else { return; };
            let mut map = images.borrow_mut();
            let list = map.entry(batch_id).or_default();
            let next = list.len() + 1;
            let name = format!("IMG_{next:03}");
            if let Ok(img_id) = s.db.add_image(&name, list.is_empty()) {
                let _ = s.db.attach_image_to_batch(batch_id, img_id, list.is_empty());
            }
            list.push(name.clone());
            if list.len() == 1 {
                s.active_filename = name;
            }
            if let Some(p) = s.projects.iter_mut().find(|p| p.id == batch_id) {
                p.image_count = list.len();
            }
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_clicked(move || {
            // On ProjectHubScreen or EditorScreen: open Export (Batch Process) page
            let mut s = state.borrow_mut();
            if s.screen == MobileScreen::ProjectHub {
                s.open_export_page();
            } else if s.screen == MobileScreen::Editor {
                if let Some(active) = s.active_batch_id {
                    if let Some(p) = s.projects.iter_mut().find(|p| p.id == active) {
                        p.selected = true;
                    }
                }
                s.open_export_page();
            }
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_close_clicked(move || {
            let mut s = state.borrow_mut();
            s.close_export_page();
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_toggle_item(move |id| {
            let mut s = state.borrow_mut();
            s.toggle_project_selected(id as i64);
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_remove_item(move |id| {
            let mut s = state.borrow_mut();
            s.remove_from_export_queue(id as i64);
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_select_folder_clicked(move || {
            // Android: opens SAF folder chooser (ACTION_OPEN_DOCUMENT_TREE).
            let mut s = state.borrow_mut();
            s.export_folder = if s.export_folder == "/DCIM/PixelRefine/Export" {
                "/Pictures/PixelRefine".to_string()
            } else {
                "/DCIM/PixelRefine/Export".to_string()
            };
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let active_cancel = Rc::clone(&active_cancel);
        let ui_h = ui.as_weak();
        ui.on_export_cancel_all_clicked(move || {
            active_cancel.borrow().store(true, Ordering::SeqCst);
            let mut s = state.borrow_mut();
            s.cancel_all_exports();
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_toggle_mark_remove(move |id| {
            let mut s = state.borrow_mut();
            s.toggle_export_mark_remove(id as i64);
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_remove_marked_clicked(move || {
            let mut s = state.borrow_mut();
            let count = s.remove_marked_from_export_queue();
            if count > 0 {
                s.export_status_text = format!("Removed {count} batch(es)");
            }
            if let Some(ui) = ui_h.upgrade() {
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let ui_h = ui.as_weak();
        ui.on_export_edit_algorithm_clicked(move || {
            if let Some(ui) = ui_h.upgrade() {
                ui.set_show_edit_algorithm(true);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_export_edit_algorithm_applied(move || {
            let Some(ui) = ui_h.upgrade() else { return; };
            let from_idx = ui.get_edit_from_index().max(1) as usize;
            let to_idx = ui.get_edit_to_index().max(1) as usize;
            let align_v = ui.get_edit_alignment_value().to_string();
            let sr_v = ui.get_edit_sr_value().to_string();
            let denoise_v = ui.get_edit_denoising_value().to_string();
            let align = ui.get_edit_alignment_enabled().then_some(align_v.as_str());
            let sr = ui.get_edit_sr_enabled().then_some(sr_v.as_str());
            let denoise = ui.get_edit_denoising_enabled().then_some(denoise_v.as_str());

            let mut s = state.borrow_mut();
            let count = s.apply_bulk_edit_algorithm(from_idx, to_idx, align, sr, denoise);
            if count > 0 {
                s.export_status_text = format!("Updated {count} batch(es)");
            }
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            sync_ui(&ui, &s, now_secs, &list);
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let active_cancel = Rc::clone(&active_cancel);
        let ui_h = ui.as_weak();
        ui.on_export_start_process_clicked(move || {
            #[derive(Clone)]
            struct BatchJob {
                id: i64,
                name: String,
                alignment_plan: String,
                paths: Vec<String>,
                image_count: usize,
                export_folder: String,
            }

            let jobs: Vec<BatchJob> = {
                let mut s = state.borrow_mut();
                if s.export_is_processing {
                    return;
                }
                let default_align = s.alignment_label.clone();
                let export_folder = s.export_folder.clone();
                let img_map = images.borrow();

                let targets: Vec<i64> = s
                    .export_queue_ids
                    .iter()
                    .copied()
                    .filter(|id| s.projects.iter().any(|p| p.id == *id && p.selected))
                    .collect();
                if targets.is_empty() {
                    s.export_status_text = "No checked batches".to_string();
                    s.export_progress_percent = 0;
                    if let Some(ui) = ui_h.upgrade() {
                        let active = s.active_batch_id.unwrap_or(-1);
                        let list = img_map.get(&active).cloned().unwrap_or_default();
                        sync_ui(&ui, &s, now_secs, &list);
                    }
                    return;
                }

                let mut collected = Vec::with_capacity(targets.len());
                for bid in &targets {
                    if let Some(p) = s.projects.iter_mut().find(|p| p.id == *bid) {
                        p.export_status = "Waiting".to_string();
                        let paths = img_map.get(bid).cloned().unwrap_or_default();
                        collected.push(BatchJob {
                            id: p.id,
                            name: p.name.clone(),
                            alignment_plan: resolve_alignment_for_batch(
                                &p.algo_summary,
                                &default_align,
                            ),
                            image_count: p.image_count.max(paths.len()).clamp(2, 4),
                            paths,
                            export_folder: export_folder.clone(),
                        });
                    }
                }
                s.export_is_processing = true;
                s.export_progress_percent = 0;
                s.export_status_text = "Starting...".to_string();
                s.export_eta_text = "--:--".to_string();
                if let Some(ui) = ui_h.upgrade() {
                    let active = s.active_batch_id.unwrap_or(-1);
                    let list = img_map.get(&active).cloned().unwrap_or_default();
                    sync_ui(&ui, &s, now_secs, &list);
                }
                collected
            };

            let cancel = Arc::new(AtomicBool::new(false));
            *active_cancel.borrow_mut() = Arc::clone(&cancel);
            let job_id = next_job_id();

            std::thread::spawn(move || {
                let started = Instant::now();
                let total = jobs.len();
                let mut completed_outputs = 0usize;

                for (idx, job) in jobs.iter().enumerate() {
                    if cancel.load(Ordering::SeqCst) {
                        let _ = slint::invoke_from_event_loop(move || {
                            with_ui_ctx(|ctx| {
                                if ctx.active_job_id != job_id {
                                    return;
                                }
                                let mut s = ctx.state.borrow_mut();
                                s.cancel_all_exports();
                                if let Some(ui) = ctx.ui.upgrade() {
                                    let active = s.active_batch_id.unwrap_or(-1);
                                    let list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                    sync_ui(&ui, &s, ctx.now_secs, &list);
                                }
                            });
                        });
                        return;
                    }

                    let bid = job.id;
                    let bname = job.name.clone();
                    let align_label = job.alignment_plan.clone();
                    let start_pct = ((idx as f32 / total as f32) * 100.0).round() as i32;
                    let _ = slint::invoke_from_event_loop(move || {
                        with_ui_ctx(|ctx| {
                            if ctx.active_job_id != job_id {
                                return;
                            }
                            let mut s = ctx.state.borrow_mut();
                            if let Some(p) = s.projects.iter_mut().find(|p| p.id == bid) {
                                p.export_status = "Processing".to_string();
                            }
                            s.export_progress_percent = start_pct;
                            s.export_status_text = format!("{} ({})", bname, align_label);
                            if let Some(ui) = ctx.ui.upgrade() {
                                let active = s.active_batch_id.unwrap_or(-1);
                                let list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                sync_ui(&ui, &s, ctx.now_secs, &list);
                            }
                        });
                    });

                    let mut last_pct_int = -1i32;
                    let mut on_progress = |inner_pct: f32, msg: &str| {
                        let fraction = ((idx as f32) + (inner_pct / 100.0)) / (total as f32);
                        let overall_pct = (fraction * 100.0).clamp(0.0, 100.0).round() as i32;
                        if overall_pct == last_pct_int && inner_pct < 99.9 {
                            return;
                        }
                        last_pct_int = overall_pct;
                        let eta = format_eta(started.elapsed().as_secs_f32(), fraction);
                        let status = format!("{}: {}", job.name, msg);
                        let _ = slint::invoke_from_event_loop(move || {
                            with_ui_ctx(|ctx| {
                                if ctx.active_job_id != job_id {
                                    return;
                                }
                                let mut s = ctx.state.borrow_mut();
                                if !s.export_is_processing {
                                    return;
                                }
                                s.export_progress_percent = overall_pct;
                                s.export_status_text = status;
                                s.export_eta_text = eta;
                                if let Some(ui) = ctx.ui.upgrade() {
                                    let active = s.active_batch_id.unwrap_or(-1);
                                    let list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                    sync_ui(&ui, &s, ctx.now_secs, &list);
                                }
                            });
                        });
                    };

                    let result = if all_paths_exist(&job.paths) {
                        let out_path = build_output_png_path(&job.export_folder, &job.name);
                        run_average_paths_with_cancel(
                            &job.paths,
                            &job.alignment_plan,
                            out_path,
                            &cancel,
                            &mut on_progress,
                        )
                    } else {
                        let synth = generate_synthetic_textured_frames(160, 120, job.image_count);
                        run_average_frames_with_cancel(
                            &synth,
                            &job.alignment_plan,
                            &cancel,
                            &mut on_progress,
                        )
                    };

                    match result {
                        Ok(res) => {
                            if res.output_path.is_some() {
                                completed_outputs += 1;
                            }
                            let done_pct = (((idx + 1) as f32 / total as f32) * 100.0).round() as i32;
                            let _ = slint::invoke_from_event_loop(move || {
                                with_ui_ctx(|ctx| {
                                    if ctx.active_job_id != job_id {
                                        return;
                                    }
                                    let mut s = ctx.state.borrow_mut();
                                    if let Some(p) = s.projects.iter_mut().find(|p| p.id == bid) {
                                        p.export_status = "Done".to_string();
                                    }
                                    s.export_progress_percent = done_pct;
                                    if let Some(ui) = ctx.ui.upgrade() {
                                        let active = s.active_batch_id.unwrap_or(-1);
                                        let list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                        sync_ui(&ui, &s, ctx.now_secs, &list);
                                    }
                                });
                            });
                        }
                        Err(err) => {
                            let cancelled = cancel.load(Ordering::SeqCst)
                                || err.to_ascii_lowercase().contains("cancel");
                            let _ = slint::invoke_from_event_loop(move || {
                                with_ui_ctx(|ctx| {
                                    if ctx.active_job_id != job_id {
                                        return;
                                    }
                                    let mut s = ctx.state.borrow_mut();
                                    if cancelled {
                                        s.cancel_all_exports();
                                    } else {
                                        if let Some(p) = s.projects.iter_mut().find(|p| p.id == bid) {
                                            p.export_status = "Waiting".to_string();
                                        }
                                        s.export_is_processing = false;
                                        s.export_status_text = format!("Error: {err}");
                                    }
                                    if let Some(ui) = ctx.ui.upgrade() {
                                        let active = s.active_batch_id.unwrap_or(-1);
                                        let list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                        sync_ui(&ui, &s, ctx.now_secs, &list);
                                    }
                                });
                            });
                            return;
                        }
                    }
                }

                let final_msg = if completed_outputs > 0 {
                    format!("Completed ({completed_outputs} saved)")
                } else {
                    "Completed".to_string()
                };
                let _ = slint::invoke_from_event_loop(move || {
                    with_ui_ctx(|ctx| {
                        if ctx.active_job_id != job_id {
                            return;
                        }
                        let mut s = ctx.state.borrow_mut();
                        s.export_is_processing = false;
                        s.export_progress_percent = 100;
                        s.export_status_text = final_msg;
                        s.export_eta_text = "00:00".to_string();
                        if let Some(ui) = ctx.ui.upgrade() {
                            let active = s.active_batch_id.unwrap_or(-1);
                            let list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                            sync_ui(&ui, &s, ctx.now_secs, &list);
                        }
                    });
                });
            });
        });
    }
    {
        let state = Rc::clone(&state);
        let ui_h = ui.as_weak();
        ui.on_back_clicked(move || {
            let mut s = state.borrow_mut();
            s.back_to_hub(now_secs);
            if let Some(ui) = ui_h.upgrade() {
                ui.set_open_dropdown(0);
                sync_ui(&ui, &s, now_secs, &[]);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_denoising_selected(move |id| {
            let mut s = state.borrow_mut();
            s.denoising_label = id.to_string();
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_alignment_selected(move |id| {
            let mut s = state.borrow_mut();
            s.alignment_label = id.to_string();
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_reference_image_selected(move |id| {
            let mut s = state.borrow_mut();
            let chosen = id.to_string();
            s.active_filename = chosen.clone();
            let active = s.active_batch_id.unwrap_or(-1);
            if active > 0 {
                if let Ok(rows) = s.db.get_batch_images(active) {
                    if let Some(row) = rows.iter().find(|r| r.path == chosen) {
                        let _ = s.db.set_reference_image(active, row.id);
                    }
                }
            }
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                if Path::new(&chosen).exists() {
                    if let Ok(img) = Image::load_from_path(Path::new(&chosen)) {
                        ui.set_preview_image(img);
                    }
                }
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let active_cancel = Rc::clone(&active_cancel);
        let ui_h = ui.as_weak();
        ui.on_start_clicked(move || {
            let (align, list, batch_name, export_folder) = {
                let mut s = state.borrow_mut();
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                if s.execution.is_busy() {
                    active_cancel.borrow().store(true, Ordering::SeqCst);
                    s.execution = ExecutionState::Cancelling;
                    if let Some(ui) = ui_h.upgrade() {
                        sync_ui(&ui, &s, now_secs, &list);
                    }
                    return;
                }
                if list.is_empty() {
                    s.execution = ExecutionState::from_progress(0.0, "Add images first");
                    if let Some(ui) = ui_h.upgrade() {
                        sync_ui(&ui, &s, now_secs, &list);
                    }
                    return;
                }
                let batch_name = s
                    .active_project()
                    .map(|p| p.name.clone())
                    .unwrap_or_else(|| "batch".to_string());
                let align = s.alignment_label.clone();
                let export_folder = s.export_folder.clone();
                s.execution = ExecutionState::from_progress(0.0, "Starting...");
                if let Some(ui) = ui_h.upgrade() {
                    sync_ui(&ui, &s, now_secs, &list);
                }
                (align, list, batch_name, export_folder)
            };

            let cancel = Arc::new(AtomicBool::new(false));
            *active_cancel.borrow_mut() = Arc::clone(&cancel);
            let job_id = next_job_id();

            std::thread::spawn(move || {
                let mut last_pct_int = -1i32;
                let mut on_progress = |pct: f32, msg: &str| {
                    let pct_int = pct.round() as i32;
                    if pct_int == last_pct_int && pct < 99.9 {
                        return;
                    }
                    last_pct_int = pct_int;
                    let msg_owned = msg.to_string();
                    let _ = slint::invoke_from_event_loop(move || {
                        with_ui_ctx(|ctx| {
                            if ctx.active_job_id != job_id {
                                return;
                            }
                            let mut s = ctx.state.borrow_mut();
                            s.execution = ExecutionState::from_progress(pct, &msg_owned);
                            if let Some(ui) = ctx.ui.upgrade() {
                                let active = s.active_batch_id.unwrap_or(-1);
                                let cur_list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                sync_ui(&ui, &s, ctx.now_secs, &cur_list);
                            }
                        });
                    });
                };

                let result = if all_paths_exist(&list) {
                    let out_path = build_output_png_path(&export_folder, &batch_name);
                    run_average_paths_with_cancel(
                        &list,
                        &align,
                        out_path,
                        &cancel,
                        &mut on_progress,
                    )
                } else {
                    let synth = generate_synthetic_textured_frames(160, 120, list.len().clamp(2, 6));
                    run_average_frames_with_cancel(&synth, &align, &cancel, &mut on_progress)
                };

                match result {
                    Ok(res) => {
                        let out_img = res.image;
                        let _ = slint::invoke_from_event_loop(move || {
                            with_ui_ctx(|ctx| {
                                if ctx.active_job_id != job_id {
                                    return;
                                }
                                let mut s = ctx.state.borrow_mut();
                                s.execution = ExecutionState::Completed { cancelled: false };
                                if let Some(ui) = ctx.ui.upgrade() {
                                    ui.set_preview_image(rgba_to_slint_image(&out_img));
                                    let active = s.active_batch_id.unwrap_or(-1);
                                    let cur_list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                    sync_ui(&ui, &s, ctx.now_secs, &cur_list);
                                }
                            });
                        });
                    }
                    Err(err) => {
                        let cancelled = cancel.load(Ordering::SeqCst)
                            || err.to_ascii_lowercase().contains("cancel");
                        let _ = slint::invoke_from_event_loop(move || {
                            with_ui_ctx(|ctx| {
                                if ctx.active_job_id != job_id {
                                    return;
                                }
                                let mut s = ctx.state.borrow_mut();
                                if cancelled {
                                    s.execution = ExecutionState::Completed { cancelled: true };
                                } else {
                                    s.execution = ExecutionState::from_progress(0.0, &format!("Error: {err}"));
                                }
                                if let Some(ui) = ctx.ui.upgrade() {
                                    let active = s.active_batch_id.unwrap_or(-1);
                                    let cur_list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                    sync_ui(&ui, &s, ctx.now_secs, &cur_list);
                                }
                            });
                        });
                    }
                }
            });
        });
    }

    ui.run()
}
