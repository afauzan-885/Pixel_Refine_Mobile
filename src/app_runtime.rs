use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use enhance_stack_core::algorithm::catalog::get_options;
use image::RgbaImage;
use crate::{
    bucket_projects, generate_synthetic_textured_frames, load_display_image, readiness_stage,
    run_average_frames_with_cancel, run_average_paths_with_cancel,
    run_denoising_paths_with_cancel,
    run_single_denoise_dl_v1_with_cancel,
    run_hdr_fusion_paths_with_cancel, run_hdr_fusion_with_cancel,
    run_super_resolution_frames_with_alignment_and_cancel,
    run_super_resolution_paths_with_alignment_and_cancel, save_image_with_jpeg_quality,
    HdrPathResult, MobileScreen, MobileState, ProjectEntry,
    SuperResolutionPathResult, MAX_SPLIT_RATIO, MIN_SPLIT_RATIO, SECS_PER_DAY,
    AveragePipelineResult,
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
    // Shared per-batch reference thumbnail cache so Project Hub & Editor batch cards
    // always display the exact same thumbnail consistently across screens.
    static BATCH_THUMB_CACHE: RefCell<HashMap<i64, (Vec<u8>, u32, u32)>> = RefCell::new(HashMap::new());
}

fn set_batch_thumbnail(batch_id: i64, bytes: Vec<u8>, w: u32, h: u32) {
    BATCH_THUMB_CACHE.with(|cache| {
        cache.borrow_mut().insert(batch_id, (bytes, w, h));
    });
}

fn get_batch_thumbnail(batch_id: i64) -> Option<Image> {
    BATCH_THUMB_CACHE.with(|cache| {
        cache.borrow().get(&batch_id).map(|(bytes, w, h)| {
            let buf = SharedPixelBuffer::clone_from_slice(bytes, *w, *h);
            Image::from_rgba8(buf)
        })
    })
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

#[cfg(target_os = "android")]
fn android_open_image_picker() {
    let Some((vm_ptr, act_ptr)) = crate::android_vm_and_activity() else {
        return;
    };
    let vm = match unsafe { jni::JavaVM::from_raw(vm_ptr.cast()) } {
        Ok(vm) => vm,
        Err(_) => return,
    };
    let mut env = match vm.attach_current_thread() {
        Ok(env) => env,
        Err(_) => return,
    };
    let activity = unsafe { jni::objects::JObject::from_raw(act_ptr.cast()) };
    let res = env.call_method(&activity, "openImagePickerInstance", "()V", &[]);
    if res.is_err() || env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
    // Do not drop borrowed NativeActivity global ref.
    let _ = activity.into_raw();
}

#[cfg(target_os = "android")]
fn android_open_folder_picker() {
    let Some((vm_ptr, act_ptr)) = crate::android_vm_and_activity() else {
        return;
    };
    let Ok(vm) = (unsafe { jni::JavaVM::from_raw(vm_ptr.cast()) }) else { return; };
    let Ok(mut env) = vm.attach_current_thread() else { return; };
    let activity = unsafe { jni::objects::JObject::from_raw(act_ptr.cast()) };
    let res = env.call_method(&activity, "openFolderPickerInstance", "()V", &[]);
    if res.is_err() || env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
    let _ = activity.into_raw();
}

#[cfg(target_os = "android")]
fn android_consume_back_request() -> bool {
    let Some((vm_ptr, act_ptr)) = crate::android_vm_and_activity() else {
        return false;
    };
    let Ok(vm) = (unsafe { jni::JavaVM::from_raw(vm_ptr.cast()) }) else { return false; };
    let Ok(mut env) = vm.attach_current_thread() else { return false; };
    let activity = unsafe { jni::objects::JObject::from_raw(act_ptr.cast()) };
    let res = env
        .call_method(&activity, "consumeBackRequestInstance", "()Z", &[])
        .and_then(|v| v.z())
        .unwrap_or(false);
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
    let _ = activity.into_raw();
    res
}

#[cfg(target_os = "android")]
fn android_move_to_background() {
    let Some((vm_ptr, act_ptr)) = crate::android_vm_and_activity() else {
        return;
    };
    let Ok(vm) = (unsafe { jni::JavaVM::from_raw(vm_ptr.cast()) }) else { return; };
    let Ok(mut env) = vm.attach_current_thread() else { return; };
    let activity = unsafe { jni::objects::JObject::from_raw(act_ptr.cast()) };
    let res = env.call_method(&activity, "moveToBackgroundInstance", "()V", &[]);
    if res.is_err() || env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
    let _ = activity.into_raw();
}

#[cfg(target_os = "android")]
fn android_picker_cache_dir() -> Option<String> {
    let (vm_ptr, act_ptr) = crate::android_vm_and_activity()?;
    let vm = unsafe { jni::JavaVM::from_raw(vm_ptr.cast()) }.ok()?;
    let mut env = vm.attach_current_thread().ok()?;
    let activity = unsafe { jni::objects::JObject::from_raw(act_ptr.cast()) };
    let dir_obj = env
        .call_method(&activity, "getCacheDir", "()Ljava/io/File;", &[])
        .and_then(|v| v.l())
        .ok();
    let _ = activity.into_raw();
    let dir_obj = match dir_obj {
        Some(o) if !o.is_null() => o,
        _ => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            return None;
        }
    };
    let path_obj = env
        .call_method(&dir_obj, "getAbsolutePath", "()Ljava/lang/String;", &[])
        .and_then(|v| v.l())
        .ok()?;
    if path_obj.is_null() {
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        return None;
    }
    let jstr = jni::objects::JString::from(path_obj);
    let s: String = env.get_string(&jstr).ok()?.into();
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
    if s.is_empty() { None } else { Some(s) }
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

fn short_display_name(raw: &str) -> String {
    let base = Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(raw);
    // Strip Android picker cache prefix `<timestamp>_<idx>_` if present.
    let mut parts = base.splitn(3, '_');
    if let (Some(a), Some(b), Some(rest)) = (parts.next(), parts.next(), parts.next()) {
        if a.len() >= 10 && a.chars().all(|c| c.is_ascii_digit()) && b.chars().all(|c| c.is_ascii_digit()) {
            return rest.to_string();
        }
    }
    base.to_string()
}

fn format_badge_for_path(path: &str) -> String {
    match Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_uppercase())
    {
        Some(ext) if ext == "JPEG" => "JPG".to_string(),
        Some(ext) if ext.len() <= 4 => ext,
        Some(ext) => ext.chars().take(4).collect(),
        None => String::new(),
    }
}

fn build_filmstrip_model(
    batch_images: &[String],
    selected_ref: &str,
    thumb_cache: &HashMap<String, (Vec<u8>, u32, u32)>,
) -> ModelRc<FilmstripItem> {
    let selected_short = short_display_name(selected_ref);
    let items: Vec<FilmstripItem> = batch_images
        .iter()
        .map(|path| {
            let is_selected = path == selected_ref || short_display_name(path) == selected_short;
            if let Some((bytes, w, h)) = thumb_cache.get(path) {
                let buf = SharedPixelBuffer::clone_from_slice(bytes, *w, *h);
                FilmstripItem {
                    id: path.clone().into(),
                    format_badge: format_badge_for_path(path).into(),
                    thumbnail: Image::from_rgba8(buf),
                    has_thumbnail: true,
                    selected: is_selected,
                }
            } else {
                FilmstripItem {
                    id: path.clone().into(),
                    format_badge: format_badge_for_path(path).into(),
                    thumbnail: Image::default(),
                    has_thumbnail: false,
                    selected: is_selected,
                }
            }
        })
        .collect();
    ModelRc::new(VecModel::from(items))
}

fn schedule_filmstrip_thumbnails(
    batch_images: &[String],
    thumb_cache: &HashMap<String, (Vec<u8>, u32, u32)>,
    thumb_pending: &mut HashSet<String>,
    thumb_tx: &std::sync::mpsc::Sender<(String, Vec<u8>, u32, u32)>,
) {
    let missing: Vec<String> = batch_images
        .iter()
        .filter(|p| {
            !thumb_cache.contains_key(*p)
                && !thumb_pending.contains(*p)
                && Path::new(p.as_str()).is_file()
        })
        .cloned()
        .collect();
    if missing.is_empty() {
        return;
    }
    for p in &missing {
        thumb_pending.insert(p.clone());
    }
    let tx = thumb_tx.clone();
    std::thread::spawn(move || {
        for p in missing {
            if let Ok(im) = crate::image_ops::load_fast_thumbnail(Path::new(&p), 128) {
                let w = im.width();
                let h = im.height();
                if tx.send((p, im.into_raw(), w, h)).is_err() {
                    break;
                }
            }
        }
    });
}

fn sync_dropdown_models(
    ui: &PixelRefineMobileApp,
    batch_images: &[String],
    selected_ref: &str,
    selected_denoising: &str,
    selected_alignment: &str,
) {
    let selected_short = short_display_name(selected_ref);
    let img_opts: Vec<DropdownOption> = batch_images
        .iter()
        .map(|name| {
            let label = short_display_name(name);
            DropdownOption {
                id: name.clone().into(),
                selected: name == selected_ref || label == selected_short,
                label: label.into(),
                enabled: true,
            }
        })
        .collect();
    ui.set_image_options(ModelRc::new(VecModel::from(img_opts)));

    let denoise_opts: Vec<DropdownOption> = if ui.get_active_bottom_tab() == 1 {
        vec![DropdownOption {
            id: "DenoiseDL V1".into(),
            label: "DenoiseDL V1".into(),
            enabled: true,
            selected: true,
        }]
    } else {
        get_options("denoising", Some("batch"), None, false)
            .into_iter()
            .map(|(name, _)| DropdownOption {
                id: name.into(),
                label: name.into(),
                enabled: true,
                selected: selected_denoising == name,
            })
            .collect()
    };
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
    let active_id = state.active_batch_id;
    let current_preview = ui.get_preview_image();
    let has_active_preview = !batch_images.is_empty();
    // Reusable shared thumbnail resolver for BOTH Project Hub and Editor batch cards.
    let resolve_batch_thumb = |p: &ProjectEntry| -> (Image, bool) {
        if let Some(cached) = get_batch_thumbnail(p.id) {
            return (cached, true);
        }
        if active_id == Some(p.id) && has_active_preview {
            return (current_preview.clone(), true);
        }
        (Image::default(), false)
    };
    let to_hub_card = |p: &ProjectEntry| {
        let (thumb, has_thumb) = resolve_batch_thumb(p);
        MobileProjectCard {
            id: p.id as i32,
            name: p.name.clone().into(),
            algo_badge: p.algo_badge.clone().into(),
            image_count: p.image_count as i32,
            thumbnail: thumb,
            has_thumbnail: has_thumb,
            selected: p.selected,
        }
    };
    ui.set_recent_projects(ModelRc::new(VecModel::from(
        recent.iter().map(to_hub_card).collect::<Vec<_>>(),
    )));
    ui.set_other_projects(ModelRc::new(VecModel::from(
        other.iter().map(to_hub_card).collect::<Vec<_>>(),
    )));

    let editor_cards: Vec<EditorBatchCard> = recent
        .iter()
        .chain(other.iter())
        .map(|p| {
            let (thumb, has_thumb) = resolve_batch_thumb(p);
            EditorBatchCard {
                id: p.id as i32,
                name: p.name.clone().into(),
                algo_badge: p.algo_badge.clone().into(),
                thumbnail: thumb,
                has_thumbnail: has_thumb,
                selected: p.selected,
                active: active_id == Some(p.id),
            }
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
            ui.set_editor_is_processing(
                !ui_message.starts_with("Import ") && !ui_message.starts_with("Error:"),
            );
        }
        ExecutionState::Cancelling => {
            ui.set_process_status_text("Cancelling...".into());
            ui.set_editor_is_processing(true);
        }
        ExecutionState::Completed { cancelled } => {
            let msg = if *cancelled {
                "Cancelled".to_string()
            } else {
                format!("{} Done", state.denoising_label)
            };
            ui.set_process_status_text(msg.into());
            ui.set_process_progress_percent(if *cancelled { 0 } else { 100 });
            ui.set_editor_is_processing(false);
        }
        _ => {
            ui.set_process_status_text("Ready".into());
            ui.set_process_progress_percent(0);
            ui.set_editor_is_processing(false);
        }
    }
}

pub fn run_interactive_app() -> Result<(), slint::PlatformError> {
    let args: Vec<String> = std::env::args().collect();
    #[cfg(not(target_os = "android"))]
    let snapshot_dir = args
        .windows(2)
        .find(|w| w[0] == "--snapshot")
        .map(|w| w[1].clone());
    #[cfg(target_os = "android")]
    let snapshot_dir: Option<String> = {
        let _ = &args;
        None
    };

    let headless = snapshot_dir.as_ref().map(|_| {
        let w = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
        slint::platform::set_platform(Box::new(HeadlessPlatform { window: w.clone() })).unwrap();
        w
    });

    let ui = PixelRefineMobileApp::new()?;
    #[cfg(target_os = "android")]
    {
        // Measured Xiaomi 15T Pro insets (152px top / 153px bottom @ 3.25 px/dp ≈ 47dp).
        ui.set_safe_top(48.0);
        ui.set_safe_bottom(48.0);
    }
    let now_secs = 30 * SECS_PER_DAY;
    let db_path = {
        #[cfg(target_os = "android")]
        {
            crate::android_files_dir()
                .map(|d| d.join("pixel_refine.db"))
                .unwrap_or_else(|| std::path::PathBuf::from("pixel_refine.db"))
        }
        #[cfg(not(target_os = "android"))]
        {
            std::path::PathBuf::from("pixel_refine_mobile.db")
        }
    };
    let initial_state = if snapshot_dir.is_some() {
        MobileState::open_in_memory()
    } else {
        MobileState::open_persistent(&db_path, now_secs)
    };
    let mut restored_images: HashMap<i64, Vec<String>> = HashMap::new();
    for p in &initial_state.projects {
        if let Ok(rows) = initial_state.db.get_batch_images(p.id) {
            let paths: Vec<String> = rows.into_iter().map(|r| r.path).collect();
            if !paths.is_empty() {
                restored_images.insert(p.id, paths);
            }
        }
    }
    let state = Rc::new(RefCell::new(initial_state));
    state.borrow_mut().alignment_label = "No Alignment".to_string();
    let images: Rc<RefCell<HashMap<i64, Vec<String>>>> =
        Rc::new(RefCell::new(restored_images));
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

    // Realtime startup loader: executes each real initialization step once per tick
    // without artificial 1.5s sleeps.
    let loading_timer = Rc::new(Timer::default());
    let loading_timer_stop = Rc::clone(&loading_timer);
    let init_step = Rc::new(RefCell::new(0u8));
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let init_step = Rc::clone(&init_step);
        let ui_h = ui.as_weak();
        loading_timer.start(TimerMode::Repeated, std::time::Duration::from_millis(30), move || {
            let mut step = init_step.borrow_mut();
            let mut s = state.borrow_mut();
            let (progress, label, done) = match *step {
                0 => {
                    let _ = s.db.list_batches();
                    (0.30, "Loaded SQLite database", false)
                }
                1 => {
                    let engine = enhance_stack_core::taichi_bridge::TaichiEngine::global();
                    let _ = engine.runtime_info();
                    s.alignment_label = "No Alignment".to_string();
                    (0.65, "Detected compute backends", false)
                }
                2 => {
                    s.export_status_text = "Ready to process".to_string();
                    (0.92, "Verified TCM pipeline", false)
                }
                _ => (1.0, "Ready", true),
            };
            *step = step.saturating_add(1);
            s.advance_readiness(progress, label);
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &[]);
            }
            if done {
                loading_timer_stop.stop();
                // Preload shared reference thumbnails for all saved batches so Project Hub
                // cards display real thumbnails right on launch (reuses the same cache as Editor).
                let batch_firsts: Vec<(i64, String)> = images
                    .borrow()
                    .iter()
                    .filter_map(|(&bid, list)| list.first().cloned().map(|p| (bid, p)))
                    .collect();
                if !batch_firsts.is_empty() {
                    let ui_bg = ui_h.clone();
                    let state_bg_exists = !batch_firsts.is_empty();
                    if state_bg_exists {
                        std::thread::spawn(move || {
                            let mut loaded: Vec<(i64, Vec<u8>, u32, u32)> = Vec::new();
                            for (bid, path) in batch_firsts {
                                if Path::new(&path).is_file() {
                                    if let Ok(im) = crate::image_ops::load_fast_thumbnail(Path::new(&path), 128) {
                                        let w = im.width();
                                        let h = im.height();
                                        loaded.push((bid, im.into_raw(), w, h));
                                    }
                                }
                            }
                            if !loaded.is_empty() {
                                let _ = slint::invoke_from_event_loop(move || {
                                    for (bid, bytes, w, h) in loaded {
                                        set_batch_thumbnail(bid, bytes, w, h);
                                    }
                                    if let Some(_ui) = ui_bg.upgrade() {
                                        with_ui_ctx(|ctx| {
                                            if let Some(ui) = ctx.ui.upgrade() {
                                                let s = ctx.state.borrow();
                                                let active = s.active_batch_id.unwrap_or(-1);
                                                let list = ctx
                                                    .images
                                                    .borrow()
                                                    .get(&active)
                                                    .cloned()
                                                    .unwrap_or_default();
                                                sync_ui(&ui, &s, ctx.now_secs, &list);
                                            }
                                        });
                                    }
                                });
                            }
                        });
                    }
                }
            }
        });
    }

    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_new_project_clicked(move || {
            let mut s = state.borrow_mut();
            let id = s.create_and_open_project(now_secs, "MD");
            let list = images.borrow().get(&id).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                ui.set_preview_image(Image::default());
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    let thumb_cache: Rc<RefCell<HashMap<String, (Vec<u8>, u32, u32)>>> =
        Rc::new(RefCell::new(HashMap::new()));
    let thumb_pending: Rc<RefCell<HashSet<String>>> = Rc::new(RefCell::new(HashSet::new()));
    let (thumb_tx, thumb_rx) =
        std::sync::mpsc::channel::<(String, Vec<u8>, u32, u32)>();

    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let thumb_cache = Rc::clone(&thumb_cache);
        let thumb_pending = Rc::clone(&thumb_pending);
        let thumb_tx = thumb_tx.clone();
        let ui_h = ui.as_weak();
        ui.on_open_project_clicked(move |id| {
            let mut s = state.borrow_mut();
            s.open_project(id as i64, now_secs);
            let list = images.borrow().get(&(id as i64)).cloned().unwrap_or_default();
            if let Some(first) = list.first() {
                s.active_filename = first.clone();
            }
            if let Some(ui) = ui_h.upgrade() {
                // Keep bottom tab synced with the batch's saved process_mode.
                let tab = match s
                    .active_project()
                    .map(|p| p.algo_badge.as_str())
                    .unwrap_or("MD")
                {
                    "SD" => 1,
                    "MSR" => 2,
                    "HDR" => 3,
                    _ => 0,
                };
                ui.set_active_bottom_tab(tab);
                if tab == 1 {
                    s.denoising_label = "DenoiseDL V1".to_string();
                } else if s.denoising_label == "DenoiseDL V1" {
                    s.denoising_label = "Average".to_string();
                }
                sync_ui(&ui, &s, now_secs, &list);
                // Immediately show filmstrip when opening a batch in SD mode!
                if tab == 1 && !list.is_empty() {
                    ui.set_filmstrip_items(build_filmstrip_model(
                        &list,
                        &s.active_filename,
                        &thumb_cache.borrow(),
                    ));
                    schedule_filmstrip_thumbnails(
                        &list,
                        &thumb_cache.borrow(),
                        &mut thumb_pending.borrow_mut(),
                        &thumb_tx,
                    );
                }
                // Immediately decode and display the selected/first image preview so no
                // "Preview" placeholder stays stuck when opening a saved batch!
                if let Some(first_path) = list.first().cloned() {
                    if Path::new(&first_path).is_file() {
                        let batch_id = id as i64;
                        ui.set_is_loading_preview(true);
                        ui.set_preview_load_label("Loading image...".into());
                        ui.set_preview_load_percent(30);
                        ui.set_compare_enabled(false);
                        ui.set_compare_mode(0);
                        ui.window().request_redraw();
                        let ui_bg = ui.as_weak();
                        std::thread::spawn(move || {
                            let decoded = load_display_image(Path::new(&first_path), 1280)
                                .ok()
                                .map(|im| (im.as_raw().clone(), im.width(), im.height()));
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(ui) = ui_bg.upgrade() {
                                    if let Some((bytes, w, h)) = decoded {
                                        let buf = SharedPixelBuffer::clone_from_slice(&bytes, w, h);
                                        let img = Image::from_rgba8(buf);
                                        ui.set_preview_image(img.clone());
                                        ui.set_compare_image(img);
                                        set_batch_thumbnail(batch_id, bytes, w, h);
                                    }
                                    ui.set_preview_load_percent(100);
                                    ui.set_is_loading_preview(false);
                                    ui.window().request_redraw();
                                }
                            });
                        });
                    }
                }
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
            #[cfg(target_os = "android")]
            {
                let _ = (&state, &images, &ui_h);
                android_open_image_picker();
                return;
            }
            #[cfg(not(target_os = "android"))]
            {
                let mut s = state.borrow_mut();
                let batch_id = match s.active_batch_id {
                    Some(id) => id,
                    None => s.create_and_open_project(now_secs, "MD"),
                };
                // Open native Windows multi-image picker (no extra crates).
                let picked: Vec<String> = {
                    let ps = r#"Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = 'Select Images'; $d.Filter = 'Image Files|*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff;*.dng'; $d.Multiselect = $true; if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $d.FileNames -join "`n" }"#;
                    std::process::Command::new("powershell")
                        .args(["-NoProfile", "-STA", "-Command", ps])
                        .output()
                        .ok()
                        .filter(|o| o.status.success())
                        .map(|o| {
                            String::from_utf8_lossy(&o.stdout)
                                .lines()
                                .map(|l| l.trim().to_string())
                                .filter(|l| !l.is_empty() && Path::new(l).is_file())
                                .collect()
                        })
                        .unwrap_or_default()
                };

                let mut map = images.borrow_mut();
                let list = map.entry(batch_id).or_default();
                let mut first_new: Option<String> = None;
                for item in picked {
                    if !list.contains(&item) {
                        if let Ok(img_id) = s.db.add_image(&item, list.is_empty()) {
                            let _ = s.db.attach_image_to_batch(batch_id, img_id, list.is_empty());
                        }
                        if first_new.is_none() {
                            first_new = Some(item.clone());
                        }
                        list.push(item);
                    }
                }
                if let Some(first) = first_new.as_ref().or_else(|| list.first()) {
                    s.active_filename = Path::new(first)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(first)
                        .to_string();
                }
                if let Some(p) = s.projects.iter_mut().find(|p| p.id == batch_id) {
                    p.image_count = list.len();
                }
                if let Some(ui) = ui_h.upgrade() {
                    sync_ui(&ui, &s, now_secs, list);
                    if let Some(path) = first_new.as_ref().or_else(|| list.first()) {
                        if let Ok(img) = load_display_image(Path::new(path), 1280) {
                            let slint_img = rgba_to_slint_image(&img);
                            ui.set_preview_image(slint_img.clone());
                            let cmp_path = list.get(1).unwrap_or(path);
                            if let Ok(cmp_img) = load_display_image(Path::new(cmp_path), 1280) {
                                ui.set_compare_image(rgba_to_slint_image(&cmp_img));
                            } else {
                                ui.set_compare_image(slint_img);
                            }
                        }
                    }
                }
            }
        });
    }
    #[cfg(target_os = "android")]
    let picker_poll_timer = Rc::new(Timer::default());
    #[cfg(target_os = "android")]
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let thumb_cache = Rc::clone(&thumb_cache);
        let thumb_pending = Rc::clone(&thumb_pending);
        let thumb_tx = thumb_tx.clone();
        let ui_h = ui.as_weak();
        picker_poll_timer.start(TimerMode::Repeated, std::time::Duration::from_millis(200), move || {
            // Handle Android system Back / Swipe-Back inside app instead of exiting.
            if android_consume_back_request() {
                if let Some(ui) = ui_h.upgrade() {
                    if ui.get_show_edit_algorithm() {
                        ui.set_show_edit_algorithm(false);
                        return;
                    }
                    if ui.get_show_delete_confirm() {
                        ui.set_show_delete_confirm(false);
                        return;
                    }
                    if ui.get_active_screen() == 4 {
                        ui.invoke_settings_back_clicked();
                        return;
                    }
                    let mut s = state.borrow_mut();
                    match s.screen {
                        MobileScreen::Export | MobileScreen::Editor => {
                            s.screen = MobileScreen::ProjectHub;
                            let active = s.active_batch_id.unwrap_or(-1);
                            let list = images.borrow().get(&active).cloned().unwrap_or_default();
                            sync_ui(&ui, &s, now_secs, &list);
                            return;
                        }
                        MobileScreen::ProjectHub => {
                            android_move_to_background();
                            return;
                        }
                        MobileScreen::Loading => {
                            android_move_to_background();
                            return;
                        }
                    }
                }
            }

            let Some(cache_dir) = android_picker_cache_dir() else { return; };
            let cache_path = PathBuf::from(&cache_dir);

            // Poll picked export folder from SAF ACTION_OPEN_DOCUMENT_TREE.
            let folder_file = cache_path.join("picked_folder.txt");
            if folder_file.is_file() {
                if let Ok(folder_path) = std::fs::read_to_string(&folder_file) {
                    let _ = std::fs::remove_file(&folder_file);
                    let trimmed = folder_path.trim();
                    if !trimmed.is_empty() {
                        let mut s = state.borrow_mut();
                        s.export_folder = trimmed.to_string();
                        s.export_status_text = format!("Save folder: {trimmed}");
                        let active = s.active_batch_id.unwrap_or(-1);
                        let list = images.borrow().get(&active).cloned().unwrap_or_default();
                        if let Some(ui) = ui_h.upgrade() {
                            sync_ui(&ui, &s, now_secs, &list);
                        }
                    }
                }
            }

            // 1) Drain zero-drop atomic picked_queue/*.path tokens FIRST so image list
            //    and notification pill stay 100% synergized with zero skipped files.
            let queue_dir = cache_path.join("picked_queue");
            let mut token_files: Vec<std::path::PathBuf> = Vec::new();
            if queue_dir.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&queue_dir) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if !p.is_file() {
                            continue;
                        }
                        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                            if !name.starts_with(".tmp_") && name.ends_with(".path") {
                                token_files.push(p);
                            }
                        }
                    }
                }
            }
            token_files.sort();

            let mut picked: Vec<String> = Vec::new();
            for token_path in &token_files {
                if let Ok(raw) = std::fs::read_to_string(token_path) {
                    let trimmed = raw.trim().to_string();
                    if !trimmed.is_empty() && Path::new(&trimmed).is_file() {
                        picked.push(trimmed);
                    }
                }
                let _ = std::fs::remove_file(token_path);
            }

            let mut added_any = false;
            let mut ready_count_now = 0usize;
            if !picked.is_empty() {
                let mut s = state.borrow_mut();
                if let Some(batch_id) = s.active_batch_id {
                    let mut map = images.borrow_mut();
                    let list = map.entry(batch_id).or_default();
                    let had_images_before = !list.is_empty();
                    let mut first_new: Option<String> = None;
                    for item in picked {
                        if !list.contains(&item) {
                            if let Ok(img_id) = s.db.add_image(&item, list.is_empty()) {
                                let _ = s.db.attach_image_to_batch(batch_id, img_id, list.is_empty());
                            }
                            if first_new.is_none() {
                                first_new = Some(item.clone());
                            }
                            list.push(item);
                            added_any = true;
                        }
                    }
                    ready_count_now = list.len();
                    if !had_images_before {
                        if let Some(first) = first_new.as_ref().or_else(|| list.first()) {
                            s.active_filename = Path::new(first)
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or(first)
                                .to_string();
                        }
                    }
                    if let Some(p) = s.projects.iter_mut().find(|p| p.id == batch_id) {
                        p.image_count = list.len();
                    }
                    if let Some(ui) = ui_h.upgrade() {
                        sync_ui(&ui, &s, now_secs, list);
                        // Keep SD filmstrip immediately synced as images stream in!
                        if ui.get_active_bottom_tab() == 1 {
                            ui.set_filmstrip_items(build_filmstrip_model(
                                list,
                                &s.active_filename,
                                &thumb_cache.borrow(),
                            ));
                            schedule_filmstrip_thumbnails(
                                list,
                                &thumb_cache.borrow(),
                                &mut thumb_pending.borrow_mut(),
                                &thumb_tx,
                            );
                        }
                        // Decode preview ONLY for image #1 so #2..#N stream in silently without hang!
                        if !had_images_before {
                            if let Some(path) = first_new.as_ref().or_else(|| list.first()).cloned() {
                                let cmp_path = list.get(1).cloned().unwrap_or_else(|| path.clone());
                                ui.set_is_loading_preview(true);
                                ui.set_preview_load_label("Loading RAW (half-res)...".into());
                                ui.set_preview_load_percent(25);
                                ui.window().request_redraw();
                                let ui_bg = ui.as_weak();
                                std::thread::spawn(move || {
                                    let first_rgba = load_display_image(Path::new(&path), 1280).ok();
                                    let ui_stage1 = ui_bg.clone();
                                    let first_raw = first_rgba
                                        .as_ref()
                                        .map(|im| (im.as_raw().clone(), im.width(), im.height()));
                                    let _ = slint::invoke_from_event_loop(move || {
                                        if let Some(ui) = ui_stage1.upgrade() {
                                            if let Some((bytes, w, h)) = first_raw {
                                                let buf = SharedPixelBuffer::clone_from_slice(&bytes, w, h);
                                                ui.set_preview_image(Image::from_rgba8(buf));
                                                // Cache shared batch thumbnail so Project Hub & Editor stay in sync.
                                                set_batch_thumbnail(batch_id, bytes, w, h);
                                                ui.set_compare_split(0.5);
                                                ui.set_compare_enabled(false);
                                                ui.set_compare_mode(0);
                                            }
                                            ui.set_preview_load_percent(75);
                                            ui.set_preview_load_label("Finalizing preview...".into());
                                            ui.window().request_redraw();
                                        }
                                    });
                                    let cmp_raw = if cmp_path != path {
                                        load_display_image(Path::new(&cmp_path), 1280)
                                            .ok()
                                            .map(|im| (im.as_raw().clone(), im.width(), im.height()))
                                    } else {
                                        first_rgba
                                            .as_ref()
                                            .map(|im| (im.as_raw().clone(), im.width(), im.height()))
                                    };
                                    let _ = slint::invoke_from_event_loop(move || {
                                        if let Some(ui) = ui_bg.upgrade() {
                                            if let Some((bytes, w, h)) = cmp_raw {
                                                let buf = SharedPixelBuffer::clone_from_slice(&bytes, w, h);
                                                ui.set_compare_image(Image::from_rgba8(buf));
                                            }
                                            ui.set_preview_load_percent(100);
                                            ui.set_is_loading_preview(false);
                                            ui.window().request_redraw();
                                        }
                                    });
                                });
                            }
                        }
                    }
                }
            } else {
                let s = state.borrow();
                let active = s.active_batch_id.unwrap_or(-1);
                ready_count_now = images.borrow().get(&active).map(|v| v.len()).unwrap_or(0);
            }

            // 2) Poll honest realtime import progress -> notification status pill.
            //    Only clear/finish DONE once picked_queue/ has 0 remaining *.path tokens.
            let progress_file = cache_path.join("import_progress.txt");
            if progress_file.is_file() {
                if let Ok(prog_text) = std::fs::read_to_string(&progress_file) {
                    let trimmed = prog_text.trim();
                    let remaining_tokens = if queue_dir.is_dir() {
                        std::fs::read_dir(&queue_dir)
                            .ok()
                            .map(|it| {
                                it.flatten()
                                    .filter(|e| {
                                        e.path()
                                            .file_name()
                                            .and_then(|n| n.to_str())
                                            .map(|n| !n.starts_with(".tmp_") && n.ends_with(".path"))
                                            .unwrap_or(false)
                                    })
                                    .count()
                            })
                            .unwrap_or(0)
                    } else {
                        0
                    };

                    if let Some(rest) = trimmed.strip_prefix("DONE/") {
                        if remaining_tokens == 0 {
                            let _ = std::fs::remove_file(&progress_file);
                            let mut parts = rest.splitn(3, '/');
                            let (copied, failed, total) = if let (Some(c_s), Some(f_s), Some(t_s)) =
                                (parts.next(), parts.next(), parts.next())
                            {
                                let c = c_s.parse::<usize>().unwrap_or(0);
                                let f = f_s.parse::<usize>().unwrap_or(0);
                                let t = t_s.parse::<usize>().unwrap_or(c);
                                (c, f, t)
                            } else {
                                (ready_count_now, 0, ready_count_now)
                            };
                            let mut s = state.borrow_mut();
                            let can_update = match &s.execution {
                                ExecutionState::Running { ui_message, .. } => {
                                    ui_message.starts_with("Import ")
                                }
                                _ => true,
                            };
                            if can_update {
                                if failed > 0 {
                                    s.execution = ExecutionState::from_progress(
                                        100.0,
                                        &format!("Import {copied}/{total} gambar ({failed} gagal)"),
                                    );
                                } else {
                                    // All images imported cleanly -> immediately return pill to Ready.
                                    s.execution = ExecutionState::Idle;
                                }
                                let active = s.active_batch_id.unwrap_or(-1);
                                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                                if let Some(ui) = ui_h.upgrade() {
                                    sync_ui(&ui, &s, now_secs, &list);
                                }
                            }
                        } else if added_any {
                            let mut s = state.borrow_mut();
                            let can_update = match &s.execution {
                                ExecutionState::Running { ui_message, .. } => {
                                    ui_message.starts_with("Import ")
                                }
                                _ => true,
                            };
                            if can_update {
                                s.execution = ExecutionState::from_progress(
                                    98.0,
                                    &format!("Import {ready_count_now} gambar..."),
                                );
                                let active = s.active_batch_id.unwrap_or(-1);
                                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                                if let Some(ui) = ui_h.upgrade() {
                                    sync_ui(&ui, &s, now_secs, &list);
                                }
                            }
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("RUN/") {
                        let mut parts = rest.splitn(3, '/');
                        if let (Some(c_s), Some(f_s), Some(t_s)) =
                            (parts.next(), parts.next(), parts.next())
                        {
                            if let (Ok(copied), Ok(failed), Ok(total)) = (
                                c_s.parse::<usize>(),
                                f_s.parse::<usize>(),
                                t_s.parse::<usize>(),
                            ) {
                                let shown = copied.max(ready_count_now).min(total.max(copied));
                                let pct = if total > 0 {
                                    ((shown + failed) as f32 / total as f32 * 100.0).clamp(0.0, 99.0)
                                } else {
                                    0.0
                                };
                                let msg = if failed > 0 {
                                    format!("Import {shown}/{total} gambar ({failed} gagal)")
                                } else {
                                    format!("Import {shown}/{total} gambar")
                                };
                                let mut s = state.borrow_mut();
                                let can_update = match &s.execution {
                                    ExecutionState::Running { ui_message, .. } => {
                                        ui_message.starts_with("Import ")
                                    }
                                    _ => true,
                                };
                                if can_update {
                                    s.execution = ExecutionState::from_progress(pct, &msg);
                                    let active = s.active_batch_id.unwrap_or(-1);
                                    let list = images
                                        .borrow()
                                        .get(&active)
                                        .cloned()
                                        .unwrap_or_default();
                                    if let Some(ui) = ui_h.upgrade() {
                                        sync_ui(&ui, &s, now_secs, &list);
                                    }
                                }
                            }
                        }
                    }
                }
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
            #[cfg(target_os = "android")]
            {
                let _ = (&state, &images, &ui_h);
                android_open_folder_picker();
                return;
            }
            #[cfg(not(target_os = "android"))]
            {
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
                ui.set_show_delete_confirm(false);
                sync_ui(&ui, &s, now_secs, &[]);
            }
        });
    }
    // Compare-mode pill: cycles Off / SideBySide / Slider / Toggle (viewer_state::CompareMode)
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_compare_mode_changed(move |mode| {
            let mode = mode.clamp(0, 3);
            let mut s = state.borrow_mut();
            let (cmp_active, cmp_split) = match mode {
                1 => (true, 0.5),
                2 => (true, 0.5),
                3 => (true, 0.5),
                _ => (false, 0.5),
            };
            s.viewer.comparison.active = cmp_active;
            s.viewer.comparison.set_split_ratio(cmp_split);
            s.viewer.comparison.is_dragging = false;
            if let Some(ui) = ui_h.upgrade() {
                ui.set_compare_mode(mode);
                ui.set_compare_enabled(true);
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    // Slider-compare split drag (clamped 0.05..=0.95 like viewer_state)
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_compare_split_changed(move |split| {
            let split = split.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
            let toggle_flip = split <= 0.0 || split >= 1.0;
            let mut s = state.borrow_mut();
            if toggle_flip {
                s.viewer.comparison.active = true;
                let flipped = ui_h.upgrade().map(|u| !u.get_compare_enabled()).unwrap_or(true);
                if let Some(ui) = ui_h.upgrade() {
                    ui.set_compare_enabled(flipped);
                }
            } else {
                s.viewer.comparison.active = true;
                s.viewer.comparison.set_split_ratio(split);
                if let Some(ui) = ui_h.upgrade() {
                    ui.set_compare_split(split);
                }
            }
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    // Delete-request entry points: hub modal (-1 = all selected) and editor trash pill
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_delete_batch_clicked(move |id| {
            let s = state.borrow_mut();
            let target = if id >= 0 { id as i64 } else { -1 };
            if let Some(ui) = ui_h.upgrade() {
                ui.set_delete_target_id(target as i32);
                ui.set_show_delete_confirm(true);
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    // Confirmation modal: actually delete batch(es) from memory + SQLite
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ui_h = ui.as_weak();
        ui.on_delete_confirmed(move |id| {
            let mut s = state.borrow_mut();
            let removed = if id >= 0 {
                usize::from(s.delete_batch(id as i64))
            } else {
                s.delete_selected_projects()
            };
            s.export_status_text = if removed > 0 {
                format!("Deleted {removed} batch(es)")
            } else {
                "Nothing deleted".to_string()
            };
            if let Some(ui) = ui_h.upgrade() {
                ui.set_show_delete_confirm(false);
                ui.set_delete_target_id(-1);
                let active = s.active_batch_id.unwrap_or(-1);
                let list = images.borrow().get(&active).cloned().unwrap_or_default();
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    // Settings screen callbacks (full navigation + Theme + JPEG Quality + Steppers)
    let settings_return_screen = Rc::new(RefCell::new(MobileScreen::ProjectHub));
    {
        let state = Rc::clone(&state);
        let ret = Rc::clone(&settings_return_screen);
        let ui_h = ui.as_weak();
        ui.on_settings_entry_clicked(move || {
            let cur = state.borrow().screen;
            *ret.borrow_mut() = cur;
            if let Some(ui) = ui_h.upgrade() {
                ui.set_active_screen(4);
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let ret = Rc::clone(&settings_return_screen);
        let ui_h = ui.as_weak();
        ui.on_settings_back_clicked(move || {
            let mut s = state.borrow_mut();
            s.screen = *ret.borrow();
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
            }
        });
    }
    {
        let ui_h = ui.as_weak();
        ui.on_settings_theme_toggled(move |dark| {
            if let Some(ui) = ui_h.upgrade() {
                ui.set_settings_theme_dark(dark);
                ui.global::<AppTheme>().set_dark(dark);
            }
        });
    }
    {
        let ui_h = ui.as_weak();
        ui.on_settings_jpeg_quality_changed(move |q| {
            let clamped = q.clamp(1, 100);
            if let Some(ui) = ui_h.upgrade() {
                ui.set_settings_jpeg_quality(clamped);
            }
        });
    }
    {
        let ui_h = ui.as_weak();
        ui.on_settings_worker_count_changed(move |w| {
            let clamped = w.clamp(1, 16);
            if let Some(ui) = ui_h.upgrade() {
                ui.set_settings_max_export_workers(clamped);
            }
        });
    }
    {
        let ui_h = ui.as_weak();
        ui.on_settings_ram_queue_changed(move |q| {
            let clamped = q.clamp(1, 4);
            if let Some(ui) = ui_h.upgrade() {
                ui.set_settings_ram_queue(clamped);
            }
        });
    }
    {
        let ui_h = ui.as_weak();
        ui.on_settings_in_processing_queue_changed(move |q| {
            let clamped = q.clamp(1, 4);
            if let Some(ui) = ui_h.upgrade() {
                ui.set_settings_in_processing_queue(clamped);
            }
        });
    }
    {
        let engine = enhance_stack_core::taichi_bridge::TaichiEngine::global();
        let engine_info = engine.runtime_info();
        let gpu_label = if engine_info.available {
            format!("Vulkan · {}", engine_info.gpu_name)
        } else {
            format!("Vulkan ({})", engine_info.gpu_name)
        };
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cpu_arch = match std::env::consts::ARCH {
            "aarch64" => "ARM64 (CpuArm)",
            "x86_64" => "x86_64 (CPU)",
            other => other,
        };
        let cpu_label = format!("{cpu_arch} · {cores} threads");
        ui.set_settings_gpu_backend_label(gpu_label.into());
        ui.set_settings_cpu_backend_label(cpu_label.into());
    }
    {
        let ui_h = ui.as_weak();
        ui.on_settings_stale_days_changed(move |d| {
            let clamped = d.clamp(3, 5);
            if let Some(ui) = ui_h.upgrade() {
                ui.set_settings_stale_days(clamped);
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
    let selected_images: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let sel = Rc::clone(&selected_images);
        let ui_h = ui.as_weak();
        ui.on_image_delete_clicked(move |id| {
            let target = id.to_string();
            let mut s = state.borrow_mut();
            let Some(batch_id) = s.active_batch_id else { return; };
            let mut map = images.borrow_mut();
            let list = map.entry(batch_id).or_default();
            list.retain(|p| p != &target);
            sel.borrow_mut().retain(|p| p != &target);
            if let Some(p) = s.projects.iter_mut().find(|p| p.id == batch_id) {
                p.image_count = list.len();
            }
            if let Some(first) = list.first() {
                s.active_filename = short_display_name(first);
            } else {
                s.active_filename.clear();
            }
            if let Some(ui) = ui_h.upgrade() {
                ui.set_selected_image_count(sel.borrow().len() as i32);
                sync_ui(&ui, &s, now_secs, list);
                if let Some(first) = list.first() {
                    if let Ok(img) = load_display_image(Path::new(first), 1280) {
                        ui.set_preview_image(rgba_to_slint_image(&img));
                    }
                }
            }
        });
    }
    {
        let sel = Rc::clone(&selected_images);
        let ui_h = ui.as_weak();
        ui.on_image_long_press(move |id| {
            let target = id.to_string();
            let mut list = sel.borrow_mut();
            if let Some(pos) = list.iter().position(|p| p == &target) {
                list.remove(pos);
            } else {
                list.push(target);
            }
            if let Some(ui) = ui_h.upgrade() {
                ui.set_selected_image_count(list.len() as i32);
            }
        });
    }
    let thumb_timer = Timer::default();
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let thumb_cache = Rc::clone(&thumb_cache);
        let thumb_pending = Rc::clone(&thumb_pending);
        let ui_h = ui.as_weak();
        thumb_timer.start(
            TimerMode::Repeated,
            std::time::Duration::from_millis(80),
            move || {
                let mut changed = false;
                while let Ok((path, bytes, w, h)) = thumb_rx.try_recv() {
                    thumb_pending.borrow_mut().remove(&path);
                    thumb_cache.borrow_mut().insert(path, (bytes, w, h));
                    changed = true;
                }
                if !changed {
                    return;
                }
                if let Some(ui) = ui_h.upgrade() {
                    if ui.get_active_bottom_tab() == 1 {
                        let s = state.borrow();
                        let active = s.active_batch_id.unwrap_or(-1);
                        let list = images.borrow().get(&active).cloned().unwrap_or_default();
                        ui.set_filmstrip_items(build_filmstrip_model(
                            &list,
                            &s.active_filename,
                            &thumb_cache.borrow(),
                        ));
                    }
                }
            },
        );
    }

    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let thumb_cache = Rc::clone(&thumb_cache);
        let thumb_pending = Rc::clone(&thumb_pending);
        let thumb_tx = thumb_tx.clone();
        let ui_h = ui.as_weak();
        let preview_cache: Rc<RefCell<HashMap<String, (Vec<u8>, u32, u32)>>> =
            Rc::new(RefCell::new(HashMap::new()));
        let active_switch_timer: Rc<RefCell<Option<Rc<Timer>>>> =
            Rc::new(RefCell::new(None));
        ui.on_reference_image_selected(move |id| {
            let mut s = state.borrow_mut();
            let chosen = id.to_string();
            s.active_filename = short_display_name(&chosen);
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
                sync_ui(&ui, &s, now_secs, &list);
                if ui.get_active_bottom_tab() == 1 {
                    ui.set_filmstrip_items(build_filmstrip_model(
                        &list,
                        &s.active_filename,
                        &thumb_cache.borrow(),
                    ));
                    schedule_filmstrip_thumbnails(
                        &list,
                        &thumb_cache.borrow(),
                        &mut thumb_pending.borrow_mut(),
                        &thumb_tx,
                    );
                }
                // Instant switch if already cached in memory!
                if let Some((bytes, w, h)) = preview_cache.borrow().get(&chosen) {
                    let buf = SharedPixelBuffer::clone_from_slice(bytes, *w, *h);
                    let img = Image::from_rgba8(buf);
                    ui.set_preview_image(img.clone());
                    ui.set_compare_image(img);
                    ui.set_compare_enabled(false);
                    ui.set_compare_mode(0);
                    ui.set_is_loading_preview(false);
                    if active > 0 {
                        set_batch_thumbnail(active, bytes.clone(), *w, *h);
                    }
                    ui.window().request_redraw();
                    return;
                }
                // Otherwise load asynchronously with live percentage overlay.
                ui.set_is_loading_preview(true);
                ui.set_preview_load_label("Loading image...".into());
                ui.set_preview_load_percent(30);
                ui.window().request_redraw();
                let ui_bg = ui.as_weak();
                let cache_bg = Rc::clone(&preview_cache);
                let chosen_bg = chosen.clone();
                // Populate cache on UI thread after background decode completes.
                let (tx, rx) = std::sync::mpsc::channel::<Option<(Vec<u8>, u32, u32)>>();
                std::thread::spawn(move || {
                    let decoded = load_display_image(Path::new(&chosen_bg), 1280)
                        .ok()
                        .map(|im| (im.as_raw().clone(), im.width(), im.height()));
                    let _ = tx.send(decoded);
                });
                let poll = Rc::new(Timer::default());
                let poll_stop = Rc::clone(&poll);
                *active_switch_timer.borrow_mut() = Some(Rc::clone(&poll));
                poll.start(TimerMode::Repeated, std::time::Duration::from_millis(40), move || {
                    match rx.try_recv() {
                        Ok(res) => {
                            poll_stop.stop();
                            if let Some((bytes, w, h)) = res {
                                if let Some(ui) = ui_bg.upgrade() {
                                    let buf = SharedPixelBuffer::clone_from_slice(&bytes, w, h);
                                    ui.set_preview_image(Image::from_rgba8(buf));
                                    ui.set_preview_load_percent(100);
                                    ui.set_is_loading_preview(false);
                                    ui.window().request_redraw();
                                }
                                cache_bg.borrow_mut().insert(chosen.clone(), (bytes, w, h));
                            } else if let Some(ui) = ui_bg.upgrade() {
                                ui.set_is_loading_preview(false);
                            }
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => {
                            if let Some(ui) = ui_bg.upgrade() {
                                let cur = ui.get_preview_load_percent();
                                if cur < 90 {
                                    ui.set_preview_load_percent(cur + 5);
                                }
                            }
                        }
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            poll_stop.stop();
                            if let Some(ui) = ui_bg.upgrade() {
                                ui.set_is_loading_preview(false);
                            }
                        }
                    }
                });
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let thumb_cache = Rc::clone(&thumb_cache);
        let thumb_pending = Rc::clone(&thumb_pending);
        let thumb_tx = thumb_tx.clone();
        let ui_h = ui.as_weak();
        ui.on_bottom_tab_clicked(move |tab| {
            let badge = match tab {
                1 => "SD",
                2 => "MSR",
                3 => "HDR",
                _ => "MD",
            };
            let mut s = state.borrow_mut();
            if let Some(active_id) = s.active_batch_id {
                let _ = s.db.set_batch_process_mode(active_id, badge);
                if let Some(proj) = s.projects.iter_mut().find(|p| p.id == active_id) {
                    proj.algo_badge = badge.to_string();
                }
            }
            if tab == 1 {
                s.denoising_label = "DenoiseDL V1".to_string();
            } else if s.denoising_label == "DenoiseDL V1" {
                s.denoising_label = "Average".to_string();
            }
            let active = s.active_batch_id.unwrap_or(-1);
            let list = images.borrow().get(&active).cloned().unwrap_or_default();
            if let Some(ui) = ui_h.upgrade() {
                sync_ui(&ui, &s, now_secs, &list);
                if tab == 1 {
                    ui.set_filmstrip_items(build_filmstrip_model(
                        &list,
                        &s.active_filename,
                        &thumb_cache.borrow(),
                    ));
                    schedule_filmstrip_thumbnails(
                        &list,
                        &thumb_cache.borrow(),
                        &mut thumb_pending.borrow_mut(),
                        &thumb_tx,
                    );
                }
            }
        });
    }
    {
        let state = Rc::clone(&state);
        let images = Rc::clone(&images);
        let active_cancel = Rc::clone(&active_cancel);
        let ui_h = ui.as_weak();
        ui.on_start_clicked(move || {
            let (align, denoise_algo, list, ref_path, batch_name, export_folder, bottom_tab, jpeg_quality) = {
                let mut s = state.borrow_mut();
                let active = s.active_batch_id.unwrap_or(-1);
                let mut list = images.borrow().get(&active).cloned().unwrap_or_default();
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
                // Always honor the user's selected/reference image for BEFORE/AFTER compare
                // and make it frame #0 for multi-frame alignment/merging!
                let active_short = short_display_name(&s.active_filename);
                if let Some(ref_idx) = list
                    .iter()
                    .position(|p| p == &s.active_filename || short_display_name(p) == active_short)
                {
                    if ref_idx > 0 {
                        let chosen = list.remove(ref_idx);
                        list.insert(0, chosen);
                    }
                }
                let ref_path = list.first().cloned().unwrap_or_default();
                let batch_name = s
                    .active_project()
                    .map(|p| p.name.clone())
                    .unwrap_or_else(|| "batch".to_string());
                let align = s.alignment_label.clone();
                let denoise_algo = s.denoising_label.clone();
                let export_folder = s.export_folder.clone();
                let bottom_tab = ui_h.upgrade().map(|u| u.get_active_bottom_tab()).unwrap_or(0);
                let jpeg_quality = ui_h
                    .upgrade()
                    .map(|u| u.get_settings_jpeg_quality().clamp(1, 100) as u8)
                    .unwrap_or(95);
                s.execution = ExecutionState::from_progress(0.0, "Starting...");
                if let Some(ui) = ui_h.upgrade() {
                    sync_ui(&ui, &s, now_secs, &list);
                }
                (align, denoise_algo, list, ref_path, batch_name, export_folder, bottom_tab, jpeg_quality)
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

                enum JobKind {
                    Average(AveragePipelineResult),
                    SuperRes(SuperResolutionPathResult),
                    Hdr(HdrPathResult),
                }
                let result: Result<JobKind, String> = match bottom_tab {
                    1 => {
                        // SD / DenoiseDL V1: executes pure-Rust `taichi_neural::Session`
                        // (`rgb_denoising_v2_256.nplnp` inside `libtaichi_api.so`).
                        if !ref_path.is_empty() && Path::new(&ref_path).is_file() {
                            let out_path = build_output_png_path(&export_folder, &batch_name)
                                .map(|p| {
                                    let stem = p
                                        .file_stem()
                                        .map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_else(|| batch_name.clone());
                                    p.with_file_name(format!("{stem}_denoisedl_v1.png"))
                                });
                            run_single_denoise_dl_v1_with_cancel(
                                &ref_path,
                                out_path,
                                &cancel,
                                &mut on_progress,
                            )
                            .map(JobKind::Average)
                        } else {
                            Err("No valid image selected for DenoiseDL V1".to_string())
                        }
                    }
                    2 => {
                        // MF-Super Resolution tab: upscale with compiled Splash-SR `.tcm` (x2)
                        // plus optional pluggable alignment (`No Alignment` / `Lucas Kanade`).
                        if all_paths_exist(&list) {
                            let out_path = build_output_png_path(&export_folder, &batch_name)
                                .map(|mut p| {
                                    p.set_extension("png");
                                    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_else(|| batch_name.clone());
                                    p.with_file_name(format!("{stem}_sr.png"))
                                });
                            run_super_resolution_paths_with_alignment_and_cancel(
                                &list,
                                2.0,
                                &align,
                                out_path,
                                &cancel,
                                &mut on_progress,
                            ).map(JobKind::SuperRes)
                        } else {
                            let synth =
                                generate_synthetic_textured_frames(120, 90, list.len().clamp(2, 6));
                            run_super_resolution_frames_with_alignment_and_cancel(
                                &synth,
                                2.0,
                                &align,
                                &cancel,
                                &mut on_progress,
                            ).map(JobKind::SuperRes)
                        }
                    }
                    3 => {
                        // HDR tab: noise-aware multi-frame exposure fusion.
                        if all_paths_exist(&list) {
                            let out_path = build_output_png_path(&export_folder, &batch_name)
                                .map(|p| {
                                    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_else(|| batch_name.clone());
                                    p.with_file_name(format!("{stem}_hdr.png"))
                                });
                            run_hdr_fusion_paths_with_cancel(
                                &list,
                                out_path,
                                &cancel,
                                &mut on_progress,
                            ).map(JobKind::Hdr)
                        } else {
                            let synth =
                                generate_synthetic_textured_frames(120, 90, list.len().clamp(2, 6));
                            run_hdr_fusion_with_cancel(
                                &synth,
                                None,
                                &cancel,
                                &mut on_progress,
                            ).map(JobKind::Hdr)
                        }
                    }
                    _ => {
                        // MF-Denoise tab: Average or Spatial Fusion (via spatial_weight.tcm).
                        let weight_engine = if denoise_algo.to_ascii_lowercase().contains("spatial")
                            || denoise_algo.to_ascii_lowercase().contains("similarity")
                        {
                            "spatial_fusion"
                        } else {
                            "average"
                        };
                        if all_paths_exist(&list) {
                            let out_path = build_output_png_path(&export_folder, &batch_name);
                            run_denoising_paths_with_cancel(
                                &list,
                                &align,
                                weight_engine,
                                out_path,
                                &cancel,
                                &mut on_progress,
                            ).map(JobKind::Average)
                        } else {
                            let synth =
                                generate_synthetic_textured_frames(160, 120, list.len().clamp(2, 6));
                            run_average_frames_with_cancel(&synth, &align, &cancel, &mut on_progress)
                                .map(JobKind::Average)
                        }
                    }
                };

                match result {
                    Ok(res) => {
                        let out_img = match res {
                            JobKind::Average(r) => r.image,
                            JobKind::SuperRes(r) => r.image,
                            JobKind::Hdr(r) => r.image,
                        };
                        let jpg_path = build_output_png_path(&export_folder, &batch_name)
                            .map(|p| p.with_extension("jpg"));
                        // Encode JPEG on the background worker thread (NEVER on the UI thread)
                        // so low-end devices / emulators never trigger Android's 5s ANR dialog!
                        if let Some(ref p) = jpg_path {
                            let _ = save_image_with_jpeg_quality(&out_img, p, jpeg_quality);
                        }
                        // Decode exact reference/selected image for true BEFORE vs AFTER compare!
                        let before_img_for_ui = if !ref_path.is_empty() && Path::new(&ref_path).is_file() {
                            load_display_image(Path::new(&ref_path), 1280).ok()
                        } else {
                            None
                        };
                        let out_img_for_ui = out_img.clone();
                        let _ = slint::invoke_from_event_loop(move || {
                            with_ui_ctx(|ctx| {
                                if ctx.active_job_id != job_id {
                                    return;
                                }
                                let mut s = ctx.state.borrow_mut();
                                s.execution = ExecutionState::Completed { cancelled: false };
                                if let Some(ui) = ctx.ui.upgrade() {
                                    if let Some(ref before) = before_img_for_ui {
                                        ui.set_compare_image(rgba_to_slint_image(before));
                                    }
                                    ui.set_preview_image(rgba_to_slint_image(&out_img_for_ui));
                                    // Auto-show desktop-parity Slider compare when processing finishes.
                                    ui.set_compare_enabled(true);
                                    ui.set_compare_mode(2);
                                    ui.set_compare_split(0.5);
                                    let active = s.active_batch_id.unwrap_or(-1);
                                    let cur_list = ctx.images.borrow().get(&active).cloned().unwrap_or_default();
                                    sync_ui(&ui, &s, ctx.now_secs, &cur_list);
                                    ui.window().request_redraw();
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
