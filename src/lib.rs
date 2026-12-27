//! Core state, pipeline & workflow logic for Pixel Refine Mobile (built on `slint_framework`).

pub mod app_runtime;
pub mod image_ops;
pub mod pipeline;
pub mod project_state;
pub mod viewer_state;

pub use image_ops::{
    apply_viewer_update, crop_for_slider_compare, divider, downscale_to_fit,
    extract_raw_embedded_preview, load_display_image, load_image_from_path,
    remove_ids_from_list, resolve_delete_targets, CompareSide, DeleteScope, ViewerUpdate,
};
pub use viewer_state::{
    clamp_offset, clamp_normalized, fit_scale, scale_for_level, ViewerState, CompareMode,
    DisplaySource, DEFAULT_SPLIT_RATIO, MAX_SPLIT_RATIO, MAX_ZOOM_LEVEL, MIN_SPLIT_RATIO,
    MIN_ZOOM_LEVEL, ZOOM_FACTOR_BASE,
};
pub mod settings_state;

pub use pipeline::{
    compute_buffer_to_rgba, generate_synthetic_textured_frames, rgba_to_compute_buffer,
    run_average_frames, run_average_frames_with_cancel, run_average_paths,
    run_average_paths_with_cancel, run_denoising_paths_with_cancel,
    run_single_denoise_dl_v1_with_cancel,
    run_hdr_fusion_paths_with_cancel,
    run_hdr_fusion_with_cancel, run_super_resolution_frames_with_alignment_and_cancel,
    run_super_resolution_frames_with_cancel,
    run_super_resolution_paths_with_alignment_and_cancel,
    run_super_resolution_paths_with_cancel, save_image_with_jpeg_quality, AveragePipelineResult,
    HdrPathResult, SuperResolutionPathResult,
};
pub use project_state::{
    bucket_projects, readiness_stage, MobileScreen, MobileState, ProjectEntry, DEFAULT_STALE_DAYS,
    LOADING_STAGE_SECS, SECS_PER_DAY,
};
pub use settings_state::{
    clamp_jpeg_quality, clamp_workers, validate_stale_days, SettingsState,
    DEFAULT_ALIGNMENT, DEFAULT_DENOISING, DEFAULT_JPEG_QUALITY, DEFAULT_MAX_EXPORT_WORKERS,
    DEFAULT_SHOW_GRID, DEFAULT_THEME_DARK,
};

#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "C" fn _ZNSt6__ndk113__hash_memoryEPKvm(ptr: *const u8, len: usize) -> usize {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    if !ptr.is_null() && len > 0 {
        let bytes = core::slice::from_raw_parts(ptr, len);
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash as usize
}

#[cfg(target_os = "android")]
static ANDROID_VM_AND_ACTIVITY: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();

#[cfg(target_os = "android")]
pub(crate) fn android_vm_and_activity() -> Option<(*mut core::ffi::c_void, *mut core::ffi::c_void)> {
    ANDROID_VM_AND_ACTIVITY
        .get()
        .map(|&(vm, act)| (vm as *mut core::ffi::c_void, act as *mut core::ffi::c_void))
}

#[cfg(target_os = "android")]
static ANDROID_FILES_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

#[cfg(target_os = "android")]
pub(crate) fn android_files_dir() -> Option<std::path::PathBuf> {
    ANDROID_FILES_DIR.get().cloned()
}

#[cfg(target_os = "android")]
fn register_android_aot_tcm_root(vm_ptr: *mut core::ffi::c_void, activity_ptr: *mut core::ffi::c_void) {
    if vm_ptr.is_null() || activity_ptr.is_null() {
        return;
    }
    let res: Result<(), jni::errors::Error> = (|| {
        let vm = unsafe { jni::JavaVM::from_raw(vm_ptr as *mut jni::sys::JavaVM)? };
        let mut env = vm.attach_current_thread()?;
        let activity = unsafe { jni::objects::JObject::from_raw(activity_ptr as jni::sys::jobject) };
        let val = env.call_method(&activity, "getAotTcmDirInstance", "()Ljava/lang/String;", &[])?;
        let obj = val.l()?;
        if !obj.is_null() {
            let jstr = jni::objects::JString::from(obj);
            let dir: String = env.get_string(&jstr)?.into();
            if !dir.trim().is_empty() {
                let tcm_path = std::path::PathBuf::from(&dir);
                if let Some(files_dir) = tcm_path.parent() {
                    let _ = ANDROID_FILES_DIR.set(files_dir.to_path_buf());
                }
                enhance_stack_core::taichi_bridge::set_android_aot_tcm_root(tcm_path);
            }
        }
        // Do not drop the borrowed NativeActivity jobject.
        core::mem::forget(activity);
        Ok(())
    })();
    if let Err(err) = res {
        eprintln!("[PixelRefineMobile] failed to resolve Android aot_tcm root: {err}");
    }
}

/// Native Android entry point invoked by `NativeActivity` (`android-activity` 0.6).
/// Shares 100% of the interactive controller (loading timer, DB, pages, pipelines)
/// with the desktop binary via [`app_runtime::run_interactive_app`].
#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: slint::android::AndroidApp) {
    let vm = app.vm_as_ptr();
    let activity = app.activity_as_ptr();
    let _ = ANDROID_VM_AND_ACTIVITY.set((vm as usize, activity as usize));
    register_android_aot_tcm_root(vm, activity);
    if let Err(err) = slint::android::init(app) {
        eprintln!("[PixelRefineMobile] failed to init Slint Android backend: {err}");
        return;
    }
    if let Err(err) = app_runtime::run_interactive_app() {
        eprintln!("[PixelRefineMobile] runtime error: {err}");
    }
}
