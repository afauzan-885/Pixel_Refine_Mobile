//! Dynamic work-stealing tile scheduler with Android ADPF thermal throttling.
//!
//! Designed for big.LITTLE mobile SoCs:
//! - Threads are **never** pinned and CPU affinity is **never** modified; the OS
//!   scheduler places worker threads on cores by default.
//! - Work items (tiles `0..tile_count`) are dispatched via an atomic counter so
//!   faster performance cores automatically steal remaining tiles from slower
//!   efficiency cores.
//! - On Android API 31+, `AThermal_getThermalHeadroom` is loaded dynamically from
//!   `libandroid.so` via `dlopen`/`dlsym` to scale the worker count down before
//!   sustained throttling hits. On API 29-30 and non-Android hosts it degrades
//!   gracefully to the full logical core count.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Computes the total number of tiles covering a `width x height` grid with
/// square tiles of edge length `tile_edge`.
///
/// Returns `0` if any dimension is `0`.
pub fn tile_count_for_grid(width: usize, height: usize, tile_edge: usize) -> usize {
    if width == 0 || height == 0 || tile_edge == 0 {
        return 0;
    }
    let tiles_x = width / tile_edge + usize::from(width % tile_edge != 0);
    let tiles_y = height / tile_edge + usize::from(height % tile_edge != 0);
    tiles_x.saturating_mul(tiles_y)
}

/// Executes `f(tile_idx)` exactly once for every `tile_idx` in `0..tile_count`
/// using dynamic work-stealing over up to `max_threads` OS threads.
///
/// Does not set thread affinity or pin threads to specific cores.
/// Takes a single-threaded fast path when `tile_count <= 1 || max_threads <= 1`.
pub fn for_each_tile_work_stealing<F>(tile_count: usize, max_threads: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if tile_count == 0 {
        return;
    }
    if tile_count <= 1 || max_threads <= 1 {
        for tile_idx in 0..tile_count {
            f(tile_idx);
        }
        return;
    }

    let worker_count = max_threads.min(tile_count);
    let next_tile = AtomicUsize::new(0);

    let run_worker = || loop {
        let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
        if tile_idx >= tile_count {
            break;
        }
        f(tile_idx);
    };

    std::thread::scope(|scope| {
        for _ in 0..(worker_count - 1) {
            scope.spawn(run_worker);
        }
        run_worker();
    });
}

/// Maps an ADPF thermal headroom reading to a target worker thread count.
///
/// Band curve:
/// - `headroom < 0.70` (or NaN / negative / non-finite) -> `max_threads`
/// - `0.70 <= headroom < 0.85` -> `max(1, (max_threads * 3) / 4)`
/// - `0.85 <= headroom < 0.95` -> `max(1, max_threads / 2)`
/// - `headroom >= 0.95` -> `max(1, max_threads / 4)`
///
/// Always clamps the returned value to `1..=max_threads.max(1)`.
pub fn threads_for_headroom(max_threads: usize, headroom: f32) -> usize {
    let cap = max_threads.max(1);
    if !headroom.is_finite() || headroom < 0.70 {
        return cap;
    }
    let scaled = if headroom < 0.85 {
        cap.saturating_mul(3) / 4
    } else if headroom < 0.95 {
        cap / 2
    } else {
        cap / 4
    };
    scaled.clamp(1, cap)
}

/// Returns the platform's logical parallelism, falling back to `1`.
pub fn available_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Queries the Android ADPF thermal headroom forecast in seconds.
///
/// Returns `None` on non-Android targets, Android API < 31, or when the thermal
/// service cannot be queried.
pub fn query_thermal_headroom(forecast_seconds: f32) -> Option<f32> {
    #[cfg(target_os = "android")]
    {
        android_adpf::query_headroom(forecast_seconds)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = forecast_seconds;
        None
    }
}

/// Computes the recommended worker thread count for `max_threads` given the
/// current ADPF thermal headroom forecast.
///
/// On non-Android hosts (or when ADPF is unavailable), returns `max_threads.max(1)`.
pub fn recommended_worker_threads(max_threads: usize, forecast_seconds: f32) -> usize {
    let cap = max_threads.max(1);
    match query_thermal_headroom(forecast_seconds) {
        Some(headroom) => threads_for_headroom(cap, headroom),
        None => cap,
    }
}

/// Combines ADPF thermal headroom scaling with dynamic work-stealing tile
/// execution across all available logical cores.
pub fn for_each_tile_adaptive<F>(tile_count: usize, forecast_seconds: f32, f: F)
where
    F: Fn(usize) + Sync,
{
    let workers = recommended_worker_threads(available_threads(), forecast_seconds);
    for_each_tile_work_stealing(tile_count, workers, f);
}

#[cfg(target_os = "android")]
mod android_adpf {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    const RTLD_LOCAL: c_int = 0;
    const RTLD_NOW: c_int = 0x2;
    const MIN_THERMAL_HEADROOM_API: c_int = 31;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    type FnGetApiLevel = unsafe extern "C" fn() -> c_int;
    type FnAcquireManager = unsafe extern "C" fn() -> *mut c_void;
    type FnReleaseManager = unsafe extern "C" fn(*mut c_void);
    type FnGetThermalHeadroom = unsafe extern "C" fn(*mut c_void, c_int) -> f32;

    struct AdpfSymbols {
        acquire_manager: FnAcquireManager,
        release_manager: FnReleaseManager,
        get_thermal_headroom: FnGetThermalHeadroom,
    }

    // SAFETY: Function pointers resolved from libandroid.so are process-global
    // and safe to invoke from any thread.
    unsafe impl Send for AdpfSymbols {}
    unsafe impl Sync for AdpfSymbols {}

    static ADPF_SYMBOLS: OnceLock<Option<AdpfSymbols>> = OnceLock::new();

    unsafe fn load_symbols() -> Option<AdpfSymbols> {
        let handle = dlopen(
            b"libandroid.so\0".as_ptr() as *const c_char,
            RTLD_NOW | RTLD_LOCAL,
        );
        if handle.is_null() {
            return None;
        }

        let api_sym = dlsym(
            handle,
            b"android_get_device_api_level\0".as_ptr() as *const c_char,
        );
        if api_sym.is_null() {
            return None;
        }
        let get_api_level: FnGetApiLevel = std::mem::transmute(api_sym);
        if get_api_level() < MIN_THERMAL_HEADROOM_API {
            return None;
        }

        let acquire_sym = dlsym(
            handle,
            b"AThermal_acquireManager\0".as_ptr() as *const c_char,
        );
        let release_sym = dlsym(
            handle,
            b"AThermal_releaseManager\0".as_ptr() as *const c_char,
        );
        let headroom_sym = dlsym(
            handle,
            b"AThermal_getThermalHeadroom\0".as_ptr() as *const c_char,
        );
        if acquire_sym.is_null() || release_sym.is_null() || headroom_sym.is_null() {
            return None;
        }

        Some(AdpfSymbols {
            acquire_manager: std::mem::transmute(acquire_sym),
            release_manager: std::mem::transmute(release_sym),
            get_thermal_headroom: std::mem::transmute(headroom_sym),
        })
    }

    pub fn query_headroom(forecast_seconds: f32) -> Option<f32> {
        let syms = ADPF_SYMBOLS
            .get_or_init(|| unsafe { load_symbols() })
            .as_ref()?;
        let forecast_i32 = if forecast_seconds.is_finite() {
            forecast_seconds.round().clamp(0.0, i32::MAX as f32) as c_int
        } else {
            0
        };

        unsafe {
            let mgr = (syms.acquire_manager)();
            if mgr.is_null() {
                return None;
            }
            let headroom = (syms.get_thermal_headroom)(mgr, forecast_i32);
            (syms.release_manager)(mgr);
            if headroom.is_finite() && headroom >= 0.0 {
                Some(headroom)
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn assert_all_tiles_once(tile_count: usize, max_threads: usize) {
        let counts: Vec<AtomicUsize> = (0..tile_count).map(|_| AtomicUsize::new(0)).collect();
        for_each_tile_work_stealing(tile_count, max_threads, |idx| {
            counts[idx].fetch_add(1, Ordering::Relaxed);
        });
        for (idx, count) in counts.iter().enumerate() {
            assert_eq!(
                count.load(Ordering::Relaxed),
                1,
                "tile {idx} should execute exactly once (tile_count={tile_count}, max_threads={max_threads})"
            );
        }
    }

    #[test]
    fn work_stealing_executes_every_tile_once() {
        assert_all_tiles_once(0, 4);
        assert_all_tiles_once(1, 4);
        assert_all_tiles_once(1, 1);
        assert_all_tiles_once(3, 8);
        assert_all_tiles_once(7, 4);
        assert_all_tiles_once(256, 4);
    }

    #[test]
    fn tile_count_for_grid_handles_edges() {
        assert_eq!(tile_count_for_grid(0, 100, 32), 0);
        assert_eq!(tile_count_for_grid(100, 0, 32), 0);
        assert_eq!(tile_count_for_grid(100, 100, 0), 0);
        assert_eq!(tile_count_for_grid(64, 64, 32), 4);
        assert_eq!(tile_count_for_grid(65, 65, 32), 9);
    }

    #[test]
    fn threads_for_headroom_band_curve() {
        assert_eq!(threads_for_headroom(8, f32::NAN), 8);
        assert_eq!(threads_for_headroom(8, f32::INFINITY), 8);
        assert_eq!(threads_for_headroom(8, -0.5), 8);
        assert_eq!(threads_for_headroom(8, 0.0), 8);
        assert_eq!(threads_for_headroom(8, 0.69), 8);
        assert_eq!(threads_for_headroom(8, 0.70), 6);
        assert_eq!(threads_for_headroom(8, 0.84), 6);
        assert_eq!(threads_for_headroom(8, 0.85), 4);
        assert_eq!(threads_for_headroom(8, 0.94), 4);
        assert_eq!(threads_for_headroom(8, 0.95), 2);
        assert_eq!(threads_for_headroom(8, 1.50), 2);

        // Edge case: max_threads = 1 always clamps to 1 across every band.
        for headroom in [f32::NAN, -1.0, 0.5, 0.75, 0.90, 1.0, 2.0] {
            assert_eq!(threads_for_headroom(1, headroom), 1);
        }
        // Edge case: max_threads = 0 clamps to 1.
        assert_eq!(threads_for_headroom(0, 0.95), 1);
    }

    #[test]
    fn recommended_worker_threads_bounds() {
        for max_threads in [1, 2, 4, 8] {
            let rec = recommended_worker_threads(max_threads, 5.0);
            assert!(
                (1..=max_threads).contains(&rec),
                "recommended {rec} out of range 1..={max_threads}"
            );
        }
    }

    #[test]
    fn adaptive_executes_every_tile_once() {
        let tile_count = 64;
        let counts: Vec<AtomicUsize> = (0..tile_count).map(|_| AtomicUsize::new(0)).collect();
        for_each_tile_adaptive(tile_count, 5.0, |idx| {
            counts[idx].fetch_add(1, Ordering::Relaxed);
        });
        for (idx, count) in counts.iter().enumerate() {
            assert_eq!(count.load(Ordering::Relaxed), 1, "tile {idx} count mismatch");
        }
    }
}
