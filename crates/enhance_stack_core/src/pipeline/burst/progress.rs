//! Shared monotonic progress bands and helpers for all burst algorithms.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/progress.py`.

pub const PROGRESS_PIPELINE_START: f32 = 0.0;
pub const PROGRESS_LOAD_IMAGES_MIN: f32 = 2.0;
pub const PROGRESS_LOAD_IMAGES_MAX: f32 = 5.0;
pub const PROGRESS_ALIGN_MIN: f32 = 5.0;
pub const PROGRESS_ALIGN_MAX: f32 = 25.0;
pub const PROGRESS_MERGE_MIN: f32 = 25.0;
pub const PROGRESS_MERGE_MAX: f32 = 90.0;
pub const PROGRESS_FINALIZE_MIN: f32 = 90.0;
pub const PROGRESS_FINALIZE_MAX: f32 = 95.0;
pub const PROGRESS_SAVE: f32 = 96.0;
pub const PROGRESS_DONE: f32 = 100.0;

/// Forward a progress update to a UI/worker callback.
pub fn emit_progress(callback: &mut dyn FnMut(f32, &str), percent: f32, message: &str) {
    callback(percent.clamp(PROGRESS_PIPELINE_START, PROGRESS_DONE), message);
}

/// Map a frame index `i` / `total` (alignment loop) to the `[5, 25]` band.
pub fn align_percent(i: usize, total: usize) -> f32 {
    if total == 0 {
        return PROGRESS_ALIGN_MIN;
    }
    let ratio = (i as f32 / total as f32).clamp(0.0, 1.0);
    PROGRESS_ALIGN_MIN + ratio * (PROGRESS_ALIGN_MAX - PROGRESS_ALIGN_MIN)
}

/// Map a frame index `i` / `total` (merge / fusion loop) to the `[25, 90]` band.
pub fn merge_percent(i: usize, total: usize) -> f32 {
    if total == 0 {
        return PROGRESS_MERGE_MIN;
    }
    let ratio = (i as f32 / total as f32).clamp(0.0, 1.0);
    PROGRESS_MERGE_MIN + ratio * (PROGRESS_MERGE_MAX - PROGRESS_MERGE_MIN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_progress_bands() {
        assert_eq!(align_percent(0, 0), PROGRESS_ALIGN_MIN);
        assert_eq!(merge_percent(0, 0), PROGRESS_MERGE_MIN);

        let mut prev = PROGRESS_PIPELINE_START;
        let samples = [
            PROGRESS_LOAD_IMAGES_MIN,
            PROGRESS_LOAD_IMAGES_MAX,
            align_percent(0, 4),
            align_percent(1, 4),
            align_percent(2, 4),
            align_percent(4, 4),
            merge_percent(0, 4),
            merge_percent(1, 4),
            merge_percent(2, 4),
            merge_percent(4, 4),
            PROGRESS_FINALIZE_MIN,
            PROGRESS_FINALIZE_MAX,
            PROGRESS_SAVE,
            PROGRESS_DONE,
        ];
        for pct in samples {
            assert!(pct >= prev, "progress regressed: {pct} < {prev}");
            prev = pct;
        }
        assert_eq!(align_percent(4, 4), PROGRESS_ALIGN_MAX);
        assert_eq!(merge_percent(4, 4), PROGRESS_MERGE_MAX);
    }

    #[test]
    fn clamping_out_of_range_indices() {
        assert_eq!(align_percent(10, 4), PROGRESS_ALIGN_MAX);
        assert_eq!(merge_percent(10, 4), PROGRESS_MERGE_MAX);
    }
}
