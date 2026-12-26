//! Core state, pipeline & workflow logic for Pixel Refine Mobile (built on `slint_framework`).

pub mod pipeline;
pub mod project_state;

pub use pipeline::{
    compute_buffer_to_rgba, generate_synthetic_textured_frames, rgba_to_compute_buffer,
    run_average_frames, run_average_frames_with_cancel, run_average_paths,
    run_average_paths_with_cancel, AveragePipelineResult,
};
pub use project_state::{
    bucket_projects, readiness_stage, MobileScreen, MobileState, ProjectEntry, DEFAULT_STALE_DAYS,
    LOADING_STAGE_SECS, SECS_PER_DAY,
};
