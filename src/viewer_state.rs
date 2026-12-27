//! Pure viewer state ported from the desktop app:
//! - `enhance_stack/core/logic/Zoomable_Handler.py` (zoom / pan / fit-to-screen)
//! - `resources/GenericUILibrary/comparison.py` (slider compare with a 2px white divider)
//! - `enhance_stack/components/batch_page_v2/display_panel.py` (preview frame
//!   navigation, compare-mode plumbing, deletion entry points)
//!
//! Zero GUI dependencies: this module holds only display state and math so it can
//! be unit-tested on the host and shared by any renderer backend.

/// Compare presentation for the viewer, mirroring the desktop
/// `ImageCompareItem` (slider) plus side-by-side and A/B toggle modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareMode {
    Off,
    SideBySide,
    Slider,
    Toggle,
}

impl Default for CompareMode {
    fn default() -> Self {
        Self::Off
    }
}

/// Where the displayed image comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplaySource {
    Original,
    Processed,
    /// Compare shows `Processed` on the left and `Original` on the right.
    Swapped,
}

/// Pure viewer state: zoom, pan, current image index and compare mode.
///
/// Zoom is expressed like the desktop `Zoomable` widget: `zoom_level` counts
/// multiplicative steps of [`ZOOM_FACTOR_BASE`] above the fit-to-screen scale,
/// with [`MIN_ZOOM_LEVEL`] / [`MAX_ZOOM_LEVEL`] as bounds (level 0 == fit).
#[derive(Debug, Clone, PartialEq)]
pub struct ViewerState {
    /// Current image index into the batch's image list.
    pub current_index: usize,
    /// Number of images in the batch (0 == empty batch).
    pub image_count: usize,
    /// Zoom step counter; `0` means fit-to-screen (never goes below [`MIN_ZOOM_LEVEL`]).
    pub zoom_level: i32,
    /// Horizontal pan offset in normalized image units `0.0..=1.0` (0.5 == centered).
    pub pan_x: f32,
    /// Vertical pan offset in normalized image units `0.0..=1.0` (0.5 == centered).
    pub pan_y: f32,
    /// Current compare presentation.
    pub compare_mode: CompareMode,
    /// Slider split position for [`CompareMode::Slider`], clamped to [`MIN_SPLIT_RATIO`]..=[MAX_SPLIT_RATIO].
    pub left_split_ratio: f32,
    /// Which source feeds the compare view.
    pub display_source: DisplaySource,
    /// Whether the A/B toggle currently shows the processed image.
    pub toggle_processed: bool,
}

/// Multiplicative zoom step, matching `Zoomable_Handler._zoom_factor_base`.
pub const ZOOM_FACTOR_BASE: f32 = 1.3;
/// Lowest zoom level (zooming out); `-1` == 1/1.3 of fit, exactly like the desktop.
pub const MIN_ZOOM_LEVEL: i32 = -1;
/// Highest zoom level (zooming in), `1.3^20` above fit, exactly like the desktop.
pub const MAX_ZOOM_LEVEL: i32 = 20;
/// Lowest allowed slider split ratio.
pub const MIN_SPLIT_RATIO: f32 = 0.05;
/// Highest allowed slider split ratio.
pub const MAX_SPLIT_RATIO: f32 = 0.95;
/// Default slider split ratio (center), matching `ImageCompareItem.slider_pos`.
pub const DEFAULT_SPLIT_RATIO: f32 = 0.5;

impl Default for ViewerState {
    fn default() -> Self {
        Self {
            current_index: 0,
            image_count: 0,
            zoom_level: 0,
            pan_x: 0.5,
            pan_y: 0.5,
            compare_mode: CompareMode::Off,
            left_split_ratio: DEFAULT_SPLIT_RATIO,
            display_source: DisplaySource::Original,
            toggle_processed: true,
        }
    }
}

/// Scale that fits `image` inside `viewport` (KeepAspectRatio), never `<= 0`/NaN.
///
/// Mirrors `Zoomable_Handler.fit_scale`: `min(vw / iw, vh / ih)`.
pub fn fit_scale(viewport: (f32, f32), image: (f32, f32)) -> f32 {
    let (vw, vh) = viewport;
    let (iw, ih) = image;
    if !(vw.is_finite() && vh.is_finite() && iw.is_finite() && ih.is_finite())
        || vw <= 0.0
        || vh <= 0.0
        || iw <= 0.0
        || ih <= 0.0
    {
        return 1.0;
    }
    (vw / iw).min(vh / ih)
}

/// Absolute scale for a zoom level: `fit_scale(viewport, image) * base^level`.
pub fn scale_for_level(viewport: (f32, f32), image: (f32, f32), zoom_level: i32) -> f32 {
    let level = zoom_level.clamp(MIN_ZOOM_LEVEL, MAX_ZOOM_LEVEL);
    fit_scale(viewport, image) * ZOOM_FACTOR_BASE.powi(level)
}

/// Clamps a normalized pan/center coordinate to `0.0..=1.0` (and rejects NaN).
pub fn clamp_normalized(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.5;
    }
    v.clamp(0.0, 1.0)
}

/// Clamps pan offsets so the image never leaves the viewport.
///
/// Pan is expressed in normalized image units (`0.0..=1.0`, `0.5` == centered).
/// At `scale <= 1.0` (image fits or smaller) the image is locked to the center;
/// at higher zoom the offsets are clamped to the overscan so no blank margin is
/// ever scrolled into view (the desktop `Zoomable` pan behavior).
pub fn clamp_offset(
    pan_x: f32,
    pan_y: f32,
    viewport: (f32, f32),
    image: (f32, f32),
    scale: f32,
) -> (f32, f32) {
    let (vw, vh) = viewport;
    let (iw, ih) = image;
    let px = clamp_normalized(pan_x);
    let py = clamp_normalized(pan_y);
    if !(vw.is_finite() && vh.is_finite() && iw.is_finite() && ih.is_finite() && scale.is_finite())
        || vw <= 0.0
        || vh <= 0.0
        || iw <= 0.0
        || ih <= 0.0
        || scale <= 0.0
    {
        return (0.5, 0.5);
    }

    let visible_w = (vw / scale).min(iw);
    let visible_h = (vh / scale).min(ih);
    // Max drift of the viewport-center over the image, in normalized units.
    let max_x = ((iw - visible_w) / 2.0 / iw).max(0.0);
    let max_y = ((ih - visible_h) / 2.0 / ih).max(0.0);

    (
        px.clamp(0.5 - max_x, 0.5 + max_x),
        py.clamp(0.5 - max_y, 0.5 + max_y),
    )
}

impl ViewerState {
    pub fn new(image_count: usize) -> Self {
        Self {
            image_count,
            ..Self::default()
        }
    }

    /// Resets zoom to fit-to-screen and re-centers the pan.
    pub fn reset_zoom(&mut self) {
        self.zoom_level = 0;
        self.pan_x = 0.5;
        self.pan_y = 0.5;
    }

    /// Zooms in by one step, respecting [`MAX_ZOOM_LEVEL`].
    pub fn zoom_in(&mut self) {
        self.zoom_level = (self.zoom_level + 1).min(MAX_ZOOM_LEVEL);
    }

    /// Zooms out by one step, respecting [`MIN_ZOOM_LEVEL`].
    pub fn zoom_out(&mut self) {
        self.zoom_level = (self.zoom_level - 1).max(MIN_ZOOM_LEVEL);
    }

    /// Sets an absolute zoom level, clamped to the allowed range.
    pub fn set_zoom_level(&mut self, level: i32) {
        self.zoom_level = level.clamp(MIN_ZOOM_LEVEL, MAX_ZOOM_LEVEL);
    }

    /// Applies a pan delta (normalized image units) with clamping for the given
    /// viewport/image/scale combination.
    pub fn pan_by(&mut self, dx: f32, dy: f32, viewport: (f32, f32), image: (f32, f32), scale: f32) {
        self.pan_x = clamp_normalized(self.pan_x + dx);
        self.pan_y = clamp_normalized(self.pan_y + dy);
        let (px, py) = clamp_offset(self.pan_x, self.pan_y, viewport, image, scale);
        self.pan_x = px;
        self.pan_y = py;
    }

    /// Advances to the next image, wrapping around (no-op for empty batches).
    pub fn next_image(&mut self) {
        if self.image_count == 0 {
            return;
        }
        self.current_index = (self.current_index + 1) % self.image_count;
        self.reset_zoom();
    }

    /// Steps back to the previous image, wrapping around (no-op for empty batches).
    pub fn prev_image(&mut self) {
        if self.image_count == 0 {
            return;
        }
        self.current_index = (self.current_index + self.image_count - 1) % self.image_count;
        self.reset_zoom();
    }

    /// Jumps to `index` if it is inside the batch; keeps state otherwise.
    pub fn set_index(&mut self, index: usize) {
        if index < self.image_count {
            self.current_index = index;
            self.reset_zoom();
        }
    }

    /// Replaces the image list size, keeping the current index valid.
    pub fn set_image_count(&mut self, count: usize) {
        self.image_count = count;
        if count == 0 {
            self.current_index = 0;
        } else if self.current_index >= count {
            self.current_index = count - 1;
        }
    }

    /// Switches the compare presentation and resets the split to center.
    pub fn set_compare_mode(&mut self, mode: CompareMode) {
        if self.compare_mode != mode {
            self.left_split_ratio = DEFAULT_SPLIT_RATIO;
        }
        self.compare_mode = mode;
    }

    /// Sets the slider split ratio, clamped to [`MIN_SPLIT_RATIO`]..=[MAX_SPLIT_RATIO].
    pub fn set_split_ratio(&mut self, ratio: f32) {
        if !ratio.is_finite() {
            return;
        }
        self.left_split_ratio = ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    }

    /// Flips the A/B toggle source (only meaningful for [`CompareMode::Toggle`]).
    pub fn toggle_source(&mut self) {
        self.toggle_processed = !self.toggle_processed;
    }

    /// Fully resets to the default viewer state (used by `clear_display`).
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_scale_matches_min_of_axis_ratios() {
        assert_eq!(fit_scale((100.0, 100.0), (50.0, 100.0)), 1.0);
        assert_eq!(fit_scale((100.0, 100.0), (200.0, 100.0)), 0.5);
        assert_eq!(fit_scale((800.0, 600.0), (1600.0, 1200.0)), 0.5);
        assert_eq!(fit_scale((400.0, 300.0), (800.0, 600.0)), 0.5);
        // Portrait image in landscape viewport: height is the constraint.
        assert_eq!(fit_scale((1000.0, 500.0), (500.0, 1000.0)), 0.5);
    }

    #[test]
    fn fit_scale_rejects_degenerate_input() {
        assert_eq!(fit_scale((0.0, 100.0), (50.0, 50.0)), 1.0);
        assert_eq!(fit_scale((100.0, 0.0), (50.0, 50.0)), 1.0);
        assert_eq!(fit_scale((100.0, 100.0), (0.0, 50.0)), 1.0);
        assert_eq!(fit_scale((100.0, 100.0), (50.0, 0.0)), 1.0);
        assert_eq!(fit_scale((f32::NAN, 100.0), (50.0, 50.0)), 1.0);
        assert_eq!(fit_scale((100.0, 100.0), (f32::INFINITY, 50.0)), 1.0);
    }

    #[test]
    fn zoom_levels_respect_bounds_and_base() {
        let mut vs = ViewerState::new(3);
        assert_eq!(vs.zoom_level, 0);
        vs.zoom_out();
        assert_eq!(vs.zoom_level, MIN_ZOOM_LEVEL);
        vs.zoom_out(); // clamped
        assert_eq!(vs.zoom_level, MIN_ZOOM_LEVEL);
        for _ in 0..(MAX_ZOOM_LEVEL + 5) {
            vs.zoom_in();
        }
        assert_eq!(vs.zoom_level, MAX_ZOOM_LEVEL);
        vs.set_zoom_level(999);
        assert_eq!(vs.zoom_level, MAX_ZOOM_LEVEL);
        vs.set_zoom_level(-999);
        assert_eq!(vs.zoom_level, MIN_ZOOM_LEVEL);
        vs.set_zoom_level(2);
        assert_eq!(vs.zoom_level, 2);

        let scale = scale_for_level((800.0, 600.0), (400.0, 300.0), 2);
        assert!((scale - 2.0 * ZOOM_FACTOR_BASE.powi(2)).abs() < 1e-6);
    }

    #[test]
    fn pan_clamps_to_image_bounds_and_never_panels_when_fit() {
        // At fit scale there is no overscan: image stays centered.
        let (x, y) = clamp_offset(0.9, 0.1, (100.0, 100.0), (100.0, 100.0), 1.0);
        assert_eq!((x, y), (0.5, 0.5));

        // Zoomed 2x over a square image: center can drift 0.25 each way.
        let (x, y) = clamp_offset(0.99, 0.01, (100.0, 100.0), (100.0, 100.0), 2.0);
        assert!((x - 0.75).abs() < 1e-6);
        assert!((y - 0.25).abs() < 1e-6);

        // NaN input snaps back to center instead of poisoning the state.
        let (x, y) = clamp_offset(f32::NAN, f32::NEG_INFINITY, (100.0, 100.0), (100.0, 100.0), 2.0);
        assert_eq!((x, y), (0.5, 0.5));

        let mut vs = ViewerState::new(1);
        vs.pan_by(10.0, -10.0, (100.0, 100.0), (100.0, 100.0), 2.0);
        assert_eq!((vs.pan_x, vs.pan_y), (0.75, 0.25));
    }

    #[test]
    fn next_prev_image_wrap_and_skip_empty_batches() {
        let mut vs = ViewerState::new(3);
        vs.next_image();
        assert_eq!(vs.current_index, 1);
        vs.next_image();
        assert_eq!(vs.current_index, 2);
        vs.next_image(); // wraps
        assert_eq!(vs.current_index, 0);
        vs.prev_image(); // wraps backwards
        assert_eq!(vs.current_index, 2);
        vs.prev_image();
        assert_eq!(vs.current_index, 1);

        let mut empty = ViewerState::new(0);
        empty.next_image();
        empty.prev_image();
        assert_eq!(empty.current_index, 0);

        // Navigation resets zoom/pan like the desktop preview.
        vs.set_zoom_level(5);
        vs.next_image();
        assert_eq!(vs.zoom_level, 0);
    }

    #[test]
    fn set_index_and_count_keep_state_valid() {
        let mut vs = ViewerState::new(4);
        vs.set_index(2);
        assert_eq!(vs.current_index, 2);
        vs.set_index(99);
        assert_eq!(vs.current_index, 2);
        vs.set_image_count(2);
        assert_eq!(vs.current_index, 1);
        vs.set_image_count(0);
        assert_eq!((vs.current_index, vs.image_count), (0, 0));
    }

    #[test]
    fn compare_mode_switch_resets_split() {
        let mut vs = ViewerState::new(1);
        vs.set_split_ratio(0.9);
        vs.set_compare_mode(CompareMode::Slider);
        assert_eq!(vs.left_split_ratio, DEFAULT_SPLIT_RATIO);
        vs.set_split_ratio(1.5);
        assert_eq!(vs.left_split_ratio, MAX_SPLIT_RATIO);
        vs.set_split_ratio(-1.0);
        assert_eq!(vs.left_split_ratio, MIN_SPLIT_RATIO);
        vs.set_split_ratio(f32::NAN);
        assert_eq!(vs.left_split_ratio, MIN_SPLIT_RATIO);
        vs.set_split_ratio(0.42);
        assert_eq!(vs.left_split_ratio, 0.42);
        // Re-selecting the same mode must not snap the split back to center.
        vs.set_compare_mode(CompareMode::Slider);
        assert_eq!(vs.left_split_ratio, 0.42);
    }
}
