//! DNG colour, capture EXIF, and CFA metadata helpers for RAW Native output.
//!
//! Mirror of Python `enhance_stack/core/pipeline/burst/raw_pipeline/metadata.py`.

/// Normalized 2x2 Bayer CFA channel codes (legacy green-2 code `3` mapped to `1`).
pub fn normalize_cfa_rgb_codes(cfa_pattern: [u8; 4]) -> [u8; 4] {
    [
        if cfa_pattern[0] == 3 { 1 } else { cfa_pattern[0] },
        if cfa_pattern[1] == 3 { 1 } else { cfa_pattern[1] },
        if cfa_pattern[2] == 3 { 1 } else { cfa_pattern[2] },
        if cfa_pattern[3] == 3 { 1 } else { cfa_pattern[3] },
    ]
}

/// DNG camera tags copied verbatim when independent of source strip layout.
pub const DNG_CAMERA_TAGS: &[u16] = &[
    50710, 50711, 50713, 50718, 50721, 50722, 50723, 50724, 50727, 50728, 50729, 50730, 50731,
    50732, 50734, 50778, 50779, 37398, 50964, 50965, 51041,
];

/// Metadata extracted from a reference DNG/RAW capture.
#[derive(Debug, Clone, PartialEq)]
pub struct DngSourceMetadata {
    pub width: usize,
    pub height: usize,
    pub cfa_pattern: [u8; 4],
    pub black_level: [f32; 4],
    pub white_level: f32,
    pub orientation: u16,
    pub bits_per_sample: u16,
}

impl Default for DngSourceMetadata {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            cfa_pattern: [0, 1, 1, 2], // RGGB
            black_level: [0.0; 4],
            white_level: 16383.0,
            orientation: 1,
            bits_per_sample: 14,
        }
    }
}
