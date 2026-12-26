//! Shared low-level helpers used by image-processing algorithms.
//!
//! 1:1 port of `pixel_refine_desktop/shared_common/runtime/shared_utils.py`.

use serde_json::{Map, Value};
use std::fs;
use std::path::Path;

/// Supported camera RAW extensions (lowercase, including leading dot).
pub const RAW_EXTENSIONS: &[&str] = &[
    ".dng", ".cr2", ".cr3", ".nef", ".arw", ".rw2", ".orf", ".raf", ".pef", ".srw",
];

/// Returns true if `path` has a known camera RAW extension.
pub fn is_raw_extension(path: &Path) -> bool {
    let ext = match path.extension().and_then(|e| e.to_str()) {
        Some(e) => format!(".{}", e.to_ascii_lowercase()),
        None => return false,
    };
    RAW_EXTENSIONS.contains(&ext.as_str())
}

/// Read EXIF orientation tag (`0x0112`) from a JPEG/TIFF file, defaulting to `1`.
pub fn read_orientation(path: &Path) -> u16 {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(_) => return 1,
    };
    parse_exif_orientation(&bytes).unwrap_or(1)
}

/// Parse EXIF orientation tag (`0x0112`) directly from raw JPEG or TIFF bytes.
pub fn parse_exif_orientation(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 4 {
        return None;
    }

    // JPEG: SOI (FF D8) -> scan markers for APP1 (FF E1) containing "Exif\0\0"
    if bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 <= bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            // Skip fill bytes
            while i < bytes.len() && bytes[i] == 0xFF {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                // EOI or SOS: stop scanning metadata
                break;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            if marker == 0xE1 && seg_len >= 8 {
                let payload = &bytes[i + 2..i + seg_len];
                if payload.starts_with(b"Exif\0\0") {
                    return parse_tiff_orientation(&payload[6..]);
                }
            }
            i += seg_len;
        }
        return None;
    }

    // Direct TIFF header ("II" or "MM")
    parse_tiff_orientation(bytes)
}

fn parse_tiff_orientation(tiff: &[u8]) -> Option<u16> {
    if tiff.len() < 8 {
        return None;
    }
    let little_endian = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let s = tiff.get(off..off + 2)?;
        Some(if little_endian {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let s = tiff.get(off..off + 4)?;
        Some(if little_endian {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };

    if read_u16(2)? != 0x002A {
        return None;
    }
    let ifd0_offset = read_u32(4)? as usize;
    let entry_count = read_u16(ifd0_offset)? as usize;

    for idx in 0..entry_count {
        let entry_off = ifd0_offset + 2 + idx * 12;
        if entry_off + 12 > tiff.len() {
            break;
        }
        let tag = read_u16(entry_off)?;
        if tag == 0x0112 {
            let orient = read_u16(entry_off + 8)?;
            if (1..=8).contains(&orient) {
                return Some(orient);
            }
            return None;
        }
    }
    None
}

/// Bake an EXIF orientation (`1..=8`) into a packed row-major f32 image buffer.
///
/// Formulas match `PIL.ImageOps.exif_transpose` and Python `apply_orientation`:
/// - `1`: identity
/// - `2`: horizontal flip (`fliplr`)
/// - `3`: rotate 180 deg (`rot90(2)`)
/// - `4`: vertical flip (`flipud`)
/// - `5`: transpose (`fliplr(rot90(-1))`)
/// - `6`: rotate 90 deg clockwise (`rot90(-1)`)
/// - `7`: transverse (`fliplr(rot90(1))`)
/// - `8`: rotate 90 deg counter-clockwise (`rot90(1)`)
///
/// Returns `(transformed_pixels, new_width, new_height)`.
pub fn apply_orientation(
    image: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    orientation: u16,
) -> (Vec<f32>, usize, usize) {
    assert_eq!(
        image.len(),
        width * height * channels,
        "apply_orientation: buffer length mismatch"
    );

    if !matches!(orientation, 2..=8) || width == 0 || height == 0 || channels == 0 {
        return (image.to_vec(), width, height);
    }

    let (out_w, out_h) = match orientation {
        5..=8 => (height, width),
        _ => (width, height),
    };

    let mut out = vec![0.0f32; out_w * out_h * channels];

    for y in 0..height {
        for x in 0..width {
            let (nx, ny) = match orientation {
                // fliplr
                2 => (width - 1 - x, y),
                // rot90(2) = 180 deg
                3 => (width - 1 - x, height - 1 - y),
                // flipud
                4 => (x, height - 1 - y),
                // fliplr(rot90(-1)): rot90(-1) maps (x,y)->(height-1-y, x); fliplr -> (y, x)
                5 => (y, x),
                // rot90(-1) = 90 deg CW: (x,y) -> (height-1-y, x)
                6 => (height - 1 - y, x),
                // fliplr(rot90(1)): rot90(1) maps (x,y)->(y, width-1-x); fliplr -> (height-1-y, width-1-x)
                7 => (height - 1 - y, width - 1 - x),
                // rot90(1) = 90 deg CCW: (x,y) -> (y, width-1-x)
                8 => (y, width - 1 - x),
                _ => (x, y),
            };
            let src_idx = (y * width + x) * channels;
            let dst_idx = (ny * out_w + nx) * channels;
            out[dst_idx..dst_idx + channels].copy_from_slice(&image[src_idx..src_idx + channels]);
        }
    }

    (out, out_w, out_h)
}

/// Best-effort current process RSS in MiB.
pub fn get_ram_usage_mib() -> f64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
    }
    0.0
}

/// Return `image_<N>` dataset keys in numeric order.
pub fn sorted_image_keys(keys: &[String]) -> Vec<String> {
    let mut filtered: Vec<(usize, String)> = keys
        .iter()
        .filter_map(|k| {
            let suffix = k.strip_prefix("image_")?;
            let num = suffix.parse::<usize>().ok()?;
            Some((num, k.clone()))
        })
        .collect();
    filtered.sort_by_key(|(num, _)| *num);
    filtered.into_iter().map(|(_, k)| k).collect()
}

/// Restore a normalized or full-range f32 image buffer to `u8` with safe clipping.
pub fn restore_output_dtype_u8(image: &[f32]) -> Vec<u8> {
    let max_val = image
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let scale = if max_val.is_finite() && max_val <= 1.5 {
        255.0
    } else {
        1.0
    };
    image
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                0
            } else {
                (v * scale).round().clamp(0.0, 255.0) as u8
            }
        })
        .collect()
}

/// Restore a normalized or full-range f32 image buffer to `u16` with safe clipping.
pub fn restore_output_dtype_u16(image: &[f32]) -> Vec<u16> {
    let max_val = image
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let scale = if max_val.is_finite() && max_val <= 1.5 {
        65535.0
    } else {
        1.0
    };
    image
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                0
            } else {
                (v * scale).round().clamp(0.0, 65535.0) as u16
            }
        })
        .collect()
}

/// Load default config map and overlay per-batch parameters when present.
pub fn resolve_batch_config(
    defaults: &Map<String, Value>,
    ctx_params: Option<&Map<String, Value>>,
    parameter_key: &str,
) -> Map<String, Value> {
    let mut config = defaults.clone();
    if let Some(params) = ctx_params {
        if let Some(Value::Object(overrides)) = params.get(parameter_key) {
            for (k, v) in overrides {
                config.insert(k.clone(), v.clone());
            }
        }
    }
    config
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn raw_extension_detection_is_case_insensitive() {
        assert!(is_raw_extension(Path::new("photo.DNG")));
        assert!(is_raw_extension(Path::new("shot.cr3")));
        assert!(is_raw_extension(Path::new("raw.nef")));
        assert!(!is_raw_extension(Path::new("image.png")));
        assert!(!is_raw_extension(Path::new("image.jpg")));
        assert!(!is_raw_extension(Path::new("no_ext")));
    }

    #[test]
    fn exif_orientation_transforms_match_pil_spec() {
        // 2x3 image (width=3, height=2, 1 channel):
        // [1, 2, 3]
        // [4, 5, 6]
        let src = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

        // 1: identity
        assert_eq!(apply_orientation(&src, 3, 2, 1, 1), (src.clone(), 3, 2));
        // 2: fliplr
        assert_eq!(
            apply_orientation(&src, 3, 2, 1, 2),
            (vec![3.0, 2.0, 1.0, 6.0, 5.0, 4.0], 3, 2)
        );
        // 3: rot180
        assert_eq!(
            apply_orientation(&src, 3, 2, 1, 3),
            (vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0], 3, 2)
        );
        // 4: flipud
        assert_eq!(
            apply_orientation(&src, 3, 2, 1, 4),
            (vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0], 3, 2)
        );
        // 5: transpose -> width=2, height=3: [1,4], [2,5], [3,6]
        assert_eq!(
            apply_orientation(&src, 3, 2, 1, 5),
            (vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 2, 3)
        );
        // 6: rot90 CW -> width=2, height=3: [4,1], [5,2], [6,3]
        assert_eq!(
            apply_orientation(&src, 3, 2, 1, 6),
            (vec![4.0, 1.0, 5.0, 2.0, 6.0, 3.0], 2, 3)
        );
        // 7: transverse -> width=2, height=3: [6,3], [5,2], [4,1]
        assert_eq!(
            apply_orientation(&src, 3, 2, 1, 7),
            (vec![6.0, 3.0, 5.0, 2.0, 4.0, 1.0], 2, 3)
        );
        // 8: rot90 CCW -> width=2, height=3: [3,6], [2,5], [1,4]
        assert_eq!(
            apply_orientation(&src, 3, 2, 1, 8),
            (vec![3.0, 6.0, 2.0, 5.0, 1.0, 4.0], 2, 3)
        );
    }

    #[test]
    fn parse_jpeg_exif_orientation_tag() {
        // Minimal TIFF (little endian) with 1 IFD entry: tag 0x0112, type SHORT, count 1, value 6
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&0x002Au16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes()); // entry count
        tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // orientation
        tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
        tiff.extend_from_slice(&1u32.to_le_bytes()); // count
        tiff.extend_from_slice(&6u16.to_le_bytes()); // value = 6
        tiff.extend_from_slice(&0u16.to_le_bytes()); // padding

        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        let seg_len = (2 + 6 + tiff.len()) as u16;
        jpeg.extend_from_slice(&seg_len.to_be_bytes());
        jpeg.extend_from_slice(b"Exif\0\0");
        jpeg.extend_from_slice(&tiff);
        jpeg.extend_from_slice(&[0xFF, 0xD9]);

        assert_eq!(parse_exif_orientation(&jpeg), Some(6));
    }

    #[test]
    fn sorted_image_keys_uses_numeric_order() {
        let keys = vec![
            "image_10".to_string(),
            "meta".to_string(),
            "image_2".to_string(),
            "image_1".to_string(),
        ];
        assert_eq!(
            sorted_image_keys(&keys),
            vec!["image_1", "image_2", "image_10"]
        );
    }

    #[test]
    fn restore_output_dtype_scales_normalized_and_clips() {
        assert_eq!(restore_output_dtype_u8(&[0.0, 0.5, 1.0, 1.2]), vec![0, 128, 255, 255]);
        assert_eq!(restore_output_dtype_u8(&[0.0, 127.4, 300.0]), vec![0, 127, 255]);
        assert_eq!(restore_output_dtype_u16(&[0.0, 1.0]), vec![0, 65535]);
    }

    #[test]
    fn resolve_batch_config_overlays_overrides() {
        let defaults = json!({ "a": 1, "b": "x" }).as_object().unwrap().clone();
        let params = json!({ "similarity_params": { "b": "y", "c": true } })
            .as_object()
            .unwrap()
            .clone();
        let merged = resolve_batch_config(&defaults, Some(&params), "similarity_params");
        assert_eq!(merged["a"], json!(1));
        assert_eq!(merged["b"], json!("y"));
        assert_eq!(merged["c"], json!(true));
    }
}
