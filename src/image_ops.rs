//! Pure image operations for the mobile viewer, ported from:
//! - `enhance_stack/core/logic/image_display_helper.py` (decode + downscale to
//!   display bounds, `half_res` previews, reference/result compare loading)
//! - `resources/GenericUILibrary/comparison.py` (slider compare clipping and
//!   the 2px white divider line)
//! - `enhance_stack/components/batch_page_v2/batch_page_v2_layout.py` and
//!   `batch_page_controller.py` (delete-target resolution, without the SQL)
//!
//! Everything here is pure data-in/data-out so the UI layer stays dumb.

use std::path::Path;

use image::{ImageFormat, Rgba, RgbaImage};

/// Pure-Rust embedded JPEG preview extractor for RAW/DNG camera files
/// (`.dng`, `.cr2`, `.nef`, `.arw`, `.rw2`, `.orf`, `.raf`).
/// Scans the file for the largest valid JPEG stream (`FF D8 FF ... FF D9`) so
/// RAW bursts display instantly in the mobile Display Panel with zero C++.
pub fn extract_raw_embedded_preview(path: &Path) -> Option<RgbaImage> {
    let bytes = std::fs::read(path).ok()?;
    let mut best: Option<&[u8]> = None;
    let mut i = 0usize;
    while i + 3 < bytes.len() {
        if bytes[i] == 0xFF && bytes[i + 1] == 0xD8 && bytes[i + 2] == 0xFF {
            let start = i;
            let mut j = start + 3;
            while j + 1 < bytes.len() {
                if bytes[j] == 0xFF && bytes[j + 1] == 0xD9 {
                    let end = j + 2;
                    let len = end - start;
                    // Ignore tiny EXIF thumbnails (< 8 KB) when larger preview exists
                    if len >= 8 * 1024 && best.is_none_or(|b| len > b.len()) {
                        best = Some(&bytes[start..end]);
                    }
                    i = end;
                    break;
                }
                j += 1;
            }
            if j + 1 >= bytes.len() {
                break;
            }
        } else {
            i += 1;
        }
    }
    let slice = best?;
    image::load_from_memory_with_format(slice, ImageFormat::Jpeg)
        .ok()
        .map(|d| d.into_rgba8())
}

/// Pure-Rust Lossless JPEG (ISO/IEC 10918-1 SOF3 / LJ92) decoder for tiled DNG
/// files (`Compression = 7`). Supports `Nf` components (1/2/4), 8..=16-bit
/// precision, Huffman DC tables, and predictors 1..=7.
fn decode_lj92_tile(buf: &[u8]) -> Option<(usize, usize, usize, Vec<u16>)> {
    if buf.len() < 8 || buf[0] != 0xFF || buf[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    let mut precision = 0usize;
    let mut height = 0usize;
    let mut width = 0usize;
    let mut ncomp = 0usize;
    let mut huff_counts = [[0u8; 16]; 4];
    let mut huff_syms: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut comp_td = [0usize; 4];
    let mut predictor = 1u8;
    let mut sos_end = 0usize;

    while pos + 4 <= buf.len() {
        if buf[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker = buf[pos + 1];
        if marker == 0xD8 || marker == 0x00 || (0xD0..=0xD7).contains(&marker) {
            pos += 2;
            continue;
        }
        if marker == 0xD9 {
            break;
        }
        let seg_len = u16::from_be_bytes([buf[pos + 2], buf[pos + 3]]) as usize;
        let seg_start = pos + 4;
        let seg_end = pos + 2 + seg_len;
        if seg_end > buf.len() {
            return None;
        }
        match marker {
            0xC3 => {
                // SOF3
                precision = buf[seg_start] as usize;
                height = u16::from_be_bytes([buf[seg_start + 1], buf[seg_start + 2]]) as usize;
                width = u16::from_be_bytes([buf[seg_start + 3], buf[seg_start + 4]]) as usize;
                ncomp = buf[seg_start + 5] as usize;
                if ncomp == 0 || ncomp > 4 || width == 0 || height == 0 {
                    return None;
                }
            }
            0xC4 => {
                // DHT
                let mut h = seg_start;
                while h + 17 <= seg_end {
                    let info = buf[h];
                    let id = (info & 0x0F) as usize;
                    h += 1;
                    if id >= 4 {
                        return None;
                    }
                    let mut total = 0usize;
                    for l in 0..16 {
                        huff_counts[id][l] = buf[h + l];
                        total += buf[h + l] as usize;
                    }
                    h += 16;
                    if h + total > seg_end {
                        return None;
                    }
                    huff_syms[id] = buf[h..h + total].to_vec();
                    h += total;
                }
            }
            0xDA => {
                // SOS
                let ns = buf[seg_start] as usize;
                let mut s = seg_start + 1;
                for c in 0..ns.min(4) {
                    let _cs = buf[s];
                    comp_td[c] = ((buf[s + 1] >> 4) & 0x0F) as usize;
                    s += 2;
                }
                predictor = buf[s];
                sos_end = seg_end;
                break;
            }
            _ => {}
        }
        pos = seg_end;
    }

    if sos_end == 0 || width == 0 || height == 0 || ncomp == 0 {
        return None;
    }

    // Build canonical Huffman decode tables (fast lookup by code length 1..=16)
    let mut min_code = [[0u32; 17]; 4];
    let mut max_code = [[0i32; 17]; 4];
    let mut val_ptr = [[0usize; 17]; 4];
    for t in 0..4 {
        let mut code = 0u32;
        let mut idx = 0usize;
        for len in 1..=16 {
            let cnt = huff_counts[t][len - 1] as usize;
            if cnt == 0 {
                max_code[t][len] = -1;
            } else {
                min_code[t][len] = code;
                val_ptr[t][len] = idx;
                idx += cnt;
                code += cnt as u32;
                max_code[t][len] = (code as i32) - 1;
            }
            code <<= 1;
        }
    }

    // Bit reader with JPEG byte-stuffing (0xFF 0x00 -> 0xFF)
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
        buf: u64,
        bits: u32,
    }
    impl<'a> BitReader<'a> {
        fn refill(&mut self) {
            while self.bits <= 32 && self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                if b == 0xFF {
                    if self.pos < self.data.len() && self.data[self.pos] == 0x00 {
                        self.pos += 1;
                    } else if self.pos < self.data.len() {
                        // Reached marker; pad with zero bits
                        self.pos = self.data.len();
                        break;
                    }
                }
                self.buf = (self.buf << 8) | (b as u64);
                self.bits += 8;
            }
        }
        fn read_bit(&mut self) -> u32 {
            if self.bits == 0 {
                self.refill();
            }
            if self.bits == 0 {
                return 0;
            }
            self.bits -= 1;
            ((self.buf >> self.bits) & 1) as u32
        }
        fn read_bits(&mut self, n: u32) -> u32 {
            if n == 0 {
                return 0;
            }
            if self.bits < n {
                self.refill();
            }
            if self.bits < n {
                let v = (self.buf << (n - self.bits)) & ((1u64 << n) - 1);
                self.bits = 0;
                return v as u32;
            }
            self.bits -= n;
            ((self.buf >> self.bits) & ((1u64 << n) - 1)) as u32
        }
    }

    let mut br = BitReader {
        data: &buf[sos_end..],
        pos: 0,
        buf: 0,
        bits: 0,
    };
    let mut out = vec![0u16; width * height * ncomp];
    let init_pred = 1i32 << (precision.clamp(2, 16) - 1);

    for y in 0..height {
        for x in 0..width {
            for c in 0..ncomp {
                let td = comp_td[c].min(3);
                let mut code = 0u32;
                let mut ssss = 0u32;
                let mut found = false;
                for len in 1..=16 {
                    code = (code << 1) | br.read_bit();
                    if (code as i32) <= max_code[td][len] {
                        let off = val_ptr[td][len] + (code - min_code[td][len]) as usize;
                        if off < huff_syms[td].len() {
                            ssss = huff_syms[td][off] as u32;
                            found = true;
                        }
                        break;
                    }
                }
                if !found {
                    return None;
                }
                let diff = if ssss == 0 {
                    0i32
                } else if ssss == 16 {
                    32768i32
                } else {
                    let bits = br.read_bits(ssss) as i32;
                    let half = 1i32 << (ssss - 1);
                    if bits < half {
                        bits - ((1i32 << ssss) - 1)
                    } else {
                        bits
                    }
                };
                let pred = if y == 0 && x == 0 {
                    init_pred
                } else if y == 0 {
                    out[(y * width + (x - 1)) * ncomp + c] as i32
                } else if x == 0 {
                    out[((y - 1) * width + x) * ncomp + c] as i32
                } else {
                    let ra = out[(y * width + (x - 1)) * ncomp + c] as i32;
                    let rb = out[((y - 1) * width + x) * ncomp + c] as i32;
                    let rc = out[((y - 1) * width + (x - 1)) * ncomp + c] as i32;
                    match predictor {
                        1 => ra,
                        2 => rb,
                        3 => rc,
                        4 => ra + rb - rc,
                        5 => ra + ((rb - rc) >> 1),
                        6 => rb + ((ra - rc) >> 1),
                        7 => (ra + rb) >> 1,
                        _ => ra,
                    }
                };
                out[(y * width + x) * ncomp + c] = pred.wrapping_add(diff) as u16;
            }
        }
    }

    Some((width, height, ncomp, out))
}

/// Lightweight pure-Rust TIFF/DNG Bayer reader for **display preview only**.
/// Supports uncompressed strips (`Compression = 1`, 8/10/12/16-bit) AND tiled
/// Lossless JPEG (`Compression = 7`, SOF3 / LJ92).
/// Decoded raw Bayer sensor mosaic (`u16`) + minimal camera metadata for
/// linear RAW denoising before demosaic and gamma 2.2 tone mapping.
pub struct DngRawBayer {
    pub width: usize,
    pub height: usize,
    pub mosaic: Vec<u16>,
    pub cfa_pattern: [u8; 4],
    pub black_level: f32,
    pub white_level: f32,
    pub orientation: u16,
}

/// Real DCB demosaicing lives in `taichi_vision/taichi_algorithm/aot_tcm/*/dcb_*.tcm`.
pub fn read_dng_raw_bayer(path: &Path) -> Option<DngRawBayer> {
    let data = std::fs::read(path).ok()?;
    if data.len() < 16 {
        return None;
    }
    let le = match &data[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |off: usize| -> Option<u16> {
        let s = data.get(off..off + 2)?;
        Some(if le { u16::from_le_bytes([s[0], s[1]]) } else { u16::from_be_bytes([s[0], s[1]]) })
    };
    let u32_at = |off: usize| -> Option<u32> {
        let s = data.get(off..off + 4)?;
        Some(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };
    if u16_at(2)? != 42 {
        return None;
    }
    let ifd = u32_at(4)? as usize;
    let count = u16_at(ifd)? as usize;

    let mut width = 0usize;
    let mut height = 0usize;
    let mut bps = 16u16;
    let mut compression = 1u16;
    let mut strip_offsets: Vec<usize> = Vec::new();
    let mut strip_counts: Vec<usize> = Vec::new();
    let mut tile_width = 0usize;
    let mut tile_length = 0usize;
    let mut tile_offsets: Vec<usize> = Vec::new();
    let mut tile_counts: Vec<usize> = Vec::new();
    let mut rows_per_strip = 0usize;
    let mut cfa_pattern = [0u8, 1u8, 1u8, 2u8]; // default RGGB
    let mut white_level = 0.0f32;
    let mut black_level = 0.0f32;
    let mut orientation = 1u16;

    let read_u32_array = |typ: u16, cnt: usize, val_off: usize| -> Vec<usize> {
        if cnt == 1 {
            let v = match typ {
                3 => u16_at(val_off).unwrap_or(0) as usize,
                _ => u32_at(val_off).unwrap_or(0) as usize,
            };
            return vec![v];
        }
        let table_off = u32_at(val_off).unwrap_or(0) as usize;
        let mut out = Vec::with_capacity(cnt);
        for k in 0..cnt {
            let v = match typ {
                3 => u16_at(table_off + k * 2).unwrap_or(0) as usize,
                _ => u32_at(table_off + k * 4).unwrap_or(0) as usize,
            };
            out.push(v);
        }
        out
    };

    for k in 0..count {
        let e = ifd + 2 + k * 12;
        let (Some(tag), Some(typ), Some(cnt)) = (u16_at(e), u16_at(e + 2), u32_at(e + 4)) else {
            break;
        };
        let cnt = cnt as usize;
        let val_off = e + 8;
        match tag {
            256 => width = read_u32_array(typ, 1, val_off)[0],
            257 => height = read_u32_array(typ, 1, val_off)[0],
            258 => bps = u16_at(val_off).unwrap_or(16),
            259 => compression = u16_at(val_off).unwrap_or(1),
            273 => strip_offsets = read_u32_array(typ, cnt, val_off),
            274 => orientation = u16_at(val_off).unwrap_or(1),
            278 => rows_per_strip = read_u32_array(typ, 1, val_off)[0],
            279 => strip_counts = read_u32_array(typ, cnt, val_off),
            322 => tile_width = read_u32_array(typ, 1, val_off)[0],
            323 => tile_length = read_u32_array(typ, 1, val_off)[0],
            324 => tile_offsets = read_u32_array(typ, cnt, val_off),
            325 => tile_counts = read_u32_array(typ, cnt, val_off),
            33422 if cnt >= 4 => {
                if let Some(s) = data.get(val_off..val_off + 4) {
                    cfa_pattern = [s[0], s[1], s[2], s[3]];
                }
            }
            50714 => {
                // BlackLevel: when count > 1, val_off holds an offset pointer to the array.
                if typ == 3 {
                    black_level = read_u32_array(typ, cnt, val_off)
                        .first()
                        .copied()
                        .unwrap_or(0) as f32;
                } else if typ == 4 {
                    black_level = read_u32_array(typ, cnt, val_off)
                        .first()
                        .copied()
                        .unwrap_or(0) as f32;
                } else if typ == 5 {
                    let off = u32_at(val_off).unwrap_or(0) as usize;
                    if let (Some(n), Some(d)) = (u32_at(off), u32_at(off + 4)) {
                        if d > 0 {
                            black_level = n as f32 / d as f32;
                        }
                    }
                }
            }
            50717 => {
                // WhiteLevel: when count > 1, val_off holds an offset pointer to the array.
                white_level = read_u32_array(typ, cnt, val_off)
                    .first()
                    .copied()
                    .unwrap_or(0) as f32;
            }
            _ => {}
        }
    }

    let is_uncompressed = compression == 1 && !strip_offsets.is_empty();
    let is_lj92_tiled = compression == 7 && tile_width > 0 && tile_length > 0 && !tile_offsets.is_empty();
    if width < 4 || height < 4 || (!is_uncompressed && !is_lj92_tiled) {
        return None;
    }
    if rows_per_strip == 0 {
        rows_per_strip = height;
    }
    let max_val = if white_level > black_level {
        white_level
    } else {
        ((1u32 << bps.min(16)) - 1) as f32
    };
    let inv_range = 1.0 / (max_val - black_level).max(1.0);

    let mut mosaic = vec![0u16; width * height];
    if is_lj92_tiled {
        let tiles_across = (width + tile_width - 1) / tile_width;
        for (tidx, &toff) in tile_offsets.iter().enumerate() {
            let tcnt = tile_counts.get(tidx).copied().unwrap_or(0);
            let Some(tile_bytes) = data.get(toff..toff.saturating_add(tcnt)) else {
                continue;
            };
            let Some((dw, dh, nc, pixels)) = decode_lj92_tile(tile_bytes) else {
                continue;
            };
            let tx = (tidx % tiles_across) * tile_width;
            let ty = (tidx / tiles_across) * tile_length;
            let real_w = dw * nc;
            for ry in 0..dh {
                let y = ty + ry;
                if y >= height {
                    break;
                }
                for rx in 0..real_w {
                    let x = tx + rx;
                    if x >= width {
                        break;
                    }
                    mosaic[y * width + x] = pixels[ry * real_w + rx];
                }
            }
        }
    } else {
        // Build contiguous raw mosaic buffer from uncompressed strips
        let total_bytes: usize = strip_counts.iter().copied().sum();
        if total_bytes == 0 {
            return None;
        }
        let row_bytes = match bps {
            8 => width,
            10 => (width * 10 + 7) / 8,
            12 => (width * 12 + 7) / 8,
            16 => width * 2,
            _ => return None,
        };
        for (sidx, &soff) in strip_offsets.iter().enumerate() {
            let scnt = strip_counts.get(sidx).copied().unwrap_or(row_bytes * rows_per_strip);
            let Some(strip) = data.get(soff..soff.saturating_add(scnt)) else {
                break;
            };
            let y0 = sidx * rows_per_strip;
            let max_rows = (height.saturating_sub(y0)).min(rows_per_strip);
            for ry in 0..max_rows {
                let y = y0 + ry;
                let row_start = ry * row_bytes;
                let Some(row) = strip.get(row_start..row_start + row_bytes) else {
                    break;
                };
                let dst = &mut mosaic[y * width..(y + 1) * width];
                match bps {
                    8 => {
                        for x in 0..width {
                            dst[x] = row[x] as u16;
                        }
                    }
                    10 => {
                        let groups = width / 4;
                        for g in 0..groups {
                            let b = &row[g * 5..g * 5 + 5];
                            let x = g * 4;
                            dst[x] = ((b[0] as u16) << 2) | ((b[1] as u16) >> 6);
                            dst[x + 1] = (((b[1] as u16) & 0x3F) << 4) | ((b[2] as u16) >> 4);
                            dst[x + 2] = (((b[2] as u16) & 0x0F) << 6) | ((b[3] as u16) >> 2);
                            dst[x + 3] = (((b[3] as u16) & 0x03) << 8) | (b[4] as u16);
                        }
                    }
                    12 => {
                        let pairs = width / 2;
                        for p in 0..pairs {
                            let b = &row[p * 3..p * 3 + 3];
                            let x = p * 2;
                            dst[x] = ((b[0] as u16) << 4) | ((b[1] as u16) >> 4);
                            dst[x + 1] = (((b[1] as u16) & 0x0F) << 8) | (b[2] as u16);
                        }
                    }
                    16 => {
                        for x in 0..width {
                            dst[x] = if le {
                                u16::from_le_bytes([row[x * 2], row[x * 2 + 1]])
                            } else {
                                u16::from_be_bytes([row[x * 2], row[x * 2 + 1]])
                            };
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Some(DngRawBayer {
        width,
        height,
        mosaic,
        cfa_pattern,
        black_level,
        white_level: max_val,
        orientation,
    })
}

/// Fast 2x2 half-res Bayer demosaic + auto-WB + gamma 2.2 from a linear `[0.0, 1.0]`
/// Bayer plane (after raw denoising or straight from the sensor).
pub fn demosaic_linear_bayer_gamma(
    linear: &[f32],
    width: usize,
    height: usize,
    cfa_pattern: [u8; 4],
    orientation: u16,
) -> RgbaImage {
    let out_w = (width / 2).max(1);
    let out_h = (height / 2).max(1);
    let mut rgb = vec![0.0f32; out_w * out_h * 3];
    let mut mean_r = 0.0f64;
    let mut mean_g = 0.0f64;
    let mut mean_b = 0.0f64;
    for oy in 0..out_h {
        let y = oy * 2;
        for ox in 0..out_w {
            let x = ox * 2;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut gn = 0.0f32;
            let mut b = 0.0f32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let c = cfa_pattern[dy * 2 + dx];
                    let v = linear[(y + dy) * width + (x + dx)].clamp(0.0, 1.0);
                    match c {
                        0 => r = v,
                        1 => {
                            g += v;
                            gn += 1.0;
                        }
                        _ => b = v,
                    }
                }
            }
            if gn > 0.0 {
                g /= gn;
            }
            let idx = (oy * out_w + ox) * 3;
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
            mean_r += r as f64;
            mean_g += g as f64;
            mean_b += b as f64;
        }
    }
    let n = (out_w * out_h).max(1) as f64;
    let (mr, mg, mb) = (mean_r / n, mean_g / n, mean_b / n);
    let gain_r = (mg / mr.max(1e-5)).clamp(0.5, 4.0) as f32;
    let gain_b = (mg / mb.max(1e-5)).clamp(0.5, 4.0) as f32;
    let exp_gain = (0.18 / (mg.max(1e-4) as f32)).clamp(0.5, 8.0);
    let to_srgb = |v: f32| -> u8 {
        let x = v.clamp(0.0, 1.0);
        let g = x.powf(1.0 / 2.2);
        (g * 255.0).round().clamp(0.0, 255.0) as u8
    };
    let mut out = RgbaImage::new(out_w as u32, out_h as u32);
    for oy in 0..out_h {
        for ox in 0..out_w {
            let idx = (oy * out_w + ox) * 3;
            out.put_pixel(
                ox as u32,
                oy as u32,
                Rgba([
                    to_srgb(rgb[idx] * gain_r * exp_gain),
                    to_srgb(rgb[idx + 1] * exp_gain),
                    to_srgb(rgb[idx + 2] * gain_b * exp_gain),
                    255,
                ]),
            );
        }
    }
    match orientation {
        3 => image::imageops::rotate180(&out),
        6 => image::imageops::rotate90(&out),
        8 => image::imageops::rotate270(&out),
        _ => out,
    }
}

fn read_dng_bayer_preview(path: &Path) -> Option<RgbaImage> {
    let raw = read_dng_raw_bayer(path)?;
    let inv_range = 1.0 / (raw.white_level - raw.black_level).max(1.0);
    let linear: Vec<f32> = raw
        .mosaic
        .iter()
        .map(|&v| ((v as f32) - raw.black_level).max(0.0) * inv_range)
        .collect();
    Some(demosaic_linear_bayer_gamma(
        &linear,
        raw.width,
        raw.height,
        raw.cfa_pattern,
        raw.orientation,
    ))
}

/// Loads a display-ready image (supports PNG/JPEG **and** DNG/RAW via embedded
/// JPEG preview or uncompressed Bayer preview fallback), scaled to fit `max_edge`.
pub fn load_display_image(path: &Path, max_edge: u32) -> Result<RgbaImage, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let decoded = if matches!(
        ext.as_str(),
        "dng" | "cr2" | "cr3" | "nef" | "arw" | "rw2" | "orf" | "raf" | "pef"
    ) {
        extract_raw_embedded_preview(path)
            .or_else(|| read_dng_bayer_preview(path))
            .ok_or_else(|| format!("Failed to decode RAW preview for '{}'", path.display()))?
    } else {
        image::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?
            .into_rgba8()
    };
    if max_edge == 0 || max_edge == u32::MAX {
        Ok(decoded)
    } else {
        Ok(downscale_to_fit(&decoded, max_edge, max_edge))
    }
}

/// Fast lightweight thumbnail loader for the SD horizontal filmstrip & batch cards.
/// For RAW/DNG, scans only the first 256 KB for an embedded JPEG preview (avoiding
/// scanning 15+ MB when no preview exists), falls back to `load_display_image`, and
/// downscales with `FilterType::Nearest` for snappy UI rendering.
pub fn load_fast_thumbnail(path: &Path, max_edge: u32) -> Result<RgbaImage, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let decoded = if matches!(
        ext.as_str(),
        "dng" | "cr2" | "cr3" | "nef" | "arw" | "rw2" | "orf" | "raf" | "pef"
    ) {
        extract_raw_embedded_preview_head(path, 256 * 1024)
            .or_else(|| read_dng_bayer_preview(path))
            .ok_or_else(|| format!("Failed to decode RAW thumbnail for '{}'", path.display()))?
    } else {
        image::open(path)
            .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?
            .into_rgba8()
    };
    let (w, h) = (decoded.width(), decoded.height());
    if max_edge == 0 || (w <= max_edge && h <= max_edge) {
        return Ok(decoded);
    }
    let scale = (max_edge as f32 / w as f32).min(max_edge as f32 / h as f32);
    let new_w = ((w as f32 * scale).round() as u32).clamp(1, w);
    let new_h = ((h as f32 * scale).round() as u32).clamp(1, h);
    Ok(image::imageops::resize(
        &decoded,
        new_w,
        new_h,
        image::imageops::FilterType::Nearest,
    ))
}

fn extract_raw_embedded_preview_head(path: &Path, max_bytes: usize) -> Option<RgbaImage> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; max_bytes];
    let n = file.read(&mut buf).ok()?;
    buf.truncate(n);
    let mut i = 0usize;
    while i + 3 < buf.len() {
        if buf[i] == 0xFF && buf[i + 1] == 0xD8 && buf[i + 2] == 0xFF {
            let start = i;
            let mut j = start + 3;
            while j + 1 < buf.len() {
                if buf[j] == 0xFF && buf[j + 1] == 0xD9 {
                    let end = j + 2;
                    if end - start >= 4 * 1024 {
                        if let Ok(d) =
                            image::load_from_memory_with_format(&buf[start..end], ImageFormat::Jpeg)
                        {
                            return Some(d.into_rgba8());
                        }
                    }
                    i = end;
                    break;
                }
                j += 1;
            }
            if j + 1 >= buf.len() {
                break;
            }
        } else {
            i += 1;
        }
    }
    None
}

use crate::viewer_state::{CompareMode, ViewerState, MAX_SPLIT_RATIO, MIN_SPLIT_RATIO};

/// Which side of a slider comparison an image belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareSide {
    Left,
    Right,
}

/// Downscale `img` so it fits inside `max_w x max_h` (KeepAspectRatio, never upscales).
///
/// Mirrors the desktop `ImageLoaderThread._resize_image` / PIL `thumbnail()`
/// behavior: if the image already fits, it is returned unchanged.
pub fn downscale_to_fit(img: &RgbaImage, max_w: u32, max_h: u32) -> RgbaImage {
    let (w, h) = (img.width(), img.height());
    if max_w == 0 || max_h == 0 || w == 0 || h == 0 {
        return img.clone();
    }
    if w <= max_w && h <= max_h {
        return img.clone();
    }
    let scale = (max_w as f32 / w as f32).min(max_h as f32 / h as f32);
    // At least 1x1, never larger than the source.
    let new_w = ((w as f32 * scale).round() as u32).clamp(1, w);
    let new_h = ((h as f32 * scale).round() as u32).clamp(1, h);
    image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Triangle)
}

/// Extracts the left portion of `img` up to `split_ratio` of its width.
pub fn clip_left(img: &RgbaImage, split_ratio: f32) -> RgbaImage {
    let ratio = split_ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return img.clone();
    }
    let split_x = ((w as f32 * ratio).round() as u32).min(w);
    let split_x = split_x.min(w.saturating_sub(1));
    let mut out = RgbaImage::new(split_x, h);
    for y in 0..h {
        for x in 0..split_x {
            out.put_pixel(x, y, *img.get_pixel(x, y));
        }
    }
    out
}

/// Extracts the right portion of `img` from `split_ratio` of its width.
pub fn clip_right(img: &RgbaImage, split_ratio: f32) -> RgbaImage {
    let ratio = split_ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return img.clone();
    }
    let split_x = ((w as f32 * ratio).round() as u32).min(w.saturating_sub(1));
    let out_w = w - split_x;
    let mut out = RgbaImage::new(out_w, h);
    for y in 0..h {
        for x in split_x..w {
            out.put_pixel(x - split_x, y, *img.get_pixel(x, y));
        }
    }
    out
}

/// Builds the 2px white divider shown at the slider position.
///
/// Mirrors `comparison.to_qml`: `x: width * sliderPos - 1; width: 2; color: 'white'`.
pub fn divider(height: u32) -> RgbaImage {
    RgbaImage::from_pixel(2, height.max(1), Rgba([255, 255, 255, 255]))
}

/// Splits a pair of same-size compare images at `split_ratio`.
///
/// Returns `(left_clipped, right_clipped, divider)` where `left_clipped` holds
/// the left part of `left`, `right_clipped` the right part of `right`, and
/// `divider` a 2px white RGBA strip the height of the images. Mismatched sizes
/// are resolved exactly like the desktop `ComparisonImageLoaderThread`: the
/// right image is scaled to the left image's size (IgnoreAspectRatio) before
/// the split, so the two sides always stay registered.
pub fn crop_for_slider_compare(
    left: &RgbaImage,
    right: &RgbaImage,
    split_ratio: f32,
) -> (RgbaImage, RgbaImage, RgbaImage) {
    let ratio = split_ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
    if left.dimensions() != right.dimensions() && right.width() > 0 {
        let right = image::imageops::resize(
            right,
            left.width(),
            left.height(),
            image::imageops::FilterType::Triangle,
        );
        return (
            clip_left(left, ratio),
            clip_right(&right, ratio),
            divider(left.height()),
        );
    }
    (
        clip_left(left, ratio),
        clip_right(right, ratio),
        divider(left.height()),
    )
}

/// Loads an image from disk into an RGBA buffer.
///
/// Reports decode failures as human-readable errors (the desktop threads emit
/// `error_occurred` signals; here the caller gets the message directly).
pub fn load_image_from_path(path: &str) -> Result<RgbaImage, String> {
    if path.trim().is_empty() {
        return Err("Image path is empty".to_string());
    }
    let p = Path::new(path);
    if !p.exists() {
        return Err(format!("File not found: {path}"));
    }
    if !p.is_file() {
        return Err(format!("Not a file: {path}"));
    }
    match image::open(p) {
        Ok(img) => Ok(img.into_rgba8()),
        Err(e) => Err(format!("Failed to load image: {path}: {e}")),
    }
}

/// What to delete, mirroring the desktop `BatchDeleteWorker(batch_ids=...)`
/// constructor: either one batch or a multi-selection of batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeleteScope {
    Single(i64),
    Multi(Vec<i64>),
}

/// Resolves a [`DeleteScope`] against the current selection.
///
/// Returns a de-duplicated, ascending list of batch IDs to delete:
/// - [`DeleteScope::Single`] deletes exactly that one ID (even if unselected).
/// - [`DeleteScope::Multi`] deletes the union of `selected_ids`; an empty
///   selection deletes nothing (the desktop asks the user to select first).
pub fn resolve_delete_targets(scope: &DeleteScope, selected_ids: &[i64]) -> Vec<i64> {
    match scope {
        DeleteScope::Single(id) => vec![*id],
        DeleteScope::Multi(selection) => {
            let mut ids: Vec<i64> = if selection.is_empty() {
                selected_ids.to_vec()
            } else {
                selection.clone()
            };
            ids.sort_unstable();
            ids.dedup();
            ids
        }
    }
}

/// Deletes `ids` from `images` (the in-memory list the UI renders), returning
/// the updated list. Pure bookkeeping: persistence stays with the DB layer.
pub fn remove_ids_from_list(images: &[String], ids: &[i64]) -> Vec<String> {
    images
        .iter()
        .enumerate()
        .filter(|(idx, _)| !ids.contains(&(*idx as i64)))
        .map(|(_, img)| img.clone())
        .collect()
}

/// How the viewer should present the current image after an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewerUpdate {
    /// Show the image at the given index (resets zoom to fit).
    ShowIndex(usize),
    /// Step one image forward (wraps).
    Next,
    /// Step one image backward (wraps).
    Prev,
    /// Show the compare view for the current image.
    Compare,
}

/// Applies `update` to `state`, mirroring the desktop preview navigation
/// (`_show_next_frame` / `_show_prev_frame` / compare activation).
pub fn apply_viewer_update(state: &mut ViewerState, update: ViewerUpdate) {
    match update {
        ViewerUpdate::ShowIndex(i) => state.set_index(i),
        ViewerUpdate::Next => state.next_image(),
        ViewerUpdate::Prev => state.prev_image(),
        ViewerUpdate::Compare => state.set_compare_mode(CompareMode::Slider),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, color: [u8; 4]) -> RgbaImage {
        RgbaImage::from_pixel(w, h, Rgba(color))
    }

    #[test]
    fn downscale_fits_inside_bounds_keeping_aspect() {
        let img = solid(2000, 1000, [255, 0, 0, 255]);
        let out = downscale_to_fit(&img, 500, 500);
        assert_eq!((out.width(), out.height()), (500, 250));

        // Portrait image: width is the constraint.
        let img = solid(1000, 2000, [0, 255, 0, 255]);
        let out = downscale_to_fit(&img, 500, 500);
        assert_eq!((out.width(), out.height()), (250, 500));

        // Already smaller: untouched.
        let img = solid(100, 50, [0, 0, 255, 255]);
        let out = downscale_to_fit(&img, 500, 500);
        assert_eq!((out.width(), out.height()), (100, 50));

        // Degenerate bounds: no panic, image unchanged.
        let img = solid(64, 32, [9, 9, 9, 255]);
        let out = downscale_to_fit(&img, 0, 100);
        assert_eq!((out.width(), out.height()), (64, 32));
        let out = downscale_to_fit(&img, 100, 0);
        assert_eq!((out.width(), out.height()), (64, 32));
    }

    #[test]
    fn slider_split_clips_and_divides() {
        let left = solid(100, 40, [255, 0, 0, 255]);
        let right = solid(100, 40, [0, 0, 255, 255]);
        let (lc, rc, dv) = crop_for_slider_compare(&left, &right, 0.5);
        assert_eq!((lc.width(), lc.height()), (50, 40));
        assert_eq!((rc.width(), rc.height()), (50, 40));
        assert_eq!((dv.width(), dv.height()), (2, 40));
        assert_eq!(dv.get_pixel(0, 0), &Rgba([255, 255, 255, 255]));

        // Extreme splits clamp into 0.05..=0.95 so both slices stay non-empty.
        let (lc, rc, _) = crop_for_slider_compare(&left, &right, 0.0);
        assert_eq!((lc.width(), rc.width()), (5, 95));
        let (lc, rc, _) = crop_for_slider_compare(&left, &right, 1.0);
        assert_eq!((lc.width(), rc.width()), (95, 5));

        // Ratio outside 0..1 is clamped into the same band.
        let (lc, rc, _) = crop_for_slider_compare(&left, &right, 2.0);
        assert_eq!((lc.width(), rc.width()), (95, 5));

        // Mismatched sizes: right is resized to the left's size first.
        let right_small = solid(40, 20, [0, 255, 0, 255]);
        let (lc, rc, dv) = crop_for_slider_compare(&left, &right_small, 0.5);
        assert_eq!((lc.width(), lc.height()), (50, 40));
        assert_eq!((rc.width(), rc.height()), (50, 40));
        assert_eq!(dv.height(), 40);
    }

    #[test]
    fn delete_scope_single_and_multi_resolution() {
        // Single: exactly that ID.
        assert_eq!(
            resolve_delete_targets(&DeleteScope::Single(7), &[]),
            vec![7]
        );
        // Single ignores the selection entirely.
        assert_eq!(
            resolve_delete_targets(&DeleteScope::Single(7), &[1, 2, 3]),
            vec![7]
        );
        // Multi: union of the selection, de-duplicated and sorted.
        assert_eq!(
            resolve_delete_targets(&DeleteScope::Multi(vec![9, 3, 9, 1]), &[]),
            vec![1, 3, 9]
        );
        // Multi with an explicit empty selection falls back to `selected_ids`.
        assert_eq!(
            resolve_delete_targets(&DeleteScope::Multi(vec![]), &[4, 2, 4]),
            vec![2, 4]
        );
        // Multi with both empty deletes nothing.
        assert!(resolve_delete_targets(&DeleteScope::Multi(vec![]), &[]).is_empty());
    }

    #[test]
    fn remove_ids_and_viewer_updates() {
        let images = vec!["a".into(), "b".into(), "c".into()];
        assert_eq!(remove_ids_from_list(&images, &[1]), vec!["a".to_string(), "c".to_string()]);
        assert_eq!(remove_ids_from_list(&images, &[0, 2]), vec!["b".to_string()]);
        assert!(remove_ids_from_list(&images, &[0, 1, 2]).is_empty());
        assert_eq!(remove_ids_from_list(&images, &[]), images);

        let mut vs = ViewerState::new(3);
        apply_viewer_update(&mut vs, ViewerUpdate::ShowIndex(1));
        assert_eq!(vs.current_index, 1);
        apply_viewer_update(&mut vs, ViewerUpdate::Next);
        assert_eq!(vs.current_index, 2);
        apply_viewer_update(&mut vs, ViewerUpdate::Prev);
        assert_eq!(vs.current_index, 1);
        apply_viewer_update(&mut vs, ViewerUpdate::Compare);
        assert_eq!(vs.compare_mode, CompareMode::Slider);
        assert_eq!(vs.left_split_ratio, crate::viewer_state::DEFAULT_SPLIT_RATIO);
    }

    #[test]
    fn load_image_reports_missing_and_bad_files() {
        assert!(load_image_from_path("").is_err());
        assert!(load_image_from_path("Z:/definitely/not/here.png").is_err());
        let err = load_image_from_path("Z:/definitely/not/here.png").unwrap_err();
        assert!(err.contains("File not found"), "unexpected error: {err}");
        // Directory is rejected as not-a-file.
        assert!(load_image_from_path(".").is_err());
    }
}
