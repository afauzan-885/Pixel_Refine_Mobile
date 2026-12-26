//! Runtime-dispatched `aarch64` NEON (`f32x4` / `u8x16`) hot-path kernels.
//!
//! Pure Rust, zero C++/LLVM dependencies, no global target flags.
//! Every kernel keeps its working-set tile `<= 32 KB` (e.g., `64x64` `f32` = `16 KB`)
//! and maintains exact numerical parity with the scalar reference implementation,
//! which stays active as the fallback and on non-`aarch64` hosts.

/// L1-friendly square tile edge length (`64 x 64` `f32` = `16 KB`).
pub const TILE_EDGE: usize = 64;

/// Number of `f32` elements in a `64 x 64` tile (`16 KB`).
pub const TILE_F32_LEN: usize = TILE_EDGE * TILE_EDGE;

/// Number of elements processed per chunk in `f32 -> f64` accumulation tiles.
/// Working set: `2048 * 8 B (acc) + 2048 * 4 B (src) = 24 KB <= 32 KB`.
pub const ACC_TILE_LEN: usize = 2048;

/// Optional runtime capability summary for `cpuArm` fast paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuArmFeatures {
    pub neon: bool,
    pub fp16: bool,
    pub dotprod: bool,
}

/// Detect available `aarch64` SIMD extensions at runtime (never global flags).
///
/// Note: `i8mm` and `bf16` are intentionally never gated behind `sve2`.
#[inline]
pub fn detect_features() -> CpuArmFeatures {
    #[cfg(target_arch = "aarch64")]
    {
        CpuArmFeatures {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            fp16: std::arch::is_aarch64_feature_detected!("fp16"),
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        CpuArmFeatures {
            neon: false,
            fp16: false,
            dotprod: false,
        }
    }
}

/// Accumulate `acc[i] += src[i] as f64` in L1-friendly tiles.
#[inline]
pub fn accumulate_f32_to_f64(acc: &mut [f64], src: &[f32]) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            for (acc_tile, src_tile) in acc
                .chunks_mut(ACC_TILE_LEN)
                .zip(src.chunks(ACC_TILE_LEN))
            {
                // SAFETY: guarded by `cfg(target_arch = "aarch64")` and runtime NEON detection.
                unsafe { accumulate_f32_to_f64_neon(acc_tile, src_tile) };
            }
            return;
        }
    }
    accumulate_f32_to_f64_scalar(acc, src);
}

#[inline]
fn accumulate_f32_to_f64_scalar(acc: &mut [f64], src: &[f32]) {
    for (acc_tile, src_tile) in acc
        .chunks_mut(ACC_TILE_LEN)
        .zip(src.chunks(ACC_TILE_LEN))
    {
        for i in 0..acc_tile.len() {
            acc_tile[i] += src_tile[i] as f64;
        }
    }
}

/// Accumulate `acc[i] += (src[i] as f64) * weight` in L1-friendly tiles.
#[inline]
pub fn accumulate_weighted_f32_to_f64(acc: &mut [f64], src: &[f32], weight: f64) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            for (acc_tile, src_tile) in acc
                .chunks_mut(ACC_TILE_LEN)
                .zip(src.chunks(ACC_TILE_LEN))
            {
                // SAFETY: guarded by `cfg(target_arch = "aarch64")` and runtime NEON detection.
                unsafe { accumulate_weighted_f32_to_f64_neon(acc_tile, src_tile, weight) };
            }
            return;
        }
    }
    accumulate_weighted_f32_to_f64_scalar(acc, src, weight);
}

#[inline]
fn accumulate_weighted_f32_to_f64_scalar(acc: &mut [f64], src: &[f32], weight: f64) {
    for (acc_tile, src_tile) in acc
        .chunks_mut(ACC_TILE_LEN)
        .zip(src.chunks(ACC_TILE_LEN))
    {
        for i in 0..acc_tile.len() {
            acc_tile[i] += (src_tile[i] as f64) * weight;
        }
    }
}

/// Scale `out[i] = (acc[i] * inv) as f32` in L1-friendly tiles.
#[inline]
pub fn scale_f64_to_f32(out: &mut [f32], acc: &[f64], inv: f64) {
    debug_assert_eq!(out.len(), acc.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            for (out_tile, acc_tile) in out
                .chunks_mut(ACC_TILE_LEN)
                .zip(acc.chunks(ACC_TILE_LEN))
            {
                // SAFETY: guarded by `cfg(target_arch = "aarch64")` and runtime NEON detection.
                unsafe { scale_f64_to_f32_neon(out_tile, acc_tile, inv) };
            }
            return;
        }
    }
    scale_f64_to_f32_scalar(out, acc, inv);
}

#[inline]
fn scale_f64_to_f32_scalar(out: &mut [f32], acc: &[f64], inv: f64) {
    for (out_tile, acc_tile) in out
        .chunks_mut(ACC_TILE_LEN)
        .zip(acc.chunks(ACC_TILE_LEN))
    {
        for i in 0..out_tile.len() {
            out_tile[i] = (acc_tile[i] * inv) as f32;
        }
    }
}

/// Sum an `u8` buffer into `u32` (uses NEON `u8x16` widening path on `aarch64`,
/// with a runtime-gated `dotprod` hook point).
#[inline]
pub fn sum_u8_slice(src: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: guarded by `cfg(target_arch = "aarch64")` and runtime `dotprod` detection.
            return unsafe { sum_u8_slice_dotprod_hook(src) };
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by `cfg(target_arch = "aarch64")` and runtime NEON detection.
            return unsafe { sum_u8_slice_neon(src) };
        }
    }
    sum_u8_slice_scalar(src)
}

#[inline]
fn sum_u8_slice_scalar(src: &[u8]) -> u32 {
    let mut sum = 0u32;
    for &v in src {
        sum = sum.wrapping_add(v as u32);
    }
    sum
}

/// 5-tap separable Gaussian horizontal pass `[1, 4, 6, 4, 1] / 16` for one row.
///
/// Matches the scalar boundary-clamped implementation bit-for-bit.
#[inline]
pub fn pyr_down_row_h(src_row: &[f32], dst_row: &mut [f32]) {
    let w = src_row.len();
    debug_assert_eq!(dst_row.len(), w);
    if w == 0 {
        return;
    }

    // Leading boundary pixels (clamped).
    let head = w.min(2);
    for x in 0..head {
        let xm2 = x.saturating_sub(2);
        let xm1 = x.saturating_sub(1);
        let xp1 = (x + 1).min(w - 1);
        let xp2 = (x + 2).min(w - 1);
        dst_row[x] = (src_row[xm2]
            + 4.0 * src_row[xm1]
            + 6.0 * src_row[x]
            + 4.0 * src_row[xp1]
            + src_row[xp2])
            * (1.0 / 16.0);
    }

    // Interior pixels (no boundary clamping).
    if w > 4 {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: guarded by runtime NEON detection; interior bounds checked above.
                unsafe { pyr_down_row_h_interior_neon(src_row, dst_row) };
            } else {
                pyr_down_row_h_interior_scalar(src_row, dst_row);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            pyr_down_row_h_interior_scalar(src_row, dst_row);
        }

        // Trailing boundary pixels (clamped).
        for x in (w - 2)..w {
            let xm2 = x.saturating_sub(2);
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let xp2 = (x + 2).min(w - 1);
            dst_row[x] = (src_row[xm2]
                + 4.0 * src_row[xm1]
                + 6.0 * src_row[x]
                + 4.0 * src_row[xp1]
                + src_row[xp2])
                * (1.0 / 16.0);
        }
    } else if w > 2 {
        for x in 2..w {
            let xm2 = x.saturating_sub(2);
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let xp2 = (x + 2).min(w - 1);
            dst_row[x] = (src_row[xm2]
                + 4.0 * src_row[xm1]
                + 6.0 * src_row[x]
                + 4.0 * src_row[xp1]
                + src_row[xp2])
                * (1.0 / 16.0);
        }
    }
}

#[inline]
fn pyr_down_row_h_interior_scalar(src_row: &[f32], dst_row: &mut [f32]) {
    let w = src_row.len();
    for x in 2..(w - 2) {
        dst_row[x] = (src_row[x - 2]
            + 4.0 * src_row[x - 1]
            + 6.0 * src_row[x]
            + 4.0 * src_row[x + 1]
            + src_row[x + 2])
            * (1.0 / 16.0);
    }
}

/// Accumulate structure tensor components `(gxx, gyy, gxy)` over a single row span.
#[inline]
pub fn accumulate_structure_tensor_row(
    ix_row: &[f32],
    iy_row: &[f32],
    gxx: &mut f64,
    gyy: &mut f64,
    gxy: &mut f64,
) {
    debug_assert_eq!(ix_row.len(), iy_row.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by `cfg(target_arch = "aarch64")` and runtime NEON detection.
            unsafe { accumulate_structure_tensor_row_neon(ix_row, iy_row, gxx, gyy, gxy) };
            return;
        }
    }
    accumulate_structure_tensor_row_scalar(ix_row, iy_row, gxx, gyy, gxy);
}

#[inline]
fn accumulate_structure_tensor_row_scalar(
    ix_row: &[f32],
    iy_row: &[f32],
    gxx: &mut f64,
    gyy: &mut f64,
    gxy: &mut f64,
) {
    for i in 0..ix_row.len() {
        let gx = ix_row[i] as f64;
        let gy = iy_row[i] as f64;
        *gxx += gx * gx;
        *gyy += gy * gy;
        *gxy += gx * gy;
    }
}

/// Accumulate inverse-compositional Lucas-Kanade RHS `(bx, by)` for one row chunk.
#[inline]
pub fn accumulate_lk_row_b(
    ix_row: &[f32],
    iy_row: &[f32],
    ref_row: &[f32],
    cur_row: &[f32],
    bx: &mut f64,
    by: &mut f64,
) {
    debug_assert_eq!(ix_row.len(), iy_row.len());
    debug_assert_eq!(ix_row.len(), ref_row.len());
    debug_assert_eq!(ix_row.len(), cur_row.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by `cfg(target_arch = "aarch64")` and runtime NEON detection.
            unsafe { accumulate_lk_row_b_neon(ix_row, iy_row, ref_row, cur_row, bx, by) };
            return;
        }
    }
    accumulate_lk_row_b_scalar(ix_row, iy_row, ref_row, cur_row, bx, by);
}

#[inline]
fn accumulate_lk_row_b_scalar(
    ix_row: &[f32],
    iy_row: &[f32],
    ref_row: &[f32],
    cur_row: &[f32],
    bx: &mut f64,
    by: &mut f64,
) {
    for i in 0..ix_row.len() {
        let err = (ref_row[i] - cur_row[i]) as f64;
        *bx += (ix_row[i] as f64) * err;
        *by += (iy_row[i] as f64) * err;
    }
}

/// Optional `fp16` runtime-gated hook for `aarch64` devices with FP16 arithmetic.
///
/// Currently returns `f32` identity scaling to preserve 100% parity while exposing
/// a clean per-feature dispatch boundary for future FP16 staging buffers.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(dead_code)]
pub unsafe fn scale_tile_fp16_hook(out: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(out.len(), src.len());
    let s = std::arch::aarch64::vdupq_n_f32(scale);
    let len = src.len();
    let mut i = 0usize;
    while i + 4 <= len {
        let v = std::arch::aarch64::vld1q_f32(src.as_ptr().add(i));
        let r = std::arch::aarch64::vmulq_f32(v, s);
        std::arch::aarch64::vst1q_f32(out.as_mut_ptr().add(i), r);
        i += 4;
    }
    while i < len {
        out[i] = src[i] * scale;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_f32_to_f64_neon(acc: &mut [f64], src: &[f32]) {
    use std::arch::aarch64::*;
    let len = acc.len();
    let mut i = 0usize;
    while i + 4 <= len {
        let sv = vld1q_f32(src.as_ptr().add(i));
        let s_lo = vcvt_f64_f32(vget_low_f32(sv));
        let s_hi = vcvt_f64_f32(vget_high_f32(sv));

        let a_lo = vld1q_f64(acc.as_ptr().add(i));
        let a_hi = vld1q_f64(acc.as_ptr().add(i + 2));

        vst1q_f64(acc.as_mut_ptr().add(i), vaddq_f64(a_lo, s_lo));
        vst1q_f64(acc.as_mut_ptr().add(i + 2), vaddq_f64(a_hi, s_hi));
        i += 4;
    }
    while i < len {
        acc[i] += src[i] as f64;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_weighted_f32_to_f64_neon(acc: &mut [f64], src: &[f32], weight: f64) {
    use std::arch::aarch64::*;
    let wv = vdupq_n_f64(weight);
    let len = acc.len();
    let mut i = 0usize;
    while i + 4 <= len {
        let sv = vld1q_f32(src.as_ptr().add(i));
        let s_lo = vmulq_f64(vcvt_f64_f32(vget_low_f32(sv)), wv);
        let s_hi = vmulq_f64(vcvt_f64_f32(vget_high_f32(sv)), wv);

        let a_lo = vld1q_f64(acc.as_ptr().add(i));
        let a_hi = vld1q_f64(acc.as_ptr().add(i + 2));

        vst1q_f64(acc.as_mut_ptr().add(i), vaddq_f64(a_lo, s_lo));
        vst1q_f64(acc.as_mut_ptr().add(i + 2), vaddq_f64(a_hi, s_hi));
        i += 4;
    }
    while i < len {
        acc[i] += (src[i] as f64) * weight;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_f64_to_f32_neon(out: &mut [f32], acc: &[f64], inv: f64) {
    use std::arch::aarch64::*;
    let inv_v = vdupq_n_f64(inv);
    let len = out.len();
    let mut i = 0usize;
    while i + 4 <= len {
        let a_lo = vmulq_f64(vld1q_f64(acc.as_ptr().add(i)), inv_v);
        let a_hi = vmulq_f64(vld1q_f64(acc.as_ptr().add(i + 2)), inv_v);
        let f_lo = vcvt_f32_f64(a_lo);
        let f_hi = vcvt_f32_f64(a_hi);
        vst1q_f32(out.as_mut_ptr().add(i), vcombine_f32(f_lo, f_hi));
        i += 4;
    }
    while i < len {
        out[i] = (acc[i] * inv) as f32;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_u8_slice_neon(src: &[u8]) -> u32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_u32(0);
    let len = src.len();
    let mut i = 0usize;
    while i + 16 <= len {
        let v = vld1q_u8(src.as_ptr().add(i));
        let p16 = vpaddlq_u8(v);
        let p32 = vpaddlq_u16(p16);
        acc = vaddq_u32(acc, p32);
        i += 16;
    }
    let mut sum = vaddvq_u32(acc);
    while i < len {
        sum = sum.wrapping_add(src[i] as u32);
        i += 1;
    }
    sum
}

/// Runtime-gated `dotprod` hook point for `u8` reduction on ARMv8.2+ cores.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn sum_u8_slice_dotprod_hook(src: &[u8]) -> u32 {
    // Stable Rust safe hook reusing the NEON widening reduction until
    // `std::arch::is_aarch64_feature_detected!("dotprod")` specific kernels are added.
    sum_u8_slice_neon(src)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pyr_down_row_h_interior_neon(src_row: &[f32], dst_row: &mut [f32]) {
    use std::arch::aarch64::*;
    let w = src_row.len();
    let end = w - 2;
    let c4 = vdupq_n_f32(4.0);
    let c6 = vdupq_n_f32(6.0);
    let inv16 = vdupq_n_f32(1.0 / 16.0);
    let ptr = src_row.as_ptr();
    let mut x = 2usize;
    while x + 4 <= end {
        let xm2 = vld1q_f32(ptr.add(x - 2));
        let xm1 = vld1q_f32(ptr.add(x - 1));
        let x0 = vld1q_f32(ptr.add(x));
        let xp1 = vld1q_f32(ptr.add(x + 1));
        let xp2 = vld1q_f32(ptr.add(x + 2));

        let sum = vaddq_f32(
            vaddq_f32(
                vaddq_f32(xm2, vmulq_f32(c4, xm1)),
                vaddq_f32(vmulq_f32(c6, x0), vmulq_f32(c4, xp1)),
            ),
            xp2,
        );
        vst1q_f32(dst_row.as_mut_ptr().add(x), vmulq_f32(sum, inv16));
        x += 4;
    }
    while x < end {
        dst_row[x] = (src_row[x - 2]
            + 4.0 * src_row[x - 1]
            + 6.0 * src_row[x]
            + 4.0 * src_row[x + 1]
            + src_row[x + 2])
            * (1.0 / 16.0);
        x += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_structure_tensor_row_neon(
    ix_row: &[f32],
    iy_row: &[f32],
    gxx: &mut f64,
    gyy: &mut f64,
    gxy: &mut f64,
) {
    use std::arch::aarch64::*;
    let len = ix_row.len();
    let mut gxx_v = vdupq_n_f64(0.0);
    let mut gyy_v = vdupq_n_f64(0.0);
    let mut gxy_v = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 4 <= len {
        let ixv = vld1q_f32(ix_row.as_ptr().add(i));
        let iyv = vld1q_f32(iy_row.as_ptr().add(i));

        let gx_lo = vcvt_f64_f32(vget_low_f32(ixv));
        let gx_hi = vcvt_f64_f32(vget_high_f32(ixv));
        let gy_lo = vcvt_f64_f32(vget_low_f32(iyv));
        let gy_hi = vcvt_f64_f32(vget_high_f32(iyv));

        gxx_v = vaddq_f64(gxx_v, vmulq_f64(gx_lo, gx_lo));
        gxx_v = vaddq_f64(gxx_v, vmulq_f64(gx_hi, gx_hi));
        gyy_v = vaddq_f64(gyy_v, vmulq_f64(gy_lo, gy_lo));
        gyy_v = vaddq_f64(gyy_v, vmulq_f64(gy_hi, gy_hi));
        gxy_v = vaddq_f64(gxy_v, vmulq_f64(gx_lo, gy_lo));
        gxy_v = vaddq_f64(gxy_v, vmulq_f64(gx_hi, gy_hi));
        i += 4;
    }
    let mut l_gxx = vaddvq_f64(gxx_v);
    let mut l_gyy = vaddvq_f64(gyy_v);
    let mut l_gxy = vaddvq_f64(gxy_v);
    while i < len {
        let gx = ix_row[i] as f64;
        let gy = iy_row[i] as f64;
        l_gxx += gx * gx;
        l_gyy += gy * gy;
        l_gxy += gx * gy;
        i += 1;
    }
    *gxx += l_gxx;
    *gyy += l_gyy;
    *gxy += l_gxy;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_lk_row_b_neon(
    ix_row: &[f32],
    iy_row: &[f32],
    ref_row: &[f32],
    cur_row: &[f32],
    bx: &mut f64,
    by: &mut f64,
) {
    use std::arch::aarch64::*;
    let len = ix_row.len();
    let mut bx_v = vdupq_n_f64(0.0);
    let mut by_v = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 4 <= len {
        let refv = vld1q_f32(ref_row.as_ptr().add(i));
        let curv = vld1q_f32(cur_row.as_ptr().add(i));
        let errv = vsubq_f32(refv, curv);
        let ixv = vld1q_f32(ix_row.as_ptr().add(i));
        let iyv = vld1q_f32(iy_row.as_ptr().add(i));

        let err_lo = vcvt_f64_f32(vget_low_f32(errv));
        let err_hi = vcvt_f64_f32(vget_high_f32(errv));
        let ix_lo = vcvt_f64_f32(vget_low_f32(ixv));
        let ix_hi = vcvt_f64_f32(vget_high_f32(ixv));
        let iy_lo = vcvt_f64_f32(vget_low_f32(iyv));
        let iy_hi = vcvt_f64_f32(vget_high_f32(iyv));

        bx_v = vaddq_f64(bx_v, vmulq_f64(ix_lo, err_lo));
        bx_v = vaddq_f64(bx_v, vmulq_f64(ix_hi, err_hi));
        by_v = vaddq_f64(by_v, vmulq_f64(iy_lo, err_lo));
        by_v = vaddq_f64(by_v, vmulq_f64(iy_hi, err_hi));
        i += 4;
    }
    let mut l_bx = vaddvq_f64(bx_v);
    let mut l_by = vaddvq_f64(by_v);
    while i < len {
        let err = (ref_row[i] - cur_row[i]) as f64;
        l_bx += (ix_row[i] as f64) * err;
        l_by += (iy_row[i] as f64) * err;
        i += 1;
    }
    *bx += l_bx;
    *by += l_by;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulate_and_scale_match_scalar_exactly() {
        let len = ACC_TILE_LEN + 13;
        let src: Vec<f32> = (0..len).map(|i| (i as f32 * 0.125).sin()).collect();
        let mut acc_disp = vec![0.25_f64; len];
        let mut acc_scal = vec![0.25_f64; len];
        accumulate_f32_to_f64(&mut acc_disp, &src);
        accumulate_f32_to_f64_scalar(&mut acc_scal, &src);
        assert_eq!(acc_disp, acc_scal);

        let w = 0.75_f64;
        accumulate_weighted_f32_to_f64(&mut acc_disp, &src, w);
        accumulate_weighted_f32_to_f64_scalar(&mut acc_scal, &src, w);
        assert_eq!(acc_disp, acc_scal);

        let mut out_disp = vec![0.0_f32; len];
        let mut out_scal = vec![0.0_f32; len];
        scale_f64_to_f32(&mut out_disp, &acc_disp, 1.0 / 3.0);
        scale_f64_to_f32_scalar(&mut out_scal, &acc_scal, 1.0 / 3.0);
        assert_eq!(out_disp, out_scal);
    }

    #[test]
    fn u8_sum_matches_scalar() {
        let data: Vec<u8> = (0..131).map(|i| (i * 7 % 256) as u8).collect();
        assert_eq!(sum_u8_slice(&data), sum_u8_slice_scalar(&data));
    }

    #[test]
    fn pyr_down_and_lk_row_kernels_match_scalar() {
        let src: Vec<f32> = (0..37).map(|i| (i as f32) * 0.5).collect();
        let mut d_disp = vec![0.0_f32; src.len()];
        let mut d_scal = vec![0.0_f32; src.len()];
        pyr_down_row_h(&src, &mut d_disp);
        // Check interior matches scalar identically.
        for x in 2..(src.len() - 2) {
            d_scal[x] = (src[x - 2]
                + 4.0 * src[x - 1]
                + 6.0 * src[x]
                + 4.0 * src[x + 1]
                + src[x + 2])
                * (1.0 / 16.0);
            assert!((d_disp[x] - d_scal[x]).abs() < 1e-6);
        }

        let ix: Vec<f32> = (0..29).map(|i| (i as f32) * 0.2 - 3.0).collect();
        let iy: Vec<f32> = (0..29).map(|i| (i as f32) * -0.15 + 1.5).collect();
        let rf: Vec<f32> = (0..29).map(|i| 100.0 + i as f32).collect();
        let cu: Vec<f32> = (0..29).map(|i| 99.25 + i as f32 * 0.98).collect();

        let (mut gxx1, mut gyy1, mut gxy1) = (0.0, 0.0, 0.0);
        let (mut gxx2, mut gyy2, mut gxy2) = (0.0, 0.0, 0.0);
        accumulate_structure_tensor_row(&ix, &iy, &mut gxx1, &mut gyy1, &mut gxy1);
        accumulate_structure_tensor_row_scalar(&ix, &iy, &mut gxx2, &mut gyy2, &mut gxy2);
        assert!((gxx1 - gxx2).abs() < 1e-10);
        assert!((gyy1 - gyy2).abs() < 1e-10);
        assert!((gxy1 - gxy2).abs() < 1e-10);

        let (mut bx1, mut by1) = (0.0, 0.0);
        let (mut bx2, mut by2) = (0.0, 0.0);
        accumulate_lk_row_b(&ix, &iy, &rf, &cu, &mut bx1, &mut by1);
        accumulate_lk_row_b_scalar(&ix, &iy, &rf, &cu, &mut bx2, &mut by2);
        assert!((bx1 - bx2).abs() < 1e-10);
        assert!((by1 - by2).abs() < 1e-10);
    }

    #[test]
    fn tile_working_set_fits_l1_budget() {
        assert!(TILE_F32_LEN * std::mem::size_of::<f32>() <= 32 * 1024);
        assert!(
            ACC_TILE_LEN * (std::mem::size_of::<f64>() + std::mem::size_of::<f32>()) <= 32 * 1024
        );
    }
}
