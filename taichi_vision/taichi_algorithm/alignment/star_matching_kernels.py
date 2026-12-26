"""Pure Taichi AOT kernels for the full star_matching pipeline.

Optimized paths:
1. Unrolled branchless radius-3 separable Gaussian (`sm_gauss_vert_r3_f32` +
   `sm_gauss_horiz_r3_thresh_f32`) with fused finiteness/max scan and fused
   above-threshold candidate emission so `sm_filter_maxima_f32` inspects only
   surviving above-threshold pixels instead of the full 4K frame.
2. Generic separable Gaussian (`sm_gauss_vert_f32` / `sm_gauss_horiz_f32`) for
   non-default `smoothing_sigma` values.
3. Canonical-chirality triangle descriptors (`sm_build_triangles_f32`).
4. 2-D CSR spatial grid hash matching + atomic voting (`sm_grid_count_dst_i32`,
   `sm_grid_prefix_i32`, `sm_grid_scatter_dst_i32`, `sm_match_and_vote_grid_f32`)
   cutting triangle matching from O(M1*M2) to ~9 cells per source triangle.

Uses only scalar f32/i32 ndarrays and bounded for-loops for full compatibility
with the Taichi Rust v3 AOT subset.
"""

import taichi as ti


@ti.kernel
def sm_subsample_stats_f32(
    image: ti.types.ndarray(ti.f32, ndim=2),
    h: int,
    w: int,
    step_y: int,
    step_x: int,
    n_samples_y: int,
    n_samples_x: int,
    out_samples: ti.types.ndarray(ti.f32, ndim=1),
):
    for sy in range(n_samples_y):
        y = sy * step_y
        if y < h:
            for sx in range(n_samples_x):
                x = sx * step_x
                if x < w:
                    out_samples[sy * n_samples_x + sx] = image[y, x]


@ti.kernel
def sm_gauss_r3_tile_scan_f32(
    image: ti.types.ndarray(ti.f32, ndim=2),
    kernel: ti.types.ndarray(ti.f32, ndim=1),
    img_h: int,
    img_w: int,
    n_tiles: int,
    threshold: ti.f32,
    margin: int,
    row_max: ti.types.ndarray(ti.f32, ndim=1),
    row_bad: ti.types.ndarray(ti.i32, ndim=1),
    tile_above: ti.types.ndarray(ti.i32, ndim=2),
):
    """MT-enabled single-pass sliding-window r3 Gaussian + lock-free tile mask.

    Zero `ti.atomic_add` so Taichi Rust AOT keeps `mt_args_offset` multi-threading
    enabled across CPU worker threads. Zero full-frame intermediate writes
    (`out_vert` and `out_smooth` eliminated completely).
    """
    for y in range(img_h):
        w0 = kernel[0]
        w1 = kernel[1]
        w2 = kernel[2]
        w3 = kernel[3]
        w4 = kernel[4]
        w5 = kernel[5]
        w6 = kernel[6]

        y0 = ti.max(y - 3, 0)
        y1 = ti.max(y - 2, 0)
        y2 = ti.max(y - 1, 0)
        y4 = ti.min(y + 1, img_h - 1)
        y5 = ti.min(y + 2, img_h - 1)
        y6 = ti.min(y + 3, img_h - 1)

        in_y = 0
        if y >= margin and y < img_h - margin:
            in_y = 1
        wm = img_w - margin
        wm3 = img_w - 3

        local_max = -3.4e38
        row_sum = 0.0

        # Track pixels 0..5 for row_max/finiteness before the shifted inner loop.
        for x in range(6):
            cx = image[y, x]
            row_sum += cx
            local_max = ti.max(local_max, cx)

        # Prime vertical sums for clamped columns [-3, -2, -1, 0, 1, 2].
        v0 = (
            image[y0, 0] * w0 + image[y1, 0] * w1 + image[y2, 0] * w2
            + image[y, 0] * w3
            + image[y4, 0] * w4 + image[y5, 0] * w5 + image[y6, 0] * w6
        )
        v1 = v0
        v2 = v0
        v3 = v0
        v4 = (
            image[y0, 1] * w0 + image[y1, 1] * w1 + image[y2, 1] * w2
            + image[y, 1] * w3
            + image[y4, 1] * w4 + image[y5, 1] * w5 + image[y6, 1] * w6
        )
        v5 = (
            image[y0, 2] * w0 + image[y1, 2] * w1 + image[y2, 2] * w2
            + image[y, 2] * w3
            + image[y4, 2] * w4 + image[y5, 2] * w5 + image[y6, 2] * w6
        )

        # Tile width = 64 pixels; write unconditionally so no clear pass is needed.
        for tx in range(n_tiles):
            x_start = tx * 64
            x_end = ti.min(x_start + 64, img_w)
            flag = 0
            x_mid_end = ti.min(x_end, wm3)
            for x in range(x_start, x_mid_end):
                xp3 = x + 3
                cx = image[y, xp3]
                row_sum += cx
                local_max = ti.max(local_max, cx)
                v6 = (
                    image[y0, xp3] * w0 + image[y1, xp3] * w1 + image[y2, xp3] * w2
                    + cx * w3
                    + image[y4, xp3] * w4 + image[y5, xp3] * w5 + image[y6, xp3] * w6
                )
                acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3 + v4 * w4 + v5 * w5 + v6 * w6
                if acc > threshold and in_y == 1 and x >= margin and x < wm:
                    flag = 1
                v0 = v1
                v1 = v2
                v2 = v3
                v3 = v4
                v4 = v5
                v5 = v6
            if x_end > wm3:
                v_edge = v5
                for x in range(ti.max(x_start, wm3), x_end):
                    acc = v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3 + v4 * w4 + v5 * w5 + v_edge * w6
                    if acc > threshold and in_y == 1 and x >= margin and x < wm:
                        flag = 1
                    v0 = v1
                    v1 = v2
                    v2 = v3
                    v3 = v4
                    v4 = v5
                    v5 = v_edge
            tile_above[y, tx] = flag

        bad = 0
        if row_sum != row_sum or ti.abs(row_sum) > 3.4e38:
            bad = 1
        row_max[y] = local_max
        row_bad[y] = bad


@ti.kernel
def sm_filter_tiles_exact_f32(
    image: ti.types.ndarray(ti.f32, ndim=2),
    kernel: ti.types.ndarray(ti.f32, ndim=1),
    img_h: int,
    img_w: int,
    n_tiles: int,
    tile_above: ti.types.ndarray(ti.i32, ndim=2),
    threshold: ti.f32,
    sep: int,
    margin: int,
    max_cands: int,
    cand_rows: ti.types.ndarray(ti.i32, ndim=1),
    cand_cols: ti.types.ndarray(ti.i32, ndim=1),
    cand_vals: ti.types.ndarray(ti.f32, ndim=1),
    cand_count: ti.types.ndarray(ti.i32, ndim=1),
):
    """Verify only 1x64 pixel tiles flagged by `sm_gauss_r3_tile_scan_f32`."""
    for y in range(img_h):
        if y >= margin and y < img_h - margin:
            w0 = kernel[0]
            w1 = kernel[1]
            w2 = kernel[2]
            w3 = kernel[3]
            w4 = kernel[4]
            w5 = kernel[5]
            w6 = kernel[6]
            wm = img_w - margin
            for tx in range(n_tiles):
                if tile_above[y, tx] == 1:
                    x0 = ti.max(tx * 64, margin)
                    x1 = ti.min(tx * 64 + 64, wm)
                    for x in range(x0, x1):
                        # Compute exact smooth(y, x).
                        y0 = ti.max(y - 3, 0)
                        y1 = ti.max(y - 2, 0)
                        y2 = ti.max(y - 1, 0)
                        y4 = ti.min(y + 1, img_h - 1)
                        y5 = ti.min(y + 2, img_h - 1)
                        y6 = ti.min(y + 3, img_h - 1)
                        val = 0.0
                        for dx in range(7):
                            cx = ti.min(ti.max(x + dx - 3, 0), img_w - 1)
                            vv = (
                                image[y0, cx] * w0 + image[y1, cx] * w1 + image[y2, cx] * w2
                                + image[y, cx] * w3
                                + image[y4, cx] * w4 + image[y5, cx] * w5 + image[y6, cx] * w6
                            )
                            val += vv * kernel[dx]
                        if val > threshold:
                            is_max = 1
                            r0 = ti.max(y - sep, 0)
                            r1 = ti.min(y + sep + 1, img_h)
                            c0 = ti.max(x - sep, 0)
                            c1 = ti.min(x + sep + 1, img_w)
                            for yy in range(r0, r1):
                                if is_max == 1:
                                    ny0 = ti.max(yy - 3, 0)
                                    ny1 = ti.max(yy - 2, 0)
                                    ny2 = ti.max(yy - 1, 0)
                                    ny4 = ti.min(yy + 1, img_h - 1)
                                    ny5 = ti.min(yy + 2, img_h - 1)
                                    ny6 = ti.min(yy + 3, img_h - 1)
                                    for xx in range(c0, c1):
                                        if is_max == 1 and (yy != y or xx != x):
                                            acc = 0.0
                                            for dx in range(7):
                                                cx = ti.min(ti.max(xx + dx - 3, 0), img_w - 1)
                                                vv = (
                                                    image[ny0, cx] * w0 + image[ny1, cx] * w1 + image[ny2, cx] * w2
                                                    + image[yy, cx] * w3
                                                    + image[ny4, cx] * w4 + image[ny5, cx] * w5 + image[ny6, cx] * w6
                                                )
                                                acc += vv * kernel[dx]
                                            if acc > val:
                                                is_max = 0
                            if is_max == 1:
                                idx = ti.atomic_add(cand_count[0], 1)
                                if idx < max_cands:
                                    cand_rows[idx] = y
                                    cand_cols[idx] = x
                                    cand_vals[idx] = val


@ti.kernel
def sm_gauss_vert_r3_f32(
    image: ti.types.ndarray(ti.f32, ndim=2),
    kernel: ti.types.ndarray(ti.f32, ndim=1),
    h: int,
    w: int,
    out_vert: ti.types.ndarray(ti.f32, ndim=2),
    row_max: ti.types.ndarray(ti.f32, ndim=1),
    row_bad: ti.types.ndarray(ti.i32, ndim=1),
):
    """MT-enabled unrolled radius-3 vertical Gaussian + finiteness/max scan.

    First statement must be `for y in range(h):` so Taichi Rust AOT enables
    `mt_args_offset` multi-threading across CPU worker threads.
    """
    for y in range(h):
        w0 = kernel[0]
        w1 = kernel[1]
        w2 = kernel[2]
        w3 = kernel[3]
        w4 = kernel[4]
        w5 = kernel[5]
        w6 = kernel[6]
        hm3 = h - 3
        local_max = -3.4e38
        bad = 0
        if y >= 3 and y < hm3:
            for x in range(w):
                v3 = image[y, x]
                if v3 != v3 or ti.abs(v3) > 3.4e38:
                    bad = 1
                elif v3 > local_max:
                    local_max = v3
                out_vert[y, x] = (
                    image[y - 3, x] * w0
                    + image[y - 2, x] * w1
                    + image[y - 1, x] * w2
                    + v3 * w3
                    + image[y + 1, x] * w4
                    + image[y + 2, x] * w5
                    + image[y + 3, x] * w6
                )
        else:
            y0 = ti.max(y - 3, 0)
            y1 = ti.max(y - 2, 0)
            y2 = ti.max(y - 1, 0)
            y4 = ti.min(y + 1, h - 1)
            y5 = ti.min(y + 2, h - 1)
            y6 = ti.min(y + 3, h - 1)
            for x in range(w):
                v3 = image[y, x]
                if v3 != v3 or ti.abs(v3) > 3.4e38:
                    bad = 1
                elif v3 > local_max:
                    local_max = v3
                out_vert[y, x] = (
                    image[y0, x] * w0
                    + image[y1, x] * w1
                    + image[y2, x] * w2
                    + v3 * w3
                    + image[y4, x] * w4
                    + image[y5, x] * w5
                    + image[y6, x] * w6
                )
        row_max[y] = local_max
        row_bad[y] = bad


@ti.kernel
def sm_gauss_horiz_r3_thresh_f32(
    vert: ti.types.ndarray(ti.f32, ndim=2),
    kernel: ti.types.ndarray(ti.f32, ndim=1),
    h: int,
    w: int,
    threshold: ti.f32,
    margin: int,
    out_smooth: ti.types.ndarray(ti.f32, ndim=2),
    row_above: ti.types.ndarray(ti.i32, ndim=1),
):
    """MT-enabled unrolled radius-3 horizontal Gaussian + lock-free row-above flag."""
    for y in range(h):
        w0 = kernel[0]
        w1 = kernel[1]
        w2 = kernel[2]
        w3 = kernel[3]
        w4 = kernel[4]
        w5 = kernel[5]
        w6 = kernel[6]
        wm3 = w - 3
        flag = 0
        for x in range(3):
            acc = (
                vert[y, ti.max(x - 3, 0)] * w0
                + vert[y, ti.max(x - 2, 0)] * w1
                + vert[y, ti.max(x - 1, 0)] * w2
                + vert[y, x] * w3
                + vert[y, ti.min(x + 1, w - 1)] * w4
                + vert[y, ti.min(x + 2, w - 1)] * w5
                + vert[y, ti.min(x + 3, w - 1)] * w6
            )
            out_smooth[y, x] = acc
            if acc > threshold and x >= margin:
                flag = 1
        for x in range(3, wm3):
            acc = (
                vert[y, x - 3] * w0
                + vert[y, x - 2] * w1
                + vert[y, x - 1] * w2
                + vert[y, x] * w3
                + vert[y, x + 1] * w4
                + vert[y, x + 2] * w5
                + vert[y, x + 3] * w6
            )
            out_smooth[y, x] = acc
            if acc > threshold:
                flag = 1
        for x in range(wm3, w):
            acc = (
                vert[y, ti.max(x - 3, 0)] * w0
                + vert[y, ti.max(x - 2, 0)] * w1
                + vert[y, ti.max(x - 1, 0)] * w2
                + vert[y, x] * w3
                + vert[y, ti.min(x + 1, w - 1)] * w4
                + vert[y, ti.min(x + 2, w - 1)] * w5
                + vert[y, ti.min(x + 3, w - 1)] * w6
            )
            out_smooth[y, x] = acc
            if acc > threshold and x < w - margin:
                flag = 1
        row_above[y] = flag


@ti.kernel
def sm_filter_maxima_rows_f32(
    smooth: ti.types.ndarray(ti.f32, ndim=2),
    row_above: ti.types.ndarray(ti.i32, ndim=1),
    h: int,
    w: int,
    threshold: ti.f32,
    sep: int,
    margin: int,
    max_cands: int,
    cand_rows: ti.types.ndarray(ti.i32, ndim=1),
    cand_cols: ti.types.ndarray(ti.i32, ndim=1),
    cand_vals: ti.types.ndarray(ti.f32, ndim=1),
    cand_count: ti.types.ndarray(ti.i32, ndim=1),
):
    """Scan only rows flagged as containing at least one pixel above threshold."""
    for y in range(h):
        if y >= margin and y < h - margin and row_above[y] == 1:
            for x in range(margin, w - margin):
                val = smooth[y, x]
                if val > threshold:
                    is_max = 1
                    r0 = ti.max(y - sep, 0)
                    r1 = ti.min(y + sep + 1, h)
                    c0 = ti.max(x - sep, 0)
                    c1 = ti.min(x + sep + 1, w)
                    for yy in range(r0, r1):
                        for xx in range(c0, c1):
                            if smooth[yy, xx] > val:
                                is_max = 0
                    if is_max == 1:
                        idx = ti.atomic_add(cand_count[0], 1)
                        if idx < max_cands:
                            cand_rows[idx] = y
                            cand_cols[idx] = x
                            cand_vals[idx] = val


@ti.kernel
def sm_gauss_vert_f32(
    image: ti.types.ndarray(ti.f32, ndim=2),
    kernel: ti.types.ndarray(ti.f32, ndim=1),
    radius: int,
    h: int,
    w: int,
    out_vert: ti.types.ndarray(ti.f32, ndim=2),
    row_max: ti.types.ndarray(ti.f32, ndim=1),
    row_bad: ti.types.ndarray(ti.i32, ndim=1),
):
    """Generic vertical separable Gaussian pass with BORDER_REPLICATE + finiteness/max scan."""
    for y in range(h):
        ksize = radius * 2 + 1
        local_max = -3.4e38
        bad = 0
        for x in range(w):
            center = image[y, x]
            if center != center or ti.abs(center) > 3.4e38:
                bad = 1
            elif center > local_max:
                local_max = center
            acc = 0.0
            for k in range(ksize):
                sy = y + k - radius
                if sy < 0:
                    sy = 0
                elif sy >= h:
                    sy = h - 1
                acc += image[sy, x] * kernel[k]
            out_vert[y, x] = acc
        row_max[y] = local_max
        row_bad[y] = bad


@ti.kernel
def sm_gauss_horiz_f32(
    vert: ti.types.ndarray(ti.f32, ndim=2),
    kernel: ti.types.ndarray(ti.f32, ndim=1),
    radius: int,
    h: int,
    w: int,
    out_smooth: ti.types.ndarray(ti.f32, ndim=2),
):
    """Generic horizontal separable Gaussian pass with BORDER_REPLICATE."""
    for y in range(h):
        ksize = radius * 2 + 1
        for x in range(w):
            acc = 0.0
            for k in range(ksize):
                sx = x + k - radius
                if sx < 0:
                    sx = 0
                elif sx >= w:
                    sx = w - 1
                acc += vert[y, sx] * kernel[k]
            out_smooth[y, x] = acc


@ti.kernel
def sm_detect_candidates_f32(
    smooth: ti.types.ndarray(ti.f32, ndim=2),
    h: int,
    w: int,
    threshold: ti.f32,
    sep: int,
    margin: int,
    max_cands: int,
    cand_rows: ti.types.ndarray(ti.i32, ndim=1),
    cand_cols: ti.types.ndarray(ti.i32, ndim=1),
    cand_vals: ti.types.ndarray(ti.f32, ndim=1),
    cand_count: ti.types.ndarray(ti.i32, ndim=1),
):
    """Fallback full-frame local-maximum detector for non-radius-3 smoothing."""
    y_start = margin
    y_end = h - margin
    x_start = margin
    x_end = w - margin
    for y in range(h):
        if y >= y_start and y < y_end:
            for x in range(w):
                if x >= x_start and x < x_end:
                    val = smooth[y, x]
                    if val > threshold:
                        is_max = 1
                        r0 = ti.max(y - sep, 0)
                        r1 = ti.min(y + sep + 1, h)
                        c0 = ti.max(x - sep, 0)
                        c1 = ti.min(x + sep + 1, w)
                        for yy in range(r0, r1):
                            for xx in range(c0, c1):
                                if smooth[yy, xx] > val:
                                    is_max = 0
                        if is_max == 1:
                            idx = ti.atomic_add(cand_count[0], 1)
                            if idx < max_cands:
                                cand_rows[idx] = y
                                cand_cols[idx] = x
                                cand_vals[idx] = val


@ti.kernel
def sm_measure_stars_f32(
    image: ti.types.ndarray(ti.f32, ndim=2),
    cand_rows: ti.types.ndarray(ti.i32, ndim=1),
    cand_cols: ti.types.ndarray(ti.i32, ndim=1),
    n_cands: int,
    h: int,
    w: int,
    background: ti.f32,
    win: int,
    sat_level: ti.f32,
    max_sat_frac: ti.f32,
    min_fwhm: ti.f32,
    max_fwhm: ti.f32,
    min_roundness: ti.f32,
    out_features: ti.types.ndarray(ti.f32, ndim=2),
    out_valid: ti.types.ndarray(ti.i32, ndim=1),
):
    """Measure sub-pixel centroid, flux, FWHM, roundness, and saturation per candidate."""
    fwhm_per_sigma = 2.354820045
    for i in range(n_cands):
        row = cand_rows[i]
        col = cand_cols[i]
        y0 = ti.max(row - win, 0)
        y1 = ti.min(row + win + 1, h)
        x0 = ti.max(col - win, 0)
        x1 = ti.min(col + win + 1, w)

        flux = 0.0
        sum_x = 0.0
        sum_y = 0.0
        sat_cnt = 0
        pix_cnt = 0
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                raw = image[yy, xx]
                pix_cnt += 1
                if sat_level > 0.0 and raw >= sat_level - 1.0e-5:
                    sat_cnt += 1
                wt = raw - background
                if wt > 0.0:
                    flux += wt
                    sum_x += wt * ti.cast(xx, ti.f32)
                    sum_y += wt * ti.cast(yy, ti.f32)

        valid = 0
        cx = 0.0
        cy = 0.0
        fwhm = 0.0
        roundness = 0.0
        if flux > 0.0 and pix_cnt > 0:
            sat_frac = ti.cast(sat_cnt, ti.f32) / ti.cast(pix_cnt, ti.f32)
            if sat_level <= 0.0 or sat_frac <= max_sat_frac:
                cx = sum_x / flux
                cy = sum_y / flux
                vxx = 0.0
                vyy = 0.0
                vxy = 0.0
                for yy in range(y0, y1):
                    dy = ti.cast(yy, ti.f32) - cy
                    for xx in range(x0, x1):
                        wt = image[yy, xx] - background
                        if wt > 0.0:
                            dx = ti.cast(xx, ti.f32) - cx
                            vxx += wt * dx * dx
                            vyy += wt * dy * dy
                            vxy += wt * dx * dy
                vxx /= flux
                vyy /= flux
                vxy /= flux
                trace = vxx + vyy
                diff = vxx - vyy
                disc = ti.sqrt(ti.max(diff * diff + 4.0 * vxy * vxy, 0.0))
                lam_max = ti.max(0.5 * (trace + disc), 0.0)
                lam_min = ti.max(0.5 * (trace - disc), 0.0)
                if lam_max > 0.0:
                    fwhm = fwhm_per_sigma * ti.sqrt(lam_max)
                    if lam_min > 0.0:
                        roundness = ti.min(ti.sqrt(lam_min / lam_max), 1.0)
                    else:
                        roundness = 0.0
                    if (
                        fwhm >= min_fwhm
                        and fwhm <= max_fwhm
                        and roundness >= min_roundness
                        and cx >= 0.0
                        and cx < ti.cast(w, ti.f32)
                        and cy >= 0.0
                        and cy < ti.cast(h, ti.f32)
                    ):
                        valid = 1

        out_valid[i] = valid
        out_features[i, 0] = cx
        out_features[i, 1] = cy
        out_features[i, 2] = flux
        out_features[i, 3] = fwhm
        out_features[i, 4] = roundness


@ti.kernel
def sm_build_triangles_f32(
    star_xy: ti.types.ndarray(ti.f32, ndim=2),
    combos: ti.types.ndarray(ti.i32, ndim=2),
    n_combos: int,
    min_side_px: ti.f32,
    min_side_ratio: ti.f32,
    max_tris: int,
    out_ratios: ti.types.ndarray(ti.f32, ndim=2),
    out_side: ti.types.ndarray(ti.f32, ndim=1),
    out_chir: ti.types.ndarray(ti.i32, ndim=1),
    out_verts: ti.types.ndarray(ti.i32, ndim=2),
    out_count: ti.types.ndarray(ti.i32, ndim=1),
):
    """Build canonical-chirality triangle descriptors matching triangles.py exactly."""
    for i in range(n_combos):
        a = combos[i, 0]
        b = combos[i, 1]
        c = combos[i, 2]
        ax = star_xy[a, 0]
        ay = star_xy[a, 1]
        bx = star_xy[b, 0]
        by = star_xy[b, 1]
        cx = star_xy[c, 0]
        cy = star_xy[c, 1]

        side_a = ti.sqrt((bx - cx) * (bx - cx) + (by - cy) * (by - cy))
        side_b = ti.sqrt((ax - cx) * (ax - cx) + (ay - cy) * (ay - cy))
        side_c = ti.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by))

        s1 = side_a
        s2 = side_b
        s3 = side_c
        if s2 > s1:
            tmp = s1
            s1 = s2
            s2 = tmp
        if s3 > s2:
            tmp = s2
            s2 = s3
            s3 = tmp
        if s2 > s1:
            tmp = s1
            s1 = s2
            s2 = tmp

        if s1 > 0.0 and s1 >= min_side_px:
            ratio_b = s2 / s1
            ratio_c = s3 / s1
            is_flat = 0
            if ratio_b > 1.0 - 1.0e-6 and ratio_c > 0.999:
                is_flat = 1
            if ratio_c >= min_side_ratio and is_flat == 0:
                side_index = 0
                best_side = side_a
                if side_b > best_side:
                    side_index = 1
                    best_side = side_b
                if side_c > best_side:
                    side_index = 2

                v0 = a
                r_first = b
                r_second = c
                if side_index == 1:
                    v0 = b
                    r_first = a
                    r_second = c
                elif side_index == 2:
                    v0 = c
                    r_first = a
                    r_second = b

                v0x = star_xy[v0, 0]
                v0y = star_xy[v0, 1]
                rfx = star_xy[r_first, 0]
                rfy = star_xy[r_first, 1]
                rsx = star_xy[r_second, 0]
                rsy = star_xy[r_second, 1]

                d_first = ti.sqrt((v0x - rsx) * (v0x - rsx) + (v0y - rsy) * (v0y - rsy))
                d_second = ti.sqrt((v0x - rfx) * (v0x - rfx) + (v0y - rfy) * (v0y - rfy))
                v1 = r_first
                v2 = r_second
                q1x = rfx
                q1y = rfy
                q2x = rsx
                q2y = rsy
                if d_second > d_first:
                    v1 = r_second
                    v2 = r_first
                    q1x = rsx
                    q1y = rsy
                    q2x = rfx
                    q2y = rfy

                cross = (q1x - v0x) * (q2y - v0y) - (q1y - v0y) * (q2x - v0x)
                chirality = 1
                if cross < 0.0:
                    chirality = -1

                dx = q2x - q1x
                dy = q2y - q1y
                if dx < 0.0 or (dx == 0.0 and dy < 0.0):
                    dx = -dx
                    dy = -dy

                idx = ti.atomic_add(out_count[0], 1)
                if idx < max_tris:
                    out_ratios[idx, 0] = ratio_b
                    out_ratios[idx, 1] = ratio_c
                    out_ratios[idx, 2] = dx
                    out_ratios[idx, 3] = dy
                    out_side[idx] = s1
                    out_chir[idx] = chirality
                    out_verts[idx, 0] = v0
                    out_verts[idx, 1] = v1
                    out_verts[idx, 2] = v2


@ti.kernel
def sm_clear_votes_i32(
    votes: ti.types.ndarray(ti.i32, ndim=2),
    n_rows: int,
    n_cols: int,
):
    for r in range(n_rows):
        for c in range(n_cols):
            votes[r, c] = 0


@ti.kernel
def sm_grid_clear_i32(
    cell_counts: ti.types.ndarray(ti.i32, ndim=1),
    n_cells: int,
):
    for c in range(n_cells):
        cell_counts[c] = 0


@ti.kernel
def sm_grid_count_dst_i32(
    dst_ratios: ti.types.ndarray(ti.f32, ndim=2),
    n_dst: int,
    inv_cell: ti.f32,
    grid_n: int,
    cell_counts: ti.types.ndarray(ti.i32, ndim=1),
):
    for j in range(n_dst):
        kx = int(dst_ratios[j, 0] * inv_cell)
        ky = int(dst_ratios[j, 1] * inv_cell)
        if kx < 0:
            kx = 0
        elif kx >= grid_n:
            kx = grid_n - 1
        if ky < 0:
            ky = 0
        elif ky >= grid_n:
            ky = grid_n - 1
        ti.atomic_add(cell_counts[ky * grid_n + kx], 1)


@ti.kernel
def sm_grid_prefix_i32(
    cell_counts: ti.types.ndarray(ti.i32, ndim=1),
    n_cells: int,
    cell_offsets: ti.types.ndarray(ti.i32, ndim=1),
    cell_cursor: ti.types.ndarray(ti.i32, ndim=1),
):
    for _ in range(1):
        cell_offsets[0] = 0
        for c in range(n_cells):
            base = cell_offsets[c]
            cell_cursor[c] = base
            cell_offsets[c + 1] = base + cell_counts[c]


@ti.kernel
def sm_grid_scatter_dst_i32(
    dst_ratios: ti.types.ndarray(ti.f32, ndim=2),
    n_dst: int,
    inv_cell: ti.f32,
    grid_n: int,
    cell_cursor: ti.types.ndarray(ti.i32, ndim=1),
    dst_sorted: ti.types.ndarray(ti.i32, ndim=1),
):
    for j in range(n_dst):
        kx = int(dst_ratios[j, 0] * inv_cell)
        ky = int(dst_ratios[j, 1] * inv_cell)
        if kx < 0:
            kx = 0
        elif kx >= grid_n:
            kx = grid_n - 1
        if ky < 0:
            ky = 0
        elif ky >= grid_n:
            ky = grid_n - 1
        pos = ti.atomic_add(cell_cursor[ky * grid_n + kx], 1)
        dst_sorted[pos] = j


@ti.kernel
def sm_match_and_vote_grid_f32(
    src_ratios: ti.types.ndarray(ti.f32, ndim=2),
    src_side: ti.types.ndarray(ti.f32, ndim=1),
    src_chir: ti.types.ndarray(ti.i32, ndim=1),
    src_verts: ti.types.ndarray(ti.i32, ndim=2),
    n_src: int,
    dst_ratios: ti.types.ndarray(ti.f32, ndim=2),
    dst_side: ti.types.ndarray(ti.f32, ndim=1),
    dst_chir: ti.types.ndarray(ti.i32, ndim=1),
    dst_verts: ti.types.ndarray(ti.i32, ndim=2),
    inv_cell: ti.f32,
    grid_n: int,
    cell_offsets: ti.types.ndarray(ti.i32, ndim=1),
    dst_sorted: ti.types.ndarray(ti.i32, ndim=1),
    tolerance: ti.f32,
    scale_min: ti.f32,
    scale_max: ti.f32,
    allow_mirror: int,
    max_cands: int,
    cand_dist: ti.types.ndarray(ti.f32, ndim=2),
    cand_idx: ti.types.ndarray(ti.i32, ndim=2),
    votes: ti.types.ndarray(ti.i32, ndim=2),
):
    """Exact 3x3 CSR spatial-hash Chebyshev search + top-K + atomic star-pair voting."""
    for i in range(n_src):
        rb = src_ratios[i, 0]
        rc = src_ratios[i, 1]
        ss = src_side[i]
        sc = src_chir[i]

        for k in range(max_cands):
            cand_dist[i, k] = 1.0e9
            cand_idx[i, k] = -1

        kx = int(rb * inv_cell)
        ky = int(rc * inv_cell)
        if kx < 0:
            kx = 0
        elif kx >= grid_n:
            kx = grid_n - 1
        if ky < 0:
            ky = 0
        elif ky >= grid_n:
            ky = grid_n - 1

        ky0 = ti.max(ky - 1, 0)
        ky1 = ti.min(ky + 1, grid_n - 1)
        kx0 = ti.max(kx - 1, 0)
        kx1 = ti.min(kx + 1, grid_n - 1)

        for cy in range(ky0, ky1 + 1):
            row_base = cy * grid_n
            for cx in range(kx0, kx1 + 1):
                cid = row_base + cx
                start = cell_offsets[cid]
                end = cell_offsets[cid + 1]
                for p in range(start, end):
                    dj = dst_sorted[p]
                    if allow_mirror == 1 or dst_chir[dj] == sc:
                        db = ti.abs(dst_ratios[dj, 0] - rb)
                        if db <= tolerance:
                            dc = ti.abs(dst_ratios[dj, 1] - rc)
                            if dc <= tolerance:
                                scale = dst_side[dj] / ti.max(ss, 1.0e-12)
                                if scale >= scale_min and scale <= scale_max:
                                    dist = db
                                    if dc > dist:
                                        dist = dc
                                    if dist < cand_dist[i, max_cands - 1]:
                                        insert_pos = max_cands - 1
                                        for k in range(max_cands):
                                            if insert_pos == max_cands - 1 and dist < cand_dist[i, k]:
                                                insert_pos = k
                                        for s in range(max_cands - 1):
                                            pos = max_cands - 1 - s
                                            if pos > insert_pos:
                                                cand_dist[i, pos] = cand_dist[i, pos - 1]
                                                cand_idx[i, pos] = cand_idx[i, pos - 1]
                                        cand_dist[i, insert_pos] = dist
                                        cand_idx[i, insert_pos] = dj

        sv0 = src_verts[i, 0]
        sv1 = src_verts[i, 1]
        sv2 = src_verts[i, 2]
        for k in range(max_cands):
            dj = cand_idx[i, k]
            if dj >= 0:
                ti.atomic_add(votes[sv0, dst_verts[dj, 0]], 1)
                ti.atomic_add(votes[sv1, dst_verts[dj, 1]], 1)
                ti.atomic_add(votes[sv2, dst_verts[dj, 2]], 1)
