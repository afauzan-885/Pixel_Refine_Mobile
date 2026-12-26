"""Compile the optimized star_matching AOT module (.tcm) for CPU."""

import os
import shutil
import sys

os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")

import taichi as ti

file_dir = os.path.abspath(os.path.dirname(__file__))
project_root = os.path.abspath(os.path.join(file_dir, "../../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from taichi_vision.taichi_algorithm.alignment.star_matching_kernels import (
    sm_build_triangles_f32,
    sm_clear_votes_i32,
    sm_detect_candidates_f32,
    sm_filter_maxima_rows_f32,
    sm_filter_tiles_exact_f32,
    sm_gauss_horiz_f32,
    sm_gauss_horiz_r3_thresh_f32,
    sm_gauss_r3_tile_scan_f32,
    sm_gauss_vert_f32,
    sm_gauss_vert_r3_f32,
    sm_grid_clear_i32,
    sm_grid_count_dst_i32,
    sm_grid_prefix_i32,
    sm_grid_scatter_dst_i32,
    sm_match_and_vote_grid_f32,
    sm_measure_stars_f32,
    sm_subsample_stats_f32,
)


def _arg_nd(name, dtype, ndim):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=ndim)


def _arg_sc(name, dtype):
    return ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, dtype)


def compile_star_matching_tcm(arch=ti.cpu, save_path="star_matching_cpu.tcm"):
    print(f">>> Compiling star_matching AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)
    module = ti.aot.Module(arch)

    f32, i32 = ti.f32, ti.i32

    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_subsample_stats_f32,
        _arg_nd("image", f32, 2),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_sc("step_y", i32),
        _arg_sc("step_x", i32),
        _arg_sc("n_samples_y", i32),
        _arg_sc("n_samples_x", i32),
        _arg_nd("out_samples", f32, 1),
    )
    module.add_graph("sm_subsample_stats_f32", g.compile())

    # Fast unrolled radius-3 fused graph: vert + horiz + threshold list + local-max filter
    # Split into two graphs because we need `above_count` before dispatching `sm_filter_maxima_f32`
    # or run both inside one graph with fixed `n_above` read? Keep vert+horiz+thresh in 1 graph,
    # filter_maxima in 1 graph (only loops over ~50-500 pixels!).
    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_gauss_vert_r3_f32,
        _arg_nd("image", f32, 2),
        _arg_nd("kernel", f32, 1),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_nd("out_vert", f32, 2),
        _arg_nd("row_max", f32, 1),
        _arg_nd("row_bad", i32, 1),
    )
    g.dispatch(
        sm_gauss_horiz_r3_thresh_f32,
        _arg_nd("out_vert", f32, 2),
        _arg_nd("kernel", f32, 1),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_sc("threshold", f32),
        _arg_sc("margin", i32),
        _arg_nd("out_smooth", f32, 2),
        _arg_nd("row_above", i32, 1),
    )
    g.dispatch(
        sm_filter_maxima_rows_f32,
        _arg_nd("out_smooth", f32, 2),
        _arg_nd("row_above", i32, 1),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_sc("threshold", f32),
        _arg_sc("sep", i32),
        _arg_sc("margin", i32),
        _arg_sc("max_cands", i32),
        _arg_nd("cand_rows", i32, 1),
        _arg_nd("cand_cols", i32, 1),
        _arg_nd("cand_vals", f32, 1),
        _arg_nd("cand_count", i32, 1),
    )
    module.add_graph("sm_gauss_r3_detect_f32", g.compile())

    # Lock-free MT single-pass sliding-window r3 Gaussian + 1x64 tile mask.
    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_gauss_r3_tile_scan_f32,
        _arg_nd("image", f32, 2),
        _arg_nd("kernel", f32, 1),
        _arg_sc("img_h", i32),
        _arg_sc("img_w", i32),
        _arg_sc("n_tiles", i32),
        _arg_sc("threshold", f32),
        _arg_sc("margin", i32),
        _arg_nd("row_max", f32, 1),
        _arg_nd("row_bad", i32, 1),
        _arg_nd("tile_above", i32, 2),
    )
    g.dispatch(
        sm_filter_tiles_exact_f32,
        _arg_nd("image", f32, 2),
        _arg_nd("kernel", f32, 1),
        _arg_sc("img_h", i32),
        _arg_sc("img_w", i32),
        _arg_sc("n_tiles", i32),
        _arg_nd("tile_above", i32, 2),
        _arg_sc("threshold", f32),
        _arg_sc("sep", i32),
        _arg_sc("margin", i32),
        _arg_sc("max_cands", i32),
        _arg_nd("cand_rows", i32, 1),
        _arg_nd("cand_cols", i32, 1),
        _arg_nd("cand_vals", f32, 1),
        _arg_nd("cand_count", i32, 1),
    )
    module.add_graph("sm_gauss_r3_tile_detect_f32", g.compile())

    # Generic fallback graph for radius != 3.
    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_gauss_vert_f32,
        _arg_nd("image", f32, 2),
        _arg_nd("kernel", f32, 1),
        _arg_sc("radius", i32),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_nd("out_vert", f32, 2),
        _arg_nd("row_max", f32, 1),
        _arg_nd("row_bad", i32, 1),
    )
    g.dispatch(
        sm_gauss_horiz_f32,
        _arg_nd("out_vert", f32, 2),
        _arg_nd("kernel", f32, 1),
        _arg_sc("radius", i32),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_nd("out_smooth", f32, 2),
    )
    module.add_graph("sm_gauss_smooth_f32", g.compile())

    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_detect_candidates_f32,
        _arg_nd("smooth", f32, 2),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_sc("threshold", f32),
        _arg_sc("sep", i32),
        _arg_sc("margin", i32),
        _arg_sc("max_cands", i32),
        _arg_nd("cand_rows", i32, 1),
        _arg_nd("cand_cols", i32, 1),
        _arg_nd("cand_vals", f32, 1),
        _arg_nd("cand_count", i32, 1),
    )
    module.add_graph("sm_detect_candidates_f32", g.compile())

    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_measure_stars_f32,
        _arg_nd("image", f32, 2),
        _arg_nd("cand_rows", i32, 1),
        _arg_nd("cand_cols", i32, 1),
        _arg_sc("n_cands", i32),
        _arg_sc("h", i32),
        _arg_sc("w", i32),
        _arg_sc("background", f32),
        _arg_sc("win", i32),
        _arg_sc("sat_level", f32),
        _arg_sc("max_sat_frac", f32),
        _arg_sc("min_fwhm", f32),
        _arg_sc("max_fwhm", f32),
        _arg_sc("min_roundness", f32),
        _arg_nd("out_features", f32, 2),
        _arg_nd("out_valid", i32, 1),
    )
    module.add_graph("sm_measure_stars_f32", g.compile())

    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_build_triangles_f32,
        _arg_nd("star_xy", f32, 2),
        _arg_nd("combos", i32, 2),
        _arg_sc("n_combos", i32),
        _arg_sc("min_side_px", f32),
        _arg_sc("min_side_ratio", f32),
        _arg_sc("max_tris", i32),
        _arg_nd("out_ratios", f32, 2),
        _arg_nd("out_side", f32, 1),
        _arg_nd("out_chir", i32, 1),
        _arg_nd("out_verts", i32, 2),
        _arg_nd("out_count", i32, 1),
    )
    module.add_graph("sm_build_triangles_f32", g.compile())

    # Split CSR spatial grid hash around the deterministic host prefix sum
    # (Rust v3 Cranelift JIT currently parallelizes inner prefix-sum loops).
    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_clear_votes_i32,
        _arg_nd("votes", i32, 2),
        _arg_sc("n_rows", i32),
        _arg_sc("n_cols", i32),
    )
    g.dispatch(
        sm_grid_clear_i32,
        _arg_nd("cell_counts", i32, 1),
        _arg_sc("n_cells", i32),
    )
    g.dispatch(
        sm_grid_count_dst_i32,
        _arg_nd("dst_ratios", f32, 2),
        _arg_sc("n_dst", i32),
        _arg_sc("inv_cell", f32),
        _arg_sc("grid_n", i32),
        _arg_nd("cell_counts", i32, 1),
    )
    module.add_graph("sm_grid_count_graph_i32", g.compile())

    g = ti.graph.GraphBuilder()
    g.dispatch(
        sm_grid_scatter_dst_i32,
        _arg_nd("dst_ratios", f32, 2),
        _arg_sc("n_dst", i32),
        _arg_sc("inv_cell", f32),
        _arg_sc("grid_n", i32),
        _arg_nd("cell_cursor", i32, 1),
        _arg_nd("dst_sorted", i32, 1),
    )
    g.dispatch(
        sm_match_and_vote_grid_f32,
        _arg_nd("src_ratios", f32, 2),
        _arg_nd("src_side", f32, 1),
        _arg_nd("src_chir", i32, 1),
        _arg_nd("src_verts", i32, 2),
        _arg_sc("n_src", i32),
        _arg_nd("dst_ratios", f32, 2),
        _arg_nd("dst_side", f32, 1),
        _arg_nd("dst_chir", i32, 1),
        _arg_nd("dst_verts", i32, 2),
        _arg_sc("inv_cell", f32),
        _arg_sc("grid_n", i32),
        _arg_nd("cell_offsets", i32, 1),
        _arg_nd("dst_sorted", i32, 1),
        _arg_sc("tolerance", f32),
        _arg_sc("scale_min", f32),
        _arg_sc("scale_max", f32),
        _arg_sc("allow_mirror", i32),
        _arg_sc("max_cands", i32),
        _arg_nd("cand_dist", f32, 2),
        _arg_nd("cand_idx", i32, 2),
        _arg_nd("votes", i32, 2),
    )
    module.add_graph("sm_match_and_vote_grid_f32", g.compile())

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    module.archive(save_path)
    ti.reset()
    print(f"Archived: {save_path} ({os.path.getsize(save_path)} bytes)")


if __name__ == "__main__":
    tcm_root = os.path.abspath(os.path.join(file_dir, "../aot_tcm"))
    cpu_dir = os.path.join(tcm_root, "cpu_x86_64_windows")
    os.makedirs(cpu_dir, exist_ok=True)
    cpu_path = os.path.join(cpu_dir, "star_matching_cpu_x86_64_windows.tcm")
    compile_star_matching_tcm(arch=ti.cpu, save_path=cpu_path)
    shutil.copy2(cpu_path, os.path.join(tcm_root, "star_matching_cpu.tcm"))
