import os

os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")
os.environ.setdefault("AOT_COMPILE_ONLY", "1")

import taichi as ti
import os
import sys
import importlib

# `normalize_tcm` lived in `aot_py/aot_artifact.py`, which no longer exists in the
# tree. The v3 archive this module writes is already a single file, so normalisation
# is optional: when the helper is present it runs, otherwise the artifact is used as
# written. Silencing the import is what keeps this compiler importable at all.
try:
    from taichi_vision.taichi_algorithm.aot_py.aot_artifact import normalize_tcm
except ImportError:  # Direct ``python compile_common_tcm.py`` invocation.
    try:
        from aot_artifact import normalize_tcm
    except ImportError:
        normalize_tcm = None

file_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(file_dir, "../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

common_mod = importlib.import_module("taichi_vision.taichi_algorithm.common")
common_mod = importlib.reload(common_mod)


def compile_common_aot(arch=ti.vulkan, save_path="common_vulkan.tcm"):
    """Compile the shared module, which owns **all** frame accumulation and normalisation.

    Contract, split with the spatial weight-map module:

    * `accumulate_*` — one weighted frame into the resident accumulators;
    * `mean_division_*`, `normalize_accum_*` — accumulator finalisation;
    * no weight-map generation lives here; weight maps arrive as an input buffer.

    Keeping accumulation in one module is what lets the pipeline call a single entry point
    (`taichi_aot.accumulate`) instead of a dozen near-duplicates.
    """
    print(f"\n>>> Compiling COMMON UTILS AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)
    # Arithmetic/color graphs remain f32/i32; CPU data-movement graphs may
    # additionally use compact dtypes. Advertising Float64 unconditionally makes
    # otherwise portable SPIR-V fail device creation on Intel GPUs without
    # shaderFloat64 even though no graph consumes f64 data.
    module = ti.aot.Module(arch)

    # 1. Copy Kernels
    def add_copy(name, dtype, is_vec=False):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            src = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, dtype), ndim=2
            )
            dst = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, dtype), ndim=2
            )
        else:
            src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", dtype, ndim=2)
            dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=2)
        if name == "copy_f32_2d":
            copy_kernel = common_mod._copy_f32_2d_kernel
        elif is_vec:
            copy_kernel = common_mod._copy_vec3_kernel
        elif dtype == ti.i32:
            copy_kernel = common_mod._copy_i32_2d_kernel
        else:
            copy_kernel = common_mod._copy_kernel
        builder.dispatch(copy_kernel, src, dst)
        module.add_graph(name, builder.compile())

    add_copy("copy_f32_2d", ti.f32)
    add_copy("copy_i32_2d", ti.i32)
    add_copy("copy_vec3_2d", ti.f32, is_vec=True)
    add_copy("copy_vec3_i32_2d", ti.i32, is_vec=True)

    scatter_src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    scatter_dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)
    scatter_scalars = [
        ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, ti.i32)
        for name in ("src_y", "src_x", "dst_y", "dst_x", "core_h", "core_w")
    ]
    scatter_graph = ti.graph.GraphBuilder()
    scatter_graph.dispatch(
        common_mod._scatter_core_f32_3d_kernel,
        scatter_src,
        scatter_dst,
        *scatter_scalars,
    )
    module.add_graph("scatter_core_f32_3d", scatter_graph.compile())

    # CPU can preserve compact storage dtypes in the common copy path.  Keep
    # these graphs out of graphics backends until their driver capability
    # matrix proves native 8/16-bit SSBO/image support; the public wrappers
    # already promote safely on those backends.
    if arch == ti.cpu:
        for suffix, dtype in (
            ("u8", ti.u8),
            ("u16", ti.u16),
            ("i16", ti.i16),
            ("f16", ti.f16),
        ):
            add_copy(f"copy_{suffix}_2d", dtype)
            add_copy(f"copy_vec3_{suffix}_2d", dtype, is_vec=True)

    @ti.kernel
    def copy_1d_kernel(src: ti.types.ndarray(), dst: ti.types.ndarray()):
        for i in src:
            dst[i] = src[i]

    for name, dtype in (("copy_f32_1d", ti.f32), ("copy_i32_1d", ti.i32)):
        builder = ti.graph.GraphBuilder()
        src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", dtype, ndim=1)
        dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=1)
        one_d_kernel = (
            common_mod._copy_i32_1d_kernel if dtype == ti.i32 else copy_1d_kernel
        )
        builder.dispatch(one_d_kernel, src, dst)
        module.add_graph(name, builder.compile())

    # 2. Channel Kernels
    def add_extract(name, dtype):
        builder = ti.graph.GraphBuilder()
        src = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, dtype), ndim=2
        )
        dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=2)
        ch = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "ch", ti.i32)
        builder.dispatch(common_mod._extract_channel_kernel, src, dst, ch)
        module.add_graph(name, builder.compile())

    add_extract("extract_channel_f32", ti.f32)
    add_extract("extract_channel_i32", ti.i32)

    def add_insert(name, dtype):
        builder = ti.graph.GraphBuilder()
        src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", dtype, ndim=2)
        dst = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, dtype), ndim=2
        )
        ch = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "ch", ti.i32)
        builder.dispatch(common_mod._insert_channel_kernel, src, dst, ch)
        module.add_graph(name, builder.compile())

    add_insert("insert_channel_f32", ti.f32)
    add_insert("insert_channel_i32", ti.i32)

    def add_split_3ch(name, dtype):
        builder = ti.graph.GraphBuilder()
        src = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, dtype), ndim=2
        )
        c0 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "c0", dtype, ndim=2)
        c1 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "c1", dtype, ndim=2)
        c2 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "c2", dtype, ndim=2)

        # Using custom lambda to dispatch 3 times
        @ti.kernel
        def split_kernel(
            s: ti.types.ndarray(),
            c0: ti.types.ndarray(),
            c1: ti.types.ndarray(),
            c2: ti.types.ndarray(),
        ):
            for i, j in c0:
                c0[i, j] = s[i, j][0]
                c1[i, j] = s[i, j][1]
                c2[i, j] = s[i, j][2]

        builder.dispatch(split_kernel, src, c0, c1, c2)
        module.add_graph(name, builder.compile())

    add_split_3ch("split_3ch_f32", ti.f32)
    add_split_3ch("split_3ch_i32", ti.i32)

    def add_merge_3ch(name, dtype):
        builder = ti.graph.GraphBuilder()
        c0 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "c0", dtype, ndim=2)
        c1 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "c1", dtype, ndim=2)
        c2 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "c2", dtype, ndim=2)
        dst = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, dtype), ndim=2
        )

        @ti.kernel
        def merge_kernel(
            c0: ti.types.ndarray(),
            c1: ti.types.ndarray(),
            c2: ti.types.ndarray(),
            d: ti.types.ndarray(dtype=dtype, ndim=3),
        ):
            for i, j in c0:
                d[i, j, 0] = c0[i, j]
                d[i, j, 1] = c1[i, j]
                d[i, j, 2] = c2[i, j]

        builder.dispatch(merge_kernel, c0, c1, c2, dst)
        module.add_graph(name, builder.compile())

    add_merge_3ch("merge_3ch_f32", ti.f32)
    add_merge_3ch("merge_3ch_i32", ti.i32)

    # CPU keeps compact storage native for data-movement primitives as well
    # as copy.  Graphics backends intentionally stay on f32/i32 until their
    # SSBO/image format capability matrix is proven on each driver.
    if arch == ti.cpu:
        for suffix, dtype in (
            ("u8", ti.u8),
            ("u16", ti.u16),
            ("i16", ti.i16),
            ("f16", ti.f16),
        ):
            add_extract(f"extract_channel_{suffix}", dtype)
            add_insert(f"insert_channel_{suffix}", dtype)
            add_split_3ch(f"split_3ch_{suffix}", dtype)
            add_merge_3ch(f"merge_3ch_{suffix}", dtype)

    # 3. Color Kernels
    def add_cvt(name, kernel, dtype):
        builder = ti.graph.GraphBuilder()
        src = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, dtype), ndim=2
        )
        dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=2)
        builder.dispatch(kernel, src, dst)
        module.add_graph(name, builder.compile())

    add_cvt("rgb2gray_f32", common_mod._cvt_color_rgb_to_gray_kernel, ti.f32)
    add_cvt("rgb2gray_i32", common_mod._cvt_color_rgb_to_gray_i32_kernel, ti.i32)
    add_cvt("bgr2gray_f32", common_mod._cvt_color_bgr_to_gray_kernel, ti.f32)

    def add_gray_scaled_i32(name, kernel, is_vec=True):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            src = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, ti.i32), ndim=2
            )
        else:
            src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.i32, ndim=2)
        dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
        inv_scale = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "inv_scale", ti.f32)
        builder.dispatch(kernel, src, dst, inv_scale)
        module.add_graph(name, builder.compile())

    add_gray_scaled_i32(
        "rgb2gray_f32_scaled_i32",
        common_mod._rgb_to_gray_f32_scaled_i32_kernel,
        is_vec=True,
    )
    add_gray_scaled_i32(
        "bgr2gray_f32_scaled_i32",
        common_mod._bgr_to_gray_f32_scaled_i32_kernel,
        is_vec=True,
    )
    add_gray_scaled_i32(
        "gray_f32_scaled_i32",
        common_mod._gray_f32_scaled_i32_kernel,
        is_vec=False,
    )

    # 4. Math Kernels
    def add_absdiff(name, dtype):
        builder = ti.graph.GraphBuilder()
        src1 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src1", dtype, ndim=2)
        src2 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src2", dtype, ndim=2)
        dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=2)
        builder.dispatch(common_mod._absdiff_kernel, src1, src2, dst)
        module.add_graph(name, builder.compile())

    add_absdiff("absdiff_f32_2d", ti.f32)
    add_absdiff("absdiff_i32_2d", ti.i32)

    def add_absdiff_vec3(name, dtype):
        builder = ti.graph.GraphBuilder()
        src1 = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "src1", ti.types.vector(3, dtype), ndim=2
        )
        src2 = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "src2", ti.types.vector(3, dtype), ndim=2
        )
        dst = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, dtype), ndim=2
        )
        builder.dispatch(common_mod._absdiff_kernel, src1, src2, dst)
        module.add_graph(name, builder.compile())

    add_absdiff_vec3("absdiff_vec3_f32", ti.f32)

    # 5. Hanning Window Kernel
    def add_hanning_window(name):
        builder = ti.graph.GraphBuilder()
        dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
        h = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "H", ti.i32)
        w = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "W", ti.i32)
        exclude_boundary = ti.graph.Arg(
            ti.graph.ArgKind.SCALAR, "exclude_boundary", ti.i32
        )
        builder.dispatch(
            common_mod._generate_hanning_window_2d_kernel, dst, h, w, exclude_boundary
        )
        module.add_graph(name, builder.compile())

    add_hanning_window("hanning")
    add_hanning_window("generate_hanning_window_2d")

    # 6. Mean Division Kernels
    def add_mean_division(name, dtype, is_vec=False):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            sum_img = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "sum_img", ti.types.vector(3, dtype), ndim=2
            )
            ref_img = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "ref_img", ti.types.vector(3, dtype), ndim=2
            )
            dst = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, dtype), ndim=2
            )
        else:
            sum_img = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "sum_img", dtype, ndim=2)
            ref_img = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ref_img", dtype, ndim=2)
            dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=2)
        sum_weight = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "sum_weight", dtype, ndim=2)
        builder.dispatch(
            common_mod._mean_division_kernel, sum_img, sum_weight, ref_img, dst
        )
        module.add_graph(name, builder.compile())

    add_mean_division("mean_division_f32", ti.f32, is_vec=False)
    add_mean_division("mean_division_vec3_f32", ti.f32, is_vec=True)

    def add_normalize_accum(name, is_vec=False):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            sum_img = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "sum_img", ti.types.vector(3, ti.f32), ndim=2
            )
            dst = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, ti.f32), ndim=2
            )
            kernel = common_mod._normalize_accum_vec3_kernel
        else:
            sum_img = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "sum_img", ti.f32, ndim=2)
            dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
            kernel = common_mod._normalize_accum_kernel
        sum_weight = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "sum_weight", ti.f32, ndim=2
        )
        builder.dispatch(kernel, sum_img, sum_weight, dst)
        module.add_graph(name, builder.compile())

    add_normalize_accum("normalize_accum_f32")
    add_normalize_accum("normalize_accum_vec3_f32", is_vec=True)

    # 6b. Frame Accumulation Graphs
    sym_curr_img_full = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "current_image_full", dtype=ti.f32, ndim=3)
    sym_weight_work_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map_work", dtype=ti.f32, ndim=2)
    sym_final_img_sum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "final_image_sum", dtype=ti.f32, ndim=3)
    sym_weight_sum_full_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map_sum_full", dtype=ti.f32, ndim=2)
    sym_h_full = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_full", dtype=ti.i32)
    sym_w_full = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_full", dtype=ti.i32)
    sym_h_work = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_work", dtype=ti.i32)
    sym_w_work = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_work", dtype=ti.i32)
    sym_num_channels = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "num_channels", dtype=ti.i32)

    g_accum = ti.graph.GraphBuilder()
    g_accum.dispatch(
        common_mod._accumulate_weighted_frame_kernel,
        sym_curr_img_full, sym_weight_work_2d, sym_final_img_sum, sym_weight_sum_full_2d,
        sym_h_full, sym_w_full, sym_h_work, sym_w_work, sym_num_channels,
    )
    module.add_graph("accumulate_weighted_frame_f32", g_accum.compile())

    sym_weight_work_v3 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map_work", dtype=ti.f32, ndim=3)
    sym_weight_sum_full_v3 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map_sum_full", dtype=ti.f32, ndim=3)

    g_accum_v3 = ti.graph.GraphBuilder()
    g_accum_v3.dispatch(
        common_mod._accumulate_weighted_frame_vec3_kernel,
        sym_curr_img_full, sym_weight_work_v3, sym_final_img_sum, sym_weight_sum_full_v3,
        sym_h_full, sym_w_full, sym_h_work, sym_w_work, sym_num_channels,
    )
    module.add_graph("accumulate_weighted_frame_vec3_f32", g_accum_v3.compile())

    g_accum_s2v = ti.graph.GraphBuilder()
    g_accum_s2v.dispatch(
        common_mod._accumulate_weighted_frame_scalar_to_vec3_kernel,
        sym_curr_img_full, sym_weight_work_2d, sym_final_img_sum, sym_weight_sum_full_v3,
        sym_h_full, sym_w_full, sym_h_work, sym_w_work, sym_num_channels,
    )
    module.add_graph("accumulate_weighted_frame_scalar_to_vec3_f32", g_accum_s2v.compile())

    # 6c. CFA RAW Accumulation & Normalization Graphs
    sym_cfa_source_plane = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "source_plane", dtype=ti.f32, ndim=2)
    sym_cfa_flow = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flow_work", dtype=ti.f32, ndim=3)
    sym_cfa_weight_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map_work", dtype=ti.f32, ndim=2)
    sym_cfa_weight_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map_work", dtype=ti.f32, ndim=3)
    sym_cfa_sum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "final_cfa_sum", dtype=ti.f32, ndim=2)
    sym_cfa_weight_sum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "final_cfa_weight", dtype=ti.f32, ndim=2)
    sym_cfa_h_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_dst", dtype=ti.i32)
    sym_cfa_w_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_dst", dtype=ti.i32)
    sym_cfa_h_flow = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_flow", dtype=ti.i32)
    sym_cfa_w_flow = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_flow", dtype=ti.i32)
    sym_cfa_h_work = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_work", dtype=ti.i32)
    sym_cfa_w_work = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_work", dtype=ti.i32)
    sym_cfa_h_plane = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_plane", dtype=ti.i32)
    sym_cfa_w_plane = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_plane", dtype=ti.i32)
    sym_cfa_origin_y = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "plane_origin_y", dtype=ti.i32)
    sym_cfa_origin_x = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "plane_origin_x", dtype=ti.i32)
    sym_cfa_scale_x = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale_x", dtype=ti.f32)
    sym_cfa_scale_y = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale_y", dtype=ti.f32)
    sym_cfa_channel = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa_channel", dtype=ti.i32)

    g_cfa_weighted = ti.graph.GraphBuilder()
    g_cfa_weighted.dispatch(
        common_mod._remap_accumulate_cfa_weighted_plane_kernel,
        sym_cfa_source_plane, sym_cfa_flow, sym_cfa_weight_3d,
        sym_cfa_sum, sym_cfa_weight_sum,
        sym_cfa_h_dst, sym_cfa_w_dst, sym_cfa_h_flow, sym_cfa_w_flow,
        sym_cfa_h_work, sym_cfa_w_work, sym_cfa_h_plane, sym_cfa_w_plane,
        sym_cfa_origin_y, sym_cfa_origin_x, sym_cfa_scale_x, sym_cfa_scale_y,
        sym_cfa_channel,
    )
    module.add_graph("remap_accumulate_cfa_weighted_plane", g_cfa_weighted.compile())

    g_cfa_scalar = ti.graph.GraphBuilder()
    g_cfa_scalar.dispatch(
        common_mod._remap_accumulate_cfa_scalar_weighted_plane_kernel,
        sym_cfa_source_plane, sym_cfa_flow, sym_cfa_weight_2d,
        sym_cfa_sum, sym_cfa_weight_sum,
        sym_cfa_h_dst, sym_cfa_w_dst, sym_cfa_h_flow, sym_cfa_w_flow,
        sym_cfa_h_work, sym_cfa_w_work, sym_cfa_h_plane, sym_cfa_w_plane,
        sym_cfa_origin_y, sym_cfa_origin_x, sym_cfa_scale_x, sym_cfa_scale_y,
    )
    module.add_graph("remap_accumulate_cfa_scalar_weighted_plane", g_cfa_scalar.compile())

    sym_cfa_p0 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p0", dtype=ti.f32, ndim=2)
    sym_cfa_p1 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p1", dtype=ti.f32, ndim=2)
    sym_cfa_p2 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p2", dtype=ti.f32, ndim=2)
    sym_cfa_p3 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p3", dtype=ti.f32, ndim=2)
    sym_cfa_phase_y = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "phase_y", dtype=ti.i32)
    sym_cfa_phase_x = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "phase_x", dtype=ti.i32)
    sym_cfa_c0 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa_c0", dtype=ti.i32)
    sym_cfa_c1 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa_c1", dtype=ti.i32)
    sym_cfa_c2 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa_c2", dtype=ti.i32)
    sym_cfa_c3 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa_c3", dtype=ti.i32)

    g_cfa_scalar_4p = ti.graph.GraphBuilder()
    g_cfa_scalar_4p.dispatch(
        common_mod._remap_accumulate_cfa_scalar_weighted_4planes_kernel,
        sym_cfa_p0, sym_cfa_p1, sym_cfa_p2, sym_cfa_p3,
        sym_cfa_flow, sym_cfa_weight_2d, sym_cfa_sum, sym_cfa_weight_sum,
        sym_cfa_h_dst, sym_cfa_w_dst, sym_cfa_h_flow, sym_cfa_w_flow,
        sym_cfa_h_work, sym_cfa_w_work, sym_cfa_h_plane, sym_cfa_w_plane,
        sym_cfa_scale_x, sym_cfa_scale_y, sym_cfa_phase_y, sym_cfa_phase_x,
    )
    module.add_graph("remap_accumulate_cfa_scalar_weighted_4planes", g_cfa_scalar_4p.compile())

    g_cfa_4p = ti.graph.GraphBuilder()
    g_cfa_4p.dispatch(
        common_mod._remap_accumulate_cfa_weighted_4planes_kernel,
        sym_cfa_p0, sym_cfa_p1, sym_cfa_p2, sym_cfa_p3,
        sym_cfa_flow, sym_cfa_weight_3d, sym_cfa_sum, sym_cfa_weight_sum,
        sym_cfa_h_dst, sym_cfa_w_dst, sym_cfa_h_flow, sym_cfa_w_flow,
        sym_cfa_h_work, sym_cfa_w_work, sym_cfa_h_plane, sym_cfa_w_plane,
        sym_cfa_scale_x, sym_cfa_scale_y, sym_cfa_phase_y, sym_cfa_phase_x,
        sym_cfa_c0, sym_cfa_c1, sym_cfa_c2, sym_cfa_c3,
    )
    module.add_graph("remap_accumulate_cfa_weighted_4planes", g_cfa_4p.compile())

    sym_cfa_m_inv = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "m_inv", dtype=ti.f32, ndim=2)
    g_cfa_homog = ti.graph.GraphBuilder()
    g_cfa_homog.dispatch(
        common_mod._accumulate_cfa_homography_weighted_plane_kernel,
        sym_cfa_source_plane, sym_cfa_m_inv, sym_cfa_weight_3d,
        sym_cfa_sum, sym_cfa_weight_sum,
        sym_cfa_h_dst, sym_cfa_w_dst, sym_cfa_h_work, sym_cfa_w_work,
        sym_cfa_h_plane, sym_cfa_w_plane, sym_cfa_origin_y, sym_cfa_origin_x,
        sym_cfa_channel,
    )
    module.add_graph("accumulate_cfa_homography_weighted_plane", g_cfa_homog.compile())

    g_cfa_homog_scalar = ti.graph.GraphBuilder()
    g_cfa_homog_scalar.dispatch(
        common_mod._accumulate_cfa_homography_scalar_weighted_plane_kernel,
        sym_cfa_source_plane, sym_cfa_m_inv, sym_cfa_weight_2d,
        sym_cfa_sum, sym_cfa_weight_sum,
        sym_cfa_h_dst, sym_cfa_w_dst, sym_cfa_h_work, sym_cfa_w_work,
        sym_cfa_h_plane, sym_cfa_w_plane, sym_cfa_origin_y, sym_cfa_origin_x,
    )
    module.add_graph("accumulate_cfa_homography_scalar_weighted_plane", g_cfa_homog_scalar.compile())

    sym_norm_cfa_sum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "cfa_sum", dtype=ti.f32, ndim=2)
    sym_norm_cfa_weight = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "cfa_weight", dtype=ti.f32, ndim=2)
    sym_norm_cfa_h = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", dtype=ti.i32)
    sym_norm_cfa_w = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", dtype=ti.i32)
    g_norm_cfa = ti.graph.GraphBuilder()
    g_norm_cfa.dispatch(
        common_mod._normalize_accumulator_cfa_kernel,
        sym_norm_cfa_sum, sym_norm_cfa_weight, sym_norm_cfa_h, sym_norm_cfa_w,
    )
    module.add_graph("normalize_accumulator_cfa", g_norm_cfa.compile())

    # 6d. Region Normalization & Vec3 Mean Division Graphs
    sym_sum_img_md = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "sum_img", dtype=ti.f32, ndim=3)
    sym_sum_weight_md_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "sum_weight", dtype=ti.f32, ndim=3)
    sym_sum_weight_md_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "sum_weight", dtype=ti.f32, ndim=2)
    sym_ref_img_md = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ref_img", dtype=ti.f32, ndim=3)
    sym_dst_md = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype=ti.f32, ndim=3)
    sym_h_md = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", dtype=ti.i32)
    sym_w_md = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", dtype=ti.i32)

    g_md_v3 = ti.graph.GraphBuilder()
    g_md_v3.dispatch(
        common_mod._mean_division_vec3_weight_kernel,
        sym_sum_img_md, sym_sum_weight_md_3d, sym_ref_img_md, sym_dst_md, sym_h_md, sym_w_md,
    )
    module.add_graph("mean_division_vec3_weight", g_md_v3.compile())

    g_md_scalar = ti.graph.GraphBuilder()
    g_md_scalar.dispatch(
        common_mod._mean_division_vec3_scalar_weight_kernel,
        sym_sum_img_md, sym_sum_weight_md_2d, sym_ref_img_md, sym_dst_md, sym_h_md, sym_w_md,
    )
    module.add_graph("mean_division_vec3_scalar_weight", g_md_scalar.compile())

    sym_reg_tile_h = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "tile_h", dtype=ti.i32)
    sym_reg_tile_w = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "tile_w", dtype=ti.i32)
    sym_reg_offset_y = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_y", dtype=ti.i32)
    sym_reg_offset_x = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_x", dtype=ti.i32)
    sym_reg_denom = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "denominator", dtype=ti.f32)

    g_norm_scalar_reg = ti.graph.GraphBuilder()
    g_norm_scalar_reg.dispatch(
        common_mod._normalize_accumulator_scalar_region_kernel,
        sym_sum_img_md, sym_sum_weight_md_2d, sym_h_md, sym_w_md,
        sym_reg_tile_h, sym_reg_tile_w, sym_reg_offset_y, sym_reg_offset_x,
    )
    module.add_graph("normalize_accumulator_scalar_region", g_norm_scalar_reg.compile())

    g_norm_vec3_reg = ti.graph.GraphBuilder()
    g_norm_vec3_reg.dispatch(
        common_mod._normalize_accumulator_vec3_region_kernel,
        sym_sum_img_md, sym_sum_weight_md_3d, sym_h_md, sym_w_md,
        sym_reg_tile_h, sym_reg_tile_w, sym_reg_offset_y, sym_reg_offset_x,
    )
    module.add_graph("normalize_accumulator_vec3_region", g_norm_vec3_reg.compile())

    g_norm_uniform_reg = ti.graph.GraphBuilder()
    g_norm_uniform_reg.dispatch(
        common_mod._normalize_accumulator_uniform_region_kernel,
        sym_sum_img_md, sym_reg_denom, sym_h_md, sym_w_md,
        sym_reg_tile_h, sym_reg_tile_w, sym_reg_offset_y, sym_reg_offset_x,
    )
    module.add_graph("normalize_accumulator_uniform_region", g_norm_uniform_reg.compile())

    # 7. Scale Kernels
    def add_scale(name, is_vec=False):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            src = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, ti.f32), ndim=2
            )
            dst = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, ti.f32), ndim=2
            )
            builder.dispatch(
                common_mod._scale_f32_vec3_kernel,
                src,
                dst,
                ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.f32),
            )
        else:
            src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
            dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
            builder.dispatch(
                common_mod._scale_f32_2d_kernel,
                src,
                dst,
                ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.f32),
            )
        module.add_graph(name, builder.compile())

    add_scale("scale_f32_2d")
    add_scale("scale_vec3_f32", is_vec=True)

    # 8. Tile Stitching Kernels
    def add_stitch(name, is_vec=False):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            tile = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "tile", ti.types.vector(3, ti.f32), ndim=2
            )
            accum = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "accum", ti.types.vector(3, ti.f32), ndim=2
            )
            kernel = common_mod._stitch_tile_vec3_kernel
        else:
            tile = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tile", ti.f32, ndim=2)
            accum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "accum", ti.f32, ndim=2)
            kernel = common_mod._stitch_tile_f32_kernel
        tile_weight = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "tile_weight", ti.f32, ndim=2
        )
        hanning = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "hanning", ti.f32, ndim=2)
        weight_accum = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "weight_accum", ti.f32, ndim=2
        )
        y0 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "y0", ti.i32)
        x0 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "x0", ti.i32)
        h = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", ti.i32)
        w = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", ti.i32)
        builder.dispatch(
            kernel, tile, tile_weight, hanning, accum, weight_accum, y0, x0, h, w
        )
        module.add_graph(name, builder.compile())

    if arch != ti.vulkan:
        add_stitch("stitch_tile_f32")
        add_stitch("stitch_tile_vec3", is_vec=True)

    def add_stitch_normalized(name, is_vec=False):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            tile = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "tile", ti.types.vector(3, ti.f32), ndim=2
            )
            accum = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "accum", ti.types.vector(3, ti.f32), ndim=2
            )
            kernel = common_mod._stitch_tile_normalized_vec3_kernel
        else:
            tile = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tile", ti.f32, ndim=2)
            accum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "accum", ti.f32, ndim=2)
            kernel = common_mod._stitch_tile_normalized_f32_kernel
        tile_weight = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "tile_weight", ti.f32, ndim=2
        )
        hanning = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "hanning", ti.f32, ndim=2)
        weight_accum = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "weight_accum", ti.f32, ndim=2
        )
        y0 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "y0", ti.i32)
        x0 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "x0", ti.i32)
        h = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", ti.i32)
        w = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", ti.i32)
        builder.dispatch(
            kernel, tile, tile_weight, hanning, accum, weight_accum, y0, x0, h, w
        )
        module.add_graph(name, builder.compile())

    if arch != ti.vulkan:
        add_stitch_normalized("stitch_tile_normalized_f32")
        add_stitch_normalized("stitch_tile_normalized_vec3", is_vec=True)

    def add_stitch_batch(name, is_vec=False):
        builder = ti.graph.GraphBuilder()
        if is_vec:
            tiles = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tile", ti.f32, ndim=4)
            accum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "accum", ti.f32, ndim=3)
            kernel = common_mod._stitch_tile_batch_vec3_kernel
        else:
            tiles = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tile", ti.f32, ndim=3)
            accum = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "accum", ti.f32, ndim=2)
            kernel = common_mod._stitch_tile_batch_f32_kernel
        tile_weight = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "tile_weight", ti.f32, ndim=2
        )
        hanning = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "hanning", ti.f32, ndim=2)
        weight_accum = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "weight_accum", ti.f32, ndim=2
        )
        y0s = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y0s", ti.i32, ndim=1)
        x0s = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x0s", ti.i32, ndim=1)
        n_tiles = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n_tiles", ti.i32)
        h = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", ti.i32)
        w = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", ti.i32)
        builder.dispatch(
            kernel,
            tiles,
            tile_weight,
            hanning,
            accum,
            weight_accum,
            y0s,
            x0s,
            n_tiles,
            h,
            w,
        )
        module.add_graph(name, builder.compile())

    # Batch stitching belongs to the experimental block runtime and is not
    # called by the full-frame public API. Its seven ndarray arguments produce
    # eight SSBO bindings on Vulkan, so keep it in CPU/CUDA/OpenGL artifacts
    # until a packed-coordinate Vulkan variant is parity-qualified.
    if arch != ti.vulkan:
        add_stitch_batch("stitch_tile_batch_f32")
        add_stitch_batch("stitch_tile_batch_vec3", is_vec=True)

    # 9. copyMakeBorder Kernels (Fusing copy_make_border into common.tcm)
    border_mod = importlib.import_module(
        "taichi_vision.taichi_algorithm.image_processing.copy_make_border"
    )

    def add_border_2d(dtype_name, dtype):
        # 2D Constant
        builder = ti.graph.GraphBuilder()
        src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", dtype, ndim=2)
        dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=2)
        top = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "top", ti.i32)
        left = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "left", ti.i32)
        val = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "value", ti.f32)
        builder.dispatch(border_mod._pad_constant_kernel_2d, src, dst, top, left, val)
        module.add_graph(f"pad_constant_2d_{dtype_name}", builder.compile())

        # 2D Others (Reflect101, Reflect, Replicate, Wrap)
        for mode, kernel in [
            ("reflect101", border_mod._pad_reflect101_kernel_2d),
            ("reflect", border_mod._pad_reflect_kernel_2d),
            ("replicate", border_mod._pad_replicate_kernel_2d),
            ("wrap", border_mod._pad_wrap_kernel_2d),
        ]:
            builder = ti.graph.GraphBuilder()
            src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", dtype, ndim=2)
            dst = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dtype, ndim=2)
            top = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "top", ti.i32)
            left = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "left", ti.i32)
            builder.dispatch(kernel, src, dst, top, left)
            module.add_graph(f"pad_{mode}_2d_{dtype_name}", builder.compile())

    def add_border_3d(dtype_name, dtype):
        # 3D Constant (takes val_r, val_g, val_b)
        builder = ti.graph.GraphBuilder()
        src = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, dtype), ndim=2
        )
        dst = ti.graph.Arg(
            ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, dtype), ndim=2
        )
        top = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "top", ti.i32)
        left = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "left", ti.i32)
        val_r = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "val_r", ti.f32)
        val_g = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "val_g", ti.f32)
        val_b = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "val_b", ti.f32)
        builder.dispatch(
            border_mod._pad_constant_kernel_3d_vector,
            src,
            dst,
            top,
            left,
            val_r,
            val_g,
            val_b,
        )
        module.add_graph(f"pad_constant_3d_{dtype_name}", builder.compile())

        # 3D Others
        for mode, kernel in [
            ("reflect101", border_mod._pad_reflect101_kernel_3d_vector),
            ("reflect", border_mod._pad_reflect_kernel_3d_vector),
            ("replicate", border_mod._pad_replicate_kernel_3d_vector),
            ("wrap", border_mod._pad_wrap_kernel_3d_vector),
        ]:
            builder = ti.graph.GraphBuilder()
            src = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, dtype), ndim=2
            )
            dst = ti.graph.Arg(
                ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, dtype), ndim=2
            )
            top = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "top", ti.i32)
            left = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "left", ti.i32)
            builder.dispatch(kernel, src, dst, top, left)
            module.add_graph(f"pad_{mode}_3d_{dtype_name}", builder.compile())

    # Compile for f32, i32 types
    for dtype_name, dtype in [("f32", ti.f32), ("i32", ti.i32)]:
        add_border_2d(dtype_name, dtype)
        add_border_3d(dtype_name, dtype)

    # Universal Native Normalize & Cast graphs (i32/f32 -> f32/i32/f64/i64 on CUDA, plus packed u16/u8 everywhere)
    if arch == ti.cuda:
        src_dtypes = [("u16", ti.u16), ("i32", ti.i32), ("f32", ti.f32)]
        dst_dtypes = [
            ("u8", ti.u8),
            ("u16", ti.u16),
            ("f32", ti.f32),
            ("i32", ti.i32),
            ("f64", ti.f64),
            ("i64", ti.i64),
        ]
        for src_name, src_dt in src_dtypes:
            for dst_name, dst_dt in dst_dtypes:
                norm_kernel = common_mod.get_normalize_cast_2d_kernel(src_name, dst_name)
                builder = ti.graph.GraphBuilder()
                src_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", src_dt, ndim=2)
                dst_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dst_dt, ndim=2)
                off_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset", ti.f32)
                scl_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.f32)
                builder.dispatch(norm_kernel, src_arg, dst_arg, off_arg, scl_arg)
                module.add_graph(
                    f"cmn_normalize_2d_{src_name}_{dst_name}", builder.compile()
                )

    norm1d_b = ti.graph.GraphBuilder()
    n1_s = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=1)
    n1_d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=1)
    n1_o = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset", ti.f32)
    n1_k = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.f32)
    norm1d_b.dispatch(common_mod._normalize_1d_f32_kernel, n1_s, n1_d, n1_o, n1_k)
    module.add_graph("cmn_normalize_1d_f32_f32", norm1d_b.compile())

    norm1d_nn_b = ti.graph.GraphBuilder()
    norm1d_nn_b.dispatch(
        common_mod._normalize_1d_f32_nonneg_kernel, n1_s, n1_d, n1_o, n1_k
    )
    module.add_graph("cmn_normalize_1d_f32_f32_nonneg", norm1d_nn_b.compile())

    n2_s = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
    n2_d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
    norm2d_nn_b = ti.graph.GraphBuilder()
    norm2d_nn_b.dispatch(
        common_mod._normalize_2d_f32_nonneg_kernel, n2_s, n2_d, n1_o, n1_k
    )
    module.add_graph("cmn_normalize_2d_f32_f32_nonneg", norm2d_nn_b.compile())

    for g2_name, k2_fn in (
        ("cmn_unpack_u16_to_f32_2d", common_mod._unpack_u16_packed_i32_to_f32_2d_kernel),
        ("cmn_unpack_u8_to_f32_2d", common_mod._unpack_u8_packed_i32_to_f32_2d_kernel),
    ):
        b2 = ti.graph.GraphBuilder()
        s2_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.i32, ndim=1)
        d2_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
        w2_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", ti.i32)
        n2_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n_elems", ti.i32)
        b2.dispatch(k2_fn, s2_arg, d2_arg, w2_arg, n2_arg)
        module.add_graph(g2_name, b2.compile())

    for g_name, k_fn, src_dt, dst_dt in (
        ("cmn_unpack_u16_to_f32", common_mod._unpack_u16_packed_i32_to_f32_kernel, ti.i32, ti.f32),
        ("cmn_pack_f32_to_u16", common_mod._pack_f32_to_u16_packed_i32_kernel, ti.f32, ti.i32),
        ("cmn_unpack_u8_to_f32", common_mod._unpack_u8_packed_i32_to_f32_kernel, ti.i32, ti.f32),
        ("cmn_pack_f32_to_u8", common_mod._pack_f32_to_u8_packed_i32_kernel, ti.f32, ti.i32),
    ):
        builder = ti.graph.GraphBuilder()
        s_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", src_dt, ndim=1)
        d_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", dst_dt, ndim=1)
        n_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n_elems", ti.i32)
        builder.dispatch(k_fn, s_arg, d_arg, n_arg)
        module.add_graph(g_name, builder.compile())

    cfa_u16_b = ti.graph.GraphBuilder()
    cfa_src = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src_packed", ti.i32, ndim=2)
    cfa_p0 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p0", ti.f32, ndim=2)
    cfa_p1 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p1", ti.f32, ndim=2)
    cfa_p2 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p2", ti.f32, ndim=2)
    cfa_p3 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p3", ti.f32, ndim=2)
    cfa_py = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "phase_y", ti.i32)
    cfa_px = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "phase_x", ti.i32)
    cfa_u16_b.dispatch(
        common_mod._unpack_cfa_u16_packed_to_4planes_kernel,
        cfa_src,
        cfa_p0,
        cfa_p1,
        cfa_p2,
        cfa_p3,
        cfa_py,
        cfa_px,
    )
    module.add_graph("cmn_unpack_cfa_u16_to_4planes", cfa_u16_b.compile())

    n4_b = ti.graph.GraphBuilder()
    n4_args = [
        ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, ti.f32)
        for name in ("off0", "scl0", "off1", "scl1", "off2", "scl2", "off3", "scl3")
    ]
    n4_b.dispatch(
        common_mod._normalize_4planes_f32_nonneg_kernel,
        cfa_p0,
        cfa_p1,
        cfa_p2,
        cfa_p3,
        *n4_args,
    )
    module.add_graph("cmn_normalize_4planes_f32_nonneg", n4_b.compile())

    module.archive(save_path)
    if normalize_tcm is not None:
        normalize_tcm(save_path)
    print(f"Successfully compiled and archived to: {save_path}")
    ti.reset()


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.join(script_dir, "aot_tcm")
    os.makedirs(assets_dir, exist_ok=True)

    requested_arch = os.environ.get("AOT_ARCH", "all").lower()
    available_arches = {
        "vulkan": (ti.vulkan, "vulkan"),
        # [DISABLED non-stable backend] "directx": (getattr(ti, "directx", None), "directx"),
        # [DISABLED non-stable backend] "opengl": (ti.opengl, "opengl"),
        # [DISABLED non-stable backend] "gles": (getattr(ti, "gles", None), "gles"),
        "cuda": (ti.cuda, "cuda"),
        "cpu": (ti.cpu, "cpu"),
    }
    archs = (
        [available_arches[requested_arch]]
        if requested_arch in available_arches
        else [
            available_arches["vulkan"],
            available_arches["cuda"],
            available_arches["cpu"],
        ]
    )
    for arch, suffix in archs:
        save_path = os.path.abspath(os.path.join(assets_dir, f"common_{suffix}.tcm"))
        try:
            compile_common_aot(arch=arch, save_path=save_path)
        except Exception as e:
            print(f"Skipping {suffix}: {e}")
