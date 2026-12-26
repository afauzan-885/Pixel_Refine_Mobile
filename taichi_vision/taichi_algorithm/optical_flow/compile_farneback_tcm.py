"""
compile_farneback_tcm.py Ã¢â‚¬â€ AOT Compilation for Farneback Optical Flow
=====================================================================
Compiles Farneback GPU kernels into .tcm modules for Vulkan / CUDA / CPU.

Graphs compiled:
  - poly_expansion_f32      : vertical + horizontal polynomial expansion
  - farneback_iteration     : single iteration (tensors Ã¢â€ â€™ blur Ã¢â€ â€™ solve)
  - farneback_multi_1..5    : batched N iterations in one dispatch
  - farneback_level_*_1..5  : fused expansion + init/upsample + N iterations
  - farneback_upsample_flow : bicubic flow upsampling (reuses pyramid kernel)
  - farneback_clear_flow    : zero-initialize flow field

Usage:
    python compile_farneback_tcm.py
"""

import os

os.environ.setdefault("AOT_MODE", "0")
os.environ.setdefault("PIXEL_REFINE_AOT_COMPILE_ONLY", "1")

import taichi as ti
import numpy as np
import sys

# Add project root to sys.path
file_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aot_py"))
project_root = os.path.abspath(os.path.join(file_dir, "../../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

import importlib
fb = importlib.import_module('taichi_vision.taichi_algorithm.optical_flow.farneback_flow')
pyr = importlib.import_module('taichi_vision.taichi_algorithm.pyramid.pyramid')


def _package_tcm(module, out_dir, tcm_name):
    """Tulis artefak v3 mentah; ZIP `PK` ditolak loader v3 (`bad magic [80,75,3,4]`)."""
    tcm_path = os.path.join(out_dir, tcm_name)
    module.archive(tcm_path)
    print(f"  -> {tcm_path}")
    return tcm_path


def compile_farneback_flow(arch=ti.vulkan, out_dir=None):
    """Compile all Farneback flow graphs for the given architecture."""
    print(f"\n>>> Compiling Farneback Optical Flow AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)

    module = ti.aot.Module(arch)

    # ----- Symbolic arguments -----
    sym_src_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", dtype=ti.f32, ndim=2)
    # Fused level graphs need distinct input names because the same
    # polynomial-expansion graph is dispatched once for ref and once for
    # comp inside a single graph sequence.
    sym_ref_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ref", dtype=ti.f32, ndim=2)
    sym_comp_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "comp", dtype=ti.f32, ndim=2)
    sym_vert_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "vert", dtype=ti.f32, ndim=3)
    sym_poly_5ch = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "poly", dtype=ti.f32, ndim=3)
    sym_R0 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "R0", dtype=ti.f32, ndim=3)
    sym_R1 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "R1", dtype=ti.f32, ndim=3)
    sym_flow = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flow", dtype=ti.f32, ndim=3)
    sym_flow_src = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "flow_coarse", dtype=ti.f32, ndim=3
    )
    sym_flow_dst = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "flow_fine", dtype=ti.f32, ndim=3
    )
    sym_M = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "M", dtype=ti.f32, ndim=3)
    sym_M_smooth = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "M_smooth", dtype=ti.f32, ndim=3)

    sym_poly_weights = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "poly_weights", dtype=ti.f32, ndim=2
    )
    sym_smooth_weights = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "smooth_weights", dtype=ti.f32, ndim=1)

    sym_h = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", dtype=ti.i32)
    sym_w = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", dtype=ti.i32)
    sym_radius = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "radius", dtype=ti.i32)
    sym_smooth_radius = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "smooth_radius", dtype=ti.i32)
    sym_poly_radius = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "poly_radius", dtype=ti.i32)

    sym_ig11 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "ig11", dtype=ti.f32)
    sym_ig03 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "ig03", dtype=ti.f32)
    sym_ig33 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "ig33", dtype=ti.f32)
    sym_ig55 = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "ig55", dtype=ti.f32)

    sym_scale = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", dtype=ti.f32)

    # ----- 1. Poly Expansion (vertical + horizontal) -----
    g_poly = ti.graph.GraphBuilder()
    g_poly.dispatch(fb._poly_exp_vertical_kernel,
                    sym_src_2d, sym_vert_3d, sym_h, sym_w,
                    sym_poly_weights, sym_poly_radius)
    g_poly.dispatch(fb._poly_exp_horizontal_kernel,
                    sym_vert_3d, sym_poly_5ch, sym_h, sym_w,
                    sym_poly_weights,
                    sym_ig11, sym_ig03, sym_ig33, sym_ig55, sym_poly_radius)
    module.add_graph("poly_expansion_f32", g_poly.compile())
    print("  [OK] poly_expansion_f32")

    # ----- 2. Single iteration -----
    def _add_iteration(builder):
        builder.dispatch(fb._compute_tensors_kernel,
                         sym_R0, sym_R1, sym_flow, sym_M, sym_h, sym_w)
        builder.dispatch(fb._gaussian_blur_x_5ch_kernel,
                         sym_M, sym_M_smooth, sym_h, sym_w,
                         sym_smooth_weights, sym_smooth_radius)
        # The vertical bilateral pass feeds the solve directly: the fused
        # kernel writes only ``flow`` and keeps the smoothed tensor in
        # registers, removing one (H,W,5) store plus one load per iteration.
        builder.dispatch(fb._gaussian_blur_y_update_flow_kernel,
                         sym_M_smooth, sym_flow, sym_h, sym_w,
                         sym_smooth_weights, sym_smooth_radius)

    g_iter = ti.graph.GraphBuilder()
    _add_iteration(g_iter)
    module.add_graph("farneback_iteration", g_iter.compile())
    print("  [OK] farneback_iteration")

    # ----- 3. Batched multi-iteration graphs -----
    # Every solver iteration count the public API accepts (1..5) is compiled
    # into this same artifact, so a level never has to chain several batched
    # graphs to reach its budget.  Chaining was the source of extra
    # host/driver submissions and of the 5+3+2 fallback ladder.
    for n in (1, 2, 3, 4, 5):
        g_multi = ti.graph.GraphBuilder()
        for _ in range(n):
            _add_iteration(g_multi)
        module.add_graph(f"farneback_multi_{n}", g_multi.compile())
        print(f"  [OK] farneback_multi_{n}")

    # ----- 4. Fused coarse-to-fine level graphs -----
    # A whole level is one graph: ref/comp polynomial expansion, flow
    # initialization (clear or upsample), then N solver iterations.  This
    # removes every host/driver submission between those stages, which is the
    # part that does not shrink with image size.  One graph is compiled per
    # supported iteration count so the wrapper never chains graphs.
    def _add_poly_pair(builder):
        for source, poly in ((sym_ref_2d, sym_R0), (sym_comp_2d, sym_R1)):
            builder.dispatch(
                fb._poly_exp_vertical_kernel,
                source,
                sym_vert_3d,
                sym_h,
                sym_w,
                sym_poly_weights,
                sym_poly_radius,
            )
            builder.dispatch(
                fb._poly_exp_horizontal_kernel,
                sym_vert_3d,
                poly,
                sym_h,
                sym_w,
                sym_poly_weights,
                sym_ig11,
                sym_ig03,
                sym_ig33,
                sym_ig55,
                sym_poly_radius,
            )

    def _add_iterations(builder, count):
        for _ in range(count):
            _add_iteration(builder)

    for count in (1, 2, 3, 4, 5):
        g_level_clear = ti.graph.GraphBuilder()
        _add_poly_pair(g_level_clear)
        g_level_clear.dispatch(fb._clear_flow_kernel, sym_flow)
        _add_iterations(g_level_clear, count)
        clear_name = f"farneback_level_clear_{count}"
        module.add_graph(clear_name, g_level_clear.compile())
        print(f"  [OK] {clear_name}")

        g_level_upsample = ti.graph.GraphBuilder()
        _add_poly_pair(g_level_upsample)
        # Upsample writes straight into the buffer the iterations solve in.
        # Passing the same buffer under two graph arguments (flow_fine and
        # flow) made the aliasing invisible to the runtime, so graph
        # scheduling was free to reorder the store; CPU happened to keep the
        # order, Vulkan produced clear-flow results.
        g_level_upsample.dispatch(
            pyr._upsample_flow_kernel, sym_flow_src, sym_flow, sym_scale
        )
        _add_iterations(g_level_upsample, count)
        up_name = f"farneback_level_upsample_{count}"
        module.add_graph(up_name, g_level_upsample.compile())
        print(f"  [OK] {up_name}")

    # ----- 5. Upsample flow (reuse pyramid kernel) -----
    g_up = ti.graph.GraphBuilder()
    g_up.dispatch(pyr._upsample_flow_kernel, sym_flow_src, sym_flow_dst, sym_scale)
    module.add_graph("farneback_upsample_flow", g_up.compile())
    print("  [OK] farneback_upsample_flow")

    # ----- 6. Clear flow -----
    g_clear = ti.graph.GraphBuilder()
    g_clear.dispatch(fb._clear_flow_kernel, sym_flow)
    module.add_graph("farneback_clear_flow", g_clear.compile())
    print("  [OK] farneback_clear_flow")

    # ----- 7. Median Filter Flow -----
    g_median = ti.graph.GraphBuilder()
    g_median.dispatch(fb._median_filter_flow_kernel, sym_flow_src, sym_flow_dst, sym_h, sym_w)
    module.add_graph("farneback_median_filter", g_median.compile())
    print("  [OK] farneback_median_filter")

    # ----- 8. Copy Flow -----
    g_copy = ti.graph.GraphBuilder()
    g_copy.dispatch(fb._copy_flow_kernel, sym_flow_src, sym_flow_dst, sym_h, sym_w)
    module.add_graph("farneback_copy_flow", g_copy.compile())
    print("  [OK] farneback_copy_flow")

    # ----- Save -----
    if out_dir is None:
        out_dir = os.path.join(file_dir, "..", "aot_tcm")
    os.makedirs(out_dir, exist_ok=True)

    arch_name = {
        ti.vulkan: "vulkan_x86_64_windows",
        ti.cuda: "cuda_x86_64_windows_nvidia",
        ti.cpu: "cpu_x86_64_windows",
        # [DISABLED non-stable backend] ti.opengl: "opengl_x86_64_windows",
        getattr(ti, "gles", None): "gles",
        getattr(ti, "directx", None): "directx_x86_64_windows",
    }.get(arch, str(arch))
    tcm_name = f"farneback_{arch_name}.tcm"
    tcm_path = _package_tcm(module, out_dir, tcm_name)
    import shutil

    shutil.copy2(tcm_path, os.path.join(out_dir, f"farneback_flow_{arch_name}.tcm"))
    try:
        from taichi.artifact_targets import detect_target
        backend_key = arch_name.split("_")[0]
        target = detect_target(backend=backend_key, device="0")
        target_candidates = {
            os.path.join(out_dir, target.target_id),
            os.path.join(out_dir, f"{arch_name}_x86_64_windows"),
        }
        for sub in target_candidates:
            if os.path.isdir(sub):
                import shutil
                target_tcm = os.path.join(sub, target.artifact_name("farneback_flow"))
                shutil.copy2(tcm_path, target_tcm)
                print(f"  -> {target_tcm}")

        bundle_sub = os.path.abspath(
            os.path.join(file_dir, "../../..", "test_algorithm", "aot_targets", "bundles", target.target_id, "tcm")
        )
        if os.path.isdir(bundle_sub):
            import shutil
            bundle_tcm = os.path.join(bundle_sub, target.artifact_name("farneback_flow"))
            shutil.copy2(tcm_path, bundle_tcm)
            print(f"  -> {bundle_tcm}")
    except Exception as e:
        print(f"  Warning copying target artifact: {e}")

    ti.reset()
    print(f"Farneback flow compiled: {tcm_path}")
    return tcm_path


if __name__ == "__main__":
    requested_arch = os.environ.get("PIXEL_REFINE_AOT_ARCH", "").strip().lower()
    supported_archs = {
        "vulkan": ti.vulkan,
        "cuda": ti.cuda,
        "cpu": ti.cpu,
        # [DISABLED non-stable backend] "opengl": ti.opengl,
        # [DISABLED non-stable backend] "gles": getattr(ti, "gles", None),
        # [DISABLED non-stable backend] "directx": getattr(ti, "directx", None),
    }
    if requested_arch:
        if requested_arch not in supported_archs:
            raise ValueError(
                "PIXEL_REFINE_AOT_ARCH must be one of: "
                + ", ".join(sorted(supported_archs))
            )
        archs = [(supported_archs[requested_arch], requested_arch)]
    else:
        archs = [
            (ti.vulkan, "vulkan"),
            (ti.cuda, "cuda"),
            (ti.cpu, "cpu"),
            # [DISABLED non-stable backend] (ti.opengl, "opengl"),
        ]
    for arch, suffix in archs:
        try:
            compile_farneback_flow(arch=arch)
        except Exception as e:
            print(f"Skipping {suffix} due to error: {e}")
