"""Compile the Lanczos4 resize family to AOT `.tcm`.

The weights are table arguments, not kernel arithmetic: ``sin`` inside the
inner loop is a libm call on CPU and would erase the gain, the same way ``x**3``
did for bicubic.

Graph arguments are tables so one artifact serves every image size:

* ``rows``  (h_dst, 8) i32 - source row index per output row and tap
* ``cols``  (w_dst, 8) i32 - source column index per output column and tap
* ``wrows`` (h_dst, 8) f32 - row weights
* ``wcols`` (w_dst, 8) f32 - column weights

Border clamping is already baked into ``rows``/``cols``.
"""

import os

os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")

import sys

import taichi as ti

file_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aot_py"))
project_root = os.path.abspath(os.path.join(file_dir, "../../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from taichi_vision.taichi_algorithm.aot_py.aot_artifact import archive_module
except ImportError:  # pragma: no cover - direct script execution
    from aot_artifact import archive_module

from taichi_vision.taichi_algorithm.interpolation import lanczos4_interpolation as lanczos


TAPS = lanczos.LANCZOS_TAPS


def compile_lanczos4_aot(arch=ti.cpu, save_path="lanczos4_cpu.tcm"):
    print(f"\n>>> Compiling LANCZOS4 AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)

    module = ti.aot.Module(arch)

    rows_i = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "rows", ti.i32, ndim=2)
    cols_i = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "cols", ti.i32, ndim=2)
    wrows_f = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "wrows", ti.f32, ndim=2)
    wcols_f = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "wcols", ti.f32, ndim=2)

    src_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
    dst_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
    src_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    dst_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)

    graph_2d = ti.graph.GraphBuilder()
    graph_2d.dispatch(
        lanczos._lanczos_resize_2d, src_2d, dst_2d, rows_i, cols_i, wrows_f, wcols_f
    )
    module.add_graph("lanczos4_resize_f32_2d", graph_2d.compile())

    graph_3d = ti.graph.GraphBuilder()
    graph_3d.dispatch(
        lanczos._lanczos_resize_3d, src_3d, dst_3d, rows_i, cols_i, wrows_f, wcols_f
    )
    module.add_graph("lanczos4_resize_f32_3d", graph_3d.compile())

    # Separable passes: 8 taps per pass beats 64 taps per pixel on CPU. The
    # single-pass graphs stay registered so an existing caller keeps working.
    tmp_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tmp", ti.f32, ndim=2)
    graph_h_2d = ti.graph.GraphBuilder()
    graph_h_2d.dispatch(lanczos._lanczos_h_2d, src_2d, tmp_2d, cols_i, wcols_f)
    module.add_graph("lanczos4_resize_h_f32_2d", graph_h_2d.compile())

    graph_v_2d = ti.graph.GraphBuilder()
    graph_v_2d.dispatch(lanczos._lanczos_v_2d, tmp_2d, dst_2d, rows_i, wrows_f)
    module.add_graph("lanczos4_resize_v_f32_2d", graph_v_2d.compile())

    tmp_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tmp", ti.f32, ndim=3)
    graph_h_3d = ti.graph.GraphBuilder()
    graph_h_3d.dispatch(lanczos._lanczos_h_3d, src_3d, tmp_3d, cols_i, wcols_f)
    module.add_graph("lanczos4_resize_h_f32_3d", graph_h_3d.compile())

    graph_v_3d = ti.graph.GraphBuilder()
    graph_v_3d.dispatch(lanczos._lanczos_v_3d, tmp_3d, dst_3d, rows_i, wrows_f)
    module.add_graph("lanczos4_resize_v_f32_3d", graph_v_3d.compile())

    # Fused single-pass for downscales. The separable form still writes the
    # full (h_src x w_dst) temporary even though only (h_dst x w_dst) pixels
    # survive; the fused form reads all 64 taps once per output pixel and wins
    # as the output shrinks. Single-pass graphs stay registered as fallback.
    h_src = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_src", ti.i32)
    w_src = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_src", ti.i32)
    h_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_dst", ti.i32)
    w_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_dst", ti.i32)
    fused_3d = ti.graph.GraphBuilder()
    fused_3d.dispatch(lanczos._lanczos_fused_3d, src_3d, dst_3d, rows_i, cols_i,
                      wrows_f, wcols_f, h_src, w_src, h_dst, w_dst)
    module.add_graph("lanczos4_resize_fused_f32_3d", fused_3d.compile())

    fused_2d = ti.graph.GraphBuilder()
    fused_2d.dispatch(lanczos._lanczos_fused_2d, src_2d, dst_2d, rows_i, cols_i,
                      wrows_f, wcols_f, h_src, w_src, h_dst, w_dst)
    module.add_graph("lanczos4_resize_fused_f32_2d", fused_2d.compile())

    archive_module(module, save_path)
    print(f"Successfully compiled and archived to: {save_path}")
    ti.reset()


def artifact_path(backend):
    """Write where the module loader actually resolves the family.

    The loader resolves ``<family>_<arch>_<os>_<vendor>.tcm`` under
    ``aot_tcm/<arch>_<arch>_<os>/``; writing ``aot_tcm/<family>_<backend>.tcm``
    produces an artifact that compiles fine and is never loaded.
    """
    platform_dir = f"{backend}_x86_64_windows"
    return os.path.abspath(
        os.path.join(file_dir, "../aot_tcm", platform_dir, f"lanczos4_{backend}_x86_64_windows.tcm")
    )


if __name__ == "__main__":
    raw_arch = os.environ.get("PIXEL_REFINE_AOT_ARCH", "cpu").strip().lower() or "cpu"
    arch_obj = getattr(ti, raw_arch, None)
    if arch_obj is None:
        raise SystemExit(f"backend {raw_arch!r} is not exposed by this taichi build")

    target = artifact_path(raw_arch)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    compile_lanczos4_aot(arch=arch_obj, save_path=target)
