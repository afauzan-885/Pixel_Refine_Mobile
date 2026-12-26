import os
os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")

import taichi as ti
import os
import sys

# Add project root to sys.path to allow imports
file_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aot_py"))
project_root = os.path.abspath(os.path.join(file_dir, "../../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from taichi_vision.taichi_algorithm.aot_py.aot_artifact import archive_module
except ImportError:
    from aot_artifact import archive_module

# Set AOT Mode globally before importing taichi_worker or related scripts

from taichi_vision.taichi_algorithm.interpolation import bicubic_interpolation as bicubic


def compile_bicubic_aot(arch=ti.vulkan, save_path="bicubic_interpolation_vulkan.tcm"):
    print(f"\n>>> Compiling BICUBIC AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)

    # Compile Module
    module = ti.aot.Module(arch)

    # Common Scalar Args
    h_src = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_src", ti.i32)
    w_src = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_src", ti.i32)
    h_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_dst", ti.i32)
    w_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_dst", ti.i32)
    n_samples = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n_samples", ti.i32)

    # 1. Graph: Bicubic Resize (Grayscale / 2D)
    g_resize_2d = ti.graph.GraphBuilder()
    src_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
    dst_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)

    bicubic.bicubic_resize(
        g=g_resize_2d,
        src_arg=src_2d,
        dst_arg=dst_2d,
        h_src_arg=h_src,
        w_src_arg=w_src,
        h_dst_arg=h_dst,
        w_dst_arg=w_dst,
        is_rgb_aot=False,
    )
    module.add_graph("bicubic_resize_f32_2d", g_resize_2d.compile())

    # 2. Graph: Bicubic Resize (RGB / Vector3)
    g_resize_3d = ti.graph.GraphBuilder()
    src_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    dst_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)

    bicubic.bicubic_resize(
        g=g_resize_3d,
        src_arg=src_3d,
        dst_arg=dst_3d,
        h_src_arg=h_src,
        w_src_arg=w_src,
        h_dst_arg=h_dst,
        w_dst_arg=w_dst,
        is_rgb_aot=True,
    )
    module.add_graph("bicubic_resize_f32_3d", g_resize_3d.compile())

    # 3. Graph: Bicubic Sampling (Grayscale / 2D)
    g_sample_2d = ti.graph.GraphBuilder()
    src_s2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
    coords_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "coords", ti.f32, ndim=2)
    results_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "results", ti.f32, ndim=1)

    g_sample_2d.dispatch(
        bicubic._bicubic_sample_kernel_2d,
        src_s2d,
        coords_2d,
        results_2d,
        n_samples,
        h_src,
        w_src,
    )
    module.add_graph("bicubic_sample_f32_2d", g_sample_2d.compile())

    # 4. Graph: Bicubic Sampling (RGB / Vector3)
    g_sample_3d = ti.graph.GraphBuilder()
    src_s3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    coords_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "coords", ti.f32, ndim=2)
    results_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "results", ti.f32, ndim=2)

    g_sample_3d.dispatch(
        bicubic._bicubic_sample_kernel_vec3,
        src_s3d,
        coords_3d,
        results_3d,
        n_samples,
        h_src,
        w_src,
    )
    module.add_graph("bicubic_sample_f32_3d", g_sample_3d.compile())

    offset_y = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_y", ti.i32)
    offset_x = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_x", ti.i32)
    g_tile_2d = ti.graph.GraphBuilder()
    g_tile_2d.dispatch(bicubic._bicubic_resize_offset_kernel_2d, src_2d, dst_2d, h_src, w_src, h_dst, w_dst, offset_y, offset_x)
    module.add_graph("bicubic_resize_offset_f32_2d", g_tile_2d.compile())
    g_tile_3d = ti.graph.GraphBuilder()
    g_tile_3d.dispatch(bicubic._bicubic_resize_offset_kernel_vec3, src_3d, dst_3d, h_src, w_src, h_dst, w_dst, offset_y, offset_x)
    module.add_graph("bicubic_resize_offset_f32_3d", g_tile_3d.compile())

    # 4. Separable two-pass resize: 4 taps per pass instead of 16 per pixel.
    #    Pass 1 writes an (h_src x w_dst) temporary, pass 2 the (h_dst x w_dst)
    #    output. Both graphs are additive: the single-pass graphs above stay, so
    #    an older caller keeps working and the ratio can be measured directly.
    tmp_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tmp", ti.f32, ndim=3)
    g_sep_h_3d = ti.graph.GraphBuilder()
    g_sep_h_3d.dispatch(
        bicubic._bicubic_resize_h_kernel_vec3, src_3d, tmp_3d, h_src, w_src, w_dst
    )
    module.add_graph("bicubic_resize_h_f32_3d", g_sep_h_3d.compile())

    g_sep_v_3d = ti.graph.GraphBuilder()
    g_sep_v_3d.dispatch(
        bicubic._bicubic_resize_v_kernel_vec3, tmp_3d, dst_3d, h_src, h_dst, w_dst
    )
    module.add_graph("bicubic_resize_v_f32_3d", g_sep_v_3d.compile())

    tmp_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tmp", ti.f32, ndim=2)
    g_sep_h_2d = ti.graph.GraphBuilder()
    g_sep_h_2d.dispatch(
        bicubic._bicubic_resize_h_kernel_2d, src_2d, tmp_2d, h_src, w_src, w_dst
    )
    module.add_graph("bicubic_resize_h_f32_2d", g_sep_h_2d.compile())

    g_sep_v_2d = ti.graph.GraphBuilder()
    g_sep_v_2d.dispatch(
        bicubic._bicubic_resize_v_kernel_2d, tmp_2d, dst_2d, h_src, h_dst, w_dst
    )
    module.add_graph("bicubic_resize_v_f32_2d", g_sep_v_2d.compile())

    # 6. Fused single-pass resize. For downscales the separable form still
    #    pays a full (h_src x w_dst) temporary even though only (h_dst x w_dst)
    #    pixels survive. The fused form reads the 16 taps once per output
    #    pixel; the separable graphs stay registered as the fallback.
    g_fused_3d = ti.graph.GraphBuilder()
    g_fused_3d.dispatch(bicubic._bicubic_fused_vec3, src_3d, dst_3d, h_src, w_src, h_dst, w_dst)
    module.add_graph("bicubic_resize_fused_f32_3d", g_fused_3d.compile())

    g_fused_2d = ti.graph.GraphBuilder()
    g_fused_2d.dispatch(bicubic._bicubic_fused_2d, src_2d, dst_2d, h_src, w_src, h_dst, w_dst)
    module.add_graph("bicubic_resize_fused_f32_2d", g_fused_2d.compile())

    # Archive the module
    archive_module(module, save_path)
    print(f"Successfully compiled and archived to: {save_path}")
    ti.reset()


if __name__ == "__main__":
    raw_arch = os.environ.get("PIXEL_REFINE_AOT_ARCH", "cpu").strip().lower() or "cpu"
    arch_obj = getattr(ti, raw_arch, None)
    if arch_obj is None:
        raise SystemExit(f"backend {raw_arch!r} is not exposed by this taichi build")
    # Match the lanczos4 layout: the module loader resolves
    # aot_tcm/<backend>_x86_64_windows/<family>_<backend>_x86_64_windows.tcm.
    platform_dir = f"{raw_arch}_x86_64_windows"
    target = os.path.abspath(
        os.path.join(file_dir, "../aot_tcm", platform_dir, f"bicubic_{raw_arch}_x86_64_windows.tcm")
    )
    os.makedirs(os.path.dirname(target), exist_ok=True)
    compile_bicubic_aot(arch=arch_obj, save_path=target)
