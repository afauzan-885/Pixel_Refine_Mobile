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

# Set AOT Mode globally before importing taichi_worker or related scripts

from taichi_vision.taichi_algorithm.pyramid import pyramid

try:
    from taichi_vision.taichi_algorithm.aot_py.aot_artifact import archive_module
except ImportError:
    from aot_artifact import archive_module

def compile_pyramid_aot(arch=ti.vulkan, save_path="pyramid_vulkan.tcm"):
    print(f"\n>>> Compiling PYRAMID AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)

    module = ti.aot.Module(arch)

    # 1. Graph: Downsample 2x (Grayscale / Flow / Any 2D)
    # Note: pyramid._downsample_2x_kernel takes 2D f32 arrays
    g_down = ti.graph.GraphBuilder()
    src_d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
    dst_d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
    
    g_down.dispatch(pyramid._downsample_2x_kernel, src_d, dst_d)
    module.add_graph("downsample_2x_f32", g_down.compile())

    # 1.1 Graph: Separable 2x downsample (5+5 Gaussian, decimate x2).
    # Two passes through a full-height intermediate at half width: same
    # REFLECT_101 border and same binomial weights as the fused 25-tap kernel,
    # so the output matches it within float32 epsilon while reading 10 taps
    # instead of 25.
    tmp_d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tmp", ti.f32, ndim=2)
    g_down_sep = ti.graph.GraphBuilder()
    g_down_sep.dispatch(pyramid._downsample_2x_h_kernel, src_d, tmp_d)
    g_down_sep.dispatch(pyramid._downsample_2x_v_kernel, tmp_d, dst_d)
    module.add_graph("downsample_2x_sep_f32", g_down_sep.compile())

    # 1.5 Graph: Downsample 2x 3-Channel
    g_down_3ch = ti.graph.GraphBuilder()
    src_3ch = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    dst_3ch = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)
    g_down_3ch.dispatch(pyramid._downsample_2x_kernel_3ch, src_3ch, dst_3ch)
    module.add_graph("downsample_2x_3ch_f32", g_down_3ch.compile())

    tmp_3ch = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "tmp", ti.f32, ndim=3)
    g_down_sep_3ch = ti.graph.GraphBuilder()
    g_down_sep_3ch.dispatch(pyramid._downsample_2x_h_kernel_3ch, src_3ch, tmp_3ch)
    g_down_sep_3ch.dispatch(pyramid._downsample_2x_v_kernel_3ch, tmp_3ch, dst_3ch)
    module.add_graph("downsample_2x_sep_3ch_f32", g_down_sep_3ch.compile())

    offset_y = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_y", ti.i32)
    offset_x = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_x", ti.i32)
    g_down_offset = ti.graph.GraphBuilder()
    g_down_offset.dispatch(pyramid._downsample_2x_offset_kernel, src_d, dst_d, offset_y, offset_x)
    module.add_graph("downsample_2x_offset_f32", g_down_offset.compile())
    g_down_offset_3ch = ti.graph.GraphBuilder()
    g_down_offset_3ch.dispatch(pyramid._downsample_2x_offset_kernel_3ch, src_3ch, dst_3ch, offset_y, offset_x)
    module.add_graph("downsample_2x_offset_3ch_f32", g_down_offset_3ch.compile())

    # 2. Graph: Upsample Flow (3D array, HxWx2 usually but declared as 3D)
    g_up = ti.graph.GraphBuilder()
    src_u = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    dst_u = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)
    scale = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.f32)
    
    g_up.dispatch(pyramid._upsample_flow_kernel, src_u, dst_u, scale)
    module.add_graph("upsample_flow_f32", g_up.compile())

    # Archive
    archive_module(module, save_path)
    print(f"Successfully compiled and archived to: {save_path}")
    ti.reset()

if __name__ == "__main__":
    script_dir = file_dir
    assets_dir = os.path.join(script_dir, "../aot_tcm")
    os.makedirs(assets_dir, exist_ok=True)

    # Artifacts land in a target-qualified directory so the runtime loader can
    # resolve them; writing to the aot_tcm root produced files nothing loaded.
    target_ids = {
        "vulkan": "vulkan_x86_64_windows",
        "cuda": "cuda_x86_64_windows_nvidia",
        # [DISABLED non-stable backend] "opengl": "opengl_x86_64_windows",
        "cpu": "cpu_x86_64_windows",
        # [DISABLED non-stable backend] "directx": "directx_x86_64_windows",
    }
    target_override = os.environ.get("PIXEL_REFINE_TARGET_VARIANT", "").strip()

    archs = [
        (ti.vulkan, "vulkan"),
        # [DISABLED non-stable backend] (getattr(ti, "directx", None), "directx"),
        (ti.cuda, "cuda"),
        # [DISABLED non-stable backend] (ti.opengl, "opengl"),
        (ti.cpu, "cpu"),
    ]
    _req = os.environ.get("PIXEL_REFINE_AOT_ARCH", "").strip().lower()
    if _req:
        archs = [(a, s) for a, s in archs if s == _req]

    for arch, suffix in archs:
        if arch is None:
            continue
        target_id = target_override or target_ids[suffix]
        target_dir = os.path.join(assets_dir, target_id)
        os.makedirs(target_dir, exist_ok=True)
        save_path = os.path.abspath(
            os.path.join(target_dir, f"pyramid_{target_id}.tcm")
        )
        try:
            compile_pyramid_aot(arch=arch, save_path=save_path)
        except Exception as e:
            print(f"Skipping {suffix} due to error: {e}")
