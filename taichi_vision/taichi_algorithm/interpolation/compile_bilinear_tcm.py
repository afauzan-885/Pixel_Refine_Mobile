import os
os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")

import taichi as ti
import os
import sys

# Setup path to find taichi_algorithm
file_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aot_py"))
project_root = os.path.abspath(os.path.join(file_dir, "../../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from taichi_vision.taichi_algorithm.aot_py.aot_artifact import archive_module
except ImportError:
    from aot_artifact import archive_module

# Set AOT Mode for the algorithm imports

import taichi_vision.taichi_algorithm.interpolation.bilinear_interpolation as bilinear

def compile_bilinear_tcm(arch=ti.vulkan, save_path="bilinear_vulkan.tcm"):
    print(f"\n>>> Compiling Bilinear AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)

    module = ti.aot.Module(arch)

    # 1. Bilinear Resize 2D (Grayscale)
    g_resize_2d = ti.graph.GraphBuilder()
    src_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
    dst_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
    h_src = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_src", ti.i32)
    w_src = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_src", ti.i32)
    h_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_dst", ti.i32)
    w_dst = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_dst", ti.i32)
    
    g_resize_2d.dispatch(bilinear._bilinear_resize_kernel, src_2d, dst_2d, h_src, w_src, h_dst, w_dst)
    module.add_graph("bilinear_resize_f32_2d", g_resize_2d.compile())

    # 2. Bilinear Resize 3D (Color / Vector3)
    g_resize_3d = ti.graph.GraphBuilder()
    src_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    dst_3d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)
    
    g_resize_3d.dispatch(bilinear._bilinear_resize_kernel_vec3, src_3d, dst_3d, h_src, w_src, h_dst, w_dst)
    module.add_graph("bilinear_resize_f32_3d", g_resize_3d.compile())

    offset_y = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_y", ti.i32)
    offset_x = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "offset_x", ti.i32)
    g_tile_2d = ti.graph.GraphBuilder()
    g_tile_2d.dispatch(bilinear._bilinear_resize_offset_kernel, src_2d, dst_2d, h_src, w_src, h_dst, w_dst, offset_y, offset_x)
    module.add_graph("bilinear_resize_offset_f32_2d", g_tile_2d.compile())
    g_tile_3d = ti.graph.GraphBuilder()
    g_tile_3d.dispatch(bilinear._bilinear_resize_offset_kernel_vec3, src_3d, dst_3d, h_src, w_src, h_dst, w_dst, offset_y, offset_x)
    module.add_graph("bilinear_resize_offset_f32_3d", g_tile_3d.compile())

    # Bounded batch of offset tiles.  The source remains resident once while
    # one dispatch evaluates all output slots in the batch.
    offsets = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "offsets", ti.i32, ndim=2)
    dst_batch_2d = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)
    g_batch_2d = ti.graph.GraphBuilder()
    g_batch_2d.dispatch(
        bilinear._bilinear_resize_batch_offset_kernel,
        src_2d,
        dst_batch_2d,
        offsets,
        h_src,
        w_src,
        h_dst,
        w_dst,
    )
    module.add_graph("bilinear_resize_batch_offset_f32_2d", g_batch_2d.compile())

    dst_batch_3d = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY,
        "dst",
        ti.f32,
        ndim=4,
    )
    g_batch_3d = ti.graph.GraphBuilder()
    g_batch_3d.dispatch(
        bilinear._bilinear_resize_batch_offset_kernel_vec3,
        src_3d,
        dst_batch_3d,
        offsets,
        h_src,
        w_src,
        h_dst,
        w_dst,
    )
    module.add_graph("bilinear_resize_batch_offset_f32_3d", g_batch_3d.compile())

    # 4. Table-driven full-frame resize: the per-output-index scale, floor and
    #    border clamp are resolved once on the host, so the kernel is pure
    #    gather + multiply-add. The graphs above stay for older callers.
    y0t = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y0", ti.i32, ndim=1)
    y1t = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y1", ti.i32, ndim=1)
    wyt = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "wy", ti.f32, ndim=1)
    x0t = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x0", ti.i32, ndim=1)
    x1t = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x1", ti.i32, ndim=1)
    wxt = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "wx", ti.f32, ndim=1)

    g_tables_2d = ti.graph.GraphBuilder()
    g_tables_2d.dispatch(
        bilinear._bilinear_resize_tables_kernel_2d,
        src_2d, dst_2d, y0t, y1t, wyt, x0t, x1t, wxt,
    )
    module.add_graph("bilinear_resize_tables_f32_2d", g_tables_2d.compile())

    g_tables_3d = ti.graph.GraphBuilder()
    g_tables_3d.dispatch(
        bilinear._bilinear_resize_tables_kernel_3d,
        src_3d, dst_3d, y0t, y1t, wyt, x0t, x1t, wxt,
    )
    module.add_graph("bilinear_resize_tables_f32_3d", g_tables_3d.compile())

    # Archive the module
    archive_module(module, save_path)
    print(f"Successfully compiled and archived to: {save_path}")
    ti.reset()

if __name__ == "__main__":
    script_dir = file_dir
    assets_dir = os.path.join(script_dir, "../aot_tcm")
    os.makedirs(assets_dir, exist_ok=True)
    
    archs = [
        (ti.vulkan, "vulkan"),
        (ti.cuda, "cuda"),
        (ti.cpu, "cpu"),
        # [DISABLED non-stable backend] (getattr(ti, "directx", None), "directx"),
    ]
    _req = os.environ.get("PIXEL_REFINE_AOT_ARCH", "").strip().lower()
    archs = [(a, s) for a, s in archs if a is not None]
    if _req:
        archs = [(a, s) for a, s in archs if s == _req]

    
    for arch, suffix in archs:
        save_path = os.path.abspath(os.path.join(assets_dir, f"bilinear_{suffix}.tcm"))
        try:
            compile_bilinear_tcm(arch=arch, save_path=save_path)
        except Exception as e:
            print(f"Skipping {suffix} due to error: {e}")
