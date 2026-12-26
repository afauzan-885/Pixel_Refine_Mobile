import os
os.environ["AOT_MODE"] = "0"
# Compiling must not pay for the package's eager image-processing import (each is ~160 s);
# the package supports a lazy path that keeps one-submodule compiles fast.
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")

import taichi as ti
import os
import sys
import importlib

file_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aot_py"))
project_root = os.path.abspath(os.path.join(file_dir, "../../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import taichi_vision.taichi_algorithm.common as _common
importlib.reload(_common)
gaussian_mod = importlib.import_module("taichi_vision.taichi_algorithm.smoothing.gaussian")
importlib.reload(gaussian_mod)

try:
    from taichi_vision.taichi_algorithm.aot_py.aot_artifact import normalize_tcm
except ImportError:  # Direct script execution.
    from aot_artifact import normalize_tcm

def compile_gaussian_tcm(arch=None, save_path=None):
    if arch is None:
        arch_str = (
            os.environ.get("PIXEL_REFINE_AOT_ARCH")
            or os.environ.get("TARGET_BACKEND")
            or os.environ.get("AOT_ARCH")
            or "vulkan"
        ).lower()
        arch = ti.vulkan
        if arch_str == "cuda": arch = ti.cuda
        elif arch_str == "cpu": arch = ti.cpu  # `ti.x64` tidak ada di frontend Rust; setara CPU.
        elif arch_str == "opengl": arch = ti.opengl
        elif arch_str == "gles": arch = getattr(ti, "gles", None) or ti.vulkan
        elif arch_str == "directx":
            arch = getattr(ti, "directx", None)
            if arch is None:
                raise RuntimeError("this Taichi build has no ti.directx; cannot target DirectX")
    
    print(f"\n>>> Compiling GAUSSIAN BLUR AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)
    
    if save_path is None:
        save_dir = os.environ.get(
            "PIXEL_REFINE_AOT_TCM_ROOT",
            os.path.join(file_dir, "../aot_tcm"),
        )
        os.makedirs(save_dir, exist_ok=True)
        suffix = "vulkan"
        if arch == ti.cuda: suffix = "cuda"
        elif arch == ti.cpu: suffix = "cpu"  # `ti.x64` tidak ada di frontend Rust.
        elif arch == ti.opengl: suffix = "opengl"
        elif arch == getattr(ti, "gles", object()): suffix = "gles"
        elif arch == getattr(ti, "directx", object()): suffix = "directx"
        save_path = os.path.join(save_dir, f"gaussian_{suffix}.tcm")

    # Gaussian kernels and weights are f32/i32. Do not advertise Float64:
    # doing so needlessly excludes Vulkan devices lacking shaderFloat64.
    module = ti.aot.Module(arch)

    h_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", ti.i32)
    w_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", ti.i32)
    radius_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "radius", ti.i32)
    weights_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weights", ti.f32, ndim=1)

    # 3-Channel f32 (3D Scalar)
    src_3d_f32 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=3)
    dst_3d_f32 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=3)
    
    g_x_3ch_f32 = ti.graph.GraphBuilder()
    g_x_3ch_f32.dispatch(gaussian_mod._gaussian_blur_x_3ch_f32_kernel, src_3d_f32, dst_3d_f32, h_arg, w_arg, weights_arg, radius_arg)
    module.add_graph("gaussian_blur_x_3ch_f32", g_x_3ch_f32.compile())

    g_y_3ch_f32 = ti.graph.GraphBuilder()
    g_y_3ch_f32.dispatch(gaussian_mod._gaussian_blur_y_3ch_f32_kernel, src_3d_f32, dst_3d_f32, h_arg, w_arg, weights_arg, radius_arg)
    module.add_graph("gaussian_blur_y_3ch_f32", g_y_3ch_f32.compile())

    # 1-Channel f32 (2D Scalar)
    src_2d_f32 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=2)
    dst_2d_f32 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2)
    
    g_x_1ch_f32 = ti.graph.GraphBuilder()
    g_x_1ch_f32.dispatch(gaussian_mod._gaussian_blur_x_1ch_f32_kernel, src_2d_f32, dst_2d_f32, h_arg, w_arg, weights_arg, radius_arg)
    module.add_graph("gaussian_blur_x_1ch_f32", g_x_1ch_f32.compile())

    g_y_1ch_f32 = ti.graph.GraphBuilder()
    g_y_1ch_f32.dispatch(gaussian_mod._gaussian_blur_y_1ch_f32_kernel, src_2d_f32, dst_2d_f32, h_arg, w_arg, weights_arg, radius_arg)
    module.add_graph("gaussian_blur_y_1ch_f32", g_y_1ch_f32.compile())
    
    # --- VECTOR 3D GRAPHS (New Standard) ---
    src_vec3 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.types.vector(3, ti.f32), ndim=2)
    dst_vec3 = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.types.vector(3, ti.f32), ndim=2)
    
    g_x_vec3_f32 = ti.graph.GraphBuilder()
    g_x_vec3_f32.dispatch(gaussian_mod._gaussian_blur_x_vec3_f32_kernel, src_vec3, dst_vec3, h_arg, w_arg, weights_arg, radius_arg)
    module.add_graph("gaussian_blur_x_vec3_f32", g_x_vec3_f32.compile())
    
    g_y_vec3_f32 = ti.graph.GraphBuilder()
    g_y_vec3_f32.dispatch(gaussian_mod._gaussian_blur_y_vec3_f32_kernel, src_vec3, dst_vec3, h_arg, w_arg, weights_arg, radius_arg)
    module.add_graph("gaussian_blur_y_vec3_f32", g_y_vec3_f32.compile())

    # Fused strip graph TIDAK masuk .tcm: kernel strip cepat di JIT (44ms vs
    # 538ms interleaved) tetapi lambat di AOT Rust CPU bridge (379ms vs 84ms
    # 2-graph). AOT memakai 2-graph path; strip kernel tetap di gaussian.py
    # untuk jalur JIT.

    # i32 gaussian graphs tidak dipakai runtime (tidak ada di aot_api / desktop);
    # tidak dimasukkan ke .tcm untuk memangkas biaya archive.
    # Kernel i32 tetap ada di gaussian.py untuk jalur JIT.

    module.archive(save_path)
    normalize_tcm(save_path)
    print(f"Successfully compiled and archived to: {save_path}")

if __name__ == "__main__":
    compile_gaussian_tcm()
