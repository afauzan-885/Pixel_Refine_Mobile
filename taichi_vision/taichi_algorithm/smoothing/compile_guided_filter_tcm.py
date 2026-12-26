"""Compile the guided_filter element-wise graphs (1-channel, the app's usage path).

Graph names follow `aot_api.guided_filter_aot`: gf_mul_f32, gf_var_portable_f32,
gf_cov_portable_f32, gf_var_cov_f32, gf_a_portable_f32, gf_b_portable_f32,
gf_ab_f32, gf_output_f32.
"""

import os
import sys

os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")

import taichi as ti
import importlib

file_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(file_dir, "../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from taichi_vision.taichi_algorithm.aot_py.aot_artifact import archive_module
except ImportError:  # Direct invocation; the driver supplies the `aot_artifact` stub.
    from aot_artifact import archive_module

gf = importlib.import_module("taichi_vision.taichi_algorithm.smoothing.guided_filter")


def compile_guided_filter_aot(arch=ti.vulkan, save_path="guided_filter_vulkan.tcm"):
    ti.init(arch=arch, offline_cache=False)
    module = ti.aot.Module(arch)

    f32 = ti.f32
    i32 = ti.i32

    def dims():
        return (
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", i32),
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", i32),
        )

    def arr(name, ndim=2):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, f32, ndim=ndim)

    def scalar(name):
        return ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, f32)

    def build(name, kernel, args):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(kernel, *args)
        module.add_graph(name, builder.compile())

    h_arg, w_arg = dims()

    a_arg, b_arg, dst_arg = arr("a"), arr("b"), arr("dst")
    g = ti.graph.GraphBuilder()
    g.dispatch(gf._gf_mul_kernel, a_arg, b_arg, dst_arg, h_arg, w_arg)
    module.add_graph("gf_mul_f32", g.compile())

    mean_i, mean_ii, var_i = arr("mean_I"), arr("mean_II"), arr("var_I")
    g = ti.graph.GraphBuilder()
    g.dispatch(gf._gf_compute_var_kernel, mean_i, mean_ii, var_i, h_arg, w_arg)
    module.add_graph("gf_var_portable_f32", g.compile())

    mean_p, mean_ip, cov_ip = arr("mean_p"), arr("mean_Ip"), arr("cov_Ip")
    g = ti.graph.GraphBuilder()
    g.dispatch(gf._gf_compute_cov_kernel, mean_i, mean_p, mean_ip, cov_ip, h_arg, w_arg)
    module.add_graph("gf_cov_portable_f32", g.compile())

    g = ti.graph.GraphBuilder()
    g.dispatch(
        gf._gf_compute_var_cov_kernel,
        mean_i, mean_p, mean_ii, mean_ip, var_i, cov_ip, h_arg, w_arg,
    )
    module.add_graph("gf_var_cov_f32", g.compile())

    a_out, b_out = arr("a"), arr("b")
    epsilon_arg = scalar("epsilon")
    g = ti.graph.GraphBuilder()
    g.dispatch(gf._gf_compute_ab_kernel, var_i, cov_ip, mean_i, mean_p, a_out, b_out, epsilon_arg, h_arg, w_arg)
    module.add_graph("gf_ab_f32", g.compile())

    g = ti.graph.GraphBuilder()
    g.dispatch(gf._gf_compute_a_kernel, var_i, cov_ip, a_out, epsilon_arg, h_arg, w_arg)
    module.add_graph("gf_a_portable_f32", g.compile())

    g = ti.graph.GraphBuilder()
    g.dispatch(gf._gf_compute_b_kernel, mean_i, mean_p, a_out, b_out, h_arg, w_arg)
    module.add_graph("gf_b_portable_f32", g.compile())

    mean_a, mean_b, guide_arg = arr("mean_a"), arr("mean_b"), arr("I")
    dst_out = arr("dst")
    g = ti.graph.GraphBuilder()
    g.dispatch(gf._gf_output_kernel, mean_a, mean_b, guide_arg, dst_out, h_arg, w_arg)
    module.add_graph("gf_output_f32", g.compile())

    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        module.archive(save_path)
    return module


if __name__ == "__main__":
    backend = os.environ.get("PIXEL_REFINE_AOT_ARCH", "").strip().lower() or os.environ.get("AOT_ARCH", "cpu")
    arch = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "vulkan": ti.vulkan,
        # [DISABLED non-stable backend] "opengl": ti.opengl,
        # [DISABLED non-stable backend] "directx": getattr(ti, "directx", None),
    }.get(backend, ti.cpu)
    if backend == "directx":
        out_dir = os.path.abspath(os.path.join(file_dir, "../aot_tcm"))
        name = "guided_filter_directx.tcm"
    else:
        out_dir = os.path.abspath(os.path.join(file_dir, "../aot_tcm/cpu_x86_64_windows"))
        name = "guided_filter_cpu_x86_64_windows.tcm"
    os.makedirs(out_dir, exist_ok=True)
    compile_guided_filter_aot(arch=arch, save_path=os.path.join(out_dir, name))
    print("guided_filter .tcm terpasang")
