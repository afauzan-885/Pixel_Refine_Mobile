"""Compile Splash SR AOT TCM for all 5 backends.

Graphs compiled:
  - splash_sr_structure_tensor
  - splash_sr_density
  - splash_sr_bayer_accum
  - splash_sr_bayer_finalize
  - splash_sr_rgb_accum
  - splash_sr_rgb_finalize
"""

import os

os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")
os.environ.setdefault("PIXEL_REFINE_AOT_COMPILE_ONLY", "1")

import importlib
import shutil
import sys
from pathlib import Path

import taichi as ti

file_dir = Path(__file__).resolve().parent
project_root = file_dir.parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

sr_mod = importlib.import_module("taichi_vision.taichi_algorithm.splash_sr.splash_sr_engine")

ASSETS_DIR = project_root / "taichi_vision" / "taichi_algorithm" / "aot_tcm"


def _target_id_for_suffix(suffix: str) -> str:
    defaults = {
        "cpu": "cpu_x86_64_windows" if os.name == "nt" else "cpu_x86_64_linux",
        "cuda": "cuda_x86_64_windows_nvidia" if os.name == "nt" else "cuda_arm64_linux_nvidia",
        "vulkan": "vulkan_x86_64_windows" if os.name == "nt" else "vulkan_x86_64_linux",
        # [DISABLED non-stable backend] "opengl": "opengl_x86_64_windows" if os.name == "nt" else "opengl_x86_64_linux",
        # [DISABLED non-stable backend] "directx": "directx_x86_64_windows",
    }
    return defaults.get(suffix, f"{suffix}_x86_64_windows")


def compile_splash_sr(arch, save_path: Path):
    print(f"\n>>> Compiling Splash SR AOT for: {arch} -> {save_path}")
    ti.init(arch=arch, offline_cache=False)
    module = ti.aot.Module(arch)

    # Shared ndarray args
    luma_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "luma", ti.f32, ndim=2)
    st_out_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "st_out", ti.f32, ndim=3)
    st_ref_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "st_ref", ti.f32, ndim=3)
    raw_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "raw_frame", ti.f32, ndim=2)
    g_local_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "g_local", ti.f32, ndim=2)
    rgb_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "rgb_frame", ti.f32, ndim=3)
    ref_rgb_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ref_rgb", ti.f32, ndim=3)
    fx_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flow_x", ti.f32, ndim=2)
    fy_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flow_y", ti.f32, ndim=2)
    wm_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map", ti.f32, ndim=2)
    dens_acc_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "density_acc", ti.f32, ndim=3)
    dens_map_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "density_map", ti.f32, ndim=3)
    col_acc_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "color_acc", ti.f32, ndim=3)
    w_acc_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_acc", ti.f32, ndim=3)
    hr_out_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "hr_out", ti.f32, ndim=3)

    # Scalar args
    h_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", ti.i32)
    w_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", ti.i32)
    lr_h_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "lr_h", ti.i32)
    lr_w_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "lr_w", ti.i32)
    hr_h_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "hr_h", ti.i32)
    hr_w_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "hr_w", ti.i32)
    scale_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.i32)
    c00_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa00", ti.i32)
    c01_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa01", ti.i32)
    c10_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa10", ti.i32)
    c11_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "cfa11", ti.i32)
    kd_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "k_detail", ti.f32)
    kf_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "k_flat", ti.f32)
    kst_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "k_stretch", ti.f32)
    ksh_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "k_shrink", ti.f32)
    sig_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "noise_sigma", ti.f32)
    tg_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "tighten_gamma", ti.f32)
    tm_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "tighten_min", ti.f32)
    kpm_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "kp_min", ti.f32)

    g_st = ti.graph.GraphBuilder()
    g_st.dispatch(
        sr_mod.splash_sr_structure_tensor_kernel,
        luma_arg, st_out_arg, h_arg, w_arg, kd_arg, kf_arg, kst_arg, ksh_arg, sig_arg,
    )
    module.add_graph("splash_sr_structure_tensor", g_st.compile())
    print("  [OK] splash_sr_structure_tensor")

    g_dens = ti.graph.GraphBuilder()
    g_dens.dispatch(
        sr_mod.splash_sr_density_kernel,
        fx_arg, fy_arg, wm_arg, dens_acc_arg,
        lr_h_arg, lr_w_arg, hr_h_arg, hr_w_arg, scale_arg,
        c00_arg, c01_arg, c10_arg, c11_arg,
    )
    module.add_graph("splash_sr_density", g_dens.compile())
    print("  [OK] splash_sr_density")

    g_ba = ti.graph.GraphBuilder()
    g_ba.dispatch(
        sr_mod.splash_sr_bayer_accum_kernel,
        raw_arg, g_local_arg, fx_arg, fy_arg, wm_arg, st_ref_arg, dens_map_arg,
        col_acc_arg, w_acc_arg,
        lr_h_arg, lr_w_arg, hr_h_arg, hr_w_arg, scale_arg,
        c00_arg, c01_arg, c10_arg, c11_arg,
        tg_arg, tm_arg, kpm_arg,
    )
    module.add_graph("splash_sr_bayer_accum", g_ba.compile())
    print("  [OK] splash_sr_bayer_accum")

    g_bf = ti.graph.GraphBuilder()
    g_bf.dispatch(
        sr_mod.splash_sr_bayer_finalize_kernel,
        col_acc_arg, w_acc_arg, ref_rgb_arg, hr_out_arg,
        lr_h_arg, lr_w_arg, hr_h_arg, hr_w_arg, scale_arg,
    )
    module.add_graph("splash_sr_bayer_finalize", g_bf.compile())
    print("  [OK] splash_sr_bayer_finalize")

    g_ra = ti.graph.GraphBuilder()
    g_ra.dispatch(
        sr_mod.splash_sr_rgb_accum_kernel,
        rgb_arg, fx_arg, fy_arg, wm_arg, st_ref_arg, dens_map_arg,
        col_acc_arg, w_acc_arg,
        lr_h_arg, lr_w_arg, hr_h_arg, hr_w_arg, scale_arg,
        tg_arg, tm_arg, kpm_arg,
    )
    module.add_graph("splash_sr_rgb_accum", g_ra.compile())
    print("  [OK] splash_sr_rgb_accum")

    g_rf = ti.graph.GraphBuilder()
    g_rf.dispatch(
        sr_mod.splash_sr_rgb_finalize_kernel,
        col_acc_arg, w_acc_arg, ref_rgb_arg, hr_out_arg,
        lr_h_arg, lr_w_arg, hr_h_arg, hr_w_arg, scale_arg,
    )
    module.add_graph("splash_sr_rgb_finalize", g_rf.compile())
    print("  [OK] splash_sr_rgb_finalize")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    module.archive(str(save_path))
    print(f"  [SAVED] {save_path} ({save_path.stat().st_size / 1024:.1f} KB)")
    ti.reset()


def main():
    targets = [
        (ti.vulkan, "vulkan"),
        (ti.cuda, "cuda"),
        (ti.cpu, "cpu"),
        # [DISABLED non-stable backend] (ti.opengl, "opengl"),
        # [DISABLED non-stable backend] (getattr(ti, "directx", None), "directx"),
    ]
    targets = [(a, s) for a, s in targets if a is not None]
    if len(sys.argv) > 1:
        wanted = {arg.strip().lower() for arg in sys.argv[1:]}
        targets = [(a, s) for a, s in targets if s in wanted]

    ok_list = []
    fail_list = []
    for arch, suffix in targets:
        target_id = _target_id_for_suffix(suffix)
        out_dir = ASSETS_DIR / target_id
        tcm_name = f"splash_sr_{target_id}.tcm"
        out_path = out_dir / tcm_name
        try:
            compile_splash_sr(arch, out_path)
            shutil.copy2(out_path, ASSETS_DIR / tcm_name)
            for bundle_tcm_dir in (
                project_root / "taichi_vision" / "taichi_algorithm" / "bundles" / target_id / "tcm",
                project_root / "test_algorithm" / "aot_targets" / "bundles" / target_id / "tcm",
            ):
                if bundle_tcm_dir.parent.exists():
                    bundle_tcm_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(out_path, bundle_tcm_dir / tcm_name)
            ok_list.append(suffix)
        except Exception as exc:
            print(f"  [FAIL] {suffix}: {exc}")
            fail_list.append((suffix, str(exc)))

    print(f"\n=== Splash SR AOT Compile Summary: {len(ok_list)} OK ({ok_list}), {len(fail_list)} FAIL ===")
    for s, err in fail_list:
        print(f"  FAIL {s}: {err}")


if __name__ == "__main__":
    main()
