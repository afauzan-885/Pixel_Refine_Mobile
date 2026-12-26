"""
Compile Spatial Fusion Weight Map TCM for all backends.
=======================================================
Graphs compiled:
  - deno_spatial_weight_raw
  - deno_spatial_weight_refine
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

weight_mod = importlib.import_module(
    "taichi_vision.taichi_algorithm.spatial_fusion.spatial_weight_engine"
)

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


def compile_spatial_weight(arch, save_path: Path):
    print(f"\n>>> Compiling Spatial Fusion Weight AOT for: {arch} -> {save_path}")
    ti.init(arch=arch, offline_cache=False)
    module = ti.aot.Module(arch)

    ref_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ref_img", ti.f32, ndim=2)
    curr_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "curr_img", ti.f32, ndim=2)
    w_raw_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_raw", ti.f32, ndim=2)
    w_out_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_out", ti.f32, ndim=2)

    h_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", ti.i32)
    w_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w", ti.i32)
    r_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "patch_radius", ti.i32)
    sigma_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "noise_sigma", ti.f32)
    deadzone_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "noise_deadzone", ti.f32)
    scale_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "motion_scale", ti.f32)
    cutoff_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "ghost_cutoff", ti.f32)
    refine_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "refine_strength", ti.f32)

    g_raw = ti.graph.GraphBuilder()
    g_raw.dispatch(
        weight_mod.spatial_weight_raw_kernel,
        ref_arg,
        curr_arg,
        w_raw_arg,
        h_arg,
        w_arg,
        r_arg,
        sigma_arg,
        deadzone_arg,
        scale_arg,
        cutoff_arg,
    )
    module.add_graph("deno_spatial_weight_raw", g_raw.compile())
    print("  [OK] deno_spatial_weight_raw")

    g_ref = ti.graph.GraphBuilder()
    g_ref.dispatch(
        weight_mod.spatial_weight_refine_kernel,
        w_raw_arg,
        w_out_arg,
        h_arg,
        w_arg,
        cutoff_arg,
        refine_arg,
    )
    module.add_graph("deno_spatial_weight_refine", g_ref.compile())
    print("  [OK] deno_spatial_weight_refine")

    module.archive(str(save_path))
    print(f"  [OK] Saved TCM: {save_path}")
    ti.reset()


def main():
    arch_str = (
        os.environ.get("PIXEL_REFINE_AOT_ARCH")
        or os.environ.get("TARGET_BACKEND")
        or "all"
    ).lower()

    all_archs = [
        (ti.vulkan, "vulkan"),
        (ti.cuda, "cuda"),
        (ti.cpu, "cpu"),
        # [DISABLED non-stable backend] (ti.opengl, "opengl"),
        # [DISABLED non-stable backend] (getattr(ti, "directx", None), "directx"),
    ]
    if arch_str == "all":
        archs = [(a, s) for a, s in all_archs if a is not None]
    else:
        archs = [(a, s) for a, s in all_archs if a is not None and s == arch_str]

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for arch, suffix in archs:
        target_id = _target_id_for_suffix(suffix)
        out_path = ASSETS_DIR / f"spatial_weight_{target_id}.tcm"
        try:
            compile_spatial_weight(arch, out_path)
            target_dir = ASSETS_DIR / target_id
            if target_dir.is_dir():
                dst = target_dir / f"spatial_weight_{target_id}.tcm"
                shutil.copy2(out_path, dst)
                print(f"  [OK] Copied TCM: {dst}")
            bundle_dir = project_root / "test_algorithm" / "aot_targets" / "bundles" / target_id / "tcm"
            if bundle_dir.is_dir():
                dst_b = bundle_dir / f"spatial_weight_{target_id}.tcm"
                shutil.copy2(out_path, dst_b)
                print(f"  [OK] Copied TCM: {dst_b}")
            ok += 1
        except Exception as exc:
            print(f"  [FAIL] {suffix}: {exc}")
    print(f"\nCompleted: {ok}/{len(archs)} backends compiled successfully.")


if __name__ == "__main__":
    main()
