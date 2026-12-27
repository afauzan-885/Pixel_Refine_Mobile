"""Compile Deep Analysis Fusion AOT TCM for all 5 backends.

Graphs compiled:
  - deep_fusion_prepare_ref
  - deep_fusion_warp_flow_planes
  - deep_fusion_warp_homog_planes
  - deep_fusion_pair_diff2
  - deep_fusion_box_h
  - deep_fusion_box_v_accum
  - deep_fusion_flush_accum_cfa
  - deep_fusion_green_eq_calc
  - deep_fusion_green_eq_apply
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

df_mod = importlib.import_module(
    "taichi_vision.taichi_algorithm.deep_analisis_fusion.deep_analisis_fusion_engine"
)

ASSETS_DIR = project_root / "taichi_vision" / "taichi_algorithm" / "aot_tcm"


def _target_id_for_suffix(suffix: str) -> str:
    defaults = {
        "cpu": "cpu_x86_64_windows" if os.name == "nt" else "cpu_x86_64_linux",
        "cpuarm": "cpu_arm64_android",
        "cpu_arm64_android": "cpu_arm64_android",
        "cuda": "cuda_x86_64_windows_nvidia" if os.name == "nt" else "cuda_arm64_linux_nvidia",
        "vulkan": "vulkan_x86_64_windows" if os.name == "nt" else "vulkan_x86_64_linux",
        "vulkan_arm64_android": "vulkan_arm64_android",
        # [DISABLED non-stable backend] "opengl": "opengl_x86_64_windows" if os.name == "nt" else "opengl_x86_64_linux",
        # [DISABLED non-stable backend] "directx": "directx_x86_64_windows",
    }
    return defaults.get(suffix, f"{suffix}_x86_64_windows")


def compile_deep_analisis_fusion(arch, save_path):
    save_path = Path(save_path)
    print(f"\n>>> Compiling Deep Analysis Fusion AOT for: {arch} -> {save_path}")
    ti.init(arch=arch, offline_cache=False)
    module = ti.aot.Module(arch)

    # Ndarray args
    p0_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p0", ti.f32, ndim=2)
    p1_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p1", ti.f32, ndim=2)
    p2_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p2", ti.f32, ndim=2)
    p3_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p3", ti.f32, ndim=2)
    rp0_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "rp0", ti.f32, ndim=2)
    rp1_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "rp1", ti.f32, ndim=2)
    rp2_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "rp2", ti.f32, ndim=2)
    rp3_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "rp3", ti.f32, ndim=2)
    ap0_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ap0", ti.f32, ndim=2)
    ap1_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ap1", ti.f32, ndim=2)
    ap2_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ap2", ti.f32, ndim=2)
    ap3_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ap3", ti.f32, ndim=2)
    acc0_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "acc0", ti.f32, ndim=2)
    acc1_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "acc1", ti.f32, ndim=2)
    acc2_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "acc2", ti.f32, ndim=2)
    acc3_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "acc3", ti.f32, ndim=2)
    acc_w_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "acc_w", ti.f32, ndim=2)
    flow_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flow_work", ti.f32, ndim=3)
    w_work_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "weight_map_work", ti.f32, ndim=2)
    ref_luma_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ref_luma", ti.f32, ndim=2)
    ones_w_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ones_weight", ti.f32, ndim=2)
    sup_luma_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "sup_luma", ti.f32, ndim=2)
    plane_w_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "plane_weight", ti.f32, ndim=2)
    d2_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "d2_buf", ti.f32, ndim=2)
    mse_tmp_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "mse_tmp", ti.f32, ndim=2)
    sum_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "final_cfa_sum", ti.f32, ndim=2)
    w_acc_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "final_cfa_weight", ti.f32, ndim=2)
    mosaic_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "mosaic", ti.f32, ndim=2)
    corr_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "corr_buf", ti.f32, ndim=2)

    # Scalar args
    h_dst_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_dst", ti.i32)
    w_dst_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_dst", ti.i32)
    h_flow_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_flow", ti.i32)
    w_flow_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_flow", ti.i32)
    h_work_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_work", ti.i32)
    w_work_s_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_work", ti.i32)
    h_plane_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h_plane", ti.i32)
    w_plane_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "w_plane", ti.i32)
    scale_x_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale_x", ti.f32)
    scale_y_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale_y", ti.f32)
    phase_y_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "phase_y", ti.i32)
    phase_x_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "phase_x", ti.i32)

    m00_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m00", ti.f32)
    m01_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m01", ti.f32)
    m02_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m02", ti.f32)
    m10_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m10", ti.f32)
    m11_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m11", ti.f32)
    m12_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m12", ti.f32)
    m20_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m20", ti.f32)
    m21_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m21", ti.f32)
    m22_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "m22", ti.f32)

    dy_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "dy", ti.i32)
    dx_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "dx", ti.i32)
    rad_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "rad", ti.i32)
    nf_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "noise_floor_2s2", ti.f32)
    invh2_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "inv_h2", ti.f32)
    strength_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "nlm_strength", ti.f32)

    g1oy_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "g1_oy", ti.i32)
    g1ox_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "g1_ox", ti.i32)
    g2oy_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "g2_oy", ti.i32)
    g2ox_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "g2_ox", ti.i32)
    sigma_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "sigma_luma", ti.f32)

    def _add(name, fn, *args):
        g = ti.graph.GraphBuilder()
        g.dispatch(fn, *args)
        module.add_graph(name, g.compile())
        print(f"  [OK] {name}")

    _add(
        "deep_fusion_prepare_ref",
        df_mod.deep_fusion_prepare_ref_kernel,
        p0_arg, p1_arg, p2_arg, p3_arg,
        rp0_arg, rp1_arg, rp2_arg, rp3_arg,
        ref_luma_arg, ones_w_arg,
        acc0_arg, acc1_arg, acc2_arg, acc3_arg, acc_w_arg,
        h_plane_arg, w_plane_arg,
    )
    _add(
        "deep_fusion_warp_flow_planes",
        df_mod.deep_fusion_warp_flow_planes_kernel,
        p0_arg, p1_arg, p2_arg, p3_arg,
        flow_arg, w_work_arg,
        ap0_arg, ap1_arg, ap2_arg, ap3_arg,
        sup_luma_arg, plane_w_arg,
        acc0_arg, acc1_arg, acc2_arg, acc3_arg, acc_w_arg,
        sum_arg, w_acc_arg,
        h_dst_arg, w_dst_arg, h_flow_arg, w_flow_arg,
        h_work_arg, w_work_s_arg, h_plane_arg, w_plane_arg,
        scale_x_arg, scale_y_arg, phase_y_arg, phase_x_arg,
    )
    _add(
        "deep_fusion_warp_homog_planes",
        df_mod.deep_fusion_warp_homog_planes_kernel,
        p0_arg, p1_arg, p2_arg, p3_arg,
        w_work_arg,
        ap0_arg, ap1_arg, ap2_arg, ap3_arg,
        sup_luma_arg, plane_w_arg,
        acc0_arg, acc1_arg, acc2_arg, acc3_arg, acc_w_arg,
        sum_arg, w_acc_arg,
        h_dst_arg, w_dst_arg, h_work_arg, w_work_s_arg,
        h_plane_arg, w_plane_arg, phase_y_arg, phase_x_arg,
        m00_arg, m01_arg, m02_arg,
        m10_arg, m11_arg, m12_arg,
        m20_arg, m21_arg, m22_arg,
    )
    _add(
        "deep_fusion_pair_diff2",
        df_mod.deep_fusion_pair_diff2_kernel,
        rp0_arg, rp1_arg, rp2_arg, rp3_arg, ref_luma_arg,
        ap0_arg, ap1_arg, ap2_arg, ap3_arg, sup_luma_arg,
        d2_arg, h_plane_arg, w_plane_arg, dy_arg, dx_arg,
    )
    _add(
        "deep_fusion_box_h",
        df_mod.deep_fusion_box_h_kernel,
        d2_arg, mse_tmp_arg, h_plane_arg, w_plane_arg, rad_arg,
    )
    _add(
        "deep_fusion_box_v_accum",
        df_mod.deep_fusion_box_v_accum_kernel,
        mse_tmp_arg, plane_w_arg,
        ap0_arg, ap1_arg, ap2_arg, ap3_arg,
        acc0_arg, acc1_arg, acc2_arg, acc3_arg, acc_w_arg,
        h_plane_arg, w_plane_arg, dy_arg, dx_arg, rad_arg,
        nf_arg, invh2_arg, strength_arg,
    )
    _add(
        "deep_fusion_flush_accum_cfa",
        df_mod.deep_fusion_flush_accum_cfa_kernel,
        acc0_arg, acc1_arg, acc2_arg, acc3_arg, acc_w_arg,
        sum_arg, w_acc_arg,
        h_dst_arg, w_dst_arg, h_plane_arg, w_plane_arg,
        phase_y_arg, phase_x_arg,
    )
    _add(
        "deep_fusion_green_eq_calc",
        df_mod.deep_fusion_green_eq_calc_kernel,
        mosaic_arg, corr_arg,
        h_dst_arg, w_dst_arg, h_plane_arg, w_plane_arg,
        g1oy_arg, g1ox_arg, g2oy_arg, g2ox_arg, sigma_arg,
    )
    _add(
        "deep_fusion_green_eq_apply",
        df_mod.deep_fusion_green_eq_apply_kernel,
        mosaic_arg, corr_arg,
        h_dst_arg, w_dst_arg, h_plane_arg, w_plane_arg,
        g1oy_arg, g1ox_arg, g2oy_arg, g2ox_arg,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    module.archive(str(save_path))
    print(f"  [SAVED] {save_path} ({save_path.stat().st_size / 1024:.1f} KB)")
    ti.reset()


def main():
    targets = [
        (ti.vulkan, "vulkan"),
        (ti.cuda, "cuda"),
        (ti.cpu, "cpu"),
        (getattr(ti, "cpuArm", None), "cpu_arm64_android"),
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
        tcm_name = f"deep_analisis_fusion_{target_id}.tcm"
        out_path = out_dir / tcm_name
        try:
            compile_deep_analisis_fusion(arch, out_path)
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

    print(
        f"\n=== Deep Analysis Fusion AOT Compile Summary: "
        f"{len(ok_list)} OK ({ok_list}), {len(fail_list)} FAIL ==="
    )
    for s, err in fail_list:
        print(f"  FAIL {s}: {err}")


if __name__ == "__main__":
    main()
