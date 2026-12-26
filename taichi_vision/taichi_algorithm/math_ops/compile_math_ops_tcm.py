"""Compile the math_ops AOT module: element-wise, reduction, and linear algebra graphs.

Grafik yang dihasilkan (`math_abs`, `math_sqrt`, `math_log`, `math_exp`, `math_square`,
`math_pow`, `math_clip`, `math_where`, `math_rsum`, `math_rmax`, `math_rmin`,
`math_mag`, `math_meshgrid`, `math_sort`, `math_sort_kv`, `math_mat3_inv`,
`math_mat3_det`, `math_matmul`) adalah kontrak yang dipakai `aot_wrapper._get_module("math_ops")`.
"""

import os

os.environ["AOT_MODE"] = "0"
os.environ.setdefault("PIXEL_REFINE_ALGORITHM_LAZY_INIT", "1")

import sys

import taichi as ti

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from taichi_vision.taichi_algorithm.math_ops import math_ops_kernels


def compile_math_ops_aot(arch, save_path):
    """Compile the math_ops AOT module for one architecture."""
    print(f"\n>>> Compiling MATH_OPS AOT for: {arch}")
    ti.init(arch=arch, offline_cache=False)
    module = ti.aot.Module(arch)
    math_ops_kernels.register_graphs(module)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    module.archive(save_path)
    print(f"Successfully compiled math_ops to: {save_path}")
    ti.reset()


if __name__ == "__main__":
    _req = os.environ.get("PIXEL_REFINE_AOT_ARCH", "").strip().lower() or "all"
    _arches = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "vulkan": ti.vulkan,
        # [DISABLED non-stable backend] "opengl": ti.opengl,
        # [DISABLED non-stable backend] "directx": getattr(ti, "directx", None),
    }
    _selected = _arches.items() if _req == "all" else [(n, a) for n, a in _arches.items() if n == _req]
    if not _selected:
        raise ValueError(f"unknown PIXEL_REFINE_AOT_ARCH {_req!r}")
    _out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aot_tcm")
    for _name, _arch in _selected:
        if _arch is None:
            print(f"skipping {_name}: this Taichi build has no such arch")
            continue
        compile_math_ops_aot(_arch, os.path.join(_out_dir, f"math_ops_{_name}.tcm"))
