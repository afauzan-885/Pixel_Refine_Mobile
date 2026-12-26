"""
Compile the Spatial Fusion Weight Map AOT module.

Delegates to ``compile_spatial_weight_tcm``.
"""

from __future__ import annotations

import os
import sys

os.environ["AOT_MODE"] = "0"

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from taichi_vision.taichi_algorithm.spatial_fusion.compile_spatial_weight_tcm import (  # noqa: E402
    compile_spatial_weight,
    main as _compile_main,
)


def compile_spatial_fusion_tcm(arch=None, suffix=None, out_dir=None, save_path=None):
    """Compile the active Spatial Fusion weight TCM."""
    if arch is not None and save_path is not None:
        from pathlib import Path

        compile_spatial_weight(arch, Path(save_path))
        return str(save_path)
    _compile_main()
    return None


if __name__ == "__main__":
    _compile_main()
