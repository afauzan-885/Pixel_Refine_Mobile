"""Backward-compatibility facade for resident WeightNet v3.1 AOT compiler."""
from __future__ import annotations
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from pixel_refine_desktop.enhance_stack.core.algorithm.denoising.fusionet_engine.neural_compiler.weighnet_v3_1 import (
    DEFAULT_BUNDLE, DEFAULT_TCM_DIR, compile_single_target, main,
)
__all__ = ["DEFAULT_BUNDLE", "DEFAULT_TCM_DIR", "compile_single_target", "main"]
if __name__ == "__main__":
    main()
