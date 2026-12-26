"""Neural universal runtime: one compiled kernel pool serves many ONNX models.

Public API::

    from taichi_vision.taichi_algorithm.neural.universal import UniversalSession

    session = UniversalSession("model.onnx", backend="cuda")
    (weights,) = session.run(None, {"ref_img": x})
    session.close()

The compiled pool lives alongside WeightNet artifacts at
``pixel_refine_desktop/ui/data/aot_assets/neural/universal/<backend>/neural_<backend>.tcm``
and is staged from the C++ AOT pipeline output (the Python venv exposes no AOT
compile API); every staged artifact must pass the cgraph-manifest check against
:data:`taichi_vision.taichi_algorithm.neural.universal.kernels.KERNEL_NAMES`.

The archived universal runtime (``taichi_vision/taichi_algorithm/neural/onnx/``,
now removed from the tree) exposed the names re-exported here. They are
preserved so existing callers do not break:

``UniversalInferenceSession`` / ``UniversalSession``, ``find_universal_tcm``,
``prepare_static_model``, ``collapse_broadcast_shapes``,
``calc_4d_strides`` / ``_calc_4d_strides``, ``DEFAULT_AOT_NEURAL_DIR`` and
``BACKEND_SUBDIRS``.

An exact-profile, opt-in static graph wrapper is available as
``StaticGraphSession``. It uses a model-specific AOT graph only when its
model/target/shape manifest matches; other calls use ``UniversalSession``.
Graph-level fusion planning is exposed through :func:`build_fusion_plan`.
"""

from __future__ import annotations

# Tell the native BLAS loader where this interpreter's packages live.
#
# `current_exe()` inside the extension is the base interpreter, not the venv, so its
# guesses never contained `Lib/site-packages/numpy.libs` and the OpenBLAS accelerator
# silently never loaded (MatMul stayed at 10-16 GF/s against OpenBLAS' 140).
import os as _os
import sys as _sys

try:  # pragma: no cover - best effort, absence of the symbol is not an error
    from taichi import taichi_python as _tp

    if hasattr(_tp, "blas_add_root"):
        # `os.__file__` is the stdlib, so walking up from it gives the interpreter root
        # without `Lib/site-packages`. `sysconfig` is the authoritative answer for where
        # this interpreter's packages live; `numpy.libs` sits beside them.
        import sysconfig as _sysconfig

        _paths = _sysconfig.get_paths()
        for _site in (_paths.get("purelib"), _paths.get("platlib")):
            if _site:
                _tp.blas_add_root(_os.path.join(_site, "numpy.libs"))
        # numpy.locations is what numpy itself uses to find its bundled libraries.
        try:
            import numpy as _np

            for _cand in getattr(_np, "__path__", ()):
                _tp.blas_add_root(_os.path.join(_os.path.dirname(_cand), "numpy.libs"))
        except Exception:
            pass
except Exception:
    pass


from .compat import (
    _calc_4d_strides,
    calc_4d_strides,
    collapse_broadcast_shapes,
    prepare_static_model,
)
from .errors import (
    ArtifactError,
    NeuralUniversalError,
    UnsupportedONNXOperatorError,
    UnsupportedStepError,
)
from .fusions import FusedDispatch, FusionPlan, build_fusion_plan
from .registry import OPS, OpSpec, require
from .runtime import (
    BACKEND_SUBDIRS,
    DEFAULT_AOT_NEURAL_DIR,
    DEFAULT_POOL_DIR,
    UniversalInferenceSession,
    UniversalSession,
    find_universal_tcm,
)
from .static_session import StaticGraphSession, StaticWeightNetSession

__all__ = [
    # sessions
    "UniversalSession",
    "UniversalInferenceSession",
    "StaticGraphSession",
    "StaticWeightNetSession",  # backward-compatible alias
    # archived module-level helpers
    "find_universal_tcm",
    "prepare_static_model",
    "collapse_broadcast_shapes",
    "calc_4d_strides",
    "_calc_4d_strides",
    "DEFAULT_AOT_NEURAL_DIR",
    "DEFAULT_POOL_DIR",
    "BACKEND_SUBDIRS",
    # registry
    "OPS",
    "OpSpec",
    "require",
    # fusion planning
    "FusedDispatch",
    "FusionPlan",
    "build_fusion_plan",
    # errors
    "NeuralUniversalError",
    "UnsupportedONNXOperatorError",
    "UnsupportedStepError",
    "ArtifactError",
]
