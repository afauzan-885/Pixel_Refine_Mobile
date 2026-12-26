"""Native loader for ``.pth`` training checkpoints (``state_dict``).

A ``.pth`` checkpoint carries weights but no graph. Rebuilding the graph needs
the original ``nn.Module`` class. This module keeps a small registry mapping a
checkpoint's ``model_version`` string to a builder that reconstructs the module,
loads the weights, and supplies sample inputs for ``torch.jit.trace``. The
traced archive is then handed to :class:`TorchSession` exactly like a normal
TorchScript file, so the ONNX export + native execution path is shared.

Fail-closed: a checkpoint whose ``model_version`` is not registered is refused
with :class:`TorchCheckpointError` listing the known versions; the loader never
guesses an architecture from state-dict key names.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .errors import NeuralError
from .torch_frontend import TorchCheckpointError

#: ``builder(checkpoint_dict, model_bytes) -> (nn.Module, tuple(sample inputs))``
ModelBuilder = Callable[[Dict[str, Any], bytes], Tuple[Any, Tuple[Any, ...]]]

_REGISTRY: Dict[str, ModelBuilder] = {}

#: Directory holding the project's model-class definition scripts.
_DEFS_DIR = (
    Path(__file__).resolve().parents[2] / "test_algorithm" / "model onnx conversion"
)


def register_model(model_version: str, builder: ModelBuilder) -> None:
    """Register ``builder`` for checkpoints declaring ``model_version``."""
    _REGISTRY[str(model_version)] = builder


def known_model_versions() -> List[str]:
    return sorted(_REGISTRY)


def _import_defs(script_name: str) -> Any:
    """Import one model definition script from the conversion directory."""
    import importlib

    if str(_DEFS_DIR) not in sys.path:
        sys.path.insert(0, str(_DEFS_DIR))
    return importlib.import_module(script_name)


def _checkpoint_dict(data: bytes) -> Optional[Dict[str, Any]]:
    """Return the checkpoint dict, or ``None`` when ``data`` is not one."""
    if not data:
        return None
    try:
        import torch

        # `torch.save` writes a zip (PK magic) for both checkpoints and
        # TorchScript archives; `weights_only=True` opens a plain state dict but
        # refuses a TorchScript archive, which is exactly the discrimination we
        # need. Never pass weights_only=False here: that would execute arbitrary
        # pickled code in an untrusted file.
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception:
        return None
    if isinstance(obj, dict) and (
        "model_state_dict" in obj or "state_dict" in obj or "model_version" in obj
    ):
        return obj
    return None


# ------------------------------------------------------------------ builtins


def _build_weightnet_v2(checkpoint: Dict[str, Any], _data: bytes) -> Tuple[Any, Tuple[Any, ...]]:
    import torch

    module_mod = _import_defs("weightnet_v2")
    sd = checkpoint.get("model_state_dict", checkpoint)
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    wn_dim = int(sd["weight_net.tile_encoder.0.weight"].shape[0])
    gate_hid = int(sd["weight_net.adaptive_gate_coarse.0.weight"].shape[0])
    head_hid = int(sd["weight_net.delta_head.0.weight"].shape[0])
    model = module_mod.RawBurstWeightNetV4(
        wn_dim=wn_dim, iters=2, gate_hid=gate_hid, head_hid=head_hid
    )
    model.load_state_dict(sd, strict=True)
    model.float().eval()
    # The checkpoint's module is a step API (no `forward`); its `weight_net`
    # sub-module is the graph: forward(anc_4ch, r_prev_4ch, curr_4ch, r_den_p).
    weight_net = model.weight_net.eval()
    tx = torch.rand(1, 4, 16, 16)
    tx2 = torch.rand(1, 4, 16, 16)
    tx3 = torch.rand(1, 4, 16, 16)
    tden = torch.ones(1, 1, 16, 16)
    return weight_net, (tx, tx2, tx3, tden)


def _build_weightnet_v1(checkpoint: Dict[str, Any], _data: bytes) -> Tuple[Any, Tuple[Any, ...]]:
    import torch

    module_mod = _import_defs("weightnet_v1")
    core = module_mod.RawBurstPureWeightNet()
    sd = checkpoint.get("model_state_dict", checkpoint)
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    core.load_state_dict(sd, strict=True)
    core.float().eval()
    anchor = torch.rand(1, 1, 64, 64)
    state = core.init_state(anchor)
    sup = torch.rand(1, 1, 64, 64)

    class _Step(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.core = core
            self.anchor_packed = state["anchor_packed"].detach()
            self.anc_pyr = tuple(
                item.detach() if hasattr(item, "detach") else item
                for item in state["anc_pyr"]
            )

        def forward(self, support_1ch, r_num_p, r_den_p):
            st = {
                "R_num_p": r_num_p,
                "R_den_p": r_den_p,
                "anchor_packed": self.anchor_packed,
                "anc_pyr": self.anc_pyr,
                "orig_hw": (64, 64),
                "orig_dtype": torch.float32,
            }
            _new, w, _extra = self.core.step_support(support_1ch, st)
            return w

    wrapper = _Step().eval()
    return wrapper, (sup, state["R_num_p"], state["R_den_p"])


register_model("raw2raw_weightnet_v4_2_100k", _build_weightnet_v2)
register_model("raw2raw_pure_weightnet_4level", _build_weightnet_v1)


# -------------------------------------------------------------------- public


def checkpoint_model_version(data: bytes) -> Optional[str]:
    """The checkpoint's ``model_version`` string, or ``None`` if not a checkpoint."""
    checkpoint = _checkpoint_dict(data)
    if checkpoint is None:
        return None
    version = checkpoint.get("model_version")
    return str(version) if version is not None else ""


def trace_state_dict(
    model_bytes: bytes,
    model_defs: Optional[Dict[str, ModelBuilder]] = None,
    model_name: str = "state_dict",
) -> bytes:
    """Rebuild the module from a ``state_dict`` checkpoint and return TorchScript bytes."""
    checkpoint = _checkpoint_dict(model_bytes)
    if checkpoint is None:
        raise NeuralError(f"{model_name}: not a state_dict checkpoint")
    version = checkpoint.get("model_version")
    builders: Dict[str, ModelBuilder] = dict(_REGISTRY)
    if model_defs:
        builders.update({str(k): v for k, v in model_defs.items()})
    if not version or str(version) not in builders:
        known = sorted(builders)
        raise TorchCheckpointError(
            f"{model_name}: state_dict checkpoint declares model_version={version!r}, "
            f"which has no registered model class. Known versions: {known}. "
            "Register a builder via InferenceSession(..., model_defs={version: builder}) "
            "or taichi_vision.neural.state_dict_loader.register_model; the loader never "
            "guesses an architecture from state-dict keys."
        )
    try:
        import torch

        module, sample_inputs = builders[str(version)](checkpoint, model_bytes)
        with torch.no_grad():
            traced = torch.jit.trace(module, sample_inputs)
        buffer = io.BytesIO()
        torch.jit.save(traced, buffer)
        return buffer.getvalue()
    except TorchCheckpointError:
        raise
    except Exception as exc:
        raise NeuralError(
            f"{model_name}: could not trace state_dict model_version={version!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def maybe_trace_state_dict(
    model_bytes: bytes,
    model_defs: Optional[Dict[str, ModelBuilder]] = None,
    model_name: str = "state_dict",
) -> Optional[bytes]:
    """Trace a registered checkpoint; ``None`` when ``model_bytes`` is not one.

    A state_dict checkpoint with an unregistered ``model_version`` raises
    :class:`TorchCheckpointError` (fail closed) instead of falling through and
    producing a confusing lower-level error.
    """
    checkpoint = _checkpoint_dict(model_bytes)
    if checkpoint is None:
        return None
    return trace_state_dict(model_bytes, model_defs=model_defs, model_name=model_name)
