"""Compatibility shim for the C++-era AOT artifact helpers, backed by the Rust wheel.

Every family compile script imports `archive_module` / `normalize_tcm` from here. The Rust
`ti.aot.Module` already writes a normalized v3 `.tcm` through `archive`, so these are thin
adapters. One shim makes every compile script run on every backend; the payload backend is
chosen from the module's arch inside `ti.aot.Module.add_kernel` (see `taichi/aot.py`).
"""


def archive_module(module, save_path):
    """Write the module to `save_path` using the Rust builder.

    Accepts the Python `ti.aot.Module` wrapper (has `archive`) or a raw `AotModuleBuilder`.
    """
    target = str(save_path)
    if hasattr(module, "archive"):
        module.archive(target)
    elif hasattr(module, "save"):
        module.save(target)
    else:  # pragma: no cover - wrong type is a programming error, name it plainly
        raise TypeError(
            "archive_module expects a ti.aot.Module (with archive/save), "
            f"got {type(module).__name__}"
        )
    return target


def normalize_tcm(path):
    """No-op: the Rust builder already emits the normalized v3 container."""
    return str(path)
