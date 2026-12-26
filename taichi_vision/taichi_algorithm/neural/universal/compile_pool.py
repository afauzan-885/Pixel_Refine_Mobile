"""Compile the universal neural operator pool into one v3 `.tcm`.

Every kernel in :data:`kernels.ALL_KERNELS` becomes one graph named after the
kernel, so a loaded pool serves the same names ``runtime.py`` dispatches to and
the ``cgraph:`` manifest matches :data:`kernels.KERNEL_NAMES`.

Run with the project venv and the fork's compat package on ``sys.path``::

    venv\\Scripts\\python.exe -m taichi_vision.taichi_algorithm.neural.universal.compile_pool --check
    venv\\Scripts\\python.exe -m taichi_vision.taichi_algorithm.neural.universal.compile_pool --install
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

#: Final home of the artifact, relative to the repository root, per backend.
#:
#: The runtime looks for ``universal/<backend>/neural_<backend>.tcm`` (see
#: ``_find_pool_tcm``), so the pool is per-architecture: a CPU module cannot serve a
#: CUDA or Vulkan device, and the arch is baked into the archive at build time.
#: Subdirectory each backend's pool is installed under. Mirrors
#: ``runtime.BACKEND_SUBDIRS`` -- the runtime's ``_find_pool_tcm`` is the authority on
#: where it looks, and for CUDA that is ``universal/nvidia/``, not ``universal/cuda/``.
_BACKEND_SUBDIRS = {"cpu": "cpu", "cuda": "nvidia", "vulkan": "vulkan", "opengl": "opengl"}

INSTALL_DIRS = {
    arch: Path("pixel_refine_desktop") / "ui" / "data" / "aot_assets" / "neural" / "universal" / subdir
    for arch, subdir in _BACKEND_SUBDIRS.items()
}
#: Kept for callers that still import the CPU constants.
INSTALL_DIR = INSTALL_DIRS["cpu"]
ARTIFACT_NAME = "neural_cpu.tcm"


def artifact_name(backend: str) -> str:
    """File name of the pool for `backend`."""
    return f"neural_{backend}.tcm"

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _arch_of(ti, arch: str):
    """Module arch constant for `arch`."""
    table = {"cpu": ti.cpu, "cuda": ti.cuda, "vulkan": ti.vulkan}
    try:
        return table[arch]
    except KeyError:
        raise SystemExit(f"unknown arch {arch!r}; choose from {sorted(table)}")


def _graph_args(ti, kernel):
    """Describe one kernel's arguments so a graph node carries a real contract."""
    from taichi.types.ndarray_type import NdarrayType

    described = []
    for argument in kernel._primal.arguments:
        annotation = argument.annotation
        if isinstance(annotation, NdarrayType):
            described.append(
                ti.graph.Arg(
                    ti.graph.ArgKind.NDARRAY,
                    argument.name,
                    annotation.dtype,
                    ndim=annotation.ndim,
                )
            )
        else:
            described.append(ti.graph.Arg(ti.graph.ArgKind.SCALAR, argument.name, annotation))
    return described


def build(ti, kernels, kernel_name, arch: str = "cpu") -> tuple[str, list, list]:
    """Queue every kernel as its own graph and archive the module.

    Returns ``(staged_path, added_names, failures)``.

    Each kernel is compiled on its own before being added. `archive()` compiles the
    whole batch, and one kernel the backend cannot lower (Vulkan has no INT64 argument
    lowering, so `nu_fill_i64` / `nu_range_i64` fail) aborted the entire pool. Compiling
    per kernel turns that into a recorded failure with the other 125 kernels still in
    the archive -- which is what a GPU pool with a subset of kernels must look like.
    """
    builder = ti.aot.Module(_arch_of(ti, arch))
    added: list = []
    failed: list = []
    for kernel in kernels:
        name = kernel_name(kernel)
        try:
            graph = ti.graph.GraphBuilder()
            graph.dispatch(kernel, *_graph_args(ti, kernel))
            compiled = graph.compile()
            # Prove this kernel lowers on its own before it joins the shared module.
            probe = ti.aot.Module(_arch_of(ti, arch))
            probe.add_graph(name, compiled)
            probe.archive(os.path.join(tempfile.mkdtemp(prefix="neural_probe_"), "probe.tcm"))
            builder.add_graph(name, compiled)
            added.append(name)
        except Exception as error:  # noqa: BLE001 - collected, reported, not hidden
            failed.append((name, f"{type(error).__name__}: {' '.join(str(error).split())[:200]}"))

    staged = os.path.join(tempfile.mkdtemp(prefix=f"neural_pool_{arch}_"), artifact_name(arch))
    builder.archive(staged)
    return staged, added, failed


def verify(ti, staged: str, expected: list, arch: str = "cpu") -> tuple[bool, dict]:
    """Load the artifact back and check that every graph and kernel survived."""
    report = ti.taichi_python.inspect_tcm(staged)
    # `arch=` is not optional: the v3 loader checks the arch tag baked into the module
    # and refuses a mismatch ("module targets arch tag 3, this runtime is 0"), which is
    # how a CUDA pool failed verification even though it built cleanly.
    loaded = ti.taichi_python.load_tcm(staged, arch=arch, prewarm=False)
    names = list(loaded.graph_names()) if hasattr(loaded, "graph_names") else []
    missing = sorted(set(expected) - set(names))
    # A backend may legitimately cover a subset: Vulkan has no INT64 lowering for two
    # kernels, so the pool carries 125 of 127. The gate is that every kernel that *was*
    # queued is present and that the counts agree with each other.
    ok = (
        report["format"] == "rust-tcm-v3"
        and report["graph_count"] == len(expected)
        and report["kernel_count"] == len(expected)
        and not missing
    )
    return ok, {
        "format": report["format"],
        "graphs": report["graph_count"],
        "kernels": report["kernel_count"],
        "loaded_graphs": len(names),
        "missing": missing,
        "size_bytes": os.path.getsize(staged),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="build and verify without installing")
    parser.add_argument("--install", action="store_true", help="install the verified artifact")
    parser.add_argument(
        "--arch",
        default="cpu",
        choices=sorted(INSTALL_DIRS),
        help="target architecture the pool is compiled for (default: cpu)",
    )
    arguments = parser.parse_args(argv)
    install = arguments.install

    import taichi as ti

    arch = arguments.arch
    ti.init(arch=_arch_of(ti, arch))

    from .kernels import ALL_KERNELS, kernel_name

    staged, added, failed = build(ti, ALL_KERNELS, kernel_name, arch=arch)
    for name, message in failed:
        print(f"  GAGAL {name}: {message}")
    print(f"graph di-queue: {len(added)}/{len(ALL_KERNELS)}  gagal: {len(failed)}")

    ok, stats = verify(ti, staged, added, arch=arch)
    print(
        f"artefak: format={stats['format']} graph={stats['graphs']} kernel={stats['kernels']} "
        f"muat-balik={stats['loaded_graphs']} ukuran={stats['size_bytes']} B"
    )
    if stats["missing"]:
        print(f"  hilang setelah muat: {stats['missing'][:8]}")
    print("verdict:", "LULUS" if ok else "GAGAL")
    # A pool with a recorded subset is still a usable artifact: the runtime's
    # `_find_pool_tcm` looks up by graph name and refuses an operator the pool lacks.
    # What must NOT happen is a pool that loads but does not match the manifest.
    if not ok:
        return 1

    if install:
        destination_dir = _REPO_ROOT / INSTALL_DIRS[arch]
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / artifact_name(arch)
        with open(staged, "rb") as source, open(destination, "wb") as target:
            target.write(source.read())
        print(f"dipasang: {destination}")
    else:
        print(f"staged:   {staged}  (jalankan dengan --install untuk memasang)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
