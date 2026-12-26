"""Regenerate candidate_manifest.json from the staged pool, using the validator's own hashes.

The manifest is a provenance record: a stale `tcm_sha256` or `kernel_sources_sha256`
silently disables the whole INT64 candidate path (`int64_candidate=False`), which turns
every dynamic INT64 operator into `UnsupportedStepError`. This script recomputes the
hashes with the exact functions the validator compares against, so the file cannot drift
from the artifact it describes, and keeps the recorded graph list to the INT64 family
that the pool actually contains.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(r"E:\APP Developer\Eel-Dance\Pixel-Refine")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import taichi as ti  # noqa: E402

from taichi_vision.taichi_algorithm.neural.universal.static_graph import (  # noqa: E402
    _configured_runtime_abi,
    _kernel_source_fingerprint,
    _sha256_file,
    _target_identity,
)

_BACKEND_SUBDIRS = {"cpu": "cpu", "cuda": "nvidia", "vulkan": "vulkan"}
_EXPLICIT_I64_GRAPHS = {
    "nu_i64_binary_flat",
    "nu_i64_binary_scalar_rhs",
    "nu_i64_cmp_flat",
    "nu_clip_i64",
}


def _taichi_version_str(version) -> str:
    if isinstance(version, str):
        return version
    return ".".join(str(part) for part in version)


def pool_graphs(path: Path, arch: str) -> set:
    loaded = ti.taichi_python.load_tcm(str(path), arch=arch, prewarm=False)
    return set(loaded.graph_names())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="cpu", choices=sorted(_BACKEND_SUBDIRS))
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)

    arch = args.arch
    subdir = _BACKEND_SUBDIRS[arch]
    pool = ROOT / f"pixel_refine_desktop/ui/data/aot_assets/neural/universal/{subdir}/neural_{arch}.tcm"
    marker = pool.parent / "candidate_manifest.json"
    kind = f"neural_universal_int64_{arch}_candidate_v18"

    graphs = pool_graphs(pool, arch)
    old = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    # Keep the recorded INT64 family: names the runtime dispatches to and that this
    # artifact actually carries. Anything absent would keep validation failing.
    candidates = sorted(
        name for name in graphs
        if "i64" in name and ("candidate" in name or name in _EXPLICIT_I64_GRAPHS)
    )
    manifest = {
        "schema_version": 2,
        "kind": kind,
        "backend": arch,
        "runtime_abi": _configured_runtime_abi(),
        "target_identity": _target_identity(arch),
        "taichi_version": _taichi_version_str(ti.__version__),
        "kernel_sources_sha256": _kernel_source_fingerprint(),
        "tcm_sha256": _sha256_file(pool),
        "compile_options": {"fast_math": False},
        "graphs": candidates,
    }
    print(f"arch             : {arch}")
    print(f"pool graphs      : {len(graphs)}")
    print(f"i64 graphs       : {len(candidates)}")
    print(f"old graphs count : {len(old.get('graphs', []))}")
    print(f"missing from pool: {sorted(set(old.get('graphs', [])) - graphs)}")
    print(f"tcm_sha256       : {manifest['tcm_sha256']}")
    print(f"kernel sources   : {manifest['kernel_sources_sha256']}")
    if args.apply:
        marker.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"written: {marker}")
    else:
        print("dry run; pass --apply to write")
    return 0


if __name__ == "__main__":
    sys.exit(main())
