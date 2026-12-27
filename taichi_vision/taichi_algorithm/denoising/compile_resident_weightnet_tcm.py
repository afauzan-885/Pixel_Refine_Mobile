"""Mobile-local Ahead-Of-Time (.tcm) compiler for resident WeightNet.

Uses ``taichi_vision.taichi_algorithm.denoising.onnx_resident_aot`` directly
with zero dependency on ``pixel_refine_desktop``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import zipfile

_MOBILE_ROOT = Path(__file__).resolve().parents[3]
if str(_MOBILE_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOBILE_ROOT))

from taichi_vision.taichi_algorithm.denoising.onnx_resident_aot import compile_resident_onnx

DEFAULT_BUNDLE = _MOBILE_ROOT / "database" / "Learning_Model" / "weightNet" / "weightnet_master.bundle"
DEFAULT_TCM_DIR = _MOBILE_ROOT / "taichi_vision" / "taichi_algorithm" / "aot_tcm" / "neural"


def compile_single_target(
    backend: str,
    patch_size: int,
    *,
    bundle_path: Path = DEFAULT_BUNDLE,
    output_dir: Path = DEFAULT_TCM_DIR,
) -> Path:
    """Compile one target backend and patch size to its pre-baked neural AOT TCM."""
    bundle_path = Path(bundle_path)
    output_dir = Path(output_dir)
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"WeightNet bundle not found at {bundle_path}. "
            "Pass --bundle pointing to weightnet_master.bundle."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"weightnet_{patch_size}_{backend}.tcm"

    member_name = f"weightnet_{patch_size}_gpu_1c_fp32.onnx"
    with zipfile.ZipFile(bundle_path) as z:
        if member_name not in z.namelist():
            raise FileNotFoundError(f"Member {member_name} not found in {bundle_path}")
        model_bytes = z.read(member_name)

    print(f"[WeightNet AOT Compiler] Compiling backend={backend} patch={patch_size} -> {out_path.name}...")
    compile_resident_onnx(model_bytes, out_path, backend=backend, patch_tools=True)
    size_kb = out_path.stat().st_size / 1024
    print(f"[WeightNet AOT Compiler] Output ready: {out_path} ({size_kb:.1f} KB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile Ahead-Of-Time TCM models for resident WeightNet (mobile-local)."
    )
    parser.add_argument(
        "--backend",
        choices=("vulkan_arm64_android", "cpu_arm64_android", "vulkan", "cpu", "all"),
        default="vulkan_arm64_android",
    )
    parser.add_argument("--patch-size", choices=("512", "1024", "all"), default="all")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    parser.add_argument("--output-dir", default=str(DEFAULT_TCM_DIR))
    parser.add_argument("--worker", action="store_true", help="Internal worker mode for isolated process")

    args = parser.parse_args()
    bundle_path = Path(args.bundle).resolve()
    output_dir = Path(args.output_dir).resolve()

    if args.worker:
        compile_single_target(
            backend=args.backend,
            patch_size=int(args.patch_size),
            bundle_path=bundle_path,
            output_dir=output_dir,
        )
        return

    backends = (
        ["vulkan_arm64_android", "cpu_arm64_android"]
        if args.backend == "all"
        else [args.backend]
    )
    patches = [512, 1024] if args.patch_size == "all" else [int(args.patch_size)]

    print(f"[WeightNet AOT Compiler] Starting batch compilation: {len(backends) * len(patches)} target(s)...")
    results = []
    for b in backends:
        for p in patches:
            cmd = [
                sys.executable,
                __file__,
                "--backend", b,
                "--patch-size", str(p),
                "--bundle", str(bundle_path),
                "--output-dir", str(output_dir),
                "--worker",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[ERROR] Failed to compile backend={b} patch={p}:")
                print(proc.stdout)
                print(proc.stderr)
                sys.exit(proc.returncode)
            for line in proc.stdout.splitlines():
                if "[WeightNet AOT Compiler]" in line:
                    print(f"  {line}")
            results.append((b, p))

    print(f"\n[WeightNet AOT Compiler] Successfully compiled {len(results)} TCM target(s)!")


__all__ = [
    "DEFAULT_BUNDLE",
    "DEFAULT_TCM_DIR",
    "compile_single_target",
    "main",
]

if __name__ == "__main__":
    main()
