"""Direct Python bridge connecting `Pixel_Refine_Mobile` to the real
`pixel_refine_desktop/enhance_stack/core` backend — ZERO rewrite, 100% original
names, style, and pipeline logic preserved.

CLI / IPC usage (JSON lines over stdout):
    python backend_bridge.py ping
    python backend_bridge.py catalog
    python backend_bridge.py average --input a.png b.png --output out.png --alignment "No Alignment"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Point directly to Pixel-Refine so no core scripts are duplicated or renamed.
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PIXEL_REFINE_ROOT = WORKSPACE_ROOT / "Pixel-Refine"
for _p in (str(PIXEL_REFINE_ROOT), str(WORKSPACE_ROOT)):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)


def cmd_ping() -> dict[str, Any]:
    core_dir = PIXEL_REFINE_ROOT / "pixel_refine_desktop" / "enhance_stack" / "core"
    return {
        "ok": core_dir.exists(),
        "pixel_refine_root": str(PIXEL_REFINE_ROOT),
        "enhance_stack_core": str(core_dir),
        "python": sys.version.split()[0],
    }


def cmd_catalog() -> dict[str, Any]:
    from pixel_refine_desktop.enhance_stack.core.algorithm.catalog import (
        CATEGORIES,
        get_options,
    )

    data: dict[str, list[dict[str, Any]]] = {}
    for category in CATEGORIES:
        try:
            data[category] = list(get_options(category))
        except Exception as exc:  # pragma: no cover - runtime guard
            data[category] = [{"error": str(exc)}]
    return {"ok": True, "categories": list(CATEGORIES), "options": data}


def cmd_average(input_paths: list[str], output_path: str | None, alignment: str) -> dict[str, Any]:
    import numpy as np
    from pixel_refine_desktop.enhance_stack.core.algorithm.denoising.Average import (
        AverageDenoisingAlgorithm,
    )

    if len(input_paths) < 1:
        return {"ok": False, "error": "No input images provided"}

    try:
        from PIL import Image
    except ImportError:
        return {"ok": False, "error": "Pillow is required to load/save RGB frames in Python"}

    frames = [np.asarray(Image.open(p).convert("RGB")) for p in input_paths]
    algo = AverageDenoisingAlgorithm()

    class _SimpleContext:
        image_paths = None  # force in-memory parity path when called standalone
        alignment_selection_name = alignment
        params = {"alignment_plan": alignment}
        ref_dtype = frames[0].dtype

    result = algo.run(_SimpleContext(), frames=frames, batch_plan=alignment)
    if result is None:
        return {"ok": False, "error": "AverageDenoisingAlgorithm returned None"}

    if output_path:
        Image.fromarray(result.astype(np.uint8)).save(output_path)

    return {
        "ok": True,
        "algorithm": "AverageDenoisingAlgorithm",
        "alignment_plan": alignment,
        "frame_count": len(frames),
        "shape": list(result.shape),
        "output_path": output_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pixel_Refine_Mobile <-> enhance_stack/core bridge")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ping")
    sub.add_parser("catalog")

    p_avg = sub.add_parser("average")
    p_avg.add_argument("--input", nargs="+", required=True)
    p_avg.add_argument("--output", default=None)
    p_avg.add_argument("--alignment", default="No Alignment")

    args = parser.parse_args(argv)
    if args.command == "ping":
        payload = cmd_ping()
    elif args.command == "catalog":
        payload = cmd_catalog()
    elif args.command == "average":
        payload = cmd_average(args.input, args.output, args.alignment)
    else:  # pragma: no cover
        payload = {"ok": False, "error": f"Unknown command: {args.command}"}

    print(json.dumps(payload))
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
