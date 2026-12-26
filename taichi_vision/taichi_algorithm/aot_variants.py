"""Register a kernel and its thread-sliced variants on a v3 AOT module.

The v3 builder has no notion of "one kernel, many slices": each payload is a separate kernel.
The runtime looks for kernels named ``<base>#<index>`` and runs them concurrently over disjoint
ranges, so an artifact becomes multi-threaded without a new file format and without touching the
graph contract.

Usage (inside a ``compile_*_tcm.py`` script, after the builder exists)::

    from taichi_vision.taichi_algorithm.aot_variants import add_kernel_with_variants

    payload = compile_kernel_payload(source, "f32")
    add_kernel_with_variants(builder, "accumulate_average", source, "f32",
                             threads=4, base_kwargs=payload["add_kernel_kwargs"])

Rules this helper keeps:

* the **base kernel is always added**, so graphs and the serial path keep working;
* variants are added only for the CPU backend, because the slice payloads are host object code;
* a kernel whose loop cannot be split yields exactly one payload, and the helper then adds the
  base kernel only -- the artifact simply stays serial.
"""

from __future__ import annotations

import os

__all__ = ["add_kernel_with_variants", "variant_threads", "DEFAULT_THREADS"]


DEFAULT_THREADS = 4


def variant_threads() -> int:
    """Slice count requested for new artifacts (``PIXEL_REFINE_AOT_VARIANTS``, default 4).

    ``1`` disables variants: the helper then behaves exactly like the old single-payload path,
    which is what a cross-backend build wants when the target is not the CPU.
    """
    raw = os.environ.get("PIXEL_REFINE_AOT_VARIANTS", "").strip()
    if not raw:
        return DEFAULT_THREADS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_THREADS
    return max(1, min(value, 16))


def _is_cpu_arch(builder) -> bool:
    """True when the module targets the host CPU.

    The builder records the arch it was created with.
    """
    arch = getattr(builder, "arch", None)
    if arch is None:
        return True
    text = str(arch).lower()
    return "cpu" in text or "x64" in text


def add_kernel_with_variants(
    builder,
    name: str,
    source: str,
    dtype: str,
    *,
    threads: int | None = None,
    base_kwargs: dict | None = None,
    native=None,
) -> int:
    """Add ``name`` plus its slices; return how many variant kernels were added (0 = serial).

    ``base_kwargs`` is the usual ``payload["add_kernel_kwargs"]`` from
    ``compile_kernel_payload``; when it is omitted the base payload is compiled here so the caller
    cannot pass metadata that disagrees with the source.
    """
    if native is None:
        import taichi.taichi_python as native  # noqa: F401  (lazy: needs ti.init first)

    if base_kwargs is None:
        base_kwargs = native.compile_kernel_payload(source, dtype=dtype)["add_kernel_kwargs"]
    builder.add_kernel(name, **base_kwargs)

    requested = variant_threads() if threads is None else max(1, min(int(threads), 16))
    if requested < 2 or not _is_cpu_arch(builder):
        return 0

    variants = native.compile_kernel_variants(
        source, dtype=dtype, threads=requested, optimize=True
    )
    if len(variants) < 2:
        # The planner refused (stencil in-place, unknown bounds, atomics): stay serial.
        return 0

    added = 0
    for index, variant in enumerate(variants):
        builder.add_kernel(f"{name}#{index}", **variant["add_kernel_kwargs"])
        added += 1
    return added
