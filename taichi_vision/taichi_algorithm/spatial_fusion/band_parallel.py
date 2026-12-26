"""Split a full-frame accumulation into disjoint horizontal bands run in parallel.

Why: the Average path calls one graph (`accumulate_spatial_merging`) whose loop bounds are runtime
scalars, so the AOT variant planner cannot slice it -- the bounds are not constants at build time.
The same work is already available as a **region** graph that takes `offset_y`/`tile_h`, and each
pixel is written by exactly one region. Splitting the rows into bands therefore keeps the result
bit-identical (measured: identical for 2, 4 and 8 bands) while letting the cores work on different
rows.

Measured on 2160x3840 f32 RGB, CPU backend, graph `accumulate_spatial_merging_region`:

    full graph   282,7 ms
    2 bands      219,1 ms   (1,29x)
    4 bands      150,8 ms   (1,87x)
    8 bands      122,2 ms   (2,31x)

Everything here is fail-open to the serial path: a non-CPU backend, a missing region graph, a
degenerate shape or a worker error all leave the caller with the ordinary single call. Nothing
falls back *between backends* -- only between "split" and "not split" on the same backend.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

__all__ = ["band_count", "run_in_bands"]

#: Rows per band below which splitting costs more than it saves.
MIN_ROWS_PER_BAND = 16


def band_count(rows: int) -> int:
    """How many bands to use for `rows` rows (``PIXEL_REFINE_BAND_PARALLEL`` overrides).

    ``1`` disables splitting. The default follows the logical processor count, because the work is
    memory-bound and more bands than cores only adds contention on the same output rows.
    """
    raw = os.environ.get("PIXEL_REFINE_BAND_PARALLEL", "").strip()
    if raw.isdigit():
        requested = int(raw)
    else:
        requested = os.cpu_count() or 1
    requested = max(1, min(requested, 16))
    return max(1, min(requested, rows // MIN_ROWS_PER_BAND))


def run_in_bands(rows: int, run_band, *, bands: int | None = None) -> bool:
    """Call ``run_band(offset_y, tile_h)`` over disjoint bands; ``False`` if not attempted.

    ``run_band`` must write only the rows it is given. The caller is expected to have checked
    that the region graph exists and the backend is CPU; this function only decides the split and
    reports whether it ran more than one band.
    """
    count = band_count(rows) if bands is None else max(1, min(int(bands), rows))
    if count < 2:
        return False

    def rows_of(index: int) -> tuple[int, int]:
        begin = (rows * index) // count
        end = (rows * (index + 1)) // count
        return begin, end - begin

    spans = [rows_of(index) for index in range(count)]
    with ThreadPoolExecutor(max_workers=count) as executor:
        list(executor.map(lambda span: run_band(span[0], span[1]), spans))
    return True
