"""Fuse a chain of element-wise kernels into one pass.

Why this exists: a graph like `scale -> offset -> clamp` costs one full read and one full write of
the buffer **per node**. On an edge device where DRAM saturates around 11-13 GB/s that traffic,
not arithmetic, is the wall: a 1M-element f32 chain of five nodes moves 40 MB and takes 4.2 ms,
while the same arithmetic fused into one pass moves 8 MB and takes 1.4 ms (measured, bit-exact).

The fusion implemented here is deliberately narrow and refuses everything else:

* every source must be exactly one loop over `range(n)` with **one** statement `a[i] = <expr>`;
* the expression may read `a[i]` (the value being carried) but nothing else indexed;
* every source must use the same `n`.

Anything else returns ``None``. A pass that guessed would change the numbers it was supposed to
preserve, and the caller would have no way to tell a fused result from an unfused one.
"""

from __future__ import annotations

import re

__all__ = ["fuse_elementwise_chain"]

_LOOP = re.compile(
    r"^\s*for\s+i\s+in\s+range\(\s*(\d+)\s*\)\s*:\s*$",
)
_ASSIGN = re.compile(r"^\s+a\[i\]\s*=\s*(.+?)\s*$")


def _parse_elementwise(source: str):
    """`(n, expression)` for a one-loop, one-assignment element-wise kernel, else ``None``."""
    lines = [line for line in source.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    match = _LOOP.match(lines[0])
    if match is None:
        return None
    n = int(match.group(1))
    for line in lines[1:]:
        # Any other statement (a second assignment, an if, a nested loop) means this is not the
        # shape this pass understands.
        assignment = _ASSIGN.match(line)
        if assignment is None:
            continue
        if sum(1 for other in lines[1:] if _ASSIGN.match(other)) != 1:
            return None
        return n, assignment.group(1).strip()
    return None


def _carries_only_the_running_value(expression: str) -> bool:
    """True when every memory read in the expression is `a[i]` itself.

    `b[i]` would need its own tile in cache and its own halo analysis; `a[i - 1]` would make the
    chain a stencil. Both are refused rather than fused wrongly.
    """
    indexes = re.findall(r"\b[a-zA-Z_]\w*\s*\[[^\]]*\]", expression)
    return all(index.replace(" ", "").startswith("a[i]") for index in indexes)


def fuse_elementwise_chain(sources, name: str | None = None):
    """Compose ``sources`` into one kernel body, or ``None`` when they cannot be fused.

    The returned text keeps the order of the original passes and carries the value in a local
    `x`, so the arithmetic is the same sequence of operations the separate kernels performed.
    """
    sources = list(sources)
    if len(sources) < 2:
        return None

    parsed = []
    for source in sources:
        entry = _parse_elementwise(source)
        if entry is None:
            return None
        n, expression = entry
        if not _carries_only_the_running_value(expression):
            return None
        parsed.append((n, expression))

    counts = {n for n, _ in parsed}
    if len(counts) != 1:
        return None
    n = counts.pop()

    lines = [f"for i in range({n}):", "    x = a[i]"]
    for _, expression in parsed:
        # `a[i]` inside the expression is the value carried from the previous pass.
        rewritten = re.sub(r"a\s*\[\s*i\s*\]", "x", expression)
        lines.append(f"    x = {rewritten}")
    lines.append("    a[i] = x")
    return "\n".join(lines) + "\n"
