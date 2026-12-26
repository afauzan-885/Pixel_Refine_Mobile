"""Fused multi-head attention universal kernel.

Supports the ``com.microsoft::MultiHeadAttention`` profile used by LightGlue:
separate Q/K/V tensors shaped ``(batch, sequence, hidden)``, no masks, and
``hidden = num_heads * head_dim``.

The attention scores for one (batch, head, query) row are computed **once** and
reused for every output channel. The previous version recomputed the whole
Q·K row inside the output-channel loop, which made the kernel
``O(seq * head_dim^2)`` instead of ``O(seq * head_dim)``. At seq=1024,
head_dim=64 that was a 25x difference on the CPU backend (97s -> 3.8s for one
node).

A row of scores is kept in a per-call scratch buffer supplied by the caller, so
the kernel stays a single parallel loop over ``batch * heads * seq`` rows.
"""

import taichi as ti


@ti.kernel
def nu_attention(
    q: ti.types.ndarray(ti.f32, 1),
    k: ti.types.ndarray(ti.f32, 1),
    v: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    scores: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    seq: ti.i32,
    hidden: ti.i32,
    heads: ti.i32,
    scale: ti.f32,
):
    head_dim = hidden // heads
    for idx in range(n_batch * heads * seq):
        q_pos = idx - (idx // seq) * seq
        head = (idx // seq) - ((idx // seq) // heads) * heads
        b = idx // (seq * heads)
        q_base = (b * seq + q_pos) * hidden + head * head_dim
        row = idx * seq
        # Pass 1: one Q.K row, remembered for the remaining passes.
        #
        # The dot product uses eight partial sums. A single scalar accumulator serialises
        # the whole head_dim contraction, and at head_dim=64, seq=1024 that was the
        # kernel's entire cost (MultiHeadAttention measured 61.6% of LightGlue's wall
        # time). The partials are combined in a fixed pairwise order, so the result is
        # identical run to run.
        peak = -3.4028234663852886e38
        kp = 0
        while kp < seq:
            k_base = (b * seq + kp) * hidden + head * head_dim
            acc0 = 0.0
            acc1 = 0.0
            acc2 = 0.0
            acc3 = 0.0
            acc4 = 0.0
            acc5 = 0.0
            acc6 = 0.0
            acc7 = 0.0
            d = 0
            while d + 8 <= head_dim:
                acc0 += q[q_base + d + 0] * k[k_base + d + 0]
                acc1 += q[q_base + d + 1] * k[k_base + d + 1]
                acc2 += q[q_base + d + 2] * k[k_base + d + 2]
                acc3 += q[q_base + d + 3] * k[k_base + d + 3]
                acc4 += q[q_base + d + 4] * k[k_base + d + 4]
                acc5 += q[q_base + d + 5] * k[k_base + d + 5]
                acc6 += q[q_base + d + 6] * k[k_base + d + 6]
                acc7 += q[q_base + d + 7] * k[k_base + d + 7]
                d += 8
            dot = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7))
            while d < head_dim:
                dot += q[q_base + d] * k[k_base + d]
                d += 1
            weighted = dot * scale
            scores[row + kp] = weighted
            peak = ti.max(peak, weighted)
            kp += 1
        # Pass 2: exp(score - peak) in place, accumulating the normaliser.
        total = 0.0
        kp = 0
        while kp < seq:
            value = ti.exp(scores[row + kp] - peak)
            scores[row + kp] = value
            total += value
            kp += 1
        inv = 1.0 / total
        # Pass 3: weighted sum of V, no Q.K work left to redo.
        #
        # Four output channels per sweep: `scores[row + kp]` is loaded once and reused
        # across channels, which turns the memory traffic into one sequential read of
        # V per four outputs instead of one read per output.
        d = 0
        while d + 4 <= head_dim:
            acc0 = 0.0
            acc1 = 0.0
            acc2 = 0.0
            acc3 = 0.0
            kp = 0
            while kp < seq:
                k_base = (b * seq + kp) * hidden + head * head_dim
                weight = scores[row + kp]
                acc0 += weight * v[k_base + d]
                acc1 += weight * v[k_base + d + 1]
                acc2 += weight * v[k_base + d + 2]
                acc3 += weight * v[k_base + d + 3]
                kp += 1
            y[q_base + d] = acc0 * inv
            y[q_base + d + 1] = acc1 * inv
            y[q_base + d + 2] = acc2 * inv
            y[q_base + d + 3] = acc3 * inv
            d += 4
        while d < head_dim:
            acc = 0.0
            kp = 0
            while kp < seq:
                k_base = (b * seq + kp) * hidden + head * head_dim
                acc += scores[row + kp] * v[k_base + d]
                kp += 1
            y[q_base + d] = acc * inv
            d += 1


@ti.kernel
def nu_attention_with_bias(
    q: ti.types.ndarray(ti.f32, 1),
    k: ti.types.ndarray(ti.f32, 1),
    v: ti.types.ndarray(ti.f32, 1),
    q_bias: ti.types.ndarray(ti.f32, 1),
    k_bias: ti.types.ndarray(ti.f32, 1),
    v_bias: ti.types.ndarray(ti.f32, 1),
    o_bias: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    scores: ti.types.ndarray(ti.f32, 1),
    n_batch: ti.i32,
    seq: ti.i32,
    hidden: ti.i32,
    heads: ti.i32,
    scale: ti.f32,
):
    head_dim = hidden // heads
    for idx in range(n_batch * heads * seq):
        q_pos = idx - (idx // seq) * seq
        head = (idx // seq) - ((idx // seq) // heads) * heads
        b = idx // (seq * heads)
        q_base = (b * seq + q_pos) * hidden + head * head_dim
        row = idx * seq
        peak = -3.4028234663852886e38
        kp = 0
        while kp < seq:
            k_base = (b * seq + kp) * hidden + head * head_dim
            dot = 0.0
            d = 0
            while d < head_dim:
                dot += ((q[q_base + d] + q_bias[head * head_dim + d])
                        * (k[k_base + d] + k_bias[head * head_dim + d]))
                d += 1
            weighted = dot * scale
            scores[row + kp] = weighted
            peak = ti.max(peak, weighted)
            kp += 1
        total = 0.0
        kp = 0
        while kp < seq:
            value = ti.exp(scores[row + kp] - peak)
            scores[row + kp] = value
            total += value
            kp += 1
        inv = 1.0 / total
        d = 0
        while d < head_dim:
            acc = 0.0
            kp = 0
            while kp < seq:
                k_base = (b * seq + kp) * hidden + head * head_dim
                acc += scores[row + kp] * (v[k_base + d] + v_bias[head * head_dim + d])
                kp += 1
            y[q_base + d] = acc * inv + o_bias[head * head_dim + d]
            d += 1


ALL_ATTENTION_KERNELS = [
    nu_attention,
    nu_attention_with_bias,
]
