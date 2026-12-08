"""Causal paged attention for packed, ragged queries over one fixed KV pool.

Each program handles one query/head and gathers physical blocks on device. The
softmax and weighted sum accumulate in float32. This straightforward kernel is
correctness-oriented, not an autotuned or fused cache-write implementation.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attention(Q, K, V, TABLE, SEQ, POS, OUT,
                     H: tl.constexpr, KH: tl.constexpr, D: tl.constexpr,
                     MAX_TABLE: tl.constexpr, BLOCK: tl.constexpr,
                     STRIDE_LAYER: tl.constexpr, STRIDE_BLOCK: tl.constexpr,
                     STRIDE_HEAD: tl.constexpr, LAYER: tl.constexpr,
                     BD: tl.constexpr, BT: tl.constexpr, SCALE: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    kvhead = head // (H // KH)
    seq = tl.load(SEQ + token)
    pos = tl.load(POS + token)
    d = tl.arange(0, BD)
    t = tl.arange(0, BT)
    q = tl.load(Q + token * H * D + head * D + d, d < D, 0).to(tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    acc = tl.full((BD,), 0.0, tl.float32)
    for start in range(0, pos + 1, BT):
        indices = start + t
        valid = indices <= pos
        block = tl.load(TABLE + seq * MAX_TABLE + indices // BLOCK, valid, 0)
        offsets = (LAYER * STRIDE_LAYER + block * STRIDE_BLOCK + kvhead * STRIDE_HEAD
                   + (indices % BLOCK) * D)
        keys = tl.load(K + offsets[:, None] + d[None, :], valid[:, None] & (d[None, :] < D), 0).to(tl.float32)
        scores = tl.sum(keys * q[None, :], axis=1) * SCALE
        scores = tl.where(valid, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, axis=0))
        correction = tl.exp(maximum - new_max)
        weights = tl.exp(scores - new_max)
        values = tl.load(V + offsets[:, None] + d[None, :], valid[:, None] & (d[None, :] < D), 0).to(tl.float32)
        acc = acc * correction + tl.sum(values * weights[:, None], axis=0)
        denominator = denominator * correction + tl.sum(weights, axis=0)
        maximum = new_max
    tl.store(OUT + token * H * D + head * D + d, acc / denominator, d < D)


def packed_metadata(segments, device):
    """Block tables, token-to-sequence map and positions; constant for every layer of one call."""
    width = max(len(cache.block_table) for _, cache in segments)
    tables = [cache.block_table + [-1] * (width - len(cache.block_table)) for _, cache in segments]
    sequence = [i for i, (n, _) in enumerate(segments) for _ in range(n)]
    positions = [cache.length + i for n, cache in segments for i in range(n)]
    as_int = lambda values: torch.tensor(values, dtype=torch.int32, device=device)
    return as_int(tables), as_int(sequence), as_int(positions), width


def paged_attention(q, segments, layer_index, metadata=None):
    """Attend packed q [tokens, query heads, head dim] to reserved KV segments.

    segments contains (query length, cache). Each cache must have an active
    append with all layer K/V already written; ``cache.length`` is its old
    prefix length and query i may see keys through old length + i. ``metadata``
    is ``packed_metadata(segments, q.device)``; pass it to avoid rebuilding it per layer.
    """
    if q.ndim != 3 or not q.is_cuda or not q.is_contiguous():
        raise ValueError("q must be contiguous CUDA [tokens, heads, head_dim]")
    if not segments or sum(n for n, _ in segments) != q.shape[0]:
        raise ValueError("segments must cover all query tokens")
    pool = segments[0][1].allocator
    if any(cache.allocator is not pool or cache._pending_length != n for n, cache in segments):
        raise ValueError("all segments must use the same pool with active matching appends")
    if q.shape[1] % pool.num_kv_heads or q.shape[2] != pool.head_dim:
        raise ValueError("query heads or dimension do not match pool")
    if q.dtype != pool.dtype or q.device != pool.device:
        raise ValueError("query dtype and device must match the pool")
    table, seq, pos, width = metadata if metadata is not None else packed_metadata(segments, q.device)
    out = torch.empty_like(q)
    _paged_attention[(q.shape[0], q.shape[1])](
        q, pool.keys, pool.values, table, seq, pos, out,
        q.shape[1], pool.num_kv_heads, pool.head_dim, width, pool.block_size,
        pool.keys.stride(0), pool.keys.stride(1), pool.keys.stride(2), layer_index,
        triton.next_power_of_2(pool.head_dim), 32, 1.0 / math.sqrt(pool.head_dim), num_warps=4)
    return out
