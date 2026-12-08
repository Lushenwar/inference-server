"""A deliberately simple Qwen2 transformer forward pass.

Inputs are unpadded token IDs of shape [batch, sequence]. The return value is
float32 logits [batch, sequence, vocabulary]. An optional KV cache supports one
sequence at a time. Packed ragged execution runs one padded, masked attention call per layer. The optional
pooled allocator can use a Triton attention kernel; there is no dropout,
sampling, or padding mask.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        # Compute the variance in float32 even if lower precision is added later.
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(x.dtype)


def apply_rope(q, k, theta, position_offset=0):
    """Rotate each head using absolute positions starting at position_offset."""
    length, dim = q.shape[-2:]
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=q.device, dtype=torch.float32) / dim))
    positions = torch.arange(position_offset, position_offset + length, device=q.device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    angles = torch.cat((angles, angles), dim=-1)[None, None, :, :]
    cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

    def rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config["num_key_value_heads"]
        self.head_dim = config["hidden_size"] // self.num_heads
        self.theta = config["rope_theta"]
        self.q_proj = nn.Linear(config["hidden_size"], self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config["hidden_size"], self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config["hidden_size"], self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config["hidden_size"], bias=False)

    def forward(self, x, cache=None, layer_index=None):
        batch, length, _ = x.shape
        offset = cache.length if cache is not None else 0
        q = self.q_proj(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, self.theta, position_offset=offset)
        if cache is not None and getattr(getattr(cache, "allocator", None), "attention_backend", None) == "triton":
            from inference_server.triton_paged_attention import paged_attention
            cache.append_layer(layer_index, k, v, gather=False)
            packed_q = q.transpose(1, 2).contiguous().view(length, self.num_heads, self.head_dim)
            attended = paged_attention(packed_q, [(length, cache)], layer_index)
            return self.o_proj(attended.reshape(batch, length, -1))
        if cache is not None:
            k, v = cache.append_layer(layer_index, k, v)
        # GQA: each KV head serves a consecutive group of query heads.
        copies = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(copies, dim=1)
        v = v.repeat_interleave(copies, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        query_positions = torch.arange(offset, offset + length, device=x.device)
        key_positions = torch.arange(offset + length, device=x.device)
        future = key_positions[None, :] > query_positions[:, None]
        scores = scores.masked_fill(future, float("-inf"))
        probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attended = torch.matmul(probabilities, v).transpose(1, 2).contiguous()
        return self.o_proj(attended.view(batch, length, -1))

    def forward_packed(self, x, segments, layer_index, rotary, plan=None):
        """Project and rotate all tokens together, then run one masked attention call."""
        cos, sin = rotary
        q = self.q_proj(x).view(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        q_first, q_second = q.chunk(2, dim=-1)
        k_first, k_second = k.chunk(2, dim=-1)
        q = (q * cos + torch.cat((-q_second, q_first), dim=-1) * sin).contiguous()
        k = k * cos + torch.cat((-k_second, k_first), dim=-1) * sin
        if any(getattr(cache.allocator, "attention_backend", None) == "triton" for _, cache in segments):
            from inference_server.triton_paged_attention import paged_attention
            metadata = None
            if plan is not None:
                pool, blocks, within, _, metadata = plan
                pool.keys[layer_index][blocks, :, within] = k
                pool.values[layer_index][blocks, :, within] = v
            else:
                start = 0
                for length, cache in segments:
                    end = start + length
                    cache.append_layer(layer_index, k[start:end].transpose(0, 1)[None],
                                       v[start:end].transpose(0, 1)[None], gather=False)
                    start = end
            return self.o_proj(paged_attention(q, segments, layer_index, metadata).reshape(x.shape[0], -1))
        lengths = [length for length, _ in segments]
        offsets = [cache.length for _, cache in segments]
        pad = torch.nn.utils.rnn.pad_sequence
        if plan is not None:
            # Shared pool: one scatter writes every new token, one index gathers every
            # sequence's blocks as [batch, kv_heads, blocks * block_size, dim].
            pool, blocks, within, table, _ = plan
            pool_k, pool_v = pool.keys[layer_index], pool.values[layer_index]
            pool_k[blocks, :, within] = k
            pool_v[blocks, :, within] = v
            batch_k = pool_k[table].transpose(1, 2).flatten(2, 3)
            batch_v = pool_v[table].transpose(1, 2).flatten(2, 3)
        else:
            # Lazy blocks are separate tensors, so each cache gathers its own prefix.
            keys, values = [], []
            start = 0
            for length, cache in segments:
                end = start + length
                full_k, full_v = cache.append_layer(layer_index, k[start:end].transpose(0, 1)[None],
                                                    v[start:end].transpose(0, 1)[None])
                keys.append(full_k[0].transpose(0, 1))
                values.append(full_v[0].transpose(0, 1))
                start = end
            batch_k = pad(keys, batch_first=True).transpose(1, 2)
            batch_v = pad(values, batch_first=True).transpose(1, 2)
        batch_q = pad(list(q.split(lengths)), batch_first=True).transpose(1, 2)
        copies = self.num_heads // self.num_kv_heads
        batch_k = batch_k.repeat_interleave(copies, dim=1)
        batch_v = batch_v.repeat_interleave(copies, dim=1)
        device = x.device
        offsets = torch.tensor(offsets, device=device)
        query_positions = offsets[:, None] + torch.arange(batch_q.shape[2], device=device)
        key_positions = torch.arange(batch_k.shape[2], device=device)
        # Causal per sequence. A real query at position p only sees keys 0..p, which all
        # exist, so padding (or a pool block's stale tail) is never attended; padded
        # query rows are discarded below.
        mask = key_positions[None, None, :] <= query_positions[:, :, None]
        attended = F.scaled_dot_product_attention(batch_q, batch_k, batch_v, attn_mask=mask[:, None])
        attended = attended.transpose(1, 2).reshape(len(lengths), -1, self.num_heads * self.head_dim)
        return self.o_proj(torch.cat([attended[index, :length] for index, length in enumerate(lengths)]))


def _pooled_plan(segments, device):
    """Write slots, padded block tables and (for Triton) kernel metadata for one
    packed call, or None if the caches do not share one fixed pool. Built once per
    call and reused by every layer; ownership is checked here instead of once per
    block per layer."""
    from inference_server.paged_pool import PooledBlockAllocator
    pool = segments[0][1].allocator
    if not isinstance(pool, PooledBlockAllocator):
        return None
    if any(cache.allocator is not pool for _, cache in segments):
        return None
    size = pool.block_size
    blocks, within, tables = [], [], []
    for length, cache in segments:
        for block_id in cache.block_table:
            pool.get(block_id, cache._owner)
        for position in range(cache.length, cache.length + length):
            blocks.append(cache.block_table[position // size])
            within.append(position % size)
        tables.append(torch.tensor(cache.block_table, dtype=torch.long))
    as_index = lambda values: torch.tensor(values, dtype=torch.long, device=device)
    table = torch.nn.utils.rnn.pad_sequence(tables, batch_first=True).to(device)
    metadata = None
    if pool.attention_backend == "triton":
        from inference_server.triton_paged_attention import packed_metadata
        metadata = packed_metadata(segments, device)
    return pool, as_index(blocks), as_index(within), table, metadata


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, intermediate = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)

    def forward(self, x, cache=None, layer_index=None):
        x = x + self.self_attn(self.input_layernorm(x), cache=cache, layer_index=layer_index)
        return x + self.mlp(self.post_attention_layernorm(x))


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config["num_hidden_layers"]))
        self.norm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def forward(self, token_ids, cache=None):
        hidden = self.embed_tokens(token_ids)
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, cache=cache, layer_index=index)
        return self.norm(hidden)


class QwenForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "qwen2" or not config.get("tie_word_embeddings"):
            raise ValueError("Expected Qwen2 with tied input/output embeddings")
        if config.get("use_sliding_window", False):
            raise ValueError("Sliding-window attention is not implemented")
        if config.get("rope_scaling") is not None or config.get("use_mrope", False):
            raise ValueError("Scaled and multimodal RoPE are not implemented")
        if config.get("hidden_act") != "silu":
            raise ValueError("Only the SiLU activation is implemented")
        if config["hidden_size"] % config["num_attention_heads"]:
            raise ValueError("hidden_size must be divisible by attention heads")
        if config["num_attention_heads"] % config["num_key_value_heads"]:
            raise ValueError("query heads must be divisible by KV heads")
        if (config["hidden_size"] // config["num_attention_heads"]) % 2:
            raise ValueError("RoPE head dimension must be even")
        self.max_positions = config["max_position_embeddings"]
        self.model = Decoder(config)

    def create_cache(self, capacity):
        """Allocate storage for one request on the model's device and dtype."""
        from inference_server.kv_cache import KVCache
        if capacity > self.max_positions:
            raise ValueError("Cache capacity exceeds the configured context length")
        attention = self.model.layers[0].self_attn
        weight = self.model.embed_tokens.weight
        return KVCache(len(self.model.layers), attention.num_kv_heads, attention.head_dim,
                       capacity, device=weight.device, dtype=weight.dtype)

    def create_paged_allocator(self, max_blocks, *, pool_backend="lazy", attention_backend="torch"):
        """Create the default lazy allocator or an optional fixed-size KV pool."""
        from inference_server.paged_cache import BlockAllocator
        if pool_backend not in ("lazy", "pooled"):
            raise ValueError("pool_backend must be lazy or pooled")
        if attention_backend not in ("torch", "triton"):
            raise ValueError("attention_backend must be torch or triton")
        if pool_backend == "lazy" and attention_backend != "torch":
            raise ValueError("Triton attention requires the pooled allocator")
        attention = self.model.layers[0].self_attn
        weight = self.model.embed_tokens.weight
        args = (len(self.model.layers), attention.num_kv_heads, attention.head_dim, max_blocks)
        if pool_backend == "pooled":
            from inference_server.paged_pool import PooledBlockAllocator
            return PooledBlockAllocator(*args, device=weight.device, dtype=weight.dtype,
                                        attention_backend=attention_backend)
        return BlockAllocator(*args, device=weight.device, dtype=weight.dtype)

    def create_paged_cache(self, allocator, capacity):
        """Create a sequence's logical block table in a shared allocator."""
        from inference_server.paged_cache import PagedKVCache
        if capacity > self.max_positions:
            raise ValueError("Cache capacity exceeds the configured context length")
        return PagedKVCache(allocator, capacity)

    def forward(self, token_ids, cache=None, last_logits_only=False):
        if token_ids.ndim != 2 or token_ids.shape[1] == 0:
            raise ValueError("Expected nonempty token IDs with shape [batch, sequence]")
        offset = cache.length if cache is not None else 0
        if offset + token_ids.shape[1] > self.max_positions:
            raise ValueError("Sequence exceeds the configured context length")
        if cache is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("KV caching is inference-only; use torch.inference_mode()")
            if token_ids.shape[0] != 1:
                raise ValueError("KV caching supports only one sequence")
            if offset + token_ids.shape[1] > cache.capacity:
                raise ValueError("Cache capacity exceeded")
            weight = self.model.embed_tokens.weight
            attention = self.model.layers[0].self_attn
            if cache.device != weight.device or cache.dtype != weight.dtype:
                raise ValueError("Cache device and dtype must match the model")
            if (cache.num_layers != len(self.model.layers) or
                    cache.num_kv_heads != attention.num_kv_heads or cache.head_dim != attention.head_dim):
                raise ValueError("Cache dimensions must match the model")
            cache.begin_append(token_ids.shape[1])
        try:
            hidden = self.model(token_ids, cache=cache)
            if last_logits_only:
                hidden = hidden[:, -1:, :]
            # Qwen ties the language-model head to the input embeddings.
            logits = F.linear(hidden, self.model.embed_tokens.weight)
        except BaseException:
            if cache is not None:
                cache.abort_append()
            raise
        if cache is not None:
            cache.finish_append()
        return logits

    def forward_packed(self, items):
        """Process [(one-dimensional token IDs, cache), ...] as one ragged batch.

        Returns one next-token logit vector per item. Reservations across all
        caches are transactional for synchronous failures. Each sequence attends
        only to its own prefix; projections and MLPs process the packed tokens.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("Packed KV caching is inference-only; use torch.inference_mode()")
        if not items:
            raise ValueError("A packed batch must contain at least one sequence")
        weight = self.model.embed_tokens.weight
        attention = self.model.layers[0].self_attn
        caches = [cache for _, cache in items]
        if len({id(cache) for cache in caches}) != len(caches):
            raise ValueError("Each packed sequence needs a distinct cache")
        for token_ids, cache in items:
            if token_ids.ndim != 1 or token_ids.numel() == 0 or token_ids.dtype != torch.long:
                raise ValueError("Each packed item needs nonempty one-dimensional long token IDs")
            if token_ids.device != weight.device or cache.device != weight.device or cache.dtype != weight.dtype:
                raise ValueError("Packed tokens and caches must match the model device and dtype")
            if (cache.num_layers != len(self.model.layers) or cache.num_kv_heads != attention.num_kv_heads
                    or cache.head_dim != attention.head_dim):
                raise ValueError("Cache dimensions must match the model")
            if cache.length + token_ids.numel() > min(cache.capacity, self.max_positions):
                raise ValueError("Packed sequence exceeds cache capacity or model context")
        reserved = []
        try:
            for token_ids, cache in items:
                cache.begin_append(token_ids.numel())
                reserved.append(cache)
            packed_ids = torch.cat([token_ids for token_ids, _ in items])
            segments = [(token_ids.numel(), cache) for token_ids, cache in items]
            positions = torch.tensor([position for length, cache in segments
                                      for position in range(cache.length, cache.length + length)],
                                     device=weight.device, dtype=torch.float32)
            dim = attention.head_dim
            inv_freq = 1.0 / (attention.theta ** (torch.arange(0, dim, 2, device=weight.device,
                                                               dtype=torch.float32) / dim))
            angles = torch.outer(positions, inv_freq)
            angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
            rotary = (angles.cos().to(weight.dtype), angles.sin().to(weight.dtype))
            plan = _pooled_plan(segments, weight.device)
            hidden = self.model.embed_tokens(packed_ids)
            for index, layer in enumerate(self.model.layers):
                hidden = hidden + layer.self_attn.forward_packed(layer.input_layernorm(hidden), segments, index, rotary, plan)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            hidden = self.model.norm(hidden)
            ends = []
            position = 0
            for length, _ in segments:
                position += length
                ends.append(position - 1)
            final_hidden = torch.stack([hidden[index] for index in ends])
            logits = F.linear(final_hidden, weight)
        except BaseException:
            for cache in reserved:
                cache.abort_append()
            raise
        for cache in reserved:
            cache.finish_append()
        return logits
