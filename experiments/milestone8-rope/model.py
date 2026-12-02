"""A deliberately simple Qwen2 transformer forward pass.

Inputs are unpadded token IDs of shape [batch, sequence]. The return value is
float32 logits [batch, sequence, vocabulary]. An optional KV cache supports one
sequence at a time. Packed ragged execution is also supported. The optional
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
            from triton_paged_attention import paged_attention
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

    def forward_packed(self, x, segments, layer_index, rotary=None):
        """Project all tokens together; gather attention independently per sequence."""
        q_all, k_all, v_all = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if any(getattr(cache.allocator, "attention_backend", None) == "triton" for _, cache in segments):
            from triton_paged_attention import paged_attention
            cos, sin = rotary
            q = q_all.view(-1, self.num_heads, self.head_dim)
            k = k_all.view(-1, self.num_kv_heads, self.head_dim)
            q_first, q_second = q.chunk(2, dim=-1)
            k_first, k_second = k.chunk(2, dim=-1)
            packed_q = (q * cos + torch.cat((-q_second, q_first), dim=-1) * sin).contiguous()
            packed_k = k * cos + torch.cat((-k_second, k_first), dim=-1) * sin
            start = 0
            for length, cache in segments:
                end = start + length
                k = packed_k[start:end].view(1, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = v_all[start:end].view(1, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
                cache.append_layer(layer_index, k, v, gather=False)
                start = end
            return self.o_proj(paged_attention(packed_q, segments, layer_index).reshape(x.shape[0], -1))
        outputs = []
        start = 0
        for length, cache in segments:
            end = start + length
            q = q_all[start:end].view(1, length, self.num_heads, self.head_dim).transpose(1, 2)
            k = k_all[start:end].view(1, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v_all[start:end].view(1, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
            offset = cache.length
            q, k = apply_rope(q, k, self.theta, position_offset=offset)
            k, v = cache.append_layer(layer_index, k, v)
            copies = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(copies, dim=1)
            v = v.repeat_interleave(copies, dim=1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            query_positions = torch.arange(offset, offset + length, device=x.device)
            key_positions = torch.arange(offset + length, device=x.device)
            scores = scores.masked_fill(key_positions[None, :] > query_positions[:, None], float("-inf"))
            probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attended = torch.matmul(probabilities, v).transpose(1, 2).contiguous()
            outputs.append(attended.view(length, self.num_heads * self.head_dim))
            start = end
        return self.o_proj(torch.cat(outputs, dim=0))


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
        from kv_cache import KVCache
        if capacity > self.max_positions:
            raise ValueError("Cache capacity exceeds the configured context length")
        attention = self.model.layers[0].self_attn
        weight = self.model.embed_tokens.weight
        return KVCache(len(self.model.layers), attention.num_kv_heads, attention.head_dim,
                       capacity, device=weight.device, dtype=weight.dtype)

    def create_paged_allocator(self, max_blocks, *, pool_backend="lazy", attention_backend="torch"):
        """Create the default lazy allocator or an optional fixed-size KV pool."""
        from paged_cache import BlockAllocator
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
            from paged_pool import PooledBlockAllocator
            return PooledBlockAllocator(*args, device=weight.device, dtype=weight.dtype,
                                        attention_backend=attention_backend)
        return BlockAllocator(*args, device=weight.device, dtype=weight.dtype)

    def create_paged_cache(self, allocator, capacity):
        """Create a sequence's logical block table in a shared allocator."""
        from paged_cache import PagedKVCache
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
            rotary = None
            if any(getattr(cache.allocator, "attention_backend", None) == "triton" for _, cache in segments):
                positions = torch.tensor([position for length, cache in segments
                                          for position in range(cache.length, cache.length + length)],
                                         device=weight.device, dtype=torch.float32)
                dim = attention.head_dim
                inv_freq = 1.0 / (attention.theta ** (torch.arange(0, dim, 2, device=weight.device,
                                                                   dtype=torch.float32) / dim))
                angles = torch.outer(positions, inv_freq)
                angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
                rotary = (angles.cos().to(weight.dtype), angles.sin().to(weight.dtype))
            hidden = self.model.embed_tokens(packed_ids)
            for index, layer in enumerate(self.model.layers):
                hidden = hidden + layer.self_attn.forward_packed(layer.input_layernorm(hidden), segments, index, rotary)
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
