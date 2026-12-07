"""A single-sequence, preallocated key/value cache for decoder inference."""
import torch


class KVCache:
    """Store unexpanded KV heads for every layer in a contiguous token buffer.

    Only the prefix [0:length] is valid. Attention writes a layer's new slice;
    the model advances length only after all layers have completed.
    """
    def __init__(self, num_layers, num_kv_heads, head_dim, capacity, *, device, dtype):
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self.capacity = capacity
        self.length = 0
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.dtype = dtype
        self._pending_length = None
        shape = (num_layers, num_kv_heads, capacity, head_dim)
        self.keys = torch.empty(shape, device=device, dtype=dtype)
        self.values = torch.empty(shape, device=device, dtype=dtype)

    def reset(self):
        """Forget the valid prefix without clearing or reallocating storage."""
        if self._pending_length is not None:
            raise RuntimeError("Cannot reset a cache during an append")
        self.length = 0

    def begin_append(self, num_tokens):
        if self._pending_length is not None:
            raise RuntimeError("An append is already in progress")
        if num_tokens <= 0 or self.length + num_tokens > self.capacity:
            raise ValueError("Cache capacity exceeded or invalid append length")
        self._pending_length = num_tokens

    def finish_append(self):
        if self._pending_length is None:
            raise RuntimeError("No append is in progress")
        self.length += self._pending_length
        self._pending_length = None

    def abort_append(self):
        self._pending_length = None

    def append_layer(self, layer_index, key, value):
        """Write [1, KV heads, new tokens, head dim] and return the valid prefix."""
        if self._pending_length is None:
            raise RuntimeError("No append is in progress")
        if key.shape != value.shape or key.ndim != 4 or key.shape[0] != 1:
            raise ValueError("Expected matching single-sequence key and value tensors")
        if key.shape[2] != self._pending_length:
            raise ValueError("Key/value token count does not match the append")
        if key.shape[1] != self.keys.shape[1] or key.shape[3] != self.keys.shape[3]:
            raise ValueError("Key/value head dimensions do not match the cache")
        end = self.length + key.shape[2]
        if end > self.capacity:
            raise ValueError("Cache capacity exceeded")
        self.keys[layer_index, :, self.length:end, :].copy_(key[0])
        self.values[layer_index, :, self.length:end, :].copy_(value[0])
        return (self.keys[layer_index, :, :end, :].unsqueeze(0),
                self.values[layer_index, :, :end, :].unsqueeze(0))
