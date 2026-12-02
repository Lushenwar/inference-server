"""Lazy fixed-size KV blocks and a per-sequence logical-to-physical block table."""
import heapq

import torch

BLOCK_SIZE = 16


class OutOfBlocks(RuntimeError):
    """The bounded allocator has no room for a requested append."""


class BlockAllocator:
    """Own a finite set of block IDs, allocating GPU tensors only when needed.

    An owned physical block contains keys and values for every decoder layer.
    Freeing it drops those tensors; PyTorch may retain the memory in its own
    allocator reserve. Owner tokens prevent stale tables from freeing another
    sequence's block after an ID is reused.
    """
    def __init__(self, num_layers, num_kv_heads, head_dim, max_blocks, *, device, dtype):
        if max_blocks < 1:
            raise ValueError("max_blocks must be positive")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_blocks = max_blocks
        self.block_size = BLOCK_SIZE
        self.device = torch.device(device)
        self.dtype = dtype
        self._free = list(range(max_blocks))
        heapq.heapify(self._free)
        self._blocks = {}

    @property
    def allocated_blocks(self):
        return len(self._blocks)

    @property
    def available_blocks(self):
        return len(self._free)

    @property
    def live_tensor_bytes(self):
        return sum(key.nbytes + value.nbytes for _, key, value in self._blocks.values())

    def allocate(self, owner):
        if not self._free:
            raise OutOfBlocks("No KV blocks are available")
        block_id = heapq.heappop(self._free)
        shape = (self.num_layers, self.num_kv_heads, self.block_size, self.head_dim)
        try:
            key = torch.empty(shape, device=self.device, dtype=self.dtype)
            value = torch.empty(shape, device=self.device, dtype=self.dtype)
        except BaseException:
            heapq.heappush(self._free, block_id)
            raise
        self._blocks[block_id] = (owner, key, value)
        return block_id

    def get(self, block_id, owner):
        block = self._blocks.get(block_id)
        if block is None or block[0] is not owner:
            raise ValueError("Block is free or belongs to another sequence")
        return block[1], block[2]

    def free(self, block_id, owner):
        self.get(block_id, owner)
        del self._blocks[block_id]
        heapq.heappush(self._free, block_id)


class PagedKVCache:
    """One sequence's block table, backed by a shared BlockAllocator."""
    def __init__(self, allocator, capacity):
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self.allocator = allocator
        self.capacity = capacity
        self.length = 0
        self.num_layers = allocator.num_layers
        self.num_kv_heads = allocator.num_kv_heads
        self.head_dim = allocator.head_dim
        self.device = allocator.device
        self.dtype = allocator.dtype
        self.block_table = []
        self._owner = object()
        self._pending_length = None
        self._pending_blocks = []

    def begin_append(self, num_tokens):
        if self._pending_length is not None:
            raise RuntimeError("An append is already in progress")
        end = self.length + num_tokens
        if num_tokens <= 0 or end > self.capacity:
            raise ValueError("Cache capacity exceeded or invalid append length")
        required = (end + self.allocator.block_size - 1) // self.allocator.block_size
        additional = required - len(self.block_table)
        if additional > self.allocator.available_blocks:
            raise OutOfBlocks("Not enough KV blocks for this append")
        allocated = []
        try:
            for _ in range(additional):
                allocated.append(self.allocator.allocate(self._owner))
        except BaseException:
            for block_id in allocated:
                self.allocator.free(block_id, self._owner)
            raise
        self.block_table.extend(allocated)
        self._pending_blocks = allocated
        self._pending_length = num_tokens

    def append_layer(self, layer_index, key, value, *, gather=True):
        """Write new K/V, optionally gathering the valid prefix in token order."""
        if self._pending_length is None:
            raise RuntimeError("No append is in progress")
        expected = (1, self.num_kv_heads, self._pending_length, self.head_dim)
        if tuple(key.shape) != expected or tuple(value.shape) != expected:
            raise ValueError("Key/value shape does not match this cache append")
        size = self.allocator.block_size
        end = self.length + self._pending_length
        position = self.length
        while position < end:
            logical, within = divmod(position, size)
            count = min(size - within, end - position)
            block_key, block_value = self.allocator.get(self.block_table[logical], self._owner)
            source = position - self.length
            block_key[layer_index, :, within:within + count, :].copy_(key[0, :, source:source + count, :])
            block_value[layer_index, :, within:within + count, :].copy_(value[0, :, source:source + count, :])
            position += count
        if not gather:
            return None
        key_parts, value_parts = [], []
        for logical, block_id in enumerate(self.block_table):
            valid = min(size, end - logical * size)
            block_key, block_value = self.allocator.get(block_id, self._owner)
            key_parts.append(block_key[layer_index, :, :valid, :])
            value_parts.append(block_value[layer_index, :, :valid, :])
        return torch.cat(key_parts, dim=1).unsqueeze(0), torch.cat(value_parts, dim=1).unsqueeze(0)

    def finish_append(self):
        if self._pending_length is None:
            raise RuntimeError("No append is in progress")
        self.length += self._pending_length
        self._pending_length = None
        self._pending_blocks = []

    def abort_append(self):
        if self._pending_blocks:
            for block_id in self._pending_blocks:
                self.allocator.free(block_id, self._owner)
            del self.block_table[-len(self._pending_blocks):]
        self._pending_blocks = []
        self._pending_length = None

    def reset(self):
        """Release every physical block and forget this sequence's prefix."""
        if self._pending_length is not None:
            raise RuntimeError("Cannot reset a cache during an append")
        for block_id in self.block_table:
            self.allocator.free(block_id, self._owner)
        self.block_table.clear()
        self.length = 0
