"""Optional fixed-size KV pool compatible with the existing paged cache."""
import heapq

import torch

from inference_server.paged_cache import BLOCK_SIZE, BlockAllocator, OutOfBlocks


class PooledBlockAllocator(BlockAllocator):
    """Preallocate all physical blocks; ownership and reuse stay per sequence."""
    def __init__(self, num_layers, num_kv_heads, head_dim, max_blocks, *, device, dtype,
                 attention_backend="torch"):
        if attention_backend not in ("torch", "triton"):
            raise ValueError("attention_backend must be torch or triton")
        if attention_backend == "triton" and torch.device(device).type != "cuda":
            raise ValueError("Triton attention requires a CUDA device")
        super().__init__(num_layers, num_kv_heads, head_dim, max_blocks, device=device, dtype=dtype)
        shape = (num_layers, max_blocks, num_kv_heads, BLOCK_SIZE, head_dim)
        # Zeros, not empty: batched attention reads whole blocks and masks the unused
        # tail, and uninitialized NaNs would survive masking (0 * NaN = NaN).
        self.keys = torch.zeros(shape, device=self.device, dtype=dtype)
        self.values = torch.zeros(shape, device=self.device, dtype=dtype)
        self.device = self.keys.device
        self.attention_backend = attention_backend

    @property
    def live_tensor_bytes(self):
        return self.keys.nbytes + self.values.nbytes

    def allocate(self, owner):
        if not self._free:
            raise OutOfBlocks("No KV blocks are available")
        block_id = heapq.heappop(self._free)
        self._blocks[block_id] = owner
        return block_id

    def get(self, block_id, owner):
        if self._blocks.get(block_id) is not owner:
            raise ValueError("Block is free or belongs to another sequence")
        return self.keys[:, block_id], self.values[:, block_id]

    def free(self, block_id, owner):
        self.get(block_id, owner)
        del self._blocks[block_id]
        heapq.heappush(self._free, block_id)
