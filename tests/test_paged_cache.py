"""Small correctness and failure cases for the paged KV allocator."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.paged_cache import BLOCK_SIZE, BlockAllocator, OutOfBlocks
from test_kv_cache import make_tiny_model


def test_chunked_paged_logits_cross_block_boundary():
    model = make_tiny_model()
    ids = (torch.arange(24) % 31 + 1).unsqueeze(0)
    pool = model.create_paged_allocator(max_blocks=2)
    cache = model.create_paged_cache(pool, capacity=24)
    assert pool.allocated_blocks == 0 and pool.live_tensor_bytes == 0
    with torch.inference_mode():
        expected = model(ids, cache=model.create_cache(capacity=24))
        actual = torch.cat([model(ids[:, :15], cache=cache), model(ids[:, 15:19], cache=cache),
                            model(ids[:, 19:], cache=cache)], dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert cache.length == 24 and len(cache.block_table) == 2
    assert pool.allocated_blocks == 2


def test_shared_allocator_reset_reuses_ids_without_cross_sequence_leak():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=4)
    first = model.create_paged_cache(pool, capacity=32)
    second = model.create_paged_cache(pool, capacity=32)
    with torch.inference_mode():
        model(torch.arange(1, 18).unsqueeze(0), cache=first)
        second_prefix = torch.tensor([[8, 9, 10]])
        model(second_prefix, cache=second)
        released = list(first.block_table)
        second_ids = list(second.block_table)
        first.reset()
        third = model.create_paged_cache(pool, capacity=32)
        model(torch.tensor([[5]]), cache=third)
        assert third.block_table[0] == released[0]
        with pytest.raises(ValueError, match="another sequence"):
            pool.free(third.block_table[0], first._owner)
        suffix = torch.tensor([[11]])
        actual = model(suffix, cache=second)
        expected = model(torch.cat((second_prefix, suffix), dim=1))[:, -1:, :]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert second.block_table == second_ids
        second.reset()
        third.reset()
    assert pool.allocated_blocks == 0 and pool.live_tensor_bytes == 0
    assert pool.available_blocks == pool.max_blocks


def test_exhaustion_is_atomic_and_retry_succeeds():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    first = model.create_paged_cache(pool, capacity=32)
    second = model.create_paged_cache(pool, capacity=32)
    prefix = torch.arange(1, BLOCK_SIZE + 1).unsqueeze(0)
    with torch.inference_mode():
        model(prefix, cache=first)
        model(torch.tensor([[2]]), cache=second)
        block_ids = list(first.block_table)
        key, _ = pool.get(block_ids[0], first._owner)
        previous_key = key.clone()
        with pytest.raises(OutOfBlocks):
            model(torch.tensor([[17]]), cache=first)
        assert first.length == BLOCK_SIZE and first.block_table == block_ids
        assert torch.equal(key, previous_key)
        second.reset()
        actual = model(torch.tensor([[17]]), cache=first)
        expected = model(torch.cat((prefix, torch.tensor([[17]])), dim=1))[:, -1:, :]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_partial_allocation_failure_rolls_back(monkeypatch):
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    cache = model.create_paged_cache(pool, capacity=32)
    original_allocate = pool.allocate
    calls = []

    def fail_second(owner):
        calls.append(owner)
        if len(calls) == 2:
            raise RuntimeError("injected allocation failure")
        return original_allocate(owner)

    with monkeypatch.context() as patch:
        patch.setattr(pool, "allocate", fail_second)
        with torch.inference_mode(), pytest.raises(RuntimeError, match="injected"):
            model(torch.arange(1, 18).unsqueeze(0), cache=cache)
    assert cache.length == 0 and cache.block_table == []
    assert pool.allocated_blocks == 0 and pool.available_blocks == 2
    with torch.inference_mode():
        model(torch.arange(1, 18).unsqueeze(0), cache=cache)
    assert cache.length == 17 and pool.allocated_blocks == 2


def test_layer_failure_discards_new_blocks_and_preserves_prefix(monkeypatch):
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    cache = model.create_paged_cache(pool, capacity=32)
    prefix = torch.arange(1, 17).unsqueeze(0)
    with torch.inference_mode():
        model(prefix, cache=cache)
        key, _ = pool.get(cache.block_table[0], cache._owner)
        old_key = key.clone()

        def fail_layer(x, cache=None, layer_index=None):
            raise RuntimeError("injected layer failure")

        with monkeypatch.context() as patch:
            patch.setattr(model.model.layers[1], "forward", fail_layer)
            with pytest.raises(RuntimeError, match="injected"):
                model(torch.tensor([[17]]), cache=cache)
        assert cache.length == 16 and pool.allocated_blocks == 1
        assert torch.equal(key, old_key)
        actual = model(torch.tensor([[17]]), cache=cache)
        expected = model(torch.cat((prefix, torch.tensor([[17]])), dim=1))[:, -1:, :]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_cache_capacity_does_not_allocate_and_incompatible_pool_is_rejected():
    model = make_tiny_model()
    small_pool = model.create_paged_allocator(max_blocks=2)
    large_pool = model.create_paged_allocator(max_blocks=2)
    small = model.create_paged_cache(small_pool, capacity=16)
    large = model.create_paged_cache(large_pool, capacity=32)
    assert small_pool.live_tensor_bytes == large_pool.live_tensor_bytes == 0
    with torch.inference_mode():
        model(torch.tensor([[1]]), cache=small)
        model(torch.tensor([[1]]), cache=large)
    assert small_pool.live_tensor_bytes == large_pool.live_tensor_bytes > 0
    incompatible = BlockAllocator(2, 2, 4, 2, device="cpu", dtype=torch.float32)
    wrong = model.create_paged_cache(incompatible, 16)
    with torch.inference_mode(), pytest.raises(ValueError, match="dimensions"):
        model(torch.tensor([[1]]), cache=wrong)
    assert incompatible.allocated_blocks == 0
