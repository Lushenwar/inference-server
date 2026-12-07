"""Packed model work is real batched projection with isolated per-sequence attention."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.paged_cache import OutOfBlocks
from test_kv_cache import make_tiny_model


def test_ragged_prefill_and_decode_match_individual_forwards():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=4)
    first = model.create_paged_cache(pool, capacity=24)
    second = model.create_paged_cache(pool, capacity=24)
    a = torch.arange(1, 16)
    b = torch.tensor([25, 24, 23, 22, 21])
    with torch.inference_mode():
        packed = model.forward_packed([(a, first), (b, second)])
        expected_a = model(a.unsqueeze(0))[0, -1]
        expected_b = model(b.unsqueeze(0))[0, -1]
        torch.testing.assert_close(packed, torch.stack([expected_a, expected_b]), atol=1e-6, rtol=1e-5)
        a_tail = torch.tensor([16, 17, 18])
        b_tail = torch.tensor([20, 19])
        packed_tail = model.forward_packed([(a_tail, first), (b_tail, second)])
        full_a = model(torch.cat((a, a_tail)).unsqueeze(0))[0, -1]
        full_b = model(torch.cat((b, b_tail)).unsqueeze(0))[0, -1]
        torch.testing.assert_close(packed_tail, torch.stack([full_a, full_b]), atol=1e-6, rtol=1e-5)
    assert first.length == 18 and second.length == 7
    assert len(first.block_table) == 2 and len(second.block_table) == 1


def test_exhaustion_rolls_back_every_reservation():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    first = model.create_paged_cache(pool, capacity=32)
    second = model.create_paged_cache(pool, capacity=32)
    with torch.inference_mode():
        model(torch.arange(1, 17).unsqueeze(0), cache=first)
        model(torch.tensor([[1]]), cache=second)
        with pytest.raises(OutOfBlocks):
            model.forward_packed([(torch.tensor([2]), second), (torch.tensor([17]), first)])
        assert first.length == 16 and second.length == 1 and pool.allocated_blocks == 2
        assert first._pending_length is None and second._pending_length is None
        first.reset()
        result = model.forward_packed([(torch.tensor([2]), second)])
        expected = model(torch.tensor([[1, 2]]))[0, -1]
        torch.testing.assert_close(result[0], expected, atol=1e-6, rtol=1e-5)


def test_forward_failure_rolls_back_multiple_caches(monkeypatch):
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=3)
    first = model.create_paged_cache(pool, capacity=32)
    second = model.create_paged_cache(pool, capacity=32)
    with torch.inference_mode():
        model(torch.arange(1, 17).unsqueeze(0), cache=first)
        model(torch.tensor([[1]]), cache=second)
        original_blocks = (list(first.block_table), list(second.block_table))

        def fail(x):
            raise RuntimeError("injected packed failure")

        with monkeypatch.context() as patch:
            patch.setattr(model.model.layers[1].mlp, "forward", fail)
            with pytest.raises(RuntimeError, match="injected"):
                model.forward_packed([(torch.tensor([17]), first), (torch.tensor([2]), second)])
        assert first.length == 16 and second.length == 1 and pool.allocated_blocks == 2
        assert (first.block_table, second.block_table) == original_blocks
        packed = model.forward_packed([(torch.tensor([17]), first), (torch.tensor([2]), second)])
        expected_a = model(torch.arange(1, 18).unsqueeze(0))[0, -1]
        expected_b = model(torch.tensor([[1, 2]]))[0, -1]
        torch.testing.assert_close(packed, torch.stack([expected_a, expected_b]), atol=1e-6, rtol=1e-5)


def test_duplicate_cache_is_rejected_before_allocation():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    cache = model.create_paged_cache(pool, capacity=20)
    with torch.inference_mode(), pytest.raises(ValueError, match="distinct cache"):
        model.forward_packed([(torch.tensor([1]), cache), (torch.tensor([2]), cache)])
    assert cache.length == 0 and pool.allocated_blocks == 0


@pytest.mark.parametrize("pool_backend", ["lazy", "pooled"])
def test_mixed_prefill_and_decode_batch_matches_individual_forwards(pool_backend):
    """Padding must not leak: a 1-token decode, a fresh prefill and a mid-sequence chunk share one call."""
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=8, pool_backend=pool_backend)
    caches = [model.create_paged_cache(pool, capacity=24) for _ in range(3)]
    history = [torch.arange(1, 20), torch.tensor([], dtype=torch.long), torch.tensor([7, 8, 9])]
    chunks = [torch.tensor([20]), torch.arange(20, 31), torch.tensor([10, 11, 12, 13])]
    with torch.inference_mode():
        for tokens, cache in zip(history, caches):
            if tokens.numel():
                model(tokens.unsqueeze(0), cache=cache)
        packed = model.forward_packed(list(zip(chunks, caches)))
        expected = torch.stack([model(torch.cat((h, c)).unsqueeze(0))[0, -1] for h, c in zip(history, chunks)])
    torch.testing.assert_close(packed, expected, atol=1e-6, rtol=1e-5)
