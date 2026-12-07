"""Correctness checks for the opt-in fixed pool and Triton attention."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.paged_cache import PagedKVCache
from inference_server.paged_pool import PooledBlockAllocator
from test_kv_cache import make_tiny_model
from inference_server.scheduler import ContinuousScheduler
from test_server import tiny_model, tokenizer

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def reference(q, k, v, old_length):
    copies = q.shape[1] // k.shape[1]
    scores = torch.matmul(q.transpose(0, 1), k[0].repeat_interleave(copies, dim=0).transpose(-1, -2))
    scores /= math.sqrt(q.shape[-1])
    pos = torch.arange(q.shape[0], device=q.device) + old_length
    mask = torch.arange(k.shape[2], device=q.device)[None, :] > pos[:, None]
    probabilities = scores.masked_fill(mask, float('-inf')).softmax(dim=-1, dtype=torch.float32)
    return torch.matmul(probabilities.to(q.dtype), v[0].repeat_interleave(copies, dim=0)).transpose(0, 1)


@cuda
def test_fragmented_packed_attention_boundaries_and_gqa():
    from inference_server.triton_paged_attention import paged_attention
    torch.manual_seed(17)
    pool = PooledBlockAllocator(1, 2, 128, 20, device='cuda', dtype=torch.float32, attention_backend='triton')
    # Interleave reservations so the first sequence has a noncontiguous table.
    a, b = (PagedKVCache(pool, 80) for _ in range(2))
    with torch.inference_mode():
        for cache, length in [(a, 15), (b, 16), (a, 18), (b, 17)]:
            cache.begin_append(length)
            kv = torch.randn(1, 2, length, 128, device='cuda')
            cache.append_layer(0, kv, kv)
            cache.finish_append()
        assert a.block_table == [0, 2, 3]
        for lengths in [(1, 1), (15, 16), (1, 1)]:
            segments = list(zip(lengths, [a, b]))
            queries, expected = [], []
            for n, cache in segments:
                q = torch.randn(n, 8, 128, device='cuda')
                key = torch.randn(1, 2, n, 128, device='cuda')
                value = torch.randn_like(key)
                cache.begin_append(n)
                k, v = cache.append_layer(0, key, value)
                queries.append(q)
                expected.append(reference(q, k, v, cache.length))
            actual = paged_attention(torch.cat(queries), segments, 0)
            torch.testing.assert_close(actual, torch.cat(expected), atol=2e-6, rtol=1e-5)
            for _, cache in segments:
                cache.finish_append()
        a.reset()
        b.reset()
    assert pool.allocated_blocks == 0 and pool.available_blocks == pool.max_blocks


@cuda
@pytest.mark.parametrize('length', [1, 15, 16, 17, 31, 32, 33, 65])
def test_prefill_causal_boundaries(length):
    from inference_server.triton_paged_attention import paged_attention
    torch.manual_seed(length)
    pool = PooledBlockAllocator(1, 2, 32, 5, device='cuda', dtype=torch.float32, attention_backend='triton')
    cache = PagedKVCache(pool, 80)
    cache.begin_append(length)
    q = torch.randn(length, 4, 32, device='cuda')
    k, v = torch.randn(1, 2, length, 32, device='cuda'), torch.randn(1, 2, length, 32, device='cuda')
    gathered_k, gathered_v = cache.append_layer(0, k, v)
    actual = paged_attention(q, [(length, cache)], 0)
    torch.testing.assert_close(actual, reference(q, gathered_k, gathered_v, 0), atol=2e-6, rtol=1e-5)
    cache.finish_append()
    cache.reset()


@cuda
@pytest.mark.parametrize('backend', ['torch', 'triton'])
def test_pooled_scheduler_preemption_and_reset(backend):
    model = make_tiny_model().cuda()
    pool = model.create_paged_allocator(2, pool_backend='pooled', attention_backend=backend)
    scheduler = ContinuousScheduler(model, pool, max_active=2, prefill_token_budget=32, prefill_chunk_size=16)
    prompts = [list(range(1, 16)), list(range(16, 31))]
    requests = [scheduler.submit(str(i), prompt, 4) for i, prompt in enumerate(prompts)]
    expected = []
    with torch.inference_mode():
        for prompt in prompts:
            ids = torch.tensor([prompt], device='cuda')
            tokens = []
            for _ in range(4):
                token = model(ids, last_logits_only=True).argmax(dim=-1)
                tokens.append(int(token.item()))
                ids = torch.cat((ids, token), dim=1)
            expected.append(tokens)
    scheduler.run_until_complete(50)
    assert [request.generated for request in requests] == expected
    assert any(event['kind'] == 'preempted' for event in scheduler.trace)
    assert any(event['kind'] == 'recomputed' for event in scheduler.trace)
    assert pool.allocated_blocks == 0 and pool.available_blocks == 2
    assert pool.live_tensor_bytes == pool.keys.nbytes + pool.values.nbytes


@cuda
def test_packed_rotary_matches_torch_with_ragged_offsets():
    torch.manual_seed(29)
    model = make_tiny_model().cuda()
    pools = [model.create_paged_allocator(12, pool_backend='pooled', attention_backend=b)
             for b in ('torch', 'triton')]
    caches = [[model.create_paged_cache(pool, 32) for _ in range(2)] for pool in pools]
    chunks = [(torch.arange(1, 16, device='cuda'), torch.arange(16, 23, device='cuda')),
              (torch.arange(23, 26, device='cuda'), torch.arange(26, 44, device='cuda') % 32),
              (torch.tensor([12], device='cuda'), torch.tensor([13], device='cuda'))]
    with torch.inference_mode():
        for left, right in chunks:
            logits = [model.forward_packed([(left, group[0]), (right, group[1])]) for group in caches]
            torch.testing.assert_close(logits[0], logits[1], atol=1e-5, rtol=1e-5)
            assert torch.equal(logits[0].argmax(-1), logits[1].argmax(-1))
        for group in caches:
            for cache in group:
                cache.reset()
    assert all(pool.allocated_blocks == 0 for pool in pools)


@cuda
def test_single_sequence_triton_matches_pooled_torch():
    model = make_tiny_model().cuda()
    pools = [model.create_paged_allocator(2, pool_backend='pooled', attention_backend=b) for b in ('torch', 'triton')]
    caches = [model.create_paged_cache(pool, 32) for pool in pools]
    ids = torch.arange(1, 25, device='cuda').unsqueeze(0)
    with torch.inference_mode():
        for start, end in [(0, 15), (15, 19), (19, 24)]:
            logits = [model(ids[:, start:end], cache=cache) for cache in caches]
            torch.testing.assert_close(logits[0], logits[1], atol=1e-6, rtol=1e-5)
    for cache in caches:
        cache.reset()


@cuda
@pytest.mark.parametrize('backend', ['torch', 'triton'])
def test_pooled_server_token_telemetry(tiny_model, tokenizer, backend):
    import json
    from fastapi.testclient import TestClient
    from inference_server.server import ServerSettings, create_app
    model = tiny_model.cuda()
    settings = ServerSettings(pool_blocks=4, pool_backend='pooled', attention_backend=backend)
    prompt = 'Hello, café!'
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    expected = []
    ids = torch.tensor([prompt_ids], device='cuda')
    with torch.inference_mode():
        for _ in range(4):
            token = model(ids, last_logits_only=True).argmax(-1)
            expected.append(int(token.item()))
            ids = torch.cat((ids, token), dim=1)
            if expected[-1] == tokenizer.eos_token_id:
                break
    app = create_app(model, tokenizer, settings)
    body = {'model': settings.model_id, 'prompt': prompt, 'max_tokens': 4,
            'temperature': 0, 'return_token_ids': True}
    with TestClient(app) as client:
        response = client.post('/v1/completions', json=body)
        assert response.status_code == 200
        result = response.json()
        assert result['prompt_token_ids'] == prompt_ids
        assert result['choices'][0]['token_ids'] == expected
        with client.stream('POST', '/v1/completions', json=dict(body, stream=True)) as stream:
            assert stream.status_code == 200
            lines = [line for line in stream.iter_lines() if line and line != 'data: [DONE]']
        events = [json.loads(line.removeprefix('data: ')) for line in lines]
        assert events[0]['prompt_token_ids'] == prompt_ids
        assert [token for event in events for token in event['choices'][0]['token_ids']] == expected
        snapshot = app.state.worker.snapshot().result(timeout=10)
        assert snapshot['live_blocks'] == 0 and snapshot['live_requests'] == 0
