"""Scheduler lifecycle, admission, preemption, and output invariants."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.scheduler import ContinuousScheduler
from test_kv_cache import make_tiny_model


def independent_greedy(model, prompt, count, stop_token=None):
    ids = torch.tensor([prompt], dtype=torch.long)
    generated = []
    with torch.inference_mode():
        for _ in range(count):
            token = int(model(ids, last_logits_only=True).argmax(dim=-1).item())
            generated.append(token)
            ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
            if token == stop_token:
                break
    return generated


def assert_event_stream_matches_requests(scheduler):
    for request in scheduler.requests.values():
        events = [e for e in scheduler.trace if e['kind'] == 'token' and e['request_id'] == request.request_id]
        assert [event['token_id'] for event in events] == request.generated
        assert [event['token_index'] for event in events] == list(range(len(request.generated)))


def test_preemption_recompute_and_no_duplicate_outputs():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    scheduler = ContinuousScheduler(model, pool, max_active=2, prefill_token_budget=32, prefill_chunk_size=16)
    prompts = [list(range(1, 16)), list(range(16, 31))]
    expected = [independent_greedy(model, prompt, 4) for prompt in prompts]
    first = scheduler.submit('first', prompts[0], 4)
    second = scheduler.submit('second', prompts[1], 4)
    scheduler.run_until_complete(max_iterations=50)
    assert [first.generated, second.generated] == expected
    assert any(e['kind'] == 'preempted' and e['request_id'] == 'second' and e['released_blocks'] > 0
               for e in scheduler.trace)
    assert any(e['kind'] == 'recomputed' and e['request_id'] == 'second' for e in scheduler.trace)
    assert any(e['kind'] == 'batch' and e['phase'] == 'decode' and len(e['request_ids']) == 2
               for e in scheduler.trace)
    assert_event_stream_matches_requests(scheduler)
    assert pool.allocated_blocks == 0 and first.status == second.status == 'finished'


def test_late_arrival_joins_while_existing_requests_decode():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=6)
    scheduler = ContinuousScheduler(model, pool, max_active=3, prefill_token_budget=32, prefill_chunk_size=8)
    initial = [scheduler.submit('a', [1, 2, 3], 6), scheduler.submit('b', [4, 5, 6, 7], 5)]
    scheduler.step()
    late = scheduler.submit('late', [8, 9], 3)
    events = scheduler.step()
    assert any(e['kind'] == 'batch' and e['phase'] == 'decode' and e['request_ids'] == ['a', 'b'] for e in events)
    assert any(e['kind'] == 'admitted' and e['request_id'] == 'late' for e in events)
    assert all(r.status != 'finished' for r in initial)
    scheduler.run_until_complete(max_iterations=50)
    for request in [*initial, late]:
        assert request.generated == independent_greedy(model, list(request.prompt_ids), request.max_new_tokens)
    assert_event_stream_matches_requests(scheduler)
    assert pool.allocated_blocks == 0


def test_chunked_prefill_stop_and_impossible_request_rejection():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=1)
    scheduler = ContinuousScheduler(model, pool, max_active=2, prefill_token_budget=4, prefill_chunk_size=4)
    prompt = list(range(1, 11))
    first_token = independent_greedy(model, prompt, 1)[0]
    request = scheduler.submit('stopped', prompt, 5, stop_token_id=first_token)
    with pytest.raises(ValueError, match='fit in the block pool'):
        scheduler.submit('impossible', list(range(1, 16)), 4)
    scheduler.run_until_complete(max_iterations=20)
    assert request.generated == [first_token] and request.finish_reason == 'stop'
    assert len([e for e in scheduler.trace if e['kind'] == 'prefill_chunk']) == 3
    assert pool.allocated_blocks == 0
    assert scheduler.step() == []


def test_preemption_during_chunked_prefill_restarts_cleanly():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    scheduler = ContinuousScheduler(model, pool, max_active=2, prefill_token_budget=32, prefill_chunk_size=16)
    first_prompt = list(range(1, 17))
    second_prompt = list(range(1, 21))
    first = scheduler.submit('older', first_prompt, 5)
    second = scheduler.submit('younger', second_prompt, 2)
    scheduler.run_until_complete(max_iterations=50)
    assert first.generated == independent_greedy(model, first_prompt, 5)
    assert second.generated == independent_greedy(model, second_prompt, 2)
    admissions = [e for e in scheduler.trace if e['kind'] == 'admitted' and e['request_id'] == 'younger']
    assert len(admissions) >= 2
    assert any(e['kind'] == 'preempted' and e['request_id'] == 'younger' for e in scheduler.trace)
    assert_event_stream_matches_requests(scheduler)
    assert pool.allocated_blocks == 0


def test_failed_batched_forward_can_be_retried_without_emission(monkeypatch):
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    scheduler = ContinuousScheduler(model, pool, max_active=2, prefill_token_budget=16, prefill_chunk_size=8)
    first = scheduler.submit('a', [1, 2], 2)
    second = scheduler.submit('b', [3, 4], 2)

    def fail(x):
        raise RuntimeError('injected scheduler forward failure')

    with monkeypatch.context() as patch:
        patch.setattr(model.model.layers[1].mlp, 'forward', fail)
        with pytest.raises(RuntimeError, match='injected'):
            scheduler.step()
    assert pool.allocated_blocks == 0
    assert first.cache.length == second.cache.length == 0
    assert first.generated == second.generated == []
    assert not any(e['kind'] == 'token' for e in scheduler.trace)
    scheduler.run_until_complete(max_iterations=20)
    assert first.generated == independent_greedy(model, [1, 2], 2)
    assert second.generated == independent_greedy(model, [3, 4], 2)
    assert_event_stream_matches_requests(scheduler)
    assert pool.allocated_blocks == 0


def test_cancel_and_forget_release_active_or_waiting_requests():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    scheduler = ContinuousScheduler(model, pool, max_active=1)
    first = scheduler.submit('first', [1, 2, 3], 3)
    waiting = scheduler.submit('waiting', [4], 2)
    scheduler.step()
    assert pool.allocated_blocks == 1 and first.status == 'decode'
    assert scheduler.cancel('first') and first.status == 'cancelled'
    assert pool.allocated_blocks == 0 and not scheduler.cancel('first')
    scheduler.forget('first')
    newest = scheduler.submit('newest', [5], 1)
    assert waiting.order < newest.order
    assert scheduler.cancel('waiting') and waiting.status == 'cancelled'
    scheduler.forget('waiting')
    scheduler.run_until_complete(max_iterations=10)
    assert newest.status == 'finished' and pool.allocated_blocks == 0
    scheduler.forget('newest')
    assert not scheduler.requests and scheduler.step() == []


def test_invalid_requests_rejected_without_allocating():
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=2)
    scheduler = ContinuousScheduler(model, pool)
    for prompt, count in [([], 1), ([33], 1), ([1], 0)]:
        with pytest.raises(ValueError):
            scheduler.submit('bad', prompt, count)
    scheduler.submit('unique', [1], 1)
    with pytest.raises(ValueError, match='new nonempty'):
        scheduler.submit('unique', [1], 1)
    assert pool.allocated_blocks == 0


def test_decode_and_prefill_share_one_forward_per_step(monkeypatch):
    model = make_tiny_model()
    pool = model.create_paged_allocator(max_blocks=6)
    scheduler = ContinuousScheduler(model, pool, max_active=3, prefill_token_budget=32, prefill_chunk_size=8)
    first = scheduler.submit('a', [1, 2, 3], 4)
    scheduler.step()  # prefill 'a'; it now decodes
    late = scheduler.submit('late', list(range(4, 14)), 3)
    calls = []
    original = model.forward_packed
    monkeypatch.setattr(model, 'forward_packed', lambda items: calls.append(len(items)) or original(items))
    events = scheduler.step()
    assert calls == [2]  # one forward: a's decode token and late's first prefill chunk
    assert any(e['kind'] == 'batch' and e['phase'] == 'decode' and e['request_ids'] == ['a'] for e in events)
    assert any(e['kind'] == 'batch' and e['phase'] == 'prefill' and e['request_ids'] == ['late'] for e in events)
    scheduler.run_until_complete(max_iterations=50)
    for request in (first, late):
        assert request.generated == independent_greedy(model, list(request.prompt_ids), request.max_new_tokens)
    assert_event_stream_matches_requests(scheduler)
    assert pool.allocated_blocks == 0
