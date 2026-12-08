"""Completion API contract tests with a small model and the real Qwen tokenizer."""
import asyncio
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.model import QwenForCausalLM
from inference_server.server import ServerSettings, create_app, resolve_attention_backend
from inference_server.server_worker import ClientChannel, post_all

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-0.5B"


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)


@pytest.fixture
def tiny_model():
    torch.manual_seed(19)
    return QwenForCausalLM({
        "model_type": "qwen2", "tie_word_embeddings": True, "hidden_act": "silu",
        "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
        "num_key_value_heads": 1, "num_hidden_layers": 2, "vocab_size": 151936,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 128,
    }).eval()


def expected_completion(model, tokenizer, prompt, max_tokens):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    generated = []
    with torch.inference_mode():
        for _ in range(max_tokens):
            token = int(model(ids, last_logits_only=True).argmax(dim=-1).item())
            generated.append(token)
            ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
            if token == tokenizer.eos_token_id:
                break
    text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    reason = "stop" if generated[-1] == tokenizer.eos_token_id else "length"
    return text, len(prompt_ids), len(generated), reason


def payload(model_id, **changes):
    value = {"model": model_id, "prompt": "Hello, café!", "max_tokens": 4, "temperature": 0}
    value.update(changes)
    return value


def test_nonstream_and_stream_match_independent_model(tiny_model, tokenizer):
    settings = ServerSettings(pool_blocks=4, max_active=2, max_output_tokens=16)
    expected, prompt_count, generated_count, finish_reason = expected_completion(tiny_model, tokenizer, "Hello, café!", 4)
    app = create_app(tiny_model, tokenizer, settings)
    with TestClient(app) as client:
        response = client.post('/v1/completions', json=payload(settings.model_id))
        assert response.status_code == 200
        result = response.json()
        assert result['object'] == 'text_completion' and result['model'] == settings.model_id
        assert result['id'].startswith('cmpl-') and isinstance(result['created'], int)
        assert result['choices'][0]['text'] == expected and result['choices'][0]['finish_reason'] == finish_reason
        assert result['usage'] == {'prompt_tokens': prompt_count, 'completion_tokens': generated_count,
                                   'total_tokens': prompt_count + generated_count}
        with client.stream('POST', '/v1/completions', json=payload(settings.model_id, stream=True)) as stream:
            assert stream.status_code == 200 and stream.headers['content-type'].startswith('text/event-stream')
            lines = [line for line in stream.iter_lines() if line]
        assert lines[-1] == 'data: [DONE]'
        import json
        events = [json.loads(line.removeprefix('data: ')) for line in lines[:-1]]
        assert ''.join(e['choices'][0]['text'] for e in events) == expected
        assert events[-1]['choices'][0]['finish_reason'] == finish_reason
        assert all(e['id'] == events[0]['id'] and e['model'] == settings.model_id for e in events)
        snapshot = app.state.worker.snapshot().result(timeout=10)
        assert snapshot['live_requests'] == 0 and snapshot['live_blocks'] == 0


def test_optional_token_ids_match_stream_and_full_completion(tiny_model, tokenizer):
    import json
    settings = ServerSettings(pool_blocks=4, max_active=2, max_output_tokens=16)
    app = create_app(tiny_model, tokenizer, settings)
    with TestClient(app) as client:
        body = payload(settings.model_id, return_token_ids=True)
        result = client.post('/v1/completions', json=body).json()
        assert result['prompt_token_ids'] == tokenizer.encode(body['prompt'], add_special_tokens=True)
        with client.stream('POST', '/v1/completions', json=dict(body, stream=True)) as stream:
            lines = [line for line in stream.iter_lines() if line and line != 'data: [DONE]']
        events = [json.loads(line.removeprefix('data: ')) for line in lines]
        stream_ids = [token for event in events for token in event['choices'][0]['token_ids']]
        assert stream_ids == result['choices'][0]['token_ids']
        assert events[0]['prompt_token_ids'] == result['prompt_token_ids']
        assert all(len(event['choices'][0]['token_ids']) <= 1 for event in events)
        assert ''.join(event['choices'][0]['text'] for event in events) == result['choices'][0]['text']


def test_eos_finishes_without_emitting_special_text(tiny_model, tokenizer, monkeypatch):
    original = tiny_model.forward_packed

    def force_eos(items):
        logits = original(items)
        logits.fill_(-1000)
        logits[:, tokenizer.eos_token_id] = 1000
        return logits

    monkeypatch.setattr(tiny_model, 'forward_packed', force_eos)
    settings = ServerSettings(pool_blocks=4, max_active=2, max_output_tokens=16)
    app = create_app(tiny_model, tokenizer, settings)
    with TestClient(app) as client:
        response = client.post('/v1/completions', json=payload(settings.model_id))
        result = response.json()
        assert response.status_code == 200
        assert result['choices'][0]['text'] == '' and result['choices'][0]['finish_reason'] == 'stop'
        assert result['usage']['completion_tokens'] == 1
        with client.stream('POST', '/v1/completions', json=payload(settings.model_id, stream=True)) as stream:
            lines = [line for line in stream.iter_lines() if line]
        import json
        event = json.loads(lines[0].removeprefix('data: '))
        assert event['choices'][0]['text'] == '' and event['choices'][0]['finish_reason'] == 'stop'
        assert lines[-1] == 'data: [DONE]'
        with client.stream('POST', '/v1/completions', json=payload(settings.model_id, stream=True, return_token_ids=True)) as stream:
            telemetry_lines = [line for line in stream.iter_lines() if line and line != 'data: [DONE]']
        telemetry = [json.loads(line.removeprefix('data: ')) for line in telemetry_lines]
        assert telemetry[0]['choices'][0]['text'] == ''
        assert telemetry[0]['choices'][0]['token_ids'] == [tokenizer.eos_token_id]
        assert telemetry[-1]['choices'][0]['finish_reason'] == 'stop'
        assert app.state.worker.snapshot().result(timeout=10)['live_blocks'] == 0


@pytest.mark.parametrize('changes,status,param', [
    ({'model': 'wrong'}, 404, 'model'),
    ({'prompt': ''}, 400, 'prompt'),
    ({'prompt': ['one', 'two']}, 400, 'prompt'),
    ({'max_tokens': 0}, 400, 'max_tokens'),
    ({'max_tokens': True}, 400, 'max_tokens'),
    ({'temperature': 0.7}, 400, 'temperature'),
    ({'temperature': True}, 400, 'temperature'),
    ({'n': 2}, 400, 'n'),
    ({'stream': 'yes'}, 400, 'stream'),
    ({'return_token_ids': 'yes'}, 400, 'return_token_ids'),
    ({'top_p': 1}, 400, 'top_p'),
])
def test_unsupported_inputs_are_explicit(tiny_model, tokenizer, changes, status, param):
    settings = ServerSettings(pool_blocks=4, max_active=2, max_output_tokens=16)
    app = create_app(tiny_model, tokenizer, settings)
    with TestClient(app) as client:
        response = client.post('/v1/completions', json=payload(settings.model_id, **changes))
        assert response.status_code == status
        assert response.json()['error']['param'] == param
        assert app.state.worker.snapshot().result(timeout=10)['live_blocks'] == 0


def test_malformed_json_and_impossible_pool_request(tiny_model, tokenizer):
    settings = ServerSettings(pool_blocks=1, max_active=1, max_output_tokens=64)
    app = create_app(tiny_model, tokenizer, settings)
    with TestClient(app) as client:
        bad = client.post('/v1/completions', content='{', headers={'content-type': 'application/json'})
        assert bad.status_code == 400 and bad.json()['error']['param'] == 'body'
        impossible = client.post('/v1/completions', json=payload(settings.model_id, max_tokens=40))
        assert impossible.status_code == 400 and impossible.json()['error']['param'] == 'max_tokens'
        snapshot = app.state.worker.snapshot().result(timeout=10)
        assert snapshot['live_requests'] == 0 and snapshot['live_blocks'] == 0


def test_bounded_channel_cancels_slow_consumer():
    class FakeWorker:
        def __init__(self):
            self.cancelled = []

        def cancel(self, request_id):
            self.cancelled.append(request_id)

    async def exercise():
        worker = FakeWorker()
        channel = ClientChannel(asyncio.get_running_loop(), worker, 'slow', max_buffer=1)
        channel._deliver({'kind': 'token', 'token_id': 1})
        channel._deliver({'kind': 'token', 'token_id': 2})
        event = await channel.events.get()
        assert event['kind'] == 'error' and worker.cancelled == ['slow']
        channel._deliver({'kind': 'token', 'token_id': 3})
        assert channel.events.empty()
    asyncio.run(exercise())


def test_one_step_of_events_crosses_threads_once_and_in_order():
    async def exercise():
        loop = asyncio.get_running_loop()
        calls = []
        original = loop.call_soon_threadsafe
        loop.call_soon_threadsafe = lambda *args: (calls.append(args), original(*args))[1]
        channels = [ClientChannel(loop, None, f'r{i}', max_buffer=8) for i in range(3)]
        post_all([(c, {'kind': 'token', 'token_id': i}) for i, c in enumerate(channels)]
                 + [(channels[0], {'kind': 'finished'})])
        await asyncio.sleep(0)
        assert len(calls) == 1
        assert [channels[0].events.get_nowait()['kind'] for _ in range(2)] == ['token', 'finished']
        assert channels[2].events.get_nowait()['token_id'] == 2
    asyncio.run(exercise())


def test_auto_attention_backend_picks_triton_only_on_cuda_pool(monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "triton" else real(name))
    assert resolve_attention_backend("auto", "cuda", "pooled") == "triton"
    assert resolve_attention_backend("auto", "cpu", "pooled") == "torch"
    assert resolve_attention_backend("auto", "cuda", "lazy") == "torch"
    assert resolve_attention_backend("torch", "cuda", "pooled") == "torch"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "triton" else real(name))
    assert resolve_attention_backend("auto", "cuda", "pooled") == "torch"
