"""CPU contract tests for the serial Hugging Face baseline service."""
import json
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from hf_reference_server import create_app
from inference_server.incremental_decoder import _BYTE_LEVEL_INVERSE


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen2.5-0.5B", local_files_only=True, use_fast=True)


def payload(prompt="a", max_tokens=4):
    return {"model": "test", "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0, "n": 1, "stream": True, "return_token_ids": True}


def read_events(response):
    lines = [line.removeprefix("data: ") for line in response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


class MockModel:
    device = torch.device("cpu")

    def __init__(self, output_ids, gate=None, fail=False):
        self.output_ids = output_ids
        self.gate = gate
        self.fail = fail
        self.started = threading.Event()
        self.calls = []
        self.finished = threading.Event()

    def generate(self, input_ids, streamer, max_new_tokens, stopping_criteria, **kwargs):
        self.calls.append(input_ids.tolist()[0])
        self.started.set()
        streamer.put(input_ids)
        if self.fail:
            raise RuntimeError("mock generation failure")
        for index, token_id in enumerate(self.output_ids[:max_new_tokens]):
            streamer.put(torch.tensor([token_id]))
            if index == 0 and self.gate is not None:
                assert self.gate.wait(10), "test gate timed out"
            if stopping_criteria(input_ids, None).any():
                break
        streamer.end()
        self.finished.set()


def test_split_utf8_eos_and_one_event_per_id(tokenizer):
    reverse = {value: char for char, value in _BYTE_LEVEL_INVERSE.items()}
    ids = [tokenizer.convert_tokens_to_ids(reverse[b]) for b in "😀".encode()] + [tokenizer.eos_token_id]
    model = MockModel(ids)
    with TestClient(create_app(model, tokenizer, model_id="test")) as client:
        events = read_events(client.post("/v1/completions", json=payload(max_tokens=5)))
    choices = [event["choices"][0] for event in events]
    assert events[0]["prompt_token_ids"] == tokenizer.encode("a", add_special_tokens=True)
    assert all("prompt_token_ids" not in event for event in events[1:])
    assert [choice["token_ids"] for choice in choices[:-1]] == [[token_id] for token_id in ids]
    assert "".join(choice["text"] for choice in choices) == "😀"
    assert choices[-2]["text"] == ""  # EOS is emitted as an ID, not silently dropped.
    assert choices[-1]["finish_reason"] == "stop" and choices[-1]["token_ids"] == []


def test_terminal_partial_flush(tokenizer):
    reverse = {value: char for char, value in _BYTE_LEVEL_INVERSE.items()}
    token_id = tokenizer.convert_tokens_to_ids(reverse[0xF0])
    with TestClient(create_app(MockModel([token_id]), tokenizer, model_id="test")) as client:
        choices = [e["choices"][0] for e in read_events(client.post("/v1/completions", json=payload(max_tokens=1)))]
    assert choices[0]["token_ids"] == [token_id] and choices[0]["text"] == ""
    assert choices[1]["text"] == "\ufffd" and choices[1]["finish_reason"] == "length"


def test_nonstream_returns_token_and_prompt_ids(tokenizer):
    token_id = tokenizer.encode("a", add_special_tokens=False)[0]
    ids = [token_id, tokenizer.eos_token_id]
    with TestClient(create_app(MockModel(ids), tokenizer, model_id="test")) as client:
        response = client.post("/v1/completions", json={**payload(max_tokens=2), "stream": False})
    assert response.status_code == 200
    result = response.json()
    assert result["prompt_token_ids"] == tokenizer.encode("a", add_special_tokens=True)
    assert result["choices"][0]["token_ids"] == ids
    assert result["choices"][0]["text"] == "a" and result["choices"][0]["finish_reason"] == "stop"


def test_generation_failure_is_error_event(tokenizer):
    with TestClient(create_app(MockModel([], fail=True), tokenizer, model_id="test")) as client:
        events = read_events(client.post("/v1/completions", json=payload()))
    assert len(events) == 1 and events[0]["error"]["code"] == "generation_error"
    assert "mock generation failure" in events[0]["error"]["message"]


def test_rejects_unsupported_payload(tokenizer):
    with TestClient(create_app(MockModel([]), tokenizer, model_id="test")) as client:
        for replacement in ({"stream": "yes"}, {"return_token_ids": False}, {"n": 2},
                            {"temperature": 0.1}, {"max_tokens": 0}, {"extra": True}):
            result = client.post("/v1/completions", json={**payload(), **replacement})
            assert result.status_code == 400 and "error" in result.json()
        assert client.post("/v1/completions", json={**payload(), "model": "wrong"}).status_code == 404


@contextmanager
def live_server(model, tokenizer):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    app = create_app(model, tokenizer, model_id="test")
    arrivals = []
    second_arrived = threading.Event()

    @app.middleware("http")
    async def observe_arrivals(request, call_next):
        arrivals.append(request.url.path)
        if len(arrivals) >= 2:
            second_arrived.set()
        return await call_next(request)

    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1/completions", second_arrived
    finally:
        if model.gate is not None:
            model.gate.set()
        server.should_exit = True
        thread.join(timeout=20)
        listener.close()
        assert not thread.is_alive()


def test_live_stream_is_serial_under_overlap(tokenizer):
    gate = threading.Event()
    token_id = tokenizer.encode("a", add_special_tokens=False)[0]
    model = MockModel([token_id, token_id], gate=gate)
    with live_server(model, tokenizer) as (url, second_arrived), ThreadPoolExecutor(max_workers=1) as pool:
        with httpx.Client(timeout=20) as first_client, httpx.Client(timeout=20) as second_client:
            with first_client.stream("POST", url, json=payload("a", 2)) as response:
                lines = response.iter_lines()
                first = json.loads(next(line.removeprefix("data: ") for line in lines if line.startswith("data: ")))
                assert first["choices"][0]["token_ids"] == [token_id]
                assert model.started.wait(5) and not model.finished.is_set()
                second = pool.submit(second_client.post, url, json=payload("b", 2))
                # The second request reaches the server but cannot enter generate yet.
                assert second_arrived.wait(5), "second request did not reach server"
                assert not model.finished.is_set() and len(model.calls) == 1
                gate.set()
                remaining = [line for line in lines if line.startswith("data: ")]
                assert remaining[-1] == "data: [DONE]"
            assert len(read_events(second.result(timeout=10))) == 3
    assert len(model.calls) == 2


def test_actual_hf_generate_callback_contract(tokenizer):
    torch.manual_seed(12)
    config = Qwen2Config(vocab_size=256, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=64, eos_token_id=tokenizer.eos_token_id,
                         pad_token_id=0)
    model = Qwen2ForCausalLM(config).eval()
    ids = tokenizer.encode("a", add_special_tokens=True)
    with torch.inference_mode():
        expected = model.generate(torch.tensor([ids]), max_new_tokens=4, do_sample=False,
                                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)[0, len(ids):].tolist()
    with TestClient(create_app(model, tokenizer, model_id="test")) as client:
        choices = [e["choices"][0] for e in read_events(client.post("/v1/completions", json=payload()))]
    assert [choice["token_ids"][0] for choice in choices[:-1]] == expected
    assert "".join(c["text"] for c in choices) == tokenizer.decode(expected, skip_special_tokens=True, clean_up_tokenization_spaces=False)
