"""Network-level SSE, disconnect, and concurrent-client tests on a small model."""
import json
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import httpx
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.server import ServerSettings, create_app
from inference_server.server_worker import ClientChannel
from test_server import tiny_model, tokenizer


@contextmanager
def running_server(model, tokenizer, monkeypatch, expected_submissions=1):
    """Run an actual loopback server and hold the first or second model call."""
    gate = threading.Event()
    blocked = threading.Event()
    closed = threading.Event()
    cancelled = threading.Event()
    submitted = threading.Event()
    calls = []
    target_token = tokenizer.encode('A', add_special_tokens=False)[0]
    original_forward = model.forward_packed
    block_at = 1 if expected_submissions > 1 else 2

    def controlled_forward(items):
        calls.append(None)
        if len(calls) == block_at:
            blocked.set()
            if not gate.wait(15):
                raise RuntimeError('network test gate timed out')
        logits = original_forward(items)
        logits.fill_(-1000)
        logits[:, target_token] = 1000
        return logits

    monkeypatch.setattr(model, 'forward_packed', controlled_forward)
    settings = ServerSettings(pool_blocks=16, max_active=8, event_buffer=64, max_output_tokens=32)
    app = create_app(model, tokenizer, settings)
    original_submit = app.state.worker.submit
    submitted_ids = []

    def observe_submit(*args):
        future = original_submit(*args)
        submitted_ids.append(args[0])
        if len(submitted_ids) >= expected_submissions:
            submitted.set()
        return future

    monkeypatch.setattr(app.state.worker, 'submit', observe_submit)
    original_cancel = app.state.worker.scheduler.cancel

    def observe_cancel(request_id):
        result = original_cancel(request_id)
        if result:
            cancelled.set()
        return result

    monkeypatch.setattr(app.state.worker.scheduler, 'cancel', observe_cancel)
    original_close = ClientChannel.close

    def observe_close(channel):
        original_close(channel)
        closed.set()

    monkeypatch.setattr(ClientChannel, 'close', observe_close)
    batches = []
    original_deliver = app.state.worker._deliver_step

    def observe_batches(events):
        batches.extend(event for event in events if event['kind'] == 'batch')
        original_deliver(events)

    monkeypatch.setattr(app.state.worker, '_deliver_step', observe_batches)
    started = threading.Event()
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original_lifespan(application):
            started.set()
            yield

    app.router.lifespan_context = lifespan
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(('127.0.0.1', 0))
    listener.listen(128)
    listener.setblocking(False)
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level='error', lifespan='on'))
    thread = threading.Thread(target=server.run, kwargs={'sockets': [listener]}, daemon=True)
    thread.start()
    try:
        assert started.wait(15), 'server startup timed out'
        yield f'http://127.0.0.1:{port}', app, settings, gate, blocked, closed, cancelled, submitted, batches
    finally:
        gate.set()
        server.should_exit = True
        thread.join(timeout=20)
        listener.close()
        assert not thread.is_alive(), 'server shutdown timed out'


def first_data_line(lines):
    return next(line for line in lines if line.startswith('data: '))


def test_sse_chunk_arrives_before_generation_finishes(tiny_model, tokenizer, monkeypatch):
    with running_server(tiny_model, tokenizer, monkeypatch) as (url, app, settings, gate, blocked, _, _, _, _):
        with httpx.Client(timeout=20) as client:
            with client.stream('POST', url + '/v1/completions', json={
                'model': settings.model_id, 'prompt': 'Hello!', 'max_tokens': 4, 'temperature': 0, 'stream': True
            }) as response:
                assert response.status_code == 200
                lines = response.iter_lines()
                first = json.loads(first_data_line(lines).removeprefix('data: '))
                assert first['choices'][0]['text'] == 'A' and first['choices'][0]['finish_reason'] is None
                assert blocked.wait(10) and not gate.is_set()
                gate.set()
                remaining = [line for line in lines if line.startswith('data: ')]
        assert remaining[-1] == 'data: [DONE]'
        events = [first] + [json.loads(line.removeprefix('data: ')) for line in remaining[:-1]]
        assert ''.join(event['choices'][0]['text'] for event in events) == 'AAAA'
        assert events[-1]['choices'][0]['finish_reason'] == 'length'
        snapshot = app.state.worker.snapshot().result(timeout=10)
        assert snapshot['live_requests'] == snapshot['live_blocks'] == 0


def test_disconnect_cancels_and_releases_blocks(tiny_model, tokenizer, monkeypatch):
    with running_server(tiny_model, tokenizer, monkeypatch) as (url, app, settings, gate, blocked, closed, cancelled, _, _):
        with httpx.Client(timeout=20) as client:
            with client.stream('POST', url + '/v1/completions', json={
                'model': settings.model_id, 'prompt': 'Hello!', 'max_tokens': 12, 'temperature': 0, 'stream': True
            }) as response:
                assert json.loads(first_data_line(response.iter_lines()).removeprefix('data: '))['choices'][0]['text'] == 'A'
                assert blocked.wait(10)
            assert closed.wait(10), 'stream did not close on disconnect'
            gate.set()
            assert cancelled.wait(10), 'worker did not cancel disconnected request'
        snapshot = app.state.worker.snapshot().result(timeout=10)
        assert snapshot['live_requests'] == 0 and snapshot['live_blocks'] == 0


def test_nonstream_disconnect_cancels_and_releases_blocks(tiny_model, tokenizer, monkeypatch):
    with running_server(tiny_model, tokenizer, monkeypatch) as (url, app, settings, gate, blocked, closed, cancelled, _, _):
        port = int(url.rsplit(':', 1)[1])
        body = json.dumps({'model': settings.model_id, 'prompt': 'Hello!', 'max_tokens': 12, 'temperature': 0}).encode()
        connection = socket.create_connection(('127.0.0.1', port), timeout=10)
        try:
            header = (f'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n'
                      f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n').encode()
            connection.sendall(header + body)
            assert blocked.wait(10)
        finally:
            connection.close()
        assert closed.wait(10), 'non-streaming request did not close on disconnect'
        gate.set()
        assert cancelled.wait(10), 'worker did not cancel disconnected request'
        snapshot = app.state.worker.snapshot().result(timeout=10)
        assert snapshot['live_requests'] == 0 and snapshot['live_blocks'] == 0


def test_overlapping_http_clients_share_batched_worker(tiny_model, tokenizer, monkeypatch):
    count = 4
    with running_server(tiny_model, tokenizer, monkeypatch, expected_submissions=count) as (url, app, settings, gate, blocked, _, _, submitted, batches):
        barrier = threading.Barrier(count)

        def call(index):
            with httpx.Client(timeout=20) as client:
                barrier.wait(timeout=10)
                response = client.post(url + '/v1/completions', json={
                    'model': settings.model_id, 'prompt': f'Hello {index}!', 'max_tokens': 4, 'temperature': 0
                })
                return response.status_code, response.json()

        with ThreadPoolExecutor(max_workers=count) as executor:
            futures = [executor.submit(call, index) for index in range(count)]
            assert blocked.wait(10) and submitted.wait(10)
            gate.set()
            results = [future.result(timeout=20) for future in futures]
        assert all(status == 200 and data['choices'][0]['text'] == 'AAAA' for status, data in results)
        assert any(len(event['request_ids']) > 1 for event in batches)
        snapshot = app.state.worker.snapshot().result(timeout=10)
        assert snapshot['live_requests'] == snapshot['live_blocks'] == 0
