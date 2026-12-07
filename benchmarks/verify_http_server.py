"""Exercise real Qwen completions, SSE, overlap, and disconnect over loopback HTTP."""
import argparse
import asyncio
import json
import platform
import shlex
import socket
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import fastapi
import httpx
import torch
import transformers
import uvicorn
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.download_model import MODEL_ID, REVISION
from inference_server.incremental_decoder import IncrementalDecoder
from inference_server.server import ServerSettings, create_app
from inference_server.weights import load_model

MODEL_DIR = Path("models/Qwen2.5-0.5B")
PROMPTS = ("The capital of France is", "A cat says")


def hardware_name(device):
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    first_cpu = Path('/proc/cpuinfo').read_text().split('\n\n', 1)[0]
    fields = dict(line.split(':', 1) for line in first_cpu.splitlines() if ':' in line)
    fields = {key.strip(): value.strip() for key, value in fields.items()}
    name = fields.get('model name', '')
    if name and name.lower() != 'unknown':
        return name
    vendor = fields.get('vendor_id', 'unknown vendor')
    return (f"{vendor} {platform.machine()} virtual CPU (model name unavailable; "
            f"family {fields.get('cpu family', 'unknown')}, model {fields.get('model', 'unknown')})")


def baseline(model, tokenizer, prompt, max_tokens, device):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    tokens = []
    with torch.inference_mode():
        for _ in range(max_tokens):
            token = int(model(context, last_logits_only=True).argmax(dim=-1).item())
            tokens.append(token)
            context = torch.cat((context, torch.tensor([[token]], dtype=torch.long, device=device)), dim=1)
            if token == tokenizer.eos_token_id:
                break
    return {"text": tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            "prompt_tokens": len(prompt_ids), "completion_tokens": len(tokens), "tokens": tokens,
            "finish_reason": "stop" if tokens[-1] == tokenizer.eos_token_id else "length"}


class ForwardGate:
    """Pause a selected real forward to prove streaming/overlap ordering."""
    def __init__(self, model):
        self.original = model.forward_packed
        self.entered = threading.Event()
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.block_at = None
        self.calls = 0

    def arm(self, block_at):
        with self.lock:
            self.block_at = block_at
            self.calls = 0
            self.entered.clear()
            self.release.clear()

    def forward(self, items):
        with self.lock:
            self.calls += 1
            block = self.calls == self.block_at
        if block:
            self.entered.set()
            if not self.release.wait(120):
                raise RuntimeError('verification gate timed out')
        return self.original(items)


async def wait_event(event, label):
    if not await asyncio.to_thread(event.wait, 120):
        raise AssertionError(f'{label} timed out')


async def next_sse(lines):
    async for line in lines:
        if line.startswith('data: '):
            return line[6:]
    raise AssertionError('SSE ended without the expected data frame')


def snapshot(worker):
    return worker.snapshot().result(timeout=120)


def row(name, requests, checked, matches, done, early_checked, early_passed,
        disconnects, cancelled, batches, state):
    return {"scenario": name, "http_requests": requests, "responses_checked": checked,
            "responses_matched": matches, "sse_done_count": done, "early_stream_checks": early_checked,
            "early_stream_passed": early_passed, "disconnects": disconnects,
            "cancellations_verified": cancelled,
            "max_batch_sequences": max((len(item['request_ids']) for item in batches), default=0),
            "live_requests_after": state['live_requests'], "live_blocks_after": state['live_blocks']}


async def exercise_http(url, app, settings, gate, watched, submitted, cancelled, batches, expected, max_tokens, smoke):
    rows = []
    phases = 2 if smoke else 4
    payload = {"model": settings.model_id, "prompt": PROMPTS[0], "max_tokens": max_tokens, "temperature": 0}
    timeout = httpx.Timeout(120.0)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        with tqdm(total=phases, desc='Real HTTP scenarios', unit='scenario') as progress:
            start = len(batches)
            response = await client.post(url + '/v1/completions', json=payload)
            result = response.json()
            assert response.status_code == 200
            assert result['choices'][0]['text'] == expected[0]['text']
            assert result['choices'][0]['finish_reason'] == expected[0]['finish_reason']
            assert result['usage'] == {'prompt_tokens': expected[0]['prompt_tokens'],
                                       'completion_tokens': expected[0]['completion_tokens'],
                                       'total_tokens': expected[0]['prompt_tokens'] + expected[0]['completion_tokens']}
            state = await asyncio.to_thread(snapshot, app.state.worker)
            assert state['live_requests'] == state['live_blocks'] == 0
            rows.append(row('nonstream', 1, 1, 1, 0, 0, 0, 0, 0, batches[start:], state))
            progress.update(1)

            start = len(batches)
            gate.arm(2)
            async with client.stream('POST', url + '/v1/completions', json=dict(payload, stream=True)) as response:
                assert response.status_code == 200 and response.headers['content-type'].startswith('text/event-stream')
                lines = response.aiter_lines()
                first = json.loads(await next_sse(lines))
                assert first['choices'][0]['text'] and first['choices'][0]['finish_reason'] is None
                await wait_event(gate.entered, 'stream decode gate')
                assert not gate.release.is_set()
                gate.release.set()
                pieces = [first]
                while True:
                    data = await next_sse(lines)
                    if data == '[DONE]':
                        break
                    pieces.append(json.loads(data))
                assert all(p['id'] == first['id'] for p in pieces)
                assert ''.join(p['choices'][0]['text'] for p in pieces) == expected[0]['text']
                assert pieces[-1]['choices'][0]['finish_reason'] == expected[0]['finish_reason']
            state = await asyncio.to_thread(snapshot, app.state.worker)
            assert state['live_requests'] == state['live_blocks'] == 0
            rows.append(row('stream', 1, 1, 1, 1, 1, 1, 0, 0, batches[start:], state))
            progress.update(1)
            if smoke:
                return rows

            start = len(batches)
            gate.arm(1)
            submitted.clear()
            watched['target'] = watched['count'] + 2
            task_a = asyncio.create_task(client.post(url + '/v1/completions', json=payload))
            task_b = asyncio.create_task(client.post(url + '/v1/completions', json=dict(payload, prompt=PROMPTS[1])))
            await wait_event(gate.entered, 'overlap forward gate')
            await wait_event(submitted, 'overlapping submissions')
            gate.release.set()
            responses = await asyncio.gather(task_a, task_b)
            for index, response in enumerate(responses):
                assert response.status_code == 200
                result = response.json()
                assert result['choices'][0]['text'] == expected[index]['text']
                assert result['choices'][0]['finish_reason'] == expected[index]['finish_reason']
            state = await asyncio.to_thread(snapshot, app.state.worker)
            assert state['live_requests'] == state['live_blocks'] == 0
            overlap = row('concurrent', 2, 2, 2, 0, 0, 0, 0, 0, batches[start:], state)
            assert overlap['max_batch_sequences'] >= 2
            rows.append(overlap)
            progress.update(1)

            start = len(batches)
            gate.arm(2)
            cancelled.clear()
            async with client.stream('POST', url + '/v1/completions', json=dict(payload, stream=True)) as response:
                lines = response.aiter_lines()
                first = json.loads(await next_sse(lines))
                assert first['choices'][0]['text']
                await wait_event(gate.entered, 'disconnect decode gate')
                request_id = first['id']
            channel = watched['channels'][request_id]
            await wait_event(channel.closed_event, 'stream disconnect')
            gate.release.set()
            await wait_event(cancelled, 'request cancellation')
            state = await asyncio.to_thread(snapshot, app.state.worker)
            assert state['live_requests'] == state['live_blocks'] == 0
            rows.append(row('disconnect', 1, 0, 0, 0, 1, 1, 1, 1, batches[start:], state))
            progress.update(1)
    return rows


def update_metrics(rows, metadata, baselines):
    marker = f"# Milestone 5 completions API correctness ({metadata['device'].upper()})"
    lines = [marker, "",
             f"- Run time (UTC): {metadata['run_time']}",
             f"- Hardware: {metadata['hardware']} (device: {metadata['device']}); PyTorch threads: {metadata['threads']}.",
             f"- Model: {MODEL_ID}, revision `{REVISION}`",
             f"- Software: Python {platform.python_version()}, PyTorch {torch.__version__}, Transformers {transformers.__version__}, "
             f"FastAPI {fastapi.__version__}, Uvicorn {uvicorn.__version__}, HTTPX {httpx.__version__}.",
             f"- Settings: float32; TF32 disabled; greedy decoding; max tokens {metadata['max_tokens']}; "
             f"pool {metadata['pool_blocks']} blocks; max active {metadata['max_active']}; "
             f"prefill budget {metadata['prefill_budget']}; prefill chunk {metadata['prefill_chunk']}; "
             f"event buffer {metadata['event_buffer']}; max inflight {metadata['max_inflight']}.",
             "- Loopback HTTP used real Qwen weights. Baselines independently recomputed the entire prefix. "
             "A test-only gate paused an actual forward to verify early streaming, overlapping submissions and disconnect cleanup.", ""]
    for index, result in enumerate(baselines):
        lines.append(f"- Prompt: {PROMPTS[index]} (prompt tokens: {result['prompt_tokens']}; "
                     f"baseline completion tokens: {result['completion_tokens']}; finish reason: {result['finish_reason']}).")
    lines += ["", "| Scenario | HTTP requests | Complete responses matched | SSE done markers | Early-stream checks passed | Disconnect cancellations verified | Max batch sequences | Live requests after | Live blocks after |",
              "| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['http_requests']} | {r['responses_matched']} of {r['responses_checked']} | "
                     f"{r['sse_done_count']} | {r['early_stream_passed']} of {r['early_stream_checks']} | "
                     f"{r['cancellations_verified']} of {r['disconnects']} | {r['max_batch_sequences']} | "
                     f"{r['live_requests_after']} | {r['live_blocks_after']} |")
    lines += ["", "Run from the repository root after installing dependencies and downloading the model:",
              "", "```sh", metadata['command'], "```", ""]
    section = '\n'.join(lines)
    path = Path('METRICS.md')
    previous = path.read_text(encoding='utf-8') if path.exists() else ''
    start = previous.find(marker)
    if start < 0:
        updated = previous.rstrip() + '\n\n' + section
    else:
        end = previous.find('\n# Milestone ', start + len(marker))
        updated = previous[:start] + section + (previous[end:] if end >= 0 else '')
    path.write_text(updated, encoding='utf-8')


async def record_evidence(rows, metadata):
    import qualia
    table = qualia.table('qwen-milestone-5-http-verification', title='Completions HTTP verification')
    records = [dict(row, hardware=metadata['hardware'], device=metadata['device'], model=MODEL_ID,
                    revision=REVISION, dtype='float32', command=metadata['command']) for row in rows]
    receipt = await table.write(records)
    await table.flush()
    print('HTTP verification evidence:', receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-tokens', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--write-metrics', action='store_true')
    parser.add_argument('--record-evidence', action='store_true', help="Optional: also save results to a Qualia results store (requires the qualia package)")
    args = parser.parse_args()
    if args.threads < 1 or args.max_tokens < (2 if args.smoke else 3):
        parser.error('threads must be positive; max-tokens must be at least 2 for smoke and 3 for the full test')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model = load_model(MODEL_DIR, device=args.device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    prompts = PROMPTS[:1] if args.smoke else PROMPTS
    baselines = [baseline(model, tokenizer, prompt, args.max_tokens, args.device)
                 for prompt in tqdm(prompts, desc='Independent real-model references', unit='prompt')]
    if not IncrementalDecoder(tokenizer).push(baselines[0]['tokens'][0]):
        raise AssertionError('First reference token has no immediately streamable text')
    gate = ForwardGate(model)
    model.forward_packed = gate.forward
    settings = ServerSettings(pool_blocks=16, max_active=4, max_output_tokens=max(16, args.max_tokens), event_buffer=64)
    app = create_app(model, tokenizer, settings)
    batches, watched = [], {'count': 0, 'target': None, 'channels': {}}
    submitted, cancelled = threading.Event(), threading.Event()
    original_submit = app.state.worker.submit
    original_deliver = app.state.worker._deliver_step
    original_cancel = app.state.worker.scheduler.cancel

    def observe_submit(*values):
        future = original_submit(*values)
        watched['count'] += 1
        watched['channels'][values[0]] = values[4]
        if watched['target'] is not None and watched['count'] >= watched['target']:
            submitted.set()
        return future

    def observe_batches(events):
        batches.extend(event for event in events if event['kind'] == 'batch')
        original_deliver(events)

    def observe_cancel(request_id):
        result = original_cancel(request_id)
        if result:
            cancelled.set()
        return result

    app.state.worker.submit = observe_submit
    app.state.worker._deliver_step = observe_batches
    app.state.worker.scheduler.cancel = observe_cancel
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
        if not started.wait(120):
            raise RuntimeError('HTTP server startup timed out')
        rows = asyncio.run(exercise_http(f'http://127.0.0.1:{port}', app, settings, gate,
                                         watched, submitted, cancelled, batches, baselines, args.max_tokens, args.smoke))
    finally:
        gate.release.set()
        server.should_exit = True
        thread.join(timeout=120)
        listener.close()
        if thread.is_alive():
            raise RuntimeError('HTTP server shutdown timed out')
    metadata = {'run_time': datetime.now(timezone.utc).isoformat(), 'device': args.device,
                'hardware': hardware_name(args.device), 'threads': args.threads, 'max_tokens': args.max_tokens,
                'pool_blocks': settings.pool_blocks, 'max_active': settings.max_active,
                'prefill_budget': settings.prefill_token_budget, 'prefill_chunk': settings.prefill_chunk_size,
                'event_buffer': settings.event_buffer, 'max_inflight': settings.max_inflight,
                'command': shlex.join(['python', *sys.argv])}
    if args.write_metrics:
        update_metrics(rows, metadata, baselines)
    if args.record_evidence:
        asyncio.run(record_evidence(rows, metadata))
    print(json.dumps({'scenarios': rows, 'metadata': metadata}, indent=2))
    print('PASS: real-model HTTP scenarios matched and cleaned up')


if __name__ == '__main__':
    main()
