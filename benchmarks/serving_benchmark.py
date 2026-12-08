"""Correctness-gated, token-observing closed-loop serving benchmark."""
import argparse
import asyncio
import hashlib
import json
import math
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.download_model import MODEL_ID, REVISION


class SSEParser:
    """Frame SSE without assigning distinct timestamps within one HTTPX body chunk."""
    def __init__(self):
        self.buffer = b''

    def feed(self, data):
        self.buffer = (self.buffer + data).replace(b'\r\n', b'\n')
        output = []
        while b'\n\n' in self.buffer:
            frame, self.buffer = self.buffer.split(b'\n\n', 1)
            lines = [line[5:].lstrip() for line in frame.split(b'\n') if line.startswith(b'data:')]
            if lines:
                output.append(b'\n'.join(lines).decode('utf-8'))
        return output


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[math.ceil(fraction * len(ordered)) - 1])


def read_workload(path, count):
    prompts = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(prompts) < count:
        raise ValueError('Workload has fewer prompts than requested')
    selected = prompts[:count]
    if len({entry['id'] for entry in selected}) != count:
        raise ValueError('Prompt IDs must be unique')
    if any(len(entry['token_ids']) != 128 for entry in selected):
        raise ValueError('Every prompt must contain exactly 128 recorded tokens')
    return selected


async def request_one(client, url, entry, max_tokens, expected=None):
    payload = {'model': MODEL_ID, 'prompt': entry['text'], 'max_tokens': max_tokens,
               'temperature': 0, 'n': 1, 'stream': True, 'return_token_ids': True}
    record = {'prompt_id': entry['id'], 'start_ns': time.perf_counter_ns(), 'token_ids': [],
              'token_times_ns': [], 'first_token_ns': None, 'grouped_token_events': 0,
              'prompt_token_ids': None, 'finish_reason': None, 'done': False, 'error': None}
    parser = SSEParser()
    try:
        async with client.stream('POST', url.rstrip('/') + '/v1/completions', json=payload,
                                 headers={'accept-encoding': 'identity'}) as response:
            response.raise_for_status()
            async for raw in response.aiter_raw():
                now = time.perf_counter_ns()
                frames = parser.feed(raw)
                token_events = []
                for frame in frames:
                    if frame == '[DONE]':
                        record['done'] = True
                        continue
                    message = json.loads(frame)
                    if 'error' in message:
                        raise RuntimeError(f"Server error: {message['error']}")
                    if not message.get('choices'):
                        continue
                    choice = message['choices'][0]
                    prompt_ids = message.get('prompt_token_ids', choice.get('prompt_token_ids'))
                    if prompt_ids is not None:
                        if record['prompt_token_ids'] is not None and record['prompt_token_ids'] != prompt_ids:
                            raise ValueError('Inconsistent prompt token IDs in stream')
                        record['prompt_token_ids'] = prompt_ids
                    token_ids = choice.get('token_ids')
                    if token_ids is None:
                        if choice.get('text') and choice.get('finish_reason') is None:
                            raise ValueError('Stream returned text without token-ID metadata')
                        token_ids = []
                    if not isinstance(token_ids, list) or any(type(t) is not int for t in token_ids):
                        raise ValueError('Invalid token-ID metadata')
                    token_events.extend(token_ids)
                    if choice.get('finish_reason') is not None:
                        record['finish_reason'] = choice['finish_reason']
                if token_events:
                    if record['first_token_ns'] is None:
                        record['first_token_ns'] = now
                    if len(token_events) > 1:
                        record['grouped_token_events'] += 1
                        record['token_times_ns'].extend([None] * len(token_events))
                    else:
                        record['token_times_ns'].append(now)
                    record['token_ids'].extend(token_events)
        record['end_ns'] = time.perf_counter_ns()
        if not record['done'] or record['first_token_ns'] is None:
            raise ValueError('Missing first token or final DONE frame')
        if record['finish_reason'] not in ('stop', 'length') or len(record['token_ids']) > max_tokens:
            raise ValueError('Invalid finish reason or generated token count')
        if record['prompt_token_ids'] != entry['token_ids']:
            raise ValueError('Server tokenized the prompt differently from the workload')
        if expected is not None:
            check_reference(record, expected)
    except Exception as exc:
        record['end_ns'] = time.perf_counter_ns()
        record['error'] = f'{type(exc).__name__}: {exc}'
    return record


def check_reference(record, expected):
    """Exact match, or (with near-tie margins) a first divergence where the reference was nearly tied.

    After the first differing token the two continuations have different contexts, so
    nothing after it is compared. A divergence is accepted only if the reference's top-1
    minus top-2 logit at that position is at most expected['near_tie_margin'].
    """
    got, want = record['token_ids'], expected['token_ids']
    if got == want and record['finish_reason'] == expected['finish_reason']:
        return
    index = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    margins, limit = expected.get('margins'), expected.get('near_tie_margin')
    margin = margins[index] if margins is not None and index < len(margins) else None
    if limit is None or margin is None or margin > limit:
        raise ValueError(f'Generated token IDs or finish reason differ from the reference at token {index}'
                         f' (reference top-2 logit margin: {margin})')
    record['diverged_at'], record['divergence_margin'] = index, margin


async def generate_gold(args, prompts):
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits, trust_env=False) as client:
        result = []
        for entry in tqdm(prompts, desc='Reference outputs', unit='request'):
            observed = await request_one(client, args.url, entry, args.max_tokens)
            if observed['error']:
                raise RuntimeError(f"{entry['id']}: {observed['error']}")
            result.append({'prompt_id': entry['id'], 'token_ids': observed['token_ids'],
                           'finish_reason': observed['finish_reason']})
    artifact = {'model': MODEL_ID, 'revision': REVISION, 'max_tokens': args.max_tokens,
                'workload': str(args.workload),
                'workload_sha256': hashlib.sha256(Path(args.workload).read_bytes()).hexdigest(),
                'command': shlex.join(['python', *sys.argv]), 'server_command': args.server_command,
                'outputs': result}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"Reference token outputs saved to {args.output}")


async def run_concurrency(client, url, prompts, gold, max_tokens, concurrency, repetition, progress):
    index_queue = asyncio.Queue()
    for index in range(len(prompts)):
        index_queue.put_nowait(index)
    records = [None] * len(prompts)
    beginning = time.perf_counter_ns()

    async def consumer():
        while not index_queue.empty():
            index = index_queue.get_nowait()
            record = await request_one(client, url, prompts[index], max_tokens, gold[prompts[index]['id']])
            record['repetition'] = repetition
            record['concurrency'] = concurrency
            records[index] = record
            progress.update(1)

    await asyncio.gather(*(consumer() for _ in range(min(concurrency, len(prompts)))))
    elapsed = (time.perf_counter_ns() - beginning) / 1e9
    return records, elapsed


def summarize(backend, concurrency, repetitions, records, durations, metadata):
    successful = [r for r in records if r['error'] is None]
    per_run = []
    for repetition, duration in enumerate(durations):
        token_count = sum(len(r['token_ids']) for r in successful if r['repetition'] == repetition)
        per_run.append(token_count / duration)
    ttft = [(r['first_token_ns'] - r['start_ns']) / 1e6 for r in successful]
    intervals = [(later - earlier) / 1e6 for r in successful
                 for earlier, later in zip(r['token_times_ns'], r['token_times_ns'][1:])
                 if earlier is not None and later is not None]
    grouped = sum(r['grouped_token_events'] for r in successful)
    valid = len(successful) == len(records) and grouped == 0 and bool(intervals)
    return {'backend': backend, 'concurrency': concurrency, 'repeats': repetitions,
            'attempted': len(records), 'succeeded': len(successful), 'failed': len(records) - len(successful),
            'output_tokens': sum(len(r['token_ids']) for r in successful),
            'throughput_median_tps': float(statistics.median(per_run)),
            'ttft_p50_ms': percentile(ttft, .5), 'ttft_p99_ms': percentile(ttft, .99),
            'itl_p50_ms': percentile(intervals, .5) if valid else None,
            'itl_p99_ms': percentile(intervals, .99) if valid else None,
            'ttft_samples': len(ttft), 'itl_samples': len(intervals),
            'grouped_token_events': grouped, 'timing_valid': valid,
            'near_tie_divergences': sum(r.get('diverged_at') is not None for r in successful),
            'prompt_tokens': 128, 'max_new_tokens': metadata['max_tokens'], 'dtype': metadata.get('dtype', 'float32'),
            'model': MODEL_ID, 'revision': REVISION, 'hardware': metadata['hardware'],
            'command': metadata['command'], 'server_command': metadata['server_command']}


def update_metrics(rows, metadata, artifacts):
    marker = f"# Milestone 6 serving benchmark ({metadata['backend']})"
    def value(number):
        return 'not observable' if number is None else f'{number:.6f}'
    lines = [marker, '', f"- Hardware: {metadata['hardware']}; NVIDIA driver: {metadata['driver']}; model: {MODEL_ID}, revision `{REVISION}`.",
             '- Settings: float32, greedy, EOS enabled, prefix caching disabled; one backend on the GPU at a time.',
             f"- Workload: {metadata['requests']} fixed real-text prompts, each 128 tokens; maximum {metadata['max_tokens']} generated tokens; "
             f"{metadata['repeats']} repetitions per concurrency and {metadata['warmups']} separate warm-up requests.",
             '- Each backend first passed a per-prompt token-ID and finish-reason check against the Hugging Face greedy reference.',
             '- Throughput is the median of repetition-level output-token counts divided by first-submission-to-last-completion time. '
             'TTFT and ITL percentiles are pooled across requests using the nearest-rank definition; ITL excludes the first token. '
             'TTFT is client-observed first token arrival. If multiple tokens occur in one HTTPX body chunk, their individual arrival '
             'intervals cannot be resolved and ITL percentiles are not reported for that configuration.', '',
             '| Concurrency | Successful / attempted | Output tokens | Median throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | Observable ITL samples | Grouped token chunks |',
             '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    if metadata['backend'] == 'hf-generate':
        lines.insert(4, '- Reference implementation: one serial `generate()` worker using eager attention, with TF32 disabled.')
    for r in rows:
        lines.append(f"| {r['concurrency']} | {r['succeeded']} / {r['attempted']} | {r['output_tokens']} | "
                     f"{r['throughput_median_tps']:.6f} | {value(r['ttft_p50_ms'])} | {value(r['ttft_p99_ms'])} | "
                     f"{value(r['itl_p50_ms'])} | {value(r['itl_p99_ms'])} | {r['ttft_samples']} | "
                     f"{r['itl_samples']} | {r['grouped_token_events']} |")
    lines += ['', f"- Server software: {metadata['server_versions']}.",
              f"- Workload file: `{metadata['workload']}`; SHA-256 `{metadata['workload_sha256']}`; gold reference: `{metadata['gold']}`.",
              f"- Raw traces and per-repetition durations: `{artifacts}`.",
              f"- Gold reference server command: `{metadata['gold_server_command']}`.",
              f"- Gold generation command: `{metadata['gold_command']}`.",
              f"- Measured server command: `{metadata['server_command']}`."]
    for resume_command in metadata.get('resume_commands', []):
        lines.append(f"- Resume command: `{resume_command}`.")
    lines += ['', 'Run from the repository root:', '', '```sh', metadata['command'], '```', '']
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


async def record_table(rows, table):
    receipt = await table.write(rows, row_ids=[f"{row['backend']}:c{row['concurrency']}" for row in rows])
    await table.flush()
    print('Benchmark evidence:', receipt)


async def run_benchmark(args, prompts):
    gold_doc = json.loads(Path(args.gold).read_text(encoding='utf-8'))
    if gold_doc['model'] != MODEL_ID or gold_doc['revision'] != REVISION or gold_doc['max_tokens'] != args.max_tokens:
        raise ValueError('Reference output metadata does not match the requested model and generation limit')
    workload_hash = hashlib.sha256(Path(args.workload).read_bytes()).hexdigest()
    if gold_doc.get('workload_sha256') != workload_hash:
        raise ValueError('Reference outputs belong to different workload bytes')
    gold = {row['prompt_id']: row for row in gold_doc['outputs']}
    if args.gold_margins:
        if args.near_tie_margin is None or args.near_tie_margin < 0:
            raise ValueError('--gold-margins needs a non-negative --near-tie-margin')
        margins_doc = json.loads(Path(args.gold_margins).read_text(encoding='utf-8'))
        if margins_doc['gold_sha256'] != hashlib.sha256(Path(args.gold).read_bytes()).hexdigest():
            raise ValueError('Reference margins were computed for a different reference file')
        for row in margins_doc['outputs']:
            gold[row['prompt_id']] = {**gold[row['prompt_id']], 'margins': row['margins'],
                                      'near_tie_margin': args.near_tie_margin}
    if any(entry['id'] not in gold for entry in prompts):
        raise ValueError('Reference outputs missing workload prompts')
    nvidia = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    metadata = {'backend': args.backend, 'requests': len(prompts), 'max_tokens': args.max_tokens,
                'repeats': args.repeats, 'warmups': args.warmups, 'hardware': nvidia, 'driver': driver,
                'workload': str(args.workload), 'workload_sha256': workload_hash, 'gold': str(args.gold),
                'gold_command': gold_doc['command'], 'gold_server_command': gold_doc['server_command'],
                'server_versions': args.server_versions, 'server_command': args.server_command,
                'command': shlex.join(['python', *sys.argv]), 'dtype': args.dtype,
                'gold_margins': args.gold_margins, 'near_tie_margin': args.near_tie_margin,
                'client_keepalive': not args.no_keepalive}
    metadata['gold_sha256'] = hashlib.sha256(Path(args.gold).read_bytes()).hexdigest()
    metadata['concurrency'] = args.concurrency
    artifact_path = Path(args.output)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    traces = {}
    if artifact_path.exists():
        if not args.resume:
            raise ValueError('Output already exists; use --resume or choose a new output')
        previous = json.loads(artifact_path.read_text(encoding='utf-8'))
        keys = ('backend', 'requests', 'max_tokens', 'repeats', 'warmups', 'hardware', 'driver',
                'workload_sha256', 'gold_sha256', 'server_command', 'server_versions', 'concurrency',
                'dtype', 'near_tie_margin')
        if any(previous['metadata'].get(key) != metadata[key] for key in keys):
            raise ValueError('Checkpoint settings differ from this run')
        previous['metadata'].setdefault('resume_commands', []).append(metadata['command'])
        metadata, traces = previous['metadata'], previous['traces']
    elif args.resume:
        raise ValueError('No output checkpoint exists to resume')

    def save_checkpoint():
        temporary = artifact_path.with_suffix(artifact_path.suffix + '.tmp')
        temporary.write_text(json.dumps({'metadata': metadata, 'traces': traces}, ensure_ascii=False) + '\n', encoding='utf-8')
        temporary.replace(artifact_path)

    table, existing = None, {}
    if args.table_id:
        import qualia
        table = qualia.table(table_id=args.table_id)
        snapshot = await table.read()
        existing = dict(zip(snapshot['row_ids'], snapshot['rows']))
        if not args.resume and any(f"{args.backend}:c{c}" in existing for c in args.concurrency):
            raise ValueError('Benchmark rows already exist; use the original checkpoint with --resume')
    # httpcore hands out reused keep-alive connections slowly when a whole closed-loop batch
    # starts at once (requests reach the server over ~1 s instead of ~0.1 s); --no-keepalive avoids it.
    keepalive = 0 if args.no_keepalive else max(args.concurrency)
    limits = httpx.Limits(max_connections=max(args.concurrency), max_keepalive_connections=keepalive)
    rows = []
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits, trust_env=False) as client:
        for entry in tqdm(prompts, desc='Correctness gate', unit='request'):
            observed = await request_one(client, args.url, entry, args.max_tokens, gold[entry['id']])
            if observed['error']:
                raise RuntimeError(f"{entry['id']}: {observed['error']}; received={observed['token_ids']}; expected={gold[entry['id']]['token_ids']}")
        for entry in prompts[:args.warmups]:
            warmed = await request_one(client, args.url, entry, args.max_tokens, gold[entry['id']])
            if warmed['error']:
                raise RuntimeError(f"Warm-up failed: {warmed['error']}")
        for concurrency in args.concurrency:
            saved = traces.setdefault(str(concurrency), {'elapsed_seconds': [], 'requests': []})
            records, durations = saved['requests'], saved['elapsed_seconds']
            if len(durations) > args.repeats or len(records) != len(durations) * len(prompts):
                raise ValueError('Incomplete or malformed benchmark checkpoint')
            with tqdm(total=len(prompts) * args.repeats, initial=len(records),
                      desc=f'{args.backend} concurrency {concurrency}', unit='request') as bar:
                for repetition in range(len(durations), args.repeats):
                    observed, elapsed = await run_concurrency(client, args.url, prompts, gold, args.max_tokens, concurrency, repetition, bar)
                    records.extend(observed)
                    durations.append(elapsed)
                    save_checkpoint()
            row = summarize(args.backend, concurrency, args.repeats, records, durations, metadata)
            row_id = f"{args.backend}:c{concurrency}"
            if row_id in existing:
                if existing[row_id] != row:
                    raise ValueError(f'Captured row differs from checkpoint: {row_id}')
            elif table is not None:
                await record_table([row], table)
            rows.append(row)
            if args.write_metrics:
                update_metrics(rows, metadata, str(artifact_path))
            failures = [r for r in records if r['error']]
            if failures:
                print(f"{args.backend} concurrency {concurrency}: {len(failures)} failures; first: {failures[0]['error']}")
    print(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('gold', 'run'):
        child = sub.add_parser(name)
        child.add_argument('--url', required=True)
        child.add_argument('--workload', required=True)
        child.add_argument('--requests', type=int, default=64)
        child.add_argument('--max-tokens', type=int, default=32)
        child.add_argument('--timeout', type=float, default=600.0)
        child.add_argument('--output', required=True)
        child.add_argument('--server-command', required=True)
    run = sub.choices['run']
    run.add_argument('--backend', required=True)
    run.add_argument('--gold', required=True)
    run.add_argument('--concurrency', type=int, nargs='+', default=[1, 8, 32, 64])
    run.add_argument('--repeats', type=int, default=3)
    run.add_argument('--warmups', type=int, default=4)
    run.add_argument('--server-versions', required=True)
    run.add_argument('--table-id', help='Optional: also save summary rows to this Qualia table (requires the qualia package)')
    run.add_argument('--resume', action='store_true')
    run.add_argument('--write-metrics', action='store_true')
    run.add_argument('--no-keepalive', action='store_true', help='Open a new connection per request')
    run.add_argument('--dtype', default='float32', help='Server dtype, recorded in the results')
    run.add_argument('--gold-margins', help='Reference top-2 logit margins (benchmarks/gold_margins.py); '
                                            'enables the near-tie check')
    run.add_argument('--near-tie-margin', type=float,
                     help='Largest reference top-2 logit margin at which a first divergence is accepted')
    args = parser.parse_args()
    if args.requests < 1 or args.max_tokens < 1 or args.timeout <= 0:
        parser.error('requests, max-tokens and timeout must be positive')
    if args.mode == 'run' and (args.repeats < 1 or args.warmups < 0 or any(c < 1 for c in args.concurrency)
                               or len(set(args.concurrency)) != len(args.concurrency)):
        parser.error('repeats and distinct concurrency values must be positive; warmups cannot be negative')
    prompts = read_workload(args.workload, args.requests)
    if args.mode == 'gold':
        asyncio.run(generate_gold(args, prompts))
    else:
        asyncio.run(run_benchmark(args, prompts))


if __name__ == '__main__':
    main()
