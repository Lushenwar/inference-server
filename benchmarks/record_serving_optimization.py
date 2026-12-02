"""Capture a validated serving trace as one optimization leaderboard row."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import qualia
from serving_benchmark import summarize


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', required=True)
    parser.add_argument('--cache-snapshot', required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--approach', required=True)
    parser.add_argument('--layer', type=int, required=True)
    parser.add_argument('--table-id', default='C-8a37cfde315a')
    parser.add_argument('--bind', action='store_true')
    args = parser.parse_args()
    trace = json.loads(Path(args.trace).read_text(encoding='utf-8'))
    cache = json.loads(Path(args.cache_snapshot).read_text(encoding='utf-8'))
    meta = trace['metadata']
    if (meta['requests'], meta['max_tokens'], meta['repeats'], meta['warmups'], meta['concurrency']) != (64, 32, 3, 4, [8]):
        raise ValueError('Trace does not match fixed experiment protocol')
    for key, path in [('workload_sha256', 'data/wikitext2-qwen-128.jsonl'), ('gold_sha256', 'artifacts/milestone6-hf-gold.json')]:
        if meta[key] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise ValueError(f'Input hash mismatch for {key}')
    if cache['live_requests'] or cache['live_blocks']:
        raise ValueError('Cache snapshot is not idle')
    saved = trace['traces']['8']
    if len(saved['requests']) != meta['requests'] * meta['repeats'] or len(saved['elapsed_seconds']) != meta['repeats']:
        raise ValueError('Trace is incomplete')
    r = summarize(meta['backend'], 8, meta['repeats'], saved['requests'], saved['elapsed_seconds'], meta)
    if r['failed']:
        raise ValueError('Candidate failed token-ID or finish-reason checks')
    row = {'throughput_tps': r['throughput_median_tps'], 'ttft_p99_ms': r['ttft_p99_ms'],
           'itl_p99_ms': r['itl_p99_ms'], 'correctness_passed': True, 'pool_bytes': cache['reserved_bytes'],
           'output_tokens': r['output_tokens'], 'concurrency': 8, 'requests': meta['requests'],
           'repeats': meta['repeats'], 'hardware': meta['hardware'], 'command': meta['command'],
           'server_command': meta['server_command'], 'approach': args.approach,
           'layer': args.layer, 'task_id': args.task_id}
    table = qualia.table(table_id=args.table_id)
    existing = await table.read()
    indexed = dict(zip(existing['row_ids'], existing['rows']))
    if args.task_id in indexed:
        if indexed[args.task_id] != row:
            raise ValueError('Existing row differs from recorded observations')
    else:
        receipt = await table.write([row], row_ids=[args.task_id])
        await table.flush()
        print('Evidence receipt:', receipt)
    if args.bind:
        for name in ('throughput_tps', 'ttft_p99_ms', 'itl_p99_ms'):
            if row[name] is not None:
                await table.bind_output(args.task_id, name, row_ids=[args.task_id], columns=[name])
    print('Recorded leaderboard row:', json.dumps(row, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
