"""Recover pooled-serving results from recorded traces, capture them and write METRICS."""
import argparse
import asyncio
import json
from pathlib import Path

import qualia
from serving_benchmark import summarize


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table-id', help='Use an existing empty or matching comparison table')
    args = parser.parse_args()
    inputs = []
    for implementation in ('torch', 'triton'):
        trace_path = Path(f'artifacts/milestone7-{implementation}-traces.json')
        snapshot_path = Path(f'artifacts/milestone7-{implementation}-cache.json')
        trace = json.loads(trace_path.read_text(encoding='utf-8'))
        snapshot = json.loads(snapshot_path.read_text(encoding='utf-8'))
        inputs.append((implementation, trace, snapshot))
    shared = ('requests', 'max_tokens', 'repeats', 'warmups', 'hardware', 'driver', 'workload_sha256', 'gold_sha256', 'concurrency')
    if any(inputs[0][1]['metadata'][key] != inputs[1][1]['metadata'][key] for key in shared):
        raise ValueError('Benchmark configurations differ')
    if inputs[0][2]['reserved_bytes'] != inputs[1][2]['reserved_bytes']:
        raise ValueError('Pooled storage differs')
    rows = []
    for implementation, trace, snapshot in inputs:
        meta = trace['metadata']
        for concurrency in meta['concurrency']:
            observed = trace['traces'][str(concurrency)]
            runs, requests = observed['elapsed_seconds'], observed['requests']
            if len(runs) != meta['repeats'] or len(requests) != meta['requests'] * meta['repeats']:
                raise ValueError('Incomplete trace')
            result = summarize(meta['backend'], concurrency, meta['repeats'], requests, runs, meta)
            if result['failed']:
                raise ValueError(f"Failed requests in {implementation}: {result['failed']}")
            rows.append({'implementation': implementation, 'mode': 'closed-loop-serving',
                         'concurrency': concurrency, 'repeats': meta['repeats'],
                         'prompt_tokens': result['prompt_tokens'], 'max_new_tokens': meta['max_tokens'],
                         'throughput_tps': result['throughput_median_tps'],
                         'ttft_p50_ms': result['ttft_p50_ms'], 'ttft_p99_ms': result['ttft_p99_ms'],
                         'itl_p50_ms': result['itl_p50_ms'], 'itl_p99_ms': result['itl_p99_ms'],
                         'ttft_samples': result['ttft_samples'], 'itl_samples': result['itl_samples'],
                         'grouped_token_events': result['grouped_token_events'],
                         'attempted': result['attempted'], 'succeeded': result['succeeded'],
                         'output_tokens': result['output_tokens'], 'correctness_passed': result['failed'] == 0,
                         'reserved_bytes': snapshot['reserved_bytes'], 'live_blocks': snapshot['live_blocks'],
                         'hardware': meta['hardware'], 'command': meta['command'],
                         'server_command': meta['server_command']})
    types = {'implementation': 'str', 'mode': 'str', 'concurrency': 'int', 'repeats': 'int',
             'prompt_tokens': 'int', 'max_new_tokens': 'int', 'throughput_tps': 'float',
             'ttft_p50_ms': 'float', 'ttft_p99_ms': 'float', 'itl_p50_ms': 'float', 'itl_p99_ms': 'float',
             'ttft_samples': 'int', 'itl_samples': 'int', 'grouped_token_events': 'int',
             'attempted': 'int', 'succeeded': 'int', 'output_tokens': 'int', 'correctness_passed': 'bool',
             'reserved_bytes': 'int', 'live_blocks': 'int', 'hardware': 'str', 'command': 'str', 'server_command': 'str'}
    nullable = {'ttft_p50_ms', 'ttft_p99_ms', 'itl_p50_ms', 'itl_p99_ms'}
    if args.table_id:
        table = qualia.table(table_id=args.table_id)
    else:
        table = await qualia.Table.create(title='Pooled attention serving comparison', columns=[
            {'name': key, 'type': kind, 'nullable': key in nullable} for key, kind in types.items()])
    ids = [f"{r['implementation']}:{r['mode']}:c{r['concurrency']}" for r in rows]
    current = await table.read()
    old = dict(zip(current['row_ids'], current['rows']))
    missing = [(row, row_id) for row, row_id in zip(rows, ids) if row_id not in old]
    if any(old[row_id] != row for row, row_id in zip(rows, ids) if row_id in old):
        raise ValueError('Existing evidence rows disagree with traces')
    if missing:
        receipt = await table.write([row for row, _ in missing], row_ids=[row_id for _, row_id in missing])
        await table.flush()
        print('Evidence receipt:', receipt)
    captured = await table.read()
    table_id = captured['table_id']
    Path('artifacts/milestone7-comparison.json').write_text(json.dumps({'table_id': table_id, 'rows': rows}, indent=2) + '\n')
    value = lambda x: 'not observable' if x is None else f'{x:.6f}'
    meta = inputs[0][1]['metadata']
    lines = ['# Milestone 7 pooled attention serving comparison', '',
             'For a fresh measurement, choose new output paths for the traces and snapshots to preserve the recorded artifacts. The commands below are the exact commands used for these runs; the benchmark refuses to overwrite an existing trace.', '',
             f"- Hardware: {meta['hardware']}; driver {meta['driver']}; model Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.",
             f"- Float32, TF32 disabled, greedy decoding, EOS enabled, prefix caching disabled; {meta['requests']} real-text prompts of 128 tokens; maximum {meta['max_tokens']} new tokens; {meta['repeats']} repetitions and {meta['warmups']} sequential warm-up requests.",
             '- Both implementations use the same preallocated pool, scheduler, KV writes and HTTP service; only the attention backend changes. Each service ran alone on the GPU.',
             '- Correctness checks compare prompt IDs, generated token IDs and finish reasons with the independent Hugging Face gold reference before and during timed requests.',
             '- Throughput is the median of repetition-level output tokens divided by elapsed time from first submission through last completion. TTFT and ITL are client-observed pooled nearest-rank percentiles; unresolvable grouped chunks make ITL unreported.',
             '- Reserved bytes are the preallocated key and value tensor sizes, not CUDA allocator reservation or peak process memory. Live blocks are sampled once after each entire backend run, not peak occupancy.', '',
             '| Attention | Concurrency | Successful / attempted | Output tokens | Throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | ITL samples | Grouped chunks | Pool bytes | Post-run live blocks |',
             '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        lines.append(f"| {r['implementation']} | {r['concurrency']} | {r['succeeded']} / {r['attempted']} | {r['output_tokens']} | {value(r['throughput_tps'])} | {value(r['ttft_p50_ms'])} | {value(r['ttft_p99_ms'])} | {value(r['itl_p50_ms'])} | {value(r['itl_p99_ms'])} | {r['ttft_samples']} | {r['itl_samples']} | {r['grouped_token_events']} | {r['reserved_bytes']} | {r['live_blocks']} |")
    lines += ['', f"- Workload: `{meta['workload']}`, SHA-256 `{meta['workload_sha256']}`; gold reference: `{meta['gold']}`; model and gold-generation details are in milestone 6 above.",
              f"- Evidence table: `{table_id}`; recovery command: `python benchmarks/report_pooled_comparison.py --table-id {table_id}`."]
    for implementation, trace, snapshot in inputs:
        m = trace['metadata']
        lines += ['', f"## {implementation} reproduction", '', f"- Software: {m['server_versions']}.",
                  f"- Raw request traces: `artifacts/milestone7-{implementation}-traces.json`.",
                  f"- Post-run cache snapshot: `artifacts/milestone7-{implementation}-cache.json` (UTC {snapshot['captured_utc']}).",
                  '', 'From `inference-server`, run the server and then the benchmark in another shell:', '', '```sh', m['server_command'], m['command'],
                  f'python benchmarks/capture_pooled_cache.py --output artifacts/milestone7-{implementation}-cache.json', '```']
    path = Path('METRICS.md')
    text = path.read_text(encoding='utf-8')
    marker = '# Milestone 7 pooled attention serving comparison'
    if marker in text:
        text = text[:text.index(marker)].rstrip()
    path.write_text(text.rstrip() + '\n\n' + '\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Wrote METRICS.md using captured table {table_id}')


if __name__ == '__main__':
    asyncio.run(main())
