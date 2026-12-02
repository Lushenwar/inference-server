"""Write recorded HTTP optimization comparisons to METRICS.md."""
import asyncio
import json
import shlex
from pathlib import Path

import qualia


def fmt(value):
    return 'not observable' if value is None else f'{value:.6f}'


async def main():
    rows = (await qualia.table(table_id='C-8a37cfde315a').read())['rows']
    if not rows:
        raise ValueError('No recorded comparison rows')
    lines = ['# Milestone 8 HTTP optimization comparison', '',
             '- Each row is a separately run L4, float32, pooled Triton service using the pinned Qwen checkpoint and the 64-prompt real WikiText workload from milestone 7; max 32 output tokens, greedy EOS, no prefix caching, concurrency 8, three repeats, four warmups, and one service at a time.',
             '- Each request was checked against the independent gold token IDs and finish reason. Median output throughput is repetition-level token count divided by first-submission-to-last-completion time. Client-observed p99 values use nearest-rank pooling; inter-token latency is not reported if token events coalesce.',
             '- Pool bytes are preallocated KV tensor storage, not peak device or process memory. Trace files include the exact software versions, settings, request outcomes and individual arrival times.',
             '- The original baseline was recorded before integration changed root `model.py`; reproduce its server with `python experiments/milestone8-baseline/benchmarks/pooled_reference_server.py` and the same flags. The commands below record what actually ran at measurement time.', '',
             '| Approach | Output tokens | Throughput (tokens/s) | TTFT p99 (ms) | ITL p99 (ms) | Pool bytes | Correct |',
             '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for r in sorted(rows, key=lambda x: (x['layer'], x['approach'])):
        lines.append(f"| {r['approach']} | {r['output_tokens']} | {fmt(r['throughput_tps'])} | {fmt(r['ttft_p99_ms'])} | {fmt(r['itl_p99_ms'])} | {r['pool_bytes']} | {r['correctness_passed']} |")
    lines += ['', '- Captured comparison table: `C-8a37cfde315a`. For fresh measurements use a new `--output` path to preserve original traces.', '']
    for r in sorted(rows, key=lambda x: (x['layer'], x['approach'])):
        cmd = shlex.split(r['command'])
        output = cmd[cmd.index('--output') + 1]
        trace = json.loads(Path(output).read_text(encoding='utf-8'))
        measured = trace['traces'][str(r['concurrency'])]
        lines += [f"## {r['approach']}", '', f"- Hardware: {r['hardware']}; raw trace: `{output}`; task: `{r['task_id']}`.",
                  f"- Server software: {trace['metadata']['server_versions']}.", '',
                  '| Repetition | Output tokens | Wall time (s) | Throughput (tokens/s) |', '| ---: | ---: | ---: | ---: |']
        for rep, elapsed in enumerate(measured['elapsed_seconds']):
            count = sum(len(x['token_ids']) for x in measured['requests'] if x['repetition'] == rep and x['error'] is None)
            lines.append(f'| {rep + 1} | {count} | {elapsed:.6f} | {count / elapsed:.6f} |')
        lines += ['', '- Run the server and then the client in another shell, from `inference-server`:', '',
                  '```sh', r['server_command'], r['command'], '```', '']
    path = Path('METRICS.md')
    text = path.read_text(encoding='utf-8')
    marker = '# Milestone 8 HTTP optimization comparison'
    if marker in text:
        start = text.index(marker)
        end = text.find('\n# Milestone ', start + len(marker))
        text = text[:start].rstrip() + (text[end:] if end >= 0 else '')
    path.write_text(text.rstrip() + '\n\n' + '\n'.join(lines), encoding='utf-8')
    print('Updated METRICS.md from captured comparison')


if __name__ == '__main__':
    asyncio.run(main())
