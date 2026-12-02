"""Build a cited research note directly from captured serving benchmark rows."""
import argparse
import asyncio
from pathlib import Path

import qualia

TABLE_ID = 'C-e16323864ce6'
LABELS = {'hf-generate': 'Hugging Face generate (serial)', 'handwritten': 'Hand-written server',
          'vllm': 'vLLM'}


def number(value):
    return 'not observable' if value is None else f'{value:.6f}'


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='serving-benchmark-analysis.md')
    parser.add_argument('--expected-backends', nargs='+', default=['handwritten', 'hf-generate', 'vllm'])
    args = parser.parse_args()
    snapshot = await qualia.table(table_id=TABLE_ID).read()
    rows = [r for r in snapshot['rows'] if r['backend'] in args.expected_backends]
    if not rows:
        raise RuntimeError('No captured serving benchmark rows are available')
    settings = {(r['model'], r['revision'], r['hardware'], r['dtype'], r['prompt_tokens'], r['max_new_tokens']) for r in rows}
    if len(settings) != 1:
        raise ValueError('Captured rows do not share model, device, dtype and workload settings')
    model, revision, hardware, dtype, prompt_tokens, max_tokens = next(iter(settings))
    claim = f'[[claim:{TABLE_ID}]]'
    lines = ['---', 'qualia: writeup', '---', '', '# Qwen serving benchmark', '',
             '## Question and scope', '',
             f'This comparison measures closed-loop serving of {model} at several levels of client concurrency on {hardware}, '
             f'using {dtype} arithmetic and the pinned checkpoint revision `{revision}`. {claim}',
             f'The fixed real-text workload uses prompts of {prompt_tokens} tokens and requests up to {max_tokens} generated tokens, '
             f'with greedy decoding and EOS enabled. {claim}',
             'The source, selection method and licensing caveat are documented in [[file:inference-server/data/wikitext2-workload.md]].', '',
             '## Measurement', '',
             'Each backend runs alone on the GPU. The Hugging Face reference is a serial `generate()` service with eager attention; '
             'the hand-written server uses continuous batching and gathered paged attention. [[claim:C-db165e3ec8d9]] '
             'The vLLM process, when available, is an independently installed service. '
             'Token-ID checks against the independent reference precede the measured requests.',
             'Throughput is the median across repeated runs of generated tokens divided by the elapsed interval from first submission '
             'to last completion. Time to first token (TTFT) runs from client submission to the first token event. '
             'Inter-token latency (ITL) uses intervals within each request. Percentiles use the nearest-rank definition; '
             'sample counts and grouped token chunks are shown because individual arrival times cannot be recovered from a grouped chunk.', '',
             '## Results', '',
             '| Backend | Concurrency | Successful / attempted | Output tokens | Median throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | Observable ITL samples | Grouped token chunks |',
             '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in sorted(rows, key=lambda r: (r['concurrency'], r['backend'])):
        lines.append(f"| {LABELS.get(row['backend'], row['backend'])} | {row['concurrency']} | {row['succeeded']} / {row['attempted']} | "
                     f"{row['output_tokens']} | {number(row['throughput_median_tps'])} | {number(row['ttft_p50_ms'])} | "
                     f"{number(row['ttft_p99_ms'])} | {number(row['itl_p50_ms'])} | {number(row['itl_p99_ms'])} | "
                     f"{row['ttft_samples']} | {row['itl_samples']} | {row['grouped_token_events']} |")
    lines += ['', f'Table: Client-observed serving metrics for the fixed workload. [live] {claim}', '']
    missing = sorted(set(args.expected_backends) - {r['backend'] for r in rows})
    if missing:
        lines.append(f"The following requested backends have no captured benchmark row: {', '.join(missing)}. {claim}")
    for concurrency in sorted({r['concurrency'] for r in rows}):
        group = [r for r in rows if r['concurrency'] == concurrency]
        if len(group) > 1 and all(r['failed'] == 0 for r in group):
            winner = max(group, key=lambda r: r['throughput_median_tps'])
            lines.append(f"Among the measured backends at concurrency {concurrency}, "
                         f"{LABELS.get(winner['backend'], winner['backend'])} had the highest recorded median throughput. {claim}")
    lines += ['', '## Interpretation and limits', '',
              'This is a finite closed-loop workload; it does not establish steady-state production capacity. '
              'The serial Hugging Face service and the continuously batched services have different scheduling policies, '
              'so their differences combine scheduling and model-execution effects. '
              'For a grouped token chunk the report leaves ITL percentiles unreported rather than assigning individual token times.',
              'Exact configuration, counts, per-run traces and reproduction commands are in [[file:inference-server/METRICS.md]].', '']
    Path(args.output).write_text('\n'.join(lines), encoding='utf-8')
    print(f'Wrote {args.output} from {TABLE_ID}')


if __name__ == '__main__':
    asyncio.run(main())
