"""Write scheduler profiling results from captured tables to METRICS.md."""
import asyncio
import json
from pathlib import Path

import qualia


async def main():
    meta = json.loads(Path('artifacts/milestone8-scheduler-profile.json').read_text())['metadata']
    baseline = (await qualia.table(table_id='C-92b046340adf').read())['rows']
    stages = (await qualia.table(table_id='C-a21fc3dfddc8').read())['rows']
    ops = (await qualia.table(table_id='C-22a9dee1e5a6').read())['rows']
    lines = ['# Milestone 8 scheduler profiling', '',
             f"- Hardware: {meta['hardware']}; driver {meta['driver']}; PyTorch {meta['torch']}; model {meta['model']} revision `{meta['revision']}`.",
             f"- Pooled Triton, float32, TF32 disabled, greedy, EOS enabled; {meta['requests']} real WikiText prompts, each 128 tokens, maximum 32 output tokens; pool {meta['pool_blocks']} blocks, prefill budget {meta['prefill_budget']} and chunk size {meta['prefill_chunk']}.",
             '- This is a direct scheduler batch, not an HTTP service benchmark: all requests are submitted together, the scheduler limits active sequences, and model loading, tokenizer setup and initial pool creation are excluded. Every run verifies actual token IDs and finish reasons against the independent Hugging Face gold.',
             '- One full warmup per concurrency precedes unprofiled repeats; throughput is the median of generated tokens divided by full batch time, with a CUDA synchronization at each end. CPU time is process CPU time, which can include other threads. Peak allocated bytes are absolute PyTorch GPU allocation during the run, including model and pool; pool bytes are KV tensor storage only.', '',
             '| Concurrency | Requests | Repeats | Output tokens | Median throughput (tokens/s) | Median wall (s) | Median process CPU (s) | Peak allocated (bytes) | Pool (bytes) | Live blocks after | Correct |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for r in sorted(baseline, key=lambda x: x['concurrency']):
        lines.append(f"| {r['concurrency']} | {r['requests']} | {r['repeats']} | {r['output_tokens']} | {r['throughput_tps']:.6f} | {r['elapsed_median_s']:.6f} | {r['cpu_median_s']:.6f} | {r['peak_allocated_bytes']} | {r['pool_bytes']} | {r['live_blocks_after']} | {r['correctness_passed']} |")
    lines += ['', '- Phase rows come from a separate diagnostic pass synchronized at each scheduler step, so they are not the unprofiled throughput timing. A mixed step includes both prefill and decode and is not split between them.', '',
              '| Concurrency | Scheduler step type | Steps | Synchronized wall sum (ms) | Process CPU sum (ms) |', '| ---: | --- | ---: | ---: | ---: |']
    for r in sorted(stages, key=lambda x: (x['concurrency'], x['phase'])):
        lines.append(f"| {r['concurrency']} | {r['phase']} | {r['steps']} | {r['wall_ms']:.6f} | {r['cpu_ms']:.6f} |")
    lines += ['', '- The following diagnostic uses PyTorch Profiler on one prefill step and one decode step per concurrency, in another separate run. CPU self times include profiler effects and are not unprofiled timing estimates; GPU operator and kernel entries can overlap or be nested, so they must not be added together.', '',
              '| Concurrency | Profiled step | `cudaLaunchKernel` calls | CPU self time (µs) |', '| ---: | --- | ---: | ---: |']
    for r in sorted((r for r in ops if r['operator'] == 'cudaLaunchKernel'), key=lambda x: (x['concurrency'], x['phase'])):
        lines.append(f"| {r['concurrency']} | {r['phase']} | {r['calls']} | {r['self_cpu_us']:.3f} |")
    lines += ['', f"- Workload SHA-256: `{meta['workload_sha256']}`; raw per-run and full operator records: `artifacts/milestone8-scheduler-profile.json`.",
              '- Captured tables: `C-92b046340adf` (baseline), `C-a21fc3dfddc8` (stages), `C-22a9dee1e5a6` (operators).',
              '- These measurements preceded the packed RoPE integration. To reproduce the original code, replace the script path below with `experiments/milestone8-baseline/benchmarks/profile_scheduler.py`, which imports the preserved baseline modules.',
              '- Fresh runs must use a new output path and omit `--record-evidence` to avoid overwriting the artifact or duplicating fixed evidence rows.',
              '', 'Run from `inference-server`:', '', '```sh', meta['command'], '```', '']
    path = Path('METRICS.md')
    text = path.read_text(encoding='utf-8')
    marker = '# Milestone 8 scheduler profiling'
    if marker in text:
        start = text.index(marker)
        end = text.find('\n# Milestone ', start + len(marker))
        text = text[:start].rstrip() + (text[end:] if end >= 0 else '')
    path.write_text(text.rstrip() + '\n\n' + '\n'.join(lines), encoding='utf-8')
    print('Updated METRICS.md using captured scheduler profile tables')


if __name__ == '__main__':
    asyncio.run(main())
