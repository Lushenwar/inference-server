"""Profile a real-token scheduler workload separately from HTTP serving.

Run from the repository root. Per-step synchronized stage times are diagnostics,
not the uninstrumented throughput baseline or an HTTP latency measurement.
"""
import argparse
import asyncio
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from tqdm import tqdm
from transformers import AutoTokenizer

from inference_server.scheduler import ContinuousScheduler
from inference_server.weights import load_model

MODEL_ID = 'Qwen/Qwen2.5-0.5B'
REVISION = '060db6499f32faf8b98477b0a26969ef7d8b9987'


def load_inputs(workload_path, gold_path, count, tokenizer):
    data = Path(workload_path).read_bytes()
    examples = [json.loads(line) for line in data.decode('utf-8').splitlines() if line][:count]
    gold_doc = json.loads(Path(gold_path).read_text(encoding='utf-8'))
    if hashlib.sha256(data).hexdigest() != gold_doc['workload_sha256']:
        raise ValueError('Workload and gold hash disagree')
    if len(examples) != count or gold_doc['max_tokens'] != 32:
        raise ValueError('Unexpected workload size or gold generation length')
    gold = {item['prompt_id']: item for item in gold_doc['outputs']}
    for example in examples:
        if tokenizer.encode(example['text'], add_special_tokens=True) != example['token_ids']:
            raise ValueError(f"Tokenization mismatch: {example['id']}")
        if example['id'] not in gold:
            raise ValueError(f"Missing gold output: {example['id']}")
    return examples, gold, hashlib.sha256(data).hexdigest()


def check_outputs(scheduler, examples, gold):
    for example in examples:
        request = scheduler.requests[example['id']]
        reference = gold[example['id']]
        if request.generated != reference['token_ids'] or request.finish_reason != reference['finish_reason']:
            raise AssertionError(f"Greedy mismatch for {example['id']}")
    if scheduler.allocator.allocated_blocks:
        raise AssertionError('Live blocks remain after completion')


def create_scheduler(model, examples, concurrency, eos):
    pool = model.create_paged_allocator(640, pool_backend='pooled', attention_backend='triton')
    scheduler = ContinuousScheduler(model, pool, max_active=concurrency, prefill_token_budget=256, prefill_chunk_size=32)
    for example in examples:
        scheduler.submit(example['id'], example['token_ids'], 32, stop_token_id=eos)
    return scheduler


def run_batch(model, examples, gold, eos, concurrency, synchronize_steps=False, collect_profile=False):
    scheduler = create_scheduler(model, examples, concurrency, eos)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline_bytes = torch.cuda.memory_allocated()
    begin_wall, begin_cpu = time.perf_counter_ns(), time.process_time_ns()
    stages, operations = [], []
    profiled = set()
    while any(r.status not in ('finished', 'cancelled') for r in scheduler.requests.values()):
        anticipated = 'decode' if any(r.status == 'decode' for r in scheduler.requests.values()) else 'prefill'
        should_profile = collect_profile and anticipated not in profiled
        if synchronize_steps:
            torch.cuda.synchronize()
        start_wall, start_cpu = time.perf_counter_ns(), time.process_time_ns()
        if should_profile:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                with record_function(f'scheduler_{anticipated}'):
                    events = scheduler.step()
                torch.cuda.synchronize()
            profiled.add(anticipated)
            for entry in prof.key_averages():
                operations.append({'phase': anticipated, 'operator': entry.key,
                                   'calls': int(entry.count), 'self_cpu_us': float(entry.self_cpu_time_total),
                                   'self_device_us': float(entry.self_device_time_total)})
        else:
            events = scheduler.step()
        if synchronize_steps:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter_ns() - start_wall) / 1e6
        cpu_ms = (time.process_time_ns() - start_cpu) / 1e6
        phases = {event['phase'] for event in events if event['kind'] == 'batch'}
        actual = next(iter(phases)) if len(phases) == 1 else ('mixed' if phases else 'other')
        if should_profile and actual != anticipated:
            raise AssertionError(f'Unexpected profiled iteration: {anticipated} vs {actual}')
        if synchronize_steps:
            stages.append({'phase': actual, 'wall_ms': elapsed_ms, 'cpu_ms': cpu_ms})
    torch.cuda.synchronize()
    total_seconds = (time.perf_counter_ns() - begin_wall) / 1e9
    cpu_seconds = (time.process_time_ns() - begin_cpu) / 1e9
    check_outputs(scheduler, examples, gold)
    outputs = sum(len(scheduler.requests[x['id']].generated) for x in examples)
    return {'elapsed_seconds': total_seconds, 'cpu_seconds': cpu_seconds, 'output_tokens': outputs,
            'throughput_tps': outputs / total_seconds, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'baseline_allocated_bytes': baseline_bytes, 'pool_bytes': scheduler.allocator.live_tensor_bytes,
            'live_blocks_after': scheduler.allocator.allocated_blocks, 'stages': stages, 'operators': operations}


async def record_rows(table_name, title, rows, row_ids):
    import qualia
    table = qualia.table(table_name, title=title)
    receipt = await table.write(rows, row_ids=row_ids)
    await table.flush()
    print(f'{table_name} receipt:', receipt, flush=True)
    return receipt['table_id']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workload', default='data/wikitext2-qwen-128.jsonl')
    parser.add_argument('--gold', default='artifacts/milestone6-hf-gold.json')
    parser.add_argument('--model-dir', default='models/Qwen2.5-0.5B')
    parser.add_argument('--requests', type=int, default=8)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 8])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', required=True)
    parser.add_argument('--record-evidence', action='store_true', help="Optional: also save results to a Qualia results store (requires the qualia package)")
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model = load_model(args.model_dir, device='cuda')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    examples, gold, digest = load_inputs(args.workload, args.gold, args.requests, tokenizer)
    gpu = torch.cuda.get_device_name(0)
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    command = 'python ' + ' '.join(sys.argv)
    metadata = {'hardware': gpu, 'driver': driver, 'torch': torch.__version__, 'model': MODEL_ID,
                'revision': REVISION, 'dtype': 'float32', 'workload_sha256': digest,
                'requests': args.requests, 'repeats': args.repeats, 'command': command,
                'pool_blocks': 640, 'prefill_budget': 256, 'prefill_chunk': 32}
    runs, stage_rows, op_rows = [], [], []
    for concurrency in tqdm(args.concurrency, desc='Concurrency', unit='setting'):
        run_batch(model, examples, gold, tokenizer.eos_token_id, concurrency)
        for repetition in tqdm(range(args.repeats), desc=f'Unprofiled c{concurrency}', unit='run', leave=False):
            run = run_batch(model, examples, gold, tokenizer.eos_token_id, concurrency)
            runs.append({'concurrency': concurrency, 'repetition': repetition, **run})
        diagnostic = run_batch(model, examples, gold, tokenizer.eos_token_id, concurrency, synchronize_steps=True)
        for phase in sorted({row['phase'] for row in diagnostic['stages']}):
            group = [row for row in diagnostic['stages'] if row['phase'] == phase]
            stage_rows.append({'concurrency': concurrency, 'phase': phase, 'steps': len(group),
                               'wall_ms': float(sum(r['wall_ms'] for r in group)),
                               'cpu_ms': float(sum(r['cpu_ms'] for r in group)), 'hardware': gpu})
        profiled = run_batch(model, examples, gold, tokenizer.eos_token_id, concurrency, collect_profile=True)
        op_rows.extend({'concurrency': concurrency, **r} for r in profiled['operators'])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'metadata': metadata, 'runs': runs, 'stage_rows': stage_rows, 'operators': op_rows}, indent=2) + '\n')
    summary_rows = []
    for concurrency in args.concurrency:
        group = [r for r in runs if r['concurrency'] == concurrency]
        summary_rows.append({'concurrency': concurrency, 'requests': args.requests, 'repeats': args.repeats,
                             'throughput_tps': float(statistics.median(r['throughput_tps'] for r in group)),
                             'elapsed_median_s': float(statistics.median(r['elapsed_seconds'] for r in group)),
                             'cpu_median_s': float(statistics.median(r['cpu_seconds'] for r in group)),
                             'peak_allocated_bytes': max(r['peak_allocated_bytes'] for r in group),
                             'pool_bytes': group[0]['pool_bytes'], 'live_blocks_after': max(r['live_blocks_after'] for r in group),
                             'output_tokens': group[0]['output_tokens'], 'correctness_passed': True,
                             'hardware': gpu, 'command': command})
    if args.record_evidence:
        async def record_all():
            await record_rows('qwen-scheduler-profile-baseline-v1', 'Scheduler workload baseline', summary_rows,
                              [f'baseline:c{r["concurrency"]}' for r in summary_rows])
            await record_rows('qwen-scheduler-profile-stages-v1', 'Synchronized scheduler phase times', stage_rows,
                              [f'c{r["concurrency"]}:{r["phase"]}' for r in stage_rows])
            await record_rows('qwen-scheduler-profile-operators-v1', 'Profiled operator timings', op_rows,
                              [f'c{r["concurrency"]}:{r["phase"]}:{i}' for i, r in enumerate(op_rows)])
        asyncio.run(record_all())
    print('Unprofiled scheduler summaries:', json.dumps(summary_rows, indent=2), flush=True)
    print('Synchronized stage diagnostics:', json.dumps(stage_rows, indent=2), flush=True)
    print('Top profiler operators:', json.dumps(sorted(op_rows, key=lambda r: r['self_cpu_us'], reverse=True)[:8], indent=2), flush=True)


if __name__ == '__main__':
    main()
