"""Audit saved fixed-workload traces against original inputs and gold outputs."""
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serving_benchmark import summarize


def audit(path):
    workload_path = Path('data/wikitext2-qwen-128.jsonl')
    gold_path = Path('artifacts/milestone6-hf-gold.json')
    workload = [json.loads(line) for line in workload_path.read_text().splitlines() if line][:64]
    gold_doc = json.loads(gold_path.read_text())
    prompt = {p['id']: p for p in workload}
    gold = {g['prompt_id']: g for g in gold_doc['outputs']}
    trace = json.loads(Path(path).read_text())
    meta = trace['metadata']
    assert len(prompt) == len(gold) == 64 and set(prompt) == set(gold)
    assert meta['workload_sha256'] == hashlib.sha256(workload_path.read_bytes()).hexdigest() == gold_doc['workload_sha256']
    assert meta['gold_sha256'] == hashlib.sha256(gold_path.read_bytes()).hexdigest()
    assert (meta['requests'], meta['max_tokens'], meta['repeats'], meta['warmups'], meta['concurrency']) == (64, 32, 3, 4, [8])
    assert meta['gold_command'] == gold_doc['command'] and meta['gold_server_command'] == gold_doc['server_command']
    saved = trace['traces']['8']
    durations, records = saved['elapsed_seconds'], saved['requests']
    assert len(durations) == 3 and len(records) == 192 and all(d > 0 for d in durations)
    errors = []
    for repetition in range(3):
        rows = [r for r in records if r['repetition'] == repetition]
        assert len(rows) == 64 and Counter(r['prompt_id'] for r in rows) == Counter(prompt.keys())
        for r in rows:
            p, g = prompt[r['prompt_id']], gold[r['prompt_id']]
            bad = [field for field, valid in {
                'prompt_token_ids': r['prompt_token_ids'] == p['token_ids'],
                'token_ids': r['token_ids'] == g['token_ids'],
                'finish_reason': r['finish_reason'] == g['finish_reason'],
                'error': r['error'] is None, 'done': r['done'],
                'concurrency': r['concurrency'] == 8,
                'timestamp_order': r['first_token_ns'] is not None and r['start_ns'] <= r['first_token_ns'] <= r['end_ns'],
                'token_count': len(r['token_ids']) <= 32 and len(r['token_ids']) == len(r['token_times_ns']),
            }.items() if not valid]
            if bad:
                errors.append((repetition, r['prompt_id'], bad))
    counts = [sum(len(r['token_ids']) for r in records if r['repetition'] == rep and r['error'] is None) for rep in range(3)]
    throughputs = [count / duration for count, duration in zip(counts, durations)]
    summary = summarize(meta['backend'], 8, 3, records, durations, meta)
    assert statistics.median(throughputs) == summary['throughput_median_tps']
    print(json.dumps({'path': path, 'metadata': meta, 'durations_seconds': durations, 'output_counts': counts,
                      'throughputs_tps': throughputs, 'summary': summary, 'mismatches': errors}, indent=2))
    if errors:
        raise AssertionError('Trace differs from gold or contains errors')


if __name__ == '__main__':
    for argument in sys.argv[1:]:
        audit(argument)
