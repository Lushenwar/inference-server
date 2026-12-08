"""Record the reference's top-1 minus top-2 logit margin at every gold token position.

Teacher-forces each prompt plus its gold continuation through Hugging Face in
float32 and saves, for positions 0..len(gold tokens), how far the reference's
top choice led its runner-up. serving_benchmark.py uses these margins with
--near-tie-margin to accept a lower-precision server's first divergence only
where the float32 reference was itself nearly undecided.

Run from the repository root:
python benchmarks/gold_margins.py --output artifacts/milestone6-hf-gold-margins.json
"""
import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_server.download_model import MODEL_ID, REVISION
from serving_benchmark import read_workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', default='models/Qwen2.5-0.5B')
    parser.add_argument('--workload', default='data/wikitext2-qwen-128.jsonl')
    parser.add_argument('--gold', default='artifacts/milestone6-hf-gold.json')
    parser.add_argument('--requests', type=int, default=64)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    gold_bytes = Path(args.gold).read_bytes()
    gold_doc = json.loads(gold_bytes)
    if gold_doc['model'] != MODEL_ID or gold_doc['revision'] != REVISION:
        raise ValueError('Reference outputs are for a different model')
    gold = {row['prompt_id']: row for row in gold_doc['outputs']}
    prompts = read_workload(args.workload, args.requests)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32,
                                                 attn_implementation='eager').to(args.device).eval()
    outputs, mismatched = [], 0
    with torch.inference_mode():
        for entry in prompts:
            continuation = gold[entry['id']]['token_ids']
            ids = torch.tensor([entry['token_ids'] + continuation], device=args.device)
            # Row p predicts token p + 1: rows 127 .. 127 + n are the n + 1 generation steps.
            logits = model(ids).logits[0, len(entry['token_ids']) - 1:].float()
            top = logits.topk(2, dim=-1).values
            argmax = logits.argmax(dim=-1)[:len(continuation)].tolist()
            matches = argmax == continuation
            mismatched += not matches
            outputs.append({'prompt_id': entry['id'], 'margins': (top[:, 0] - top[:, 1]).tolist(),
                            'teacher_forced_argmax_matches': matches})
    artifact = {'model': MODEL_ID, 'revision': REVISION, 'dtype': 'float32', 'device': args.device,
                'gold': args.gold, 'gold_sha256': hashlib.sha256(gold_bytes).hexdigest(),
                'command': shlex.join(['python', *sys.argv]), 'outputs': outputs}
    Path(args.output).write_text(json.dumps(artifact, indent=1) + '\n', encoding='utf-8')
    smallest = sorted(m for row in outputs for m in row['margins'])[:5]
    print(f'Wrote {args.output}: {len(outputs)} prompts; teacher-forced argmax differs from gold in '
          f'{mismatched}; smallest margins {[round(m, 4) for m in smallest]}')


if __name__ == '__main__':
    main()
