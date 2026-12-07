"""Check real-model recompute preemption against independent greedy decoding."""
import argparse
import asyncio
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.scheduler import ContinuousScheduler
from inference_server.weights import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-evidence', action='store_true', help='Optional: also save results to a Qualia results store (requires the qualia package)')
    parser.add_argument('--evidence-table', default='qwen-triton-preemption-v1')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model_dir = 'models/Qwen2.5-0.5B'
    model = load_model(model_dir, device='cuda')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    texts = [
        'A language model reads a prompt one token at a time, storing keys and values for later attention.',
        'A computer program can calculate the sum of a list by iterating over the numbers one at a time.',
    ]
    prompts = [tokenizer.encode(text, add_special_tokens=True)[:15] for text in texts]
    if any(len(prompt) != 15 for prompt in prompts):
        raise AssertionError('preemption scenario requires 15-token prompts')
    expected = []
    with torch.inference_mode():
        for prompt in tqdm(prompts, desc='Independent greedy references', unit='prompt'):
            ids = torch.tensor([prompt], device='cuda')
            tokens = []
            for _ in range(4):
                token = model(ids, last_logits_only=True).argmax(-1)
                tokens.append(int(token.item()))
                ids = torch.cat((ids, token), dim=1)
            expected.append(tokens)
    rows = []
    for backend in tqdm(['torch', 'triton'], desc='Preemption checks', unit='backend'):
        pool = model.create_paged_allocator(2, pool_backend='pooled', attention_backend=backend)
        scheduler = ContinuousScheduler(model, pool, max_active=2, prefill_token_budget=32, prefill_chunk_size=16)
        requests = [scheduler.submit(str(i), prompt, 4) for i, prompt in enumerate(prompts)]
        scheduler.run_until_complete(50)
        exact = [request.generated for request in requests] == expected
        preemptions = sum(event['kind'] == 'preempted' for event in scheduler.trace)
        recomputations = sum(event['kind'] == 'recomputed' for event in scheduler.trace)
        live_blocks = pool.allocated_blocks
        if not exact or not preemptions or not recomputations or live_blocks:
            raise AssertionError(f'{backend}: exact={exact}, preemptions={preemptions}, '
                                 f'recomputations={recomputations}, live_blocks={live_blocks}')
        rows.append({'backend': backend, 'prompt_tokens_each': 15, 'requests': len(prompts),
                     'generated_tokens_each': 4, 'greedy_exact': exact,
                     'preemptions': preemptions, 'recomputations': recomputations,
                     'live_blocks_after': live_blocks})
    print('Preemption results:', rows, flush=True)
    async def record():
        import qualia
        table = qualia.table(args.evidence_table, title='Pooled attention preemption correctness')
        receipt = await table.write(rows, row_ids=[row['backend'] for row in rows])
        print('Evidence receipt:', receipt, flush=True)
    if args.record_evidence:
        asyncio.run(record())


if __name__ == '__main__':
    main()
