"""Validate pooled Triton attention against pooled PyTorch on real Qwen inputs.

Run from the repository root: python validation/validate_triton_attention.py --steps 50
"""
import argparse
import asyncio
import sys
from pathlib import Path

import torch
from tqdm import trange
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate_paged_cache import PAGED_PROMPTS
from validate_cache import TOLERANCE
from inference_server.weights import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', default='models/Qwen2.5-0.5B')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--record-evidence', action='store_true', help='Optional: also save results to a Qualia results store (requires the qualia package)')
    parser.add_argument('--evidence-table', default='qwen-triton-correctness-v1')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model = load_model(args.model_dir, device='cuda')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    prompts = [tokenizer(p, return_tensors='pt', add_special_tokens=True).input_ids[0].cuda() for p in PAGED_PROMPTS]
    total_blocks = sum((len(ids) + args.steps + 15) // 16 for ids in prompts)
    pools = [model.create_paged_allocator(total_blocks + 1, pool_backend='pooled', attention_backend=b)
             for b in ('torch', 'triton')]
    blocker_owners = [object(), object()]
    blockers = []
    caches = [[model.create_paged_cache(pool, len(ids) + args.steps) for ids in prompts] for pool in pools]
    max_errors = [0.0] * len(prompts)
    generated = [[] for _ in prompts]
    with torch.inference_mode():
        # Interleave chunked prefills so physical block tables become fragmented.
        cursors = [0] * len(prompts)
        final_logits = {}
        while any(pos < len(ids) for pos, ids in zip(cursors, prompts)):
            selected = [i for i, ids in enumerate(prompts) if cursors[i] < len(ids)]
            chunks = [prompts[i][cursors[i]:cursors[i] + 15] for i in selected]
            logits = [model.forward_packed([(chunk, caches[j][i]) for i, chunk in zip(selected, chunks)])
                      for j in range(2)]
            for row, i in enumerate(selected):
                if not torch.isfinite(logits[0][row]).all() or not torch.isfinite(logits[1][row]).all():
                    raise AssertionError('non-finite prefill logits')
                max_errors[i] = max(max_errors[i], (logits[0][row] - logits[1][row]).abs().max().item())
                cursors[i] += len(chunks[row])
            final_logits.update({i: (logits[0][row], logits[1][row]) for row, i in enumerate(selected)
                                 if cursors[i] == len(prompts[i])})
            if not blockers:
                blockers = [pool.allocate(owner) for pool, owner in zip(pools, blocker_owners)]
        for pool, block, owner in zip(pools, blockers, blocker_owners):
            pool.free(block, owner)
        fragmented = any(any(b != a + 1 for a, b in zip(cache.block_table, cache.block_table[1:]))
                         for cache in caches[1])
        if not fragmented:
            raise AssertionError('Validation did not create fragmented block tables')
        for step in trange(args.steps, desc='Real-model greedy checks', unit='step'):
            choices = []
            for i in range(len(prompts)):
                left, right = final_logits[i]
                if not torch.isfinite(left).all() or not torch.isfinite(right).all():
                    raise AssertionError('non-finite decode logits')
                max_errors[i] = max(max_errors[i], (left - right).abs().max().item())
                token = left.argmax()
                if token.item() != right.argmax().item():
                    raise AssertionError(f'greedy mismatch for prompt {i} at step {step}')
                generated[i].append(int(token.item()))
                choices.append(token.reshape(1))
            if step + 1 < args.steps:
                logits = [model.forward_packed([(token, caches[j][i]) for i, token in enumerate(choices)])
                          for j in range(2)]
                final_logits = {i: (logits[0][i], logits[1][i]) for i in range(len(prompts))}
        for group in caches:
            for cache in group:
                cache.reset()
        # Compare every vocabulary logit at every position in full single-sequence prefill.
        for i, ids in enumerate(prompts):
            individual = [model.create_paged_cache(pool, len(ids)) for pool in pools]
            logits = [model(ids.unsqueeze(0), cache=cache) for cache in individual]
            if not all(torch.isfinite(value).all() for value in logits):
                raise AssertionError('non-finite full prefill logits')
            max_errors[i] = max(max_errors[i], (logits[0] - logits[1]).abs().max().item())
            for cache in individual:
                cache.reset()
        if max(max_errors) >= TOLERANCE:
            raise AssertionError(f'maximum logit error {max(max_errors)} exceeds tolerance {TOLERANCE}')
        if any(pool.allocated_blocks for pool in pools):
            raise AssertionError('blocks leaked after reset')
    rows = [{'prompt_index': i, 'prompt': PAGED_PROMPTS[i], 'prompt_tokens': len(prompts[i]),
             'decode_steps': args.steps, 'max_abs_logit_error': max_errors[i],
             'logit_tolerance': TOLERANCE, 'greedy_exact': True,
             'fragmented_tables_exercised': fragmented, 'live_blocks_after_reset': 0}
            for i in range(len(prompts))]
    print('Correctness results:', rows, flush=True)
    async def record():
        import qualia
        table = qualia.table(args.evidence_table, title='Pooled Triton attention correctness')
        receipt = await table.write(rows, row_ids=[f'prompt-{i}' for i in range(len(rows))])
        print('Evidence receipt:', receipt, flush=True)
    if args.record_evidence:
        asyncio.run(record())


if __name__ == '__main__':
    main()
