"""Compare packed RoPE to the unchanged Triton model on real Qwen tokens."""
import importlib.util
import json
from pathlib import Path

import torch
from tqdm import trange
from transformers import AutoTokenizer
from validate_paged_cache import PAGED_PROMPTS
from weights import load_model


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model_dir = 'models/Qwen2.5-0.5B'
    candidate = load_model(model_dir, device='cuda')
    spec = importlib.util.spec_from_file_location('baseline_model', 'model.py')
    baseline_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline_module)
    config = json.loads(Path(model_dir, 'config.json').read_text())
    with torch.device('meta'):
        baseline = baseline_module.QwenForCausalLM(config)
    baseline.load_state_dict(candidate.state_dict(), assign=True, strict=True)
    baseline.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompts = [tokenizer(p, return_tensors='pt', add_special_tokens=True).input_ids[0].cuda() for p in PAGED_PROMPTS]
    pools = [m.create_paged_allocator(128, pool_backend='pooled', attention_backend='triton')
             for m in (baseline, candidate)]
    caches = [[m.create_paged_cache(pool, len(ids) + 55) for ids in prompts]
              for m, pool in zip((baseline, candidate), pools)]
    models = (baseline, candidate)
    max_error = 0.0
    comparisons = 0
    generated = [[] for _ in prompts]
    final = {}
    cursors = [0] * len(prompts)
    with torch.inference_mode():
        cycle = 0
        blockers = []
        while any(p < len(ids) for p, ids in zip(cursors, prompts)):
            selected = [i for i, ids in enumerate(prompts) if cursors[i] < len(ids)]
            chunks = [prompts[i][cursors[i]:cursors[i] + (7, 15, 19)[(cycle + i) % 3]] for i in selected]
            results = [m.forward_packed([(chunk, caches[j][i]) for i, chunk in zip(selected, chunks)])
                       for j, m in enumerate(models)]
            if not all(torch.isfinite(r).all() for r in results):
                raise AssertionError('Non-finite logits')
            max_error = max(max_error, (results[0] - results[1]).abs().max().item())
            comparisons += len(selected)
            for row, i in enumerate(selected):
                cursors[i] += len(chunks[row])
                if cursors[i] == len(prompts[i]):
                    final[i] = (results[0][row], results[1][row])
            if not blockers:
                owners = [object(), object()]
                blockers = [pool.allocate(owner) for pool, owner in zip(pools, owners)]
            cycle += 1
        for pool, block, owner in zip(pools, blockers, owners):
            pool.free(block, owner)
        fragmented = any(any(b != a + 1 for a, b in zip(cache.block_table, cache.block_table[1:]))
                         for cache in caches[1])
        if not fragmented:
            raise AssertionError('Fragmentation not exercised')
        for step in trange(50, desc='Packed rotary greedy validation', unit='step'):
            choices = []
            for i in range(len(prompts)):
                left, right = final[i]
                max_error = max(max_error, (left - right).abs().max().item())
                if left.argmax().item() != right.argmax().item():
                    raise AssertionError(f'greedy mismatch prompt {i} step {step}')
                token = left.argmax().reshape(1)
                generated[i].append(token.item())
                choices.append(token)
            if step < 49:
                results = [m.forward_packed([(token, caches[j][i]) for i, token in enumerate(choices)])
                           for j, m in enumerate(models)]
                if not all(torch.isfinite(r).all() for r in results):
                    raise AssertionError('Non-finite logits')
                comparisons += len(prompts)
                final = {i: (results[0][i], results[1][i]) for i in range(len(prompts))}
        for group in caches:
            for cache in group:
                cache.reset()
    if max_error >= 1e-3 or any(pool.allocated_blocks for pool in pools):
        raise AssertionError(f'logit error or cache leak: {max_error}')
    result = {'prompts': len(prompts), 'prompt_lengths': [len(x) for x in prompts],
              'decode_steps': 50, 'logit_comparisons': comparisons,
              'max_abs_logit_error': max_error, 'tolerance': 1e-3,
              'greedy_exact': True, 'fragmented_tables': fragmented, 'live_blocks_after_reset': 0}
    Path('artifacts/milestone8-rope-correctness.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Correctness:', json.dumps(result), flush=True)
    import asyncio
    import qualia
    async def record():
        receipt = await qualia.table('milestone8-packed-rope-validation', title='Packed rotary correctness').write([result], row_ids=['real-qwen'])
        print('Evidence receipt:', receipt, flush=True)
    asyncio.run(record())


if __name__ == '__main__':
    main()
