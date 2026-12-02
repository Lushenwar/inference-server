"""Write real-model Triton validation from already captured evidence tables."""
import asyncio
from pathlib import Path

import qualia


async def main():
    correctness = (await qualia.table(table_id='C-e797a84c4086').read())['rows']
    preemption = (await qualia.table(table_id='C-64103161fb68').read())['rows']
    lines = ['# Milestone 7 pooled attention correctness', '',
             '- Hardware: NVIDIA L4; model: Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.',
             '- Software: PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3; float32 with TF32 disabled.',
             '- The pooled PyTorch and Triton paths use the same model and cache layout; checks cover full prefill logits, packed chunked prefill, decode logits, fragmented physical blocks, and greedy continuation. Prompts are defined in `validate_paged_cache.py`.', '',
             '| Prompt index | Prompt tokens | Greedy steps | Maximum absolute logit error | Absolute tolerance | Exact greedy IDs | Fragmented tables exercised | Live blocks after reset |',
             '| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |']
    for r in sorted(correctness, key=lambda r: r['prompt_index']):
        lines.append(f"| {r['prompt_index']} | {r['prompt_tokens']} | {r['decode_steps']} | {r['max_abs_logit_error']:.12g} | {r['logit_tolerance']:.12g} | {r['greedy_exact']} | {r['fragmented_tables_exercised']} | {r['live_blocks_after_reset']} |")
    lines += ['', '- A separate constrained-pool test compares both paths to independent full-prefix greedy outputs and exercises preemption and recomputation.', '',
              '| Attention | Requests | Prompt tokens each | Generated tokens each | Exact greedy IDs | Preemptions | Recomputation completions | Live blocks after |',
              '| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |']
    for r in sorted(preemption, key=lambda r: r['backend']):
        lines.append(f"| {r['backend']} | {r['requests']} | {r['prompt_tokens_each']} | {r['generated_tokens_each']} | {r['greedy_exact']} | {r['preemptions']} | {r['recomputations']} | {r['live_blocks_after']} |")
    lines += ['', '- Evidence tables: `C-e797a84c4086` and `C-64103161fb68`.', '', 'Run from `inference-server`:', '', '```sh',
              'python validate_triton_attention.py --steps 50 --no-evidence', 'python validate_triton_preemption.py --no-evidence', '```', '']
    path = Path('METRICS.md')
    text = path.read_text(encoding='utf-8')
    marker = '# Milestone 7 pooled attention correctness'
    if marker in text:
        end = text.find('\n# Milestone ', text.index(marker) + len(marker))
        text = text[:text.index(marker)].rstrip() + (text[end:] if end >= 0 else '')
    path.write_text(text.rstrip() + '\n\n' + '\n'.join(lines), encoding='utf-8')
    print('Updated METRICS.md from existing correctness tables')


if __name__ == '__main__':
    asyncio.run(main())
