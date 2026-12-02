"""Document integrated packed rotary correctness from captured results."""
import asyncio
from pathlib import Path

import qualia


async def main():
    logits = (await qualia.table(table_id='C-1702e939ef3c').read())['rows']
    preemption = (await qualia.table(table_id='C-312e43d1afe5').read())['rows']
    candidate = (await qualia.table(table_id='C-a9e5ce1ff7f0').read())['rows'][0]
    test_log = Path('../.bg-logs/bg-e2276ada-a73d-51c0-982d-23a0b7f4b5b3.log').read_text()
    test_result = next(line for line in test_log.splitlines() if 'passed, 1 warning in' in line)
    lines = ['# Milestone 8 integrated correctness', '',
             '- Hardware: NVIDIA L4, PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3; Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`; float32 with TF32 disabled.',
             '- Integrated packed Triton attention is compared with the pooled PyTorch path over full prefill, packed chunked prefill, decode, and fragmented block tables, using the same prompts as milestone 7.', '',
             '| Prompt index | Prompt tokens | Greedy steps | Maximum absolute logit error | Absolute tolerance | Exact greedy IDs | Fragmentation exercised | Live blocks after reset |',
             '| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |']
    for r in sorted(logits, key=lambda x: x['prompt_index']):
        lines.append(f"| {r['prompt_index']} | {r['prompt_tokens']} | {r['decode_steps']} | {r['max_abs_logit_error']:.12g} | {r['logit_tolerance']:.12g} | {r['greedy_exact']} | {r['fragmented_tables_exercised']} | {r['live_blocks_after_reset']} |")
    lines += ['', '- The separate constrained-pool test checks greedy output against independent full-prefix computation.', '',
              '| Backend | Requests | Prompt tokens each | Generated tokens each | Exact | Preemptions | Recomputation completions | Blocks after |', '| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |']
    for r in sorted(preemption, key=lambda x: x['backend']):
        lines.append(f"| {r['backend']} | {r['requests']} | {r['prompt_tokens_each']} | {r['generated_tokens_each']} | {r['greedy_exact']} | {r['preemptions']} | {r['recomputations']} | {r['live_blocks_after']} |")
    lines += ['', '- Earlier isolated-candidate validation compared the modified model directly with the preserved original Triton model:', '',
              '| Prompts | Prompt token lengths | Greedy steps | Logit comparisons | Max absolute logit error | Tolerance | Exact greedy IDs | Fragmentation exercised | Live blocks after |',
              '| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |',
              f"| {candidate['prompts']} | {', '.join(map(str, candidate['prompt_lengths']))} | {candidate['decode_steps']} | {candidate['logit_comparisons']} | {candidate['max_abs_logit_error']:.12g} | {candidate['tolerance']:.12g} | {candidate['greedy_exact']} | {candidate['fragmented_tables']} | {candidate['live_blocks_after_reset']} |", '',
              f'- Final integrated regression suite: `{test_result}` from `python -m pytest tests -q` (the warning is Starlette’s deprecated AnyIO alias).',
              '- Captured tables: `C-1702e939ef3c`, `C-312e43d1afe5`, `C-a9e5ce1ff7f0`. The isolated candidate and integrated `model.py` were byte-identical at integration.', '',
              'Run from `inference-server`; use `--no-evidence` to avoid duplicate table rows:', '', '```sh',
              'python validate_triton_attention.py --steps 50 --no-evidence',
              'python validate_triton_preemption.py --no-evidence',
              'python -m pytest tests -q', '```', '']
    path = Path('METRICS.md')
    text = path.read_text(encoding='utf-8')
    marker = '# Milestone 8 integrated correctness'
    if marker in text:
        start = text.index(marker)
        end = text.find('\n# Milestone ', start + len(marker))
        text = text[:start].rstrip() + (text[end:] if end >= 0 else '')
    path.write_text(text.rstrip() + '\n\n' + '\n'.join(lines), encoding='utf-8')
    print('Updated integrated correctness in METRICS.md')


if __name__ == '__main__':
    asyncio.run(main())
