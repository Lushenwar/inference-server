"""Real-model comparisons between the paged and contiguous KV caches."""
import torch
from tqdm import trange

from validate_cache import PROMPTS, TOLERANCE

LONG_PROMPT = (
    "A language model reads a prompt one token at a time. "
    "For every layer it creates keys and values that describe earlier tokens. "
    "A cache can keep those values so the model does not need to recompute them. "
    "When a sequence grows across a block boundary, the next token uses a new block. "
    "A correct implementation must preserve the ordering of all earlier positions."
)
PAGED_PROMPTS = (*PROMPTS, LONG_PROMPT)


def max_difference(a, b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise AssertionError("Non-finite logits during paged-cache verification")
    return (a - b).abs().max().item()


def validate_paged_cache(model, tokenizer, device, steps):
    records = []
    with torch.inference_mode():
        for prompt in PAGED_PROMPTS:
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
            capacity = ids.shape[1] + steps
            naive = model.create_cache(capacity)
            pool = model.create_paged_allocator(max_blocks=(capacity + 15) // 16)
            paged = model.create_paged_cache(pool, capacity)
            expected_prefill = model(ids, cache=naive)
            actual_prefill = model(ids, cache=paged)
            max_error = max_difference(expected_prefill, actual_prefill)

            # Split prefill around a block boundary when the prompt is long enough.
            split_pool = model.create_paged_allocator(max_blocks=(ids.shape[1] + 15) // 16)
            split_cache = model.create_paged_cache(split_pool, ids.shape[1])
            boundaries = sorted(set([0, min(15, ids.shape[1]), min(18, ids.shape[1]), ids.shape[1]]))
            split_logits = [model(ids[:, start:end], cache=split_cache)
                            for start, end in zip(boundaries, boundaries[1:]) if end > start]
            max_error = max(max_error, max_difference(expected_prefill, torch.cat(split_logits, dim=1)))
            split_cache.reset()
            expected_logits = expected_prefill[:, -1:, :].clone()
            actual_logits = actual_prefill[:, -1:, :].clone()
            del split_logits, expected_prefill, actual_prefill
            for step in trange(steps, desc="Paged correctness", unit="token", leave=False):
                max_error = max(max_error, max_difference(expected_logits, actual_logits))
                expected_token = expected_logits.argmax(dim=-1)
                actual_token = actual_logits.argmax(dim=-1)
                if not torch.equal(expected_token, actual_token):
                    raise AssertionError(f"Paged greedy mismatch at step {step} for prompt {prompt!r}")
                if step + 1 < steps:
                    expected_logits = model(expected_token, cache=naive, last_logits_only=True)
                    actual_logits = model(actual_token, cache=paged, last_logits_only=True)
            if max_error >= TOLERANCE:
                raise AssertionError(f"Maximum paged logit error {max_error} >= {TOLERANCE}")
            records.append({"prompt": prompt, "prompt_tokens": ids.shape[1],
                            "max_abs_logit_error": max_error, "logit_tolerance": TOLERANCE,
                            "greedy_tokens_checked": steps, "greedy_tokens_match": True,
                            "final_live_blocks": pool.allocated_blocks})
            paged.reset()
            if pool.allocated_blocks:
                raise AssertionError("Paged cache retained blocks after reset")
    return records
