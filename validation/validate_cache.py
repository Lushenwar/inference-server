"""Compare cached and uncached Qwen logits and greedy continuations."""
import torch
from tqdm import trange

PROMPTS = (
    "Explain in simple terms how a computer stores information.",
    'def fibonacci(n):\n    """Return the nth Fibonacci number."""\n',
)
TOLERANCE = 1e-3


def validate_cache(model, tokenizer, device, steps):
    records = []
    with torch.inference_mode():
        for prompt in PROMPTS:
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
            cache = model.create_cache(ids.shape[1] + steps)
            full_prefill = model(ids)
            cached_prefill = model(ids, cache=cache)
            if not torch.isfinite(full_prefill).all() or not torch.isfinite(cached_prefill).all():
                raise AssertionError("Non-finite logits during prefill")
            max_error = (full_prefill - cached_prefill).abs().max().item()

            # Also exercise a prefill split into chunks, including its offset mask.
            split = max(1, ids.shape[1] // 2)
            split_cache = model.create_cache(ids.shape[1])
            first_chunk = model(ids[:, :split], cache=split_cache)
            rest_chunk = model(ids[:, split:], cache=split_cache)
            chunked = torch.cat((first_chunk, rest_chunk), dim=1)
            if not torch.isfinite(chunked).all():
                raise AssertionError("Non-finite logits during chunked prefill")
            max_error = max(max_error, (full_prefill - chunked).abs().max().item())
            del full_prefill, cached_prefill, first_chunk, rest_chunk, chunked, split_cache

            # Maintain independent histories and compare all next-token logits at every step.
            cache.reset()
            cached_logits = model(ids, cache=cache, last_logits_only=True)
            uncached_ids = ids.clone()
            for step in trange(steps, desc="Cache correctness", unit="token", leave=False):
                uncached_logits = model(uncached_ids, last_logits_only=True)
                assert torch.isfinite(cached_logits).all() and torch.isfinite(uncached_logits).all()
                max_error = max(max_error, (cached_logits - uncached_logits).abs().max().item())
                expected = uncached_logits.argmax(dim=-1)
                actual = cached_logits.argmax(dim=-1)
                if not torch.equal(expected, actual):
                    raise AssertionError(f"Greedy mismatch at step {step} for prompt {prompt!r}")
                uncached_ids = torch.cat((uncached_ids, expected), dim=1)
                if step + 1 < steps:
                    cached_logits = model(actual, cache=cache, last_logits_only=True)
            if max_error >= TOLERANCE:
                raise AssertionError(f"Maximum cache logit error {max_error} >= {TOLERANCE}")
            records.append({"prompt": prompt, "prompt_tokens": ids.shape[1],
                            "max_abs_logit_error": max_error, "logit_tolerance": TOLERANCE,
                            "greedy_tokens_checked": steps, "greedy_tokens_match": True})
    return records
