"""Integration test against the Hugging Face reference, not used by the server.

Run from the project directory: python tests/test_reference.py --device cuda
The two implementations independently recompute each greedy prefix without a cache.
"""
import argparse
import asyncio
import json
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from tqdm import trange
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.download_model import MODEL_ID, REVISION
from inference_server.weights import load_model

PROMPT = "Explain in simple terms how a computer stores information."
MODEL_DIR = Path("models/Qwen2.5-0.5B")
TOLERANCE = 1e-3


def run_test(device, steps):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    reference = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device).eval()
    manual = load_model(MODEL_DIR, device=device)
    ids = tokenizer(PROMPT, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    with torch.inference_mode():
        expected = reference(ids, use_cache=False).logits
        actual = manual(ids)
        assert actual.shape == expected.shape, (actual.shape, expected.shape)
        assert actual.dtype == torch.float32 and expected.dtype == torch.float32
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
        max_abs_error = (actual - expected).abs().max().item()
        assert max_abs_error < TOLERANCE, f"maximum logit error {max_abs_error} >= {TOLERANCE}"

        # Keep independent histories. No shared predictions, cache, or early EOS stopping.
        manual_ids, reference_ids = ids.clone(), ids.clone()
        for step in trange(steps, desc="Greedy reference comparison", unit="token"):
            manual_next = manual(manual_ids)[:, -1, :].argmax(dim=-1, keepdim=True)
            reference_next = reference(reference_ids, use_cache=False).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if not torch.equal(manual_next, reference_next):
                raise AssertionError(f"Greedy token mismatch at step {step}: "
                                     f"manual={manual_next.item()}, reference={reference_next.item()}")
            manual_ids = torch.cat((manual_ids, manual_next), dim=1)
            reference_ids = torch.cat((reference_ids, reference_next), dim=1)

    return {
        "model": MODEL_ID,
        "revision": REVISION,
        "prompt": PROMPT,
        "prompt_tokens": ids.shape[1],
        "logit_values_compared": actual.numel(),
        "max_abs_logit_error": max_abs_error,
        "logit_tolerance": TOLERANCE,
        "greedy_tokens_checked": steps,
        "greedy_tokens_match": bool(torch.equal(manual_ids, reference_ids)),
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or platform.machine(),
        "device": device,
        "dtype": "float32",
        "reference_attention": "eager",
        "tf32": False,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda or "not applicable",
    }


def write_metrics(result, command):
    text = f'''# Milestone 1 correctness measurements

- Run time (UTC): {datetime.now(timezone.utc).isoformat()}
- Hardware: {result['hardware']} (device: {result['device']})
- Model: {result['model']}, revision `{result['revision']}`
- Settings: {result['dtype']}; eager reference attention; TF32 disabled; no KV cache; unpadded single prompt; EOS does not stop the fixed-length greedy check.
- Software: Python {result['python_version']}, PyTorch {result['torch_version']}, Transformers {result['transformers_version']}, PyTorch CUDA build {result['cuda_version']}.
- Prompt: {result['prompt']}
- Prompt token count: {result['prompt_tokens']}
- Logit values compared: {result['logit_values_compared']} (all prompt positions and vocabulary entries)
- Maximum absolute logit difference: {result['max_abs_logit_error']:.10g} (required: < {result['logit_tolerance']})
- Greedy token IDs matched: {result['greedy_tokens_checked']} of {result['greedy_tokens_checked']}; exact match: {result['greedy_tokens_match']}.

Run from the repository root after installing the dependencies and downloading the pinned model:

```sh
{command}
```
'''
    metrics_path = Path("METRICS.md")
    existing = metrics_path.read_text(encoding="utf-8") if metrics_path.exists() else ""
    later_sections = existing.find("\n# Milestone 2 ")
    suffix = existing[later_sections:] if later_sections != -1 else ""
    metrics_path.write_text(text + suffix, encoding="utf-8")


async def record_evidence(result, command):
    import qualia
    table = qualia.table("qwen-milestone-1-correctness", title="Qwen forward reference verification", replace_own=True)
    row = dict(result, command=command)
    receipt = await table.write([row])
    print("Evidence table receipt:", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--write-metrics", action="store_true")
    parser.add_argument("--record-evidence", action="store_true", help="Optional: also save results to a Qualia results store (requires the qualia package)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    command = shlex.join(["python", *sys.argv])
    result = run_test(args.device, args.steps)
    if args.write_metrics:
        write_metrics(result, command)
    if args.record_evidence:
        asyncio.run(record_evidence(result, command))
    print(json.dumps(result, indent=2))
    print("PASS: reference logits and greedy token IDs agree")


if __name__ == "__main__":
    main()
