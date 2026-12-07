"""Validate the KV cache, then compare cached and uncached decode throughput.

Pass --prompt-lengths to measure several context lengths; longer prompts are the
benchmark prompt's tokens repeated and truncated to the requested length.
"""
import argparse
import asyncio
import json
import platform
import shlex
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from tqdm import trange
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "validation")]
from inference_server.download_model import MODEL_ID, REVISION
from validate_cache import PROMPTS, validate_cache
from inference_server.weights import load_model

MODEL_DIR = Path("models/Qwen2.5-0.5B")


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_decode(model, prompt_ids, cache, steps, device):
    """Prefill outside the clock; time exactly `steps` next-token decode calls."""
    if cache is not None:
        cache.reset()
    prefill = model(prompt_ids, cache=cache, last_logits_only=True)
    first_token = prefill.argmax(dim=-1)
    prefix = torch.cat((prompt_ids, first_token), dim=1) if cache is None else None
    token = first_token
    generated = []
    synchronize(device)
    start = time.perf_counter()
    for _ in range(steps):
        if cache is None:
            logits = model(prefix, last_logits_only=True)
            token = logits.argmax(dim=-1)
            prefix = torch.cat((prefix, token), dim=1)
        else:
            logits = model(token, cache=cache, last_logits_only=True)
            token = logits.argmax(dim=-1)
        generated.append(token)
    synchronize(device)
    elapsed = time.perf_counter() - start
    return elapsed, torch.cat([first_token, *generated], dim=1)


def benchmark(model, prompt_ids, device, steps, warmups, repeats):
    cache = model.create_cache(prompt_ids.shape[1] + steps)
    elapsed = {"uncached": [], "cached": []}
    with torch.inference_mode():
        for index in trange(warmups + repeats, desc="Benchmark pairs", unit="pair"):
            order = ("uncached", "cached") if index % 2 == 0 else ("cached", "uncached")
            outputs = {}
            for approach in order:
                duration, tokens = time_decode(model, prompt_ids, cache if approach == "cached" else None,
                                               steps, device)
                if index >= warmups:
                    elapsed[approach].append(duration)
                outputs[approach] = tokens
            if not torch.equal(outputs["uncached"], outputs["cached"]):
                raise AssertionError("Benchmark continuations do not match")
    return {name: {"median_decode_tokens_per_second": float(statistics.median(steps / t for t in times)),
                   "median_elapsed_seconds": float(statistics.median(times))}
            for name, times in elapsed.items()}


def make_prompt(base_ids, length):
    """Repeat the benchmark prompt's token IDs and truncate to exactly `length` tokens."""
    repeats = -(-length // base_ids.shape[1])
    return base_ids.repeat(1, repeats)[:, :length]


def update_metrics(correctness, performance, metadata, recorded_at=None):
    run_time = recorded_at or datetime.now(timezone.utc).isoformat()
    lines = ["# Milestone 2 cache correctness and decode throughput", "",
             f"- Run time (UTC): {run_time}",
             f"- Hardware: {metadata['hardware']} (device: {metadata['device']})",
             f"- Model: {MODEL_ID}, revision `{REVISION}`",
             f"- Software: Python {platform.python_version()}, PyTorch {torch.__version__}, "
             f"Transformers {transformers.__version__}, PyTorch CUDA build {torch.version.cuda or 'not applicable'}.",
             "- Settings: float32; TF32 disabled; no sampling; fixed-length greedy decoding; "
             "no EOS early stop; single unpadded request.",
             f"- Correctness: {metadata['correctness_steps']} generated tokens per prompt; "
             "all vocabulary logits checked at each prefix and for whole and chunked prefills. "
             "`[newline]` marks a newline in a prompt.", "",
             "| Correctness prompt | Prompt tokens | Maximum absolute logit difference | Greedy tokens matched |",
             "| --- | ---: | ---: | ---: |"]
    for row in correctness:
        prompt = row["prompt"].replace("\n", " [newline] ").replace("|", "\\|")
        lines.append(f"| `{prompt}` | {row['prompt_tokens']} | {row['max_abs_logit_error']:.10g} | "
                     f"{row['greedy_tokens_checked']} of {row['greedy_tokens_checked']} |")
    lines += ["", f"- Absolute logit tolerance: less than {correctness[0]['logit_tolerance']}.",
              f"- Benchmark prompt: {metadata['prompt']}",
              f"- Prompt lengths (tokens): {', '.join(str(row['prompt_tokens']) for row in performance)}; "
              "prompts longer than the benchmark prompt repeat its tokens. Cache capacity is prompt length "
              "plus decode calls.",
              f"- Decode calls timed per run: {metadata['decode_steps']}; warm-up pairs: {metadata['warmups']}; "
              f"measured pairs: {metadata['repeats']}.",
              "- Prefill, the first predicted token, cache allocation/reset, and output comparison are outside "
              "the timer; each timed call predicts one subsequent token. Both paths use last-position logits. "
              "GPU synchronization brackets each timed run, and run order alternates.", "",
              "| Prompt tokens | Method | Median decode throughput (tokens/s) | Median timed duration (s) |",
              "| ---: | --- | ---: | ---: |"]
    for row in performance:
        for method in ("uncached", "cached"):
            value = row[method]
            lines.append(f"| {row['prompt_tokens']} | {method} | {value['median_decode_tokens_per_second']:.6f} | "
                         f"{value['median_elapsed_seconds']:.6f} |")
    lines += ["", "- Uncached decode recomputes the whole prefix each step, so its cost grows with prompt length; "
              "cached decode stays roughly flat. With a short prompt on a 0.5B fp32 model, each step is bound by "
              "Python and kernel-launch overhead rather than arithmetic, so the two paths can measure about the same.",
              "", "Run from the repository root after installing dependencies and downloading the model:",
              "", "```sh", metadata["command"], "```", ""]
    section = "\n".join(lines)
    path = Path("METRICS.md")
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "# Milestone 2 cache correctness and decode throughput"
    start = text.find(marker)
    if start < 0:
        result = text.rstrip() + "\n\n" + section
    else:
        end = text.find("\n# Milestone ", start + len(marker))
        result = text[:start] + section + (text[end:] if end >= 0 else "")
    path.write_text(result, encoding="utf-8")


async def record_evidence(correctness, performance, metadata):
    import qualia
    correct_table = qualia.table("qwen-milestone-2-correctness", title="Cached versus uncached correctness")
    correct_rows = [dict(row, hardware=metadata["hardware"], dtype="float32", model=MODEL_ID,
                         revision=REVISION, command=metadata["command"]) for row in correctness]
    correct_receipt = await correct_table.write(correct_rows)
    await correct_table.flush()
    print("Correctness evidence:", correct_receipt)
    perf_table = qualia.table("qwen-milestone-2-performance", title="Decode throughput with and without KV cache")
    perf_rows = [dict(row[name], approach=name, prompt=metadata["prompt"], prompt_tokens=row["prompt_tokens"],
                      decode_steps=metadata["decode_steps"], repeats=metadata["repeats"],
                      warmup_runs=metadata["warmups"], hardware=metadata["hardware"], dtype="float32",
                      model=MODEL_ID, revision=REVISION, command=metadata["command"])
                 for row in performance for name in ("uncached", "cached")]
    perf_receipt = await perf_table.write(perf_rows)
    await perf_table.flush()
    print("Performance evidence:", perf_receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--correctness-steps", type=int, default=50)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prompt-lengths", type=int, nargs="+",
                        help="Prompt lengths in tokens to benchmark (default: the benchmark prompt's own length)")
    parser.add_argument("--write-metrics", action="store_true")
    parser.add_argument("--record-evidence", action="store_true", help="Optional: also save results to a Qualia results store (requires the qualia package)")
    args = parser.parse_args()
    if args.correctness_steps < 1 or args.decode_steps < 1 or args.warmups < 0 or args.repeats < 1:
        parser.error("step counts and repeats must be positive; warmups cannot be negative")
    if args.prompt_lengths and min(args.prompt_lengths) < 1:
        parser.error("--prompt-lengths must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = load_model(MODEL_DIR, device=args.device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    correctness = validate_cache(model, tokenizer, args.device, args.correctness_steps)
    base_ids = tokenizer(PROMPTS[0], return_tensors="pt", add_special_tokens=True).input_ids.to(args.device)
    performance = []
    for length in args.prompt_lengths or [base_ids.shape[1]]:
        prompt_ids = make_prompt(base_ids, length)
        result = benchmark(model, prompt_ids, args.device, args.decode_steps, args.warmups, args.repeats)
        performance.append({"prompt_tokens": length, **result})
    metadata = {"device": args.device,
                "hardware": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor() or platform.machine(),
                "correctness_steps": args.correctness_steps, "decode_steps": args.decode_steps,
                "warmups": args.warmups, "repeats": args.repeats, "prompt": PROMPTS[0],
                "command": shlex.join(["python", *sys.argv])}
    if args.write_metrics:
        update_metrics(correctness, performance, metadata)
    if args.record_evidence:
        asyncio.run(record_evidence(correctness, performance, metadata))
    print(json.dumps({"correctness": correctness, "performance": performance, "metadata": metadata}, indent=2))
    print("PASS: cached and uncached results agree")


if __name__ == "__main__":
    main()
