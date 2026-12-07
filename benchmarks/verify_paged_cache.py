"""Verify paged Qwen KV caching and measure persistent and peak GPU memory."""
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
from tqdm import tqdm
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "validation")]
from inference_server.download_model import MODEL_ID, REVISION
from inference_server.paged_cache import BLOCK_SIZE
from validate_paged_cache import LONG_PROMPT, validate_paged_cache
from inference_server.weights import load_model

MODEL_DIR = Path("models/Qwen2.5-0.5B")
MEMORY_POINTS = (0, 1, 15, 16, 17, 31, 32, 33, 48)


def memory_experiment(model, tokenizer, device, capacities):
    """Measure post-call live cache tensors, allocated and reserved CUDA bytes."""
    if device != "cuda":
        raise ValueError("This memory experiment requires CUDA")
    ids = tokenizer(LONG_PROMPT, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    if ids.shape[1] < max(MEMORY_POINTS):
        raise ValueError("Memory test prompt is shorter than the requested token points")
    attention = model.model.layers[0].self_attn
    bytes_per_block = (2 * len(model.model.layers) * attention.num_kv_heads * BLOCK_SIZE *
                       attention.head_dim * model.model.embed_tokens.weight.element_size())
    records = []
    with torch.inference_mode():
        for capacity in tqdm(capacities, desc="Memory configurations", unit="config"):
            if capacity < max(MEMORY_POINTS):
                raise ValueError("Each capacity must hold the tested prefix")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            pool = model.create_paged_allocator(max_blocks=(capacity + BLOCK_SIZE - 1) // BLOCK_SIZE)
            cache = model.create_paged_cache(pool, capacity)
            baseline_allocated = torch.cuda.memory_allocated()
            baseline_reserved = torch.cuda.memory_reserved()
            current = 0
            for target in MEMORY_POINTS:
                torch.cuda.reset_peak_memory_stats()
                if target > current:
                    logits = model(ids[:, current:target], cache=cache, last_logits_only=True)
                    del logits
                    current = target
                torch.cuda.synchronize()
                expected_blocks = (target + BLOCK_SIZE - 1) // BLOCK_SIZE
                if pool.allocated_blocks != expected_blocks or pool.live_tensor_bytes != expected_blocks * bytes_per_block:
                    raise AssertionError("Physical block allocation does not match the valid token count")
                records.append({"capacity_tokens": capacity, "phase": "active", "tokens": target,
                                "live_blocks": pool.allocated_blocks, "cache_tensor_bytes": pool.live_tensor_bytes,
                                "cuda_allocated_delta_bytes": torch.cuda.memory_allocated() - baseline_allocated,
                                "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                                "cuda_peak_allocated_delta_bytes": torch.cuda.max_memory_allocated() - baseline_allocated,
                                "baseline_cuda_allocated_bytes": baseline_allocated,
                                "baseline_cuda_reserved_bytes": baseline_reserved})
            cache.reset()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            records.append({"capacity_tokens": capacity, "phase": "reset", "tokens": cache.length,
                            "live_blocks": pool.allocated_blocks, "cache_tensor_bytes": pool.live_tensor_bytes,
                            "cuda_allocated_delta_bytes": torch.cuda.memory_allocated() - baseline_allocated,
                            "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                            "cuda_peak_allocated_delta_bytes": torch.cuda.max_memory_allocated() - baseline_allocated,
                            "baseline_cuda_allocated_bytes": baseline_allocated,
                            "baseline_cuda_reserved_bytes": baseline_reserved})
            if pool.allocated_blocks or pool.live_tensor_bytes:
                raise AssertionError("Reset did not free all physical blocks")
    return records, ids.shape[1], bytes_per_block


def update_metrics(correctness, memory, metadata):
    lines = ["# Milestone 3 paged cache correctness and memory", "",
             f"- Run time (UTC): {metadata['run_time']}",
             f"- Hardware: {metadata['hardware']} (device: {metadata['device']})",
             f"- Model: {MODEL_ID}, revision `{REVISION}`",
             f"- Software: Python {platform.python_version()}, PyTorch {torch.__version__}, "
             f"Transformers {transformers.__version__}, PyTorch CUDA build {torch.version.cuda}.",
             f"- Settings: float32, TF32 disabled, one sequence at a time, block size {BLOCK_SIZE}, "
             f"fixed-length greedy decoding with no EOS early stop; {metadata['steps']} tokens per prompt.",
             "- Correctness compares paged with contiguous-cache logits on whole and chunked prefill "
             "and at each decode step; `[newline]` marks a newline in a prompt.", "",
             "| Prompt | Prompt tokens | Max absolute logit difference | Greedy tokens matched | Final live blocks |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in correctness:
        prompt = row["prompt"].replace("\n", " [newline] ").replace("|", "\\|")
        lines.append(f"| `{prompt}` | {row['prompt_tokens']} | {row['max_abs_logit_error']:.10g} | "
                     f"{row['greedy_tokens_checked']} of {row['greedy_tokens_checked']} | {row['final_live_blocks']} |")
    lines += ["", f"- Required maximum absolute logit difference: less than {correctness[0]['logit_tolerance']}.",
              f"- Memory prompt: {LONG_PROMPT}",
              f"- Memory prompt tokens: {metadata['memory_prompt_tokens']}; physical block tensor bytes: {metadata['bytes_per_block']}.",
              "- Before each capacity trial, synchronize and empty PyTorch's unused CUDA cache. "
              "Allocated delta is measured relative to the model-and-input baseline after outputs are released. "
              "Peak allocated delta is the peak during the most recent forward, including all model temporaries "
              "and gather buffers, not a measurement of gather buffers alone. Reserved bytes include PyTorch's allocator reserve.", ""]
    for capacity in sorted({r['capacity_tokens'] for r in memory}):
        first = next(row for row in memory if row['capacity_tokens'] == capacity)
        lines.append(f"- Capacity {capacity} baseline: {first['baseline_cuda_allocated_bytes']} allocated bytes, "
                     f"{first['baseline_cuda_reserved_bytes']} reserved bytes.")
    lines += ["", "| Capacity | Phase | Tokens | Live blocks | Cache tensor bytes | CUDA allocated delta bytes | Peak allocated delta bytes | CUDA reserved bytes |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in memory:
        lines.append(f"| {row['capacity_tokens']} | {row['phase']} | {row['tokens']} | {row['live_blocks']} | "
                     f"{row['cache_tensor_bytes']} | {row['cuda_allocated_delta_bytes']} | "
                     f"{row['cuda_peak_allocated_delta_bytes']} | {row['cuda_reserved_bytes']} |")
    lines += ["", "Run from the repository root after installing dependencies and downloading the model:",
              "", "```sh", metadata["command"], "```", ""]
    section = "\n".join(lines)
    path = Path("METRICS.md")
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "# Milestone 3 paged cache correctness and memory"
    start = text.find(marker)
    if start < 0:
        result = text.rstrip() + "\n\n" + section
    else:
        end = text.find("\n# Milestone ", start + len(marker))
        result = text[:start] + section + (text[end:] if end >= 0 else "")
    path.write_text(result, encoding="utf-8")


async def record_evidence(correctness, memory, metadata):
    import qualia
    correct_table = qualia.table("qwen-milestone-3-correctness", title="Paged versus contiguous cache correctness")
    correct_rows = [dict(row, hardware=metadata["hardware"], model=MODEL_ID, revision=REVISION,
                         dtype="float32", block_size=BLOCK_SIZE, command=metadata["command"])
                    for row in correctness]
    correct_receipt = await correct_table.write(correct_rows)
    await correct_table.flush()
    print("Correctness evidence:", correct_receipt)
    memory_table = qualia.table("qwen-milestone-3-memory", title="Paged KV cache GPU memory by token count")
    memory_rows = [dict(row, hardware=metadata["hardware"], model=MODEL_ID, revision=REVISION,
                        dtype="float32", block_size=BLOCK_SIZE, command=metadata["command"])
                   for row in memory]
    memory_receipt = await memory_table.write(memory_rows)
    await memory_table.flush()
    print("Memory evidence:", memory_receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--small-capacity", type=int, default=64)
    parser.add_argument("--large-capacity", type=int, default=512)
    parser.add_argument("--write-metrics", action="store_true")
    parser.add_argument("--record-evidence", action="store_true", help="Optional: also save results to a Qualia results store (requires the qualia package)")
    args = parser.parse_args()
    if args.steps < 1 or args.small_capacity == args.large_capacity:
        parser.error("steps must be positive and capacities must differ")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this memory experiment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = load_model(MODEL_DIR, device=args.device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    correctness = validate_paged_cache(model, tokenizer, args.device, args.steps)
    memory, memory_prompt_tokens, bytes_per_block = memory_experiment(
        model, tokenizer, args.device, [args.small_capacity, args.large_capacity])
    small = {row["tokens"]: row["cache_tensor_bytes"] for row in memory
             if row["capacity_tokens"] == args.small_capacity and row["phase"] == "active"}
    large = {row["tokens"]: row["cache_tensor_bytes"] for row in memory
             if row["capacity_tokens"] == args.large_capacity and row["phase"] == "active"}
    if small != large:
        raise AssertionError("Live cache tensor storage differs across capacity settings")
    metadata = {"run_time": datetime.now(timezone.utc).isoformat(), "device": args.device,
                "hardware": torch.cuda.get_device_name(0), "steps": args.steps,
                "memory_prompt_tokens": memory_prompt_tokens, "bytes_per_block": bytes_per_block,
                "command": shlex.join(["python", *sys.argv])}
    if args.write_metrics:
        update_metrics(correctness, memory, metadata)
    if args.record_evidence:
        asyncio.run(record_evidence(correctness, memory, metadata))
    print(json.dumps({"correctness": correctness, "memory": memory, "metadata": metadata}, indent=2))
    print("PASS: paged outputs and block memory checks agree")


if __name__ == "__main__":
    main()
