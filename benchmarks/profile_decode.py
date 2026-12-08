"""Break down where a serving step's time goes, without HTTP. Needs CUDA.

1. forward_packed alone: a 64-sequence decode step and a 256-token prefill chunk,
   wall time (synchronized) vs GPU kernel time and kernel launches (torch.profiler).
2. Scheduler replay of the benchmark's closed loop: 64 requests in flight, each
   generating 32 tokens, a new 128-token prompt submitted whenever one finishes.
   Each step is split into model forwards (decode-only, or carrying prefill) and the rest.

Run from the repository root: python benchmarks/profile_decode.py [--dtype bfloat16]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.scheduler import ContinuousScheduler
from inference_server.weights import load_model


def synced(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def median_ms(fn, repeats):
    return statistics.median(synced(fn)[1] for _ in range(repeats))


def kernel_profile(fn, steps):
    """GPU kernel time and kernel launches per call, plus the top ops by GPU time."""
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    gpu_ms = sum(e.device_time for e in kernels) / 1000 / steps
    top = sorted(prof.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)[:8]
    return {"gpu_kernel_ms": gpu_ms, "kernel_launches": len(kernels) / steps,
            "top_gpu_ops": [(e.key[:60], round(e.self_device_time_total / 1000 / steps, 3), e.count // steps)
                            for e in top]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B")
    parser.add_argument("--workload", default="data/wikitext2-qwen-128.jsonl")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--attention-backend", choices=["torch", "triton"], default="triton")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = load_model(args.model_dir, device="cuda", dtype=getattr(torch, args.dtype))
    prompts = [json.loads(line)["token_ids"] for line in Path(args.workload).read_text().splitlines() if line][:64]
    result = {"dtype": args.dtype, "attention": args.attention_backend, "concurrency": args.concurrency,
              "gpu": torch.cuda.get_device_name()}

    # 1. forward_packed alone.
    pool = model.create_paged_allocator(640, pool_backend="pooled", attention_backend=args.attention_backend)
    caches = [model.create_paged_cache(pool, capacity=160) for _ in range(args.concurrency)]
    with torch.inference_mode():
        for index, cache in enumerate(caches):
            model.forward_packed([(torch.tensor(prompts[index % 64], device="cuda"), cache)])
        token = torch.tensor([42], device="cuda")

        def decode():
            # Roll each cache back so every call decodes at the same context length.
            logits = model.forward_packed([(token, cache) for cache in caches])
            for cache in caches:
                cache.length -= 1
            return logits

        for _ in range(3):
            decode()
        result["decode_forward_ms"] = median_ms(decode, 20)
        result["decode_kernels"] = kernel_profile(decode, 5)
        prefill_caches = [model.create_paged_cache(pool, capacity=160) for _ in range(8)]
        chunk = [(torch.tensor(prompts[i][:32], device="cuda"), cache) for i, cache in enumerate(prefill_caches)]

        def prefill():
            logits = model.forward_packed(chunk)
            for cache in prefill_caches:
                cache.reset()
            return logits

        prefill()
        result["prefill_256_tokens_forward_ms"] = median_ms(prefill, 10)
        result["prefill_kernels"] = kernel_profile(prefill, 3)
        for cache in caches + prefill_caches:
            cache.reset()

    # 2. Scheduler replay of the closed loop.
    pool = model.create_paged_allocator(640, pool_backend="pooled", attention_backend=args.attention_backend)
    scheduler = ContinuousScheduler(model, pool, max_active=args.concurrency, prefill_token_budget=256,
                                    prefill_chunk_size=32)
    phase_ms = []
    original = model.forward_packed

    def timed_forward(items):
        logits, ms = synced(lambda: original(items))
        kind = "decode_only" if all(ids.numel() == 1 for ids, _ in items) else "with_prefill"
        phase_ms[-1][kind] += ms
        phase_ms[-1]["forwards"] += 1
        phase_ms[-1]["decode_tokens"] += sum(ids.numel() == 1 for ids, _ in items)
        phase_ms[-1]["prefill_tokens"] += sum(ids.numel() for ids, _ in items if ids.numel() > 1)
        return logits

    model.forward_packed = timed_forward
    submitted = 0

    def submit():
        nonlocal submitted
        scheduler.submit(f"r{submitted}", prompts[submitted % 64], 32)
        submitted += 1

    for _ in range(args.concurrency):
        submit()
    steps = []
    with torch.inference_mode():
        for _ in range(args.steps):
            phase_ms.append({"decode_only": 0.0, "with_prefill": 0.0, "forwards": 0,
                             "decode_tokens": 0, "prefill_tokens": 0})
            _, ms = synced(scheduler.step)
            steps.append(ms)
            for request_id, request in list(scheduler.requests.items()):
                if request.status == "finished":
                    scheduler.forget(request_id)
                    submit()
    model.forward_packed = original
    warm = slice(len(steps) // 3, None)  # skip the initial all-prefill ramp
    phases, walls = phase_ms[warm], steps[warm]
    generated = sum(p["decode_tokens"] for p in phases)
    result["replay"] = {
        "steps": len(walls), "step_ms_median": statistics.median(walls),
        "forwards_per_step": statistics.mean(p["forwards"] for p in phases),
        "decode_only_forward_ms_mean": statistics.mean(p["decode_only"] for p in phases),
        "forward_with_prefill_ms_mean": statistics.mean(p["with_prefill"] for p in phases),
        "other_ms_mean": statistics.mean(w - p["decode_only"] - p["with_prefill"] for w, p in zip(walls, phases)),
        "steps_with_prefill": sum(p["prefill_tokens"] > 0 for p in phases),
        "decode_tokens_per_step": generated / len(phases),
        "prefill_tokens_per_step": sum(p["prefill_tokens"] for p in phases) / len(phases),
        "output_tokens_per_s": generated / (sum(walls) / 1000),
    }
    for section in ("decode_kernels", "prefill_kernels"):
        result[section]["top_gpu_ops"] = [" | ".join(map(str, op)) for op in result[section]["top_gpu_ops"][:5]]
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
