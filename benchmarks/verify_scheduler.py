"""Verify continuous scheduling against independent real-model greedy outputs."""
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
from inference_server.scheduler import ContinuousScheduler
from validate_paged_cache import LONG_PROMPT
from inference_server.weights import load_model

MODEL_DIR = Path("models/Qwen2.5-0.5B")


def independent_greedy(model, prompt, count, device):
    ids = torch.tensor([prompt], device=device, dtype=torch.long)
    generated = []
    with torch.inference_mode():
        for _ in range(count):
            token = model(ids, last_logits_only=True).argmax(dim=-1)
            generated.append(int(token.item()))
            ids = torch.cat((ids, token), dim=1)
    return generated


def make_workload(tokenizer, count):
    source = tokenizer(LONG_PROMPT, add_special_tokens=True).input_ids
    lengths = (4, 7, 11, 15, 16, 17, 24, 32, 48)
    limits = (4, 6, 9, 13)
    if len(source) < max(lengths):
        raise ValueError("The workload source is too short")
    workload = []
    for index in range(count):
        length = lengths[index % len(lengths)]
        start = (index // len(lengths)) % (len(source) - length + 1)
        workload.append((f"request-{index:03d}", source[start:start + length], limits[index % len(limits)]))
    return workload


def run_steps(scheduler, max_iterations, label):
    previous = sum(request.status == "finished" for request in scheduler.requests.values())
    with tqdm(total=len(scheduler.requests), initial=previous, desc=label, unit="request") as progress:
        while previous < len(scheduler.requests) and scheduler.iteration < max_iterations:
            scheduler.step()
            completed = sum(request.status == "finished" for request in scheduler.requests.values())
            progress.update(completed - previous)
            previous = completed
    if previous != len(scheduler.requests):
        raise AssertionError("Scheduler did not complete within the iteration limit")


def check_events(scheduler, expected):
    for request in scheduler.requests.values():
        if request.status != "finished" or request.generated != expected[request.request_id]:
            raise AssertionError(f"Output mismatch or unfinished request: {request.request_id}")
        events = [event for event in scheduler.trace
                  if event["kind"] == "token" and event["request_id"] == request.request_id]
        if ([event["token_id"] for event in events] != request.generated or
                [event["token_index"] for event in events] != list(range(len(request.generated)))):
            raise AssertionError(f"Missing or duplicate token event: {request.request_id}")
    if scheduler.allocator.allocated_blocks != 0:
        raise AssertionError("Blocks remained allocated after all requests finished")


def summarize(scenario, scheduler, late_ids, peak_outstanding, expected, settings):
    trace = scheduler.trace
    batches = [event for event in trace if event["kind"] == "batch"]
    decode = [event for event in batches if event["phase"] == "decode"]
    prompts = [len(r.prompt_ids) for r in scheduler.requests.values()]
    limits = [r.max_new_tokens for r in scheduler.requests.values()]
    joined = {event["request_id"] for event in trace if event["kind"] == "admitted" and event["request_id"] in late_ids}
    return {"scenario": scenario, "requests": len(expected),
            "requests_matched": sum(r.generated == expected[r.request_id] for r in scheduler.requests.values()),
            "total_generated_tokens": sum(len(r.generated) for r in scheduler.requests.values()),
            "min_prompt_tokens": min(prompts), "max_prompt_tokens": max(prompts),
            "min_requested_tokens": min(limits), "max_requested_tokens": max(limits),
            "peak_outstanding_requests": peak_outstanding, "iterations": scheduler.iteration,
            "batch_calls": len(batches), "max_batch_sequences": max((len(b["request_ids"]) for b in batches), default=0),
            "max_decode_batch_sequences": max((len(b["request_ids"]) for b in decode), default=0),
            "preemptions": sum(event["kind"] == "preempted" for event in trace),
            "recomputations": sum(event["kind"] == "recomputed" for event in trace),
            "late_arrivals": len(late_ids), "late_admissions": len(joined),
            "live_blocks_after_completion": scheduler.allocator.allocated_blocks,
            **settings}


def verify_concurrent(model, tokenizer, args):
    workload = make_workload(tokenizer, args.requests)
    expected = {request_id: independent_greedy(model, prompt, limit, args.device)
                for request_id, prompt, limit in tqdm(workload, desc="Independent references", unit="request")}
    pool = model.create_paged_allocator(args.pool_blocks)
    scheduler = ContinuousScheduler(model, pool, max_active=args.max_active,
                                    prefill_token_budget=args.prefill_budget, prefill_chunk_size=args.prefill_chunk)
    split = args.requests // 2
    for request_id, prompt, limit in workload[:split]:
        scheduler.submit(request_id, prompt, limit)
    scheduler.step()
    if not any(request.status == "decode" for request in scheduler.requests.values()):
        raise AssertionError("No original request began decoding before late arrivals")
    for request_id, prompt, limit in workload[split:]:
        scheduler.submit(request_id, prompt, limit)
    late_ids = {request_id for request_id, _, _ in workload[split:]}
    peak_outstanding = sum(request.status != "finished" for request in scheduler.requests.values())
    if peak_outstanding != args.requests:
        raise AssertionError("The workload did not have all requests outstanding concurrently")
    join_iteration = scheduler.iteration + 1
    join_events = scheduler.step()
    if not any(e["kind"] == "admitted" and e["request_id"] in late_ids for e in join_events):
        raise AssertionError("Late arrivals were not admitted in the next iteration")
    if not any(e["kind"] == "batch" and e["phase"] == "decode" and len(e["request_ids"]) > 1
               and e["iteration"] == join_iteration for e in join_events):
        raise AssertionError("Late arrivals did not join while existing requests were decoding as a batch")
    run_steps(scheduler, args.max_iterations, "Concurrent scheduling")
    check_events(scheduler, expected)
    settings = {"pool_blocks": args.pool_blocks, "max_active": args.max_active,
                "prefill_token_budget": args.prefill_budget, "prefill_chunk_size": args.prefill_chunk}
    return scheduler, summarize("concurrent", scheduler, late_ids, peak_outstanding, expected, settings)


def verify_preemption(model, tokenizer, args):
    source = tokenizer(LONG_PROMPT, add_special_tokens=True).input_ids
    workload = [("older", source[:15], 4), ("younger", source[15:30], 4)]
    expected = {request_id: independent_greedy(model, prompt, limit, args.device)
                for request_id, prompt, limit in workload}
    pool = model.create_paged_allocator(max_blocks=2)
    scheduler = ContinuousScheduler(model, pool, max_active=2, prefill_token_budget=32, prefill_chunk_size=16)
    for request_id, prompt, limit in workload:
        scheduler.submit(request_id, prompt, limit)
    try:
        scheduler.submit("impossible", source[:31], 4)
    except ValueError as error:
        if "fit in the block pool" not in str(error):
            raise
    else:
        raise AssertionError("An individually infeasible request was not rejected")
    run_steps(scheduler, args.max_iterations, "Forced preemption")
    check_events(scheduler, expected)
    if not any(e["kind"] == "preempted" and e["request_id"] == "younger" and e["released_blocks"] > 0
               for e in scheduler.trace):
        raise AssertionError("Expected a real block-releasing preemption")
    if not any(e["kind"] == "recomputed" and e["request_id"] == "younger" for e in scheduler.trace):
        raise AssertionError("Preempted request did not rebuild its cache")
    settings = {"pool_blocks": 2, "max_active": 2, "prefill_token_budget": 32, "prefill_chunk_size": 16}
    return scheduler, summarize("forced_preemption", scheduler, set(), len(workload), expected, settings)


def update_metrics(rows, metadata, trace_paths):
    lines = ["# Milestone 4 continuous batching correctness", "",
             f"- Run time (UTC): {metadata['run_time']}",
             f"- Hardware: {metadata['hardware']} (device: {metadata['device']})",
             f"- Model: {MODEL_ID}, revision `{REVISION}`",
             f"- Software: Python {platform.python_version()}, PyTorch {torch.__version__}, "
             f"Transformers {transformers.__version__}, PyTorch CUDA build {torch.version.cuda}.",
             "- Settings: float32; TF32 disabled; greedy decoding without EOS early stop; "
             "single-worker packed projections with per-sequence paged attention; "
             "references independently recompute each full prefix.",
             "- The concurrent scenario submits its second group after the first group starts decoding. "
             "The forced-preemption scenario also verifies rejection of a request that cannot fit alone.", "",
             "| Scenario | Requests matched | Generated tokens | Prompt token range | Requested token range | Peak outstanding | Iterations | Batch calls | Max batch sequences | Max decode batch | Preemptions | Recomputation completions | Late arrivals admitted | Blocks after |",
             "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for row in rows:
        lines.append(f"| {row['scenario']} | {row['requests_matched']} of {row['requests']} | {row['total_generated_tokens']} | "
                     f"{row['min_prompt_tokens']}–{row['max_prompt_tokens']} | {row['min_requested_tokens']}–{row['max_requested_tokens']} | "
                     f"{row['peak_outstanding_requests']} | {row['iterations']} | {row['batch_calls']} | "
                     f"{row['max_batch_sequences']} | {row['max_decode_batch_sequences']} | {row['preemptions']} | "
                     f"{row['recomputations']} | {row['late_admissions']} of {row['late_arrivals']} | {row['live_blocks_after_completion']} |")
    lines += [""]
    for row in rows:
        lines.append(f"- {row['scenario']} settings: pool {row['pool_blocks']} blocks; max active {row['max_active']}; "
                     f"prefill token budget {row['prefill_token_budget']}; chunk size {row['prefill_chunk_size']}.")
    if trace_paths:
        lines += ["", f"- Event traces: `{trace_paths[0]}` and `{trace_paths[1]}` (paths relative to the repository root)."]
    lines += ["", "Run from the repository root after installing dependencies and downloading the model:",
              "", "```sh", metadata['command'], "```", ""]
    section = "\n".join(lines)
    path = Path("METRICS.md")
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "# Milestone 4 continuous batching correctness"
    start = text.find(marker)
    if start < 0:
        result = text.rstrip() + "\n\n" + section
    else:
        end = text.find("\n# Milestone ", start + len(marker))
        result = text[:start] + section + (text[end:] if end >= 0 else "")
    path.write_text(result, encoding="utf-8")


async def record_evidence(rows, metadata):
    import qualia
    table = qualia.table("qwen-milestone-4-verification", title="Continuous batching correctness and scheduling")
    records = [dict(row, hardware=metadata['hardware'], model=MODEL_ID, revision=REVISION,
                    dtype="float32", command=metadata['command']) for row in rows]
    receipt = await table.write(records)
    await table.flush()
    print("Verification evidence:", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--pool-blocks", type=int, default=256)
    parser.add_argument("--max-active", type=int, default=50)
    parser.add_argument("--prefill-budget", type=int, default=384)
    parser.add_argument("--prefill-chunk", type=int, default=16)
    parser.add_argument("--max-iterations", type=int, default=400)
    parser.add_argument("--write-metrics", action="store_true")
    parser.add_argument("--record-evidence", action="store_true", help="Optional: also save results to a Qualia results store (requires the qualia package)")
    parser.add_argument("--write-trace", action="store_true")
    args = parser.parse_args()
    if args.requests < 4 or args.max_active < args.requests or args.max_iterations < 1:
        parser.error("at least four requests, max_active >= requests, and a positive iteration limit are required")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = load_model(MODEL_DIR, device=args.device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    concurrent, concurrent_row = verify_concurrent(model, tokenizer, args)
    preemption, preemption_row = verify_preemption(model, tokenizer, args)
    rows = [concurrent_row, preemption_row]
    metadata = {"run_time": datetime.now(timezone.utc).isoformat(), "device": args.device,
                "hardware": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor() or platform.machine(),
                "command": shlex.join(["python", *sys.argv])}
    trace_paths = []
    if args.write_trace:
        Path("artifacts").mkdir(exist_ok=True)
        for label, scheduler in (("concurrent", concurrent), ("preemption", preemption)):
            path = Path("artifacts") / f"milestone4-{label}-trace.json"
            path.write_text(json.dumps(scheduler.trace, indent=2) + "\n", encoding="utf-8")
            trace_paths.append(str(path))
    if args.write_metrics:
        update_metrics(rows, metadata, trace_paths)
    if args.record_evidence:
        asyncio.run(record_evidence(rows, metadata))
    print(json.dumps({"scenarios": rows, "metadata": metadata}, indent=2))
    print("PASS: continuous outputs match independent references")


if __name__ == "__main__":
    main()
