"""Time the real server's scheduler steps while the HTTP benchmark runs against it. Needs CUDA.

Runs the server in this process with scheduler.step wrapped, then the serving benchmark
as a child process. For each timed burst it reports step count, time inside steps, and
the rest of the burst's span: compare step_ms_mean with profile_decode.py's burst replay
(slower steps = contention with the HTTP thread) and idle_ms (worker waiting on requests).

Run from the repository root: python benchmarks/profile_http.py [--prefill-budget 1024]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import uvicorn
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.server import ServerSettings, create_app
from inference_server.weights import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--prefill-budget", type=int, default=256)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--switch-interval", type=float, help="sys.setswitchinterval seconds (Python default 0.005)")
    args = parser.parse_args()
    if args.switch_interval:
        sys.setswitchinterval(args.switch_interval)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = load_model(args.model_dir, device="cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    settings = ServerSettings(pool_blocks=640, max_active=64, max_output_tokens=32,
                              prefill_token_budget=args.prefill_budget, attention_backend="triton")
    app = create_app(model, tokenizer, settings)
    scheduler = app.state.worker.scheduler
    steps = []  # (start, end, tokens emitted)
    original = scheduler.step

    def timed_step():
        start = time.perf_counter()
        events = original()
        torch.cuda.synchronize()
        steps.append((start, time.perf_counter(), sum(e["kind"] == "token" for e in events)))
        return events

    scheduler.step = timed_step
    submits = []
    original_submit = scheduler.submit

    def timed_submit(*args, **kwargs):
        submits.append(time.perf_counter())
        return original_submit(*args, **kwargs)

    scheduler.submit = timed_submit
    arrivals = []

    async def timed_app(scope, receive, send):
        if scope["type"] == "http":
            arrivals.append(time.perf_counter())
        await app(scope, receive, send)

    server = uvicorn.Server(uvicorn.Config(timed_app, host="127.0.0.1", port=args.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    client_start = time.process_time(), time.perf_counter()
    result = subprocess.run(
        [sys.executable, "benchmarks/serving_benchmark.py", "run", "--backend", "profile-http",
         "--url", f"http://127.0.0.1:{args.port}", "--workload", "data/wikitext2-qwen-128.jsonl",
         "--gold", "artifacts/milestone6-hf-gold.json", "--requests", "64", "--max-tokens", "32",
         "--concurrency", str(args.concurrency), "--repeats", "3", "--warmups", "4",
         "--output", "/tmp/profile-http-trace.json", "--server-versions", "profile",
         "--server-command", "in-process"], capture_output=True, text=True)
    server_cpu = time.process_time() - client_start[0]
    wall = time.perf_counter() - client_start[1]
    server.should_exit = True
    if result.returncode:
        raise SystemExit(result.stdout[-3000:] + result.stderr[-3000:])
    child = os.times()
    trace = json.loads(Path("/tmp/profile-http-trace.json").read_text())
    elapsed = trace["traces"][str(args.concurrency)]["elapsed_seconds"]

    # perf_counter is CLOCK_MONOTONIC on Linux, shared with the client process, so each
    # timed repetition's window [first request sent, last response done] selects its steps.
    records = trace["traces"][str(args.concurrency)]["requests"]
    report = {"cpus": len(os.sched_getaffinity(0)), "prefill_token_budget": args.prefill_budget,
              "server_cpu_utilization": server_cpu / wall,
              "client_cpu_utilization": (child.children_user + child.children_system) / wall,
              "client_elapsed_s": elapsed, "repetitions": []}
    for repetition in sorted({r["repetition"] for r in records}):
        rep = [r for r in records if r["repetition"] == repetition]
        begin, end = min(r["start_ns"] for r in rep) / 1e9, max(r["end_ns"] for r in rep) / 1e9
        window = [s for s in steps if begin <= s[0] and s[1] <= end]
        inside = sum(e - s for s, e, _ in window)
        sent = sorted(r["start_ns"] / 1e9 - begin for r in rep)
        accepted = sorted(t - begin for t in submits if begin <= t <= end)
        arrived = sorted(t - begin for t in arrivals if begin <= t <= end)
        report["repetitions"].append({
            "span_s": end - begin, "steps": len(window), "step_ms_mean": 1000 * inside / len(window),
            "idle_between_steps_ms": 1000 * (window[-1][1] - window[0][0] - inside),
            "before_first_step_ms": 1000 * (window[0][0] - begin), "after_last_step_ms": 1000 * (end - window[-1][1]),
            "tokens": sum(s[2] for s in window), "tokens_first_8_steps": [s[2] for s in window[:8]],
            # Seconds after the first request was sent: client sends, server receives, worker submits, at 1st/32nd/64th.
            "client_sent_s": [round(sent[i], 3) for i in (0, len(sent) // 2, -1)],
            "server_arrived_s": [round(arrived[i], 3) for i in (0, len(arrived) // 2, -1)],
            "worker_submitted_s": [round(accepted[i], 3) for i in (0, len(accepted) // 2, -1)]})
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
