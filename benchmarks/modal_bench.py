"""Run the serving benchmark against the default (pooled) server on a Modal L4.

Run from the repository root: modal run benchmarks/modal_bench.py [--attention triton]
GPU test suite instead: modal run benchmarks/modal_bench.py --tests
Writes artifacts/v2-pooled-default[-triton]-traces.json and prints throughput next to v1.
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO = "/root/repo"
CACHE = "/cache"
SERVER_COMMAND = ("python -m inference_server.server --device cuda --host 127.0.0.1 --port 8000 "
                  "--pool-blocks 640 --max-active 64 --max-output-tokens 32")


def _run_config(attention):
    if attention not in ("torch", "triton"):
        raise ValueError("attention must be torch or triton")
    suffix = "" if attention == "torch" else f"-{attention}"
    command = f"{SERVER_COMMAND} --attention-backend {attention}"  # explicit: the server default is auto
    return f"pooled-default-{attention}", f"artifacts/v2-pooled-default{suffix}-traces.json", command
CONCURRENCY = [1, 8, 32, 64]
V1_TPS = {"v1 lazy/PyTorch": [22.5, 37.1, 40.0, 40.2],
          "v1 fixed pool/PyTorch": [22.2, 35.0, 38.0, 38.1],
          "v1 fixed pool/Triton": [25.6, 59.4, 72.4, 73.9]}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .add_local_dir(str(ROOT), REPO, ignore=[".git", "**/.git", "models", "**/__pycache__",
                                            ".pytest_cache", ".venv"])
)
volume = modal.Volume.from_name("qwen-models", create_if_missing=True)
app = modal.App("inference-server-bench", image=image)


def _tail(path, lines=60):
    return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])


def _prepare_repo():
    """cd into the repo and link the cached weights (downloaded once into the volume)."""
    import os
    import sys

    from huggingface_hub import snapshot_download

    os.chdir(REPO)
    sys.path.insert(0, REPO)
    from inference_server.download_model import ALLOW_PATTERNS, MODEL_ID, REVISION

    weights = Path(CACHE) / "Qwen2.5-0.5B"
    if not all((weights / name).exists() for name in ALLOW_PATTERNS):
        snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=str(weights),
                          allow_patterns=ALLOW_PATTERNS)
        volume.commit()
    Path("models").mkdir(exist_ok=True)
    link = Path("models/Qwen2.5-0.5B")
    if not link.exists():
        link.symlink_to(weights, target_is_directory=True)


@app.function(gpu="L4", timeout=1800, volumes={CACHE: volume})
def run_tests():
    import subprocess
    import sys

    _prepare_repo()
    result = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-rs"],
                            capture_output=True, text=True)
    return result.returncode, result.stdout[-6000:] + result.stderr[-2000:]


@app.function(gpu="L4", timeout=3600, volumes={CACHE: volume})
def bench(attention="torch"):
    import shlex
    import socket
    import subprocess
    import sys
    import time

    import torch
    import triton

    backend, output, server_command = _run_config(attention)
    _prepare_repo()

    log_path = "/tmp/server.log"
    log = open(log_path, "w")
    server = subprocess.Popen(shlex.split(server_command), stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 300
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited early with code {server.returncode}:\n{_tail(log_path)}")
            try:
                socket.create_connection(("127.0.0.1", 8000), timeout=1).close()
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Server not listening after 5 minutes:\n{_tail(log_path)}")
                time.sleep(2)

        versions = (f"PyTorch {torch.__version__}, Triton {triton.__version__}; "
                    "pooled cache default, prefill budget 256, chunk 32")
        result = subprocess.run(
            [sys.executable, "benchmarks/serving_benchmark.py", "run", "--backend", backend,
             "--url", "http://127.0.0.1:8000", "--workload", "data/wikitext2-qwen-128.jsonl",
             "--gold", "artifacts/milestone6-hf-gold.json", "--requests", "64", "--max-tokens", "32",
             "--concurrency", *map(str, CONCURRENCY), "--repeats", "3", "--warmups", "4",
             "--output", output, "--server-versions", versions, "--server-command", server_command],
            capture_output=True, text=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()

    trace = Path(output)
    return {"returncode": result.returncode, "stdout": result.stdout,
            "stderr_tail": "\n".join(result.stderr.splitlines()[-40:]),
            "server_log_tail": _tail(log_path), "trace": trace.read_bytes() if trace.exists() else None}


@app.local_entrypoint()
def main(attention: str = "torch", tests: bool = False):
    if tests:
        code, output = run_tests.remote()
        print(output)
        if code:
            raise SystemExit(f"GPU tests failed with exit code {code}")
        return
    backend, output, _ = _run_config(attention)
    out = bench.remote(attention)
    if out["trace"] is not None:
        (ROOT / output).write_bytes(out["trace"])
        print(f"Wrote {output}")
    if out["returncode"] != 0:
        print(out["stdout"][-4000:])
        print("--- benchmark stderr (tail) ---\n" + out["stderr_tail"])
        print("--- server log (tail) ---\n" + out["server_log_tail"])
        raise SystemExit(f"Benchmark failed with exit code {out['returncode']}")

    import sys
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from serving_benchmark import summarize
    artifact = json.loads(out["trace"])
    meta, traces = artifact["metadata"], artifact["traces"]
    new = {c: summarize(meta["backend"], c, meta["repeats"], traces[str(c)]["requests"],
                        traces[str(c)]["elapsed_seconds"], meta)["throughput_median_tps"]
           for c in CONCURRENCY if str(c) in traces}
    label = {"torch": "PyTorch", "triton": "Triton"}[attention]
    columns = {**V1_TPS, f"v2 pooled default/{label}": [new.get(c) for c in CONCURRENCY]}
    print("\nthroughput_median_tps (output tokens/s)")
    print("| concurrency | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    for index, c in enumerate(CONCURRENCY):
        cells = [f"{values[index]:.1f}" if values[index] is not None else "-" for values in columns.values()]
        print(f"| {c} | " + " | ".join(cells) + " |")

    bad =[(c, r) for c, saved in traces.items() for r in saved["requests"] if r["error"]]
    print(f"\nFailed or incorrect requests: {len(bad)}")
    for c, r in bad[:10]:
        print(f"  c={c} rep={r['repetition']}: {r['error']}")
