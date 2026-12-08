# Qwen inference server from scratch

**Status: v1 complete, results below. v2 is in progress: batched attention, the fixed-pool default, batched Triton cache writes, bf16 serving and one model forward per scheduler step are done: ~700 tok/s at c=64 on an L4 (v1: 40). Profiling shows each forward is limited by CPU kernel launches (~1,060 per forward), which is also why bf16 is no faster than fp32. The HTTP layer was profiled (see "Where the HTTP gap went"); CUDA graphs are next; Poisson-arrival benchmarks after that.**

A from-scratch LLM inference server for Qwen2.5-0.5B: a hand-written PyTorch forward pass, contiguous and paged KV caches, a continuous-batching scheduler with preemption, a Triton paged-attention kernel, and an OpenAI-compatible streaming completions endpoint. No Hugging Face model classes are used in the model or loader; Hugging Face provides only the tokenizer and an independent correctness reference. Every benchmark checks generated token IDs against that reference before timing anything.

## Results

All runs: NVIDIA L4, fp32, greedy decoding. Full settings, raw traces and exact commands are in [METRICS.md](METRICS.md).

**Correctness vs Hugging Face.** All 1,671,296 prompt logits match `transformers` within 1.9e-5 (tolerance 1e-3), and 50 of 50 greedy tokens match. The cached, paged, batched, preempted and Triton paths are each checked against a simpler reference path: logits within 1e-3 and identical greedy tokens.

**Serving throughput** (output tokens/s; 64 WikiText-2 prompts of 128 tokens, up to 32 new tokens each, closed-loop clients at concurrency c):

| Backend | c=1 | c=8 | c=32 | c=64 |
| --- | ---: | ---: | ---: | ---: |
| HF `generate`, serial (baseline) | 31.4 | 31.4 | 31.5 | 31.3 |
| This server: lazy paged cache, PyTorch attention | 22.5 | 37.1 | 40.0 | 40.2 |
| This server: fixed pool, PyTorch attention | 22.2 | 35.0 | 38.0 | 38.1 |
| This server: fixed pool, Triton attention | 25.6 | 59.4 | 72.4 | 73.9 |
| This server: Triton + packed RoPE | | 132.3 | | |
| v2: fixed pool (default), batched PyTorch attention | 25.1 | 135.6 | 348.1 | 381.8 |
| v2: fixed pool, Triton attention (two forwards per step) | 32.3 | 188.6 | 485.0 | 559.9 |
| v2: fixed pool, Triton attention, bf16 (two forwards per step) | 32.8 | 185.1 | 484.9 | 562.8 |
| v2: fixed pool, Triton attention, one forward per step | 33.0 | 225.1 | 606.7 | 690.1 |
| **v2: same, one event hand-off per step (current default)** | **32.5** | **224.0** | **595.1** | **699.0** |
| v2: same, `--prefill-token-budget 1024` | 33.6 | 232.1 | 612.8 | 740.7 |
| vLLM 0.10.2 (same model, fp32) | 32.0 | 256.1 | 461.8 | 383.6 |

Packed RoPE computes rotary angles once per batch instead of once per sequence per layer. It was measured at c=8 only, against a same-day Triton baseline of 61.0 tok/s; a repeat gave 136.2 vs 58.7. At c=8, vLLM is still about 2× faster than packed RoPE.

The v2 row runs one padded, masked attention call per layer and reads every sequence's KV blocks from the fixed pool in one indexed gather, instead of looping over sequences in Python. It removed the ~40 tok/s plateau. It passed the same token-ID correctness gate, and all 768 timed requests matched. Median time to first token at c=64 is 1.76 s (v2 trace: `artifacts/v2-pooled-default-traces.json`, run with `modal run benchmarks/modal_bench.py`).

The v2 Triton row writes every sequence's new K/V into the pool with one indexed write per layer and builds the kernel's block tables once per batch. Before that change, Triton wrote K/V with a per-sequence Python loop every layer and reached only 255 / 274 tok/s at c=32 / 64, behind PyTorch. Median time between tokens at c=32 is 38 ms with Triton vs 56 ms with PyTorch. Against the vLLM row (measured earlier on the same L4 and workload, not rerun), Triton is ahead at c=32 and c=64 and behind at c=1 and c=8 (traces: `artifacts/v2-triton-two-forwards-traces.json`, and `artifacts/v2-triton-before-write-fix-traces.json` for the earlier run; command `modal run benchmarks/modal_bench.py --attention triton`).

**One forward per step.** `benchmarks/profile_decode.py` showed that each model forward costs about 33 ms of CPU time launching ~1,060 small GPU kernels, while the GPU itself is busy for only 14 ms (fp32 decode at c=64). Each scheduler step ran a decode forward and then a prefill forward, paying that cost twice. Running both in one `forward_packed` call cut the step from 75 ms to 46 ms in a replay without HTTP, and raised HTTP throughput by 19–25% at c≥8, with lower tail latency (c=64 TTFT p99 2.6 s → 1.7 s). It passed the exact token-ID correctness gate and all 768 timed requests matched (trace: `artifacts/v2-pooled-default-triton-traces.json`). Against the vLLM row (measured earlier, not rerun), it is ahead at c=32 and c=64 and behind at c=8.

**Where the HTTP gap went.** The earlier comparison of 1,218 tok/s without HTTP against 690 with it was misleading. The replay refilled slots forever, but at c=64 the benchmark sends exactly 64 prompts at once and stops when they finish, which spends half its steps on prefill. Replaying that burst without HTTP gives 859 tok/s (`benchmarks/profile_decode.py --prefill-budget ...`), so the real HTTP cost is about 20%, not 43%. `benchmarks/profile_http.py` times the real server's steps during the benchmark and splits that 20%:
- **Idle between steps (~0.2 s per repetition):** the worker posted each token to the HTTP thread separately. It now hands over a whole step's events at once, which cut the idle time to ~15 ms. End-to-end throughput moved within run-to-run noise (699 vs 690 tok/s at c=64).
- **Slow request arrival (~0.2–0.4 s per repetition):** this is the benchmark client, not the server. With reused keep-alive connections, httpx delivers a batch of 64 requests over ~1 s, also against a server that does nothing. `serving_benchmark.py --no-keepalive` avoids it (706 tok/s at c=64). The default is unchanged so the rows above stay comparable.

A larger prefill budget finishes the burst's prefill in fewer steps: 1024 gives 741 tok/s at c=64 (+6%). It is not the default because each prefill step gets longer, so time-between-tokens p99 rises from 54 to 138 ms at c=64.

**bf16** (`--dtype bfloat16`, measured before the one-forward change) runs at the same speed as fp32, within 2% at every concurrency. Halving the bytes per step did not help because the GPU is not the bottleneck: at c=64 a decode step takes about 47 ms, while reading the fp32 weights once takes about 7 ms at the L4's memory bandwidth. bf16 cannot match fp32 token for token, so it is checked against the fp32 reference with a near-tie rule. Each response must match exactly up to its first differing token, and that difference is accepted only where fp32's top two logits were within 0.5 of each other (threshold fixed before the run; margins from `benchmarks/gold_margins.py`). 373 of 768 timed responses matched exactly. The other 395 differed only at positions where the fp32 margin was at most 0.157 (median 0.035), well inside the threshold; none failed (trace: `artifacts/v2-pooled-default-triton-bf16-traces.json`).

## Architecture

```
model.safetensors              (all modules below live in inference_server/)
      │
      ▼
weights.py ─────────── strict safetensors loader (bf16 → fp32, exact names and shapes)
      │
      ▼
model.py ───────────── Qwen2 forward: RMSNorm, RoPE, grouped-query attention, SwiGLU MLP;
      │                packed forward shares projections and MLP across sequences
      ▼
paged_cache.py ─────── 16-token KV blocks + per-sequence block tables
paged_pool.py          (one fixed pool at startup, the default; or lazy allocator)
triton_paged_attention.py   Triton kernel over the block tables
      │
      ▼
scheduler.py ───────── continuous batching, chunked prefill,
      │                evict-youngest preemption with recompute
      ▼
server_worker.py ───── single scheduler thread, bounded per-client queues
server.py ──────────── FastAPI /v1/completions, SSE streaming, disconnect cancellation
```

## Quickstart

Install PyTorch for your machine first, then:

```sh
python -m pip install -r requirements.txt
python -m inference_server.download_model   # pinned Qwen/Qwen2.5-0.5B revision
python -m pytest tests -q                    # CUDA-only tests skip on CPU
python -m inference_server.server --device cuda   # or --device cpu; listens on 127.0.0.1:8000
```

The server uses the fixed KV pool by default (`--pool-backend lazy` restores the lazy allocator). On CUDA with Triton installed it uses the Triton attention kernel; otherwise PyTorch attention (`--attention-backend torch` forces PyTorch).

```sh
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B","prompt":"The capital of France is","max_tokens":16,"stream":true}'
```

## Files

- `inference_server/`: the server itself.
  - `model.py`, `weights.py`: forward pass and strict checkpoint loader.
  - `kv_cache.py`, `paged_cache.py`, `paged_pool.py`: contiguous cache, lazy paged cache, fixed pool.
  - `triton_paged_attention.py`: Triton causal paged attention for packed queries.
  - `scheduler.py`, `server_worker.py`, `server.py`: batching scheduler, worker thread, HTTP API.
  - `download_model.py`, `incremental_decoder.py`: pinned model download, streaming token decoding.
- `tests/`: unit tests, plus `tests/test_reference.py` for the real-model comparison against Hugging Face.
- `validation/`: real-model checks of the cached, paged and Triton paths.
- `benchmarks/serving_benchmark.py`, `benchmarks/hf_reference_server.py`: serving benchmark and HF baseline server.
- `benchmarks/benchmark_kv_cache.py`, `benchmarks/verify_*.py`: per-milestone correctness and performance runners.
- `artifacts/`: raw traces behind every number in `METRICS.md`.

Design details, the cache and scheduler APIs, a file-by-file map, and how each verification and benchmark works are in [docs/methodology.md](docs/methodology.md).

## Known limitations / what v2 changes

This is v1. A v2 rebuild addresses what v1's benchmarks showed:

<!-- v2 is public at [batched-llm-inference](https://github.com/Lushenwar/batched-llm-inference). -->

- **Attention looped over sequences in Python.** In v1, attention ran one sequence at a time, so throughput levelled off around 40 tok/s on an L4. Fixed in v2: one batched attention call per layer, 382 tok/s at c=64 (vLLM: 384 at c=64, 462 at c=32).
- **KV blocks were created when needed by default.** Fixed in v2: the server creates one fixed pool at startup (`--pool-backend lazy` restores the old allocator).
- **Everything ran in fp32, benchmarks included.** v2 adds `--dtype bfloat16`, checked against the fp32 reference with the near-tie rule above. fp32 stays the default and the correctness reference.
- **The baseline was serial HF `generate` under closed-loop load.** v2 compares against naive static batching under Poisson arrivals, and benchmarks v1 with the same client.

Also: greedy decoding only (`temperature: 0`, `n: 1`), a single server process, and no authentication or TLS. The server binds to loopback by default.
