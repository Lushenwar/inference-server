# Milestone 1 correctness measurements

- Run time (UTC): 2026-12-02T05:48:58.084143+00:00
- Hardware: NVIDIA L4 (device: cuda)
- Model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`
- Settings: float32; eager reference attention; TF32 disabled; no KV cache; unpadded single prompt; EOS does not stop the fixed-length greedy check.
- Software: Python 3.12.15, PyTorch 2.11.0+cu128, Transformers 4.51.3, PyTorch CUDA build 12.8.
- Prompt: Explain in simple terms how a computer stores information.
- Prompt token count: 11
- Logit values compared: 1671296 (all prompt positions and vocabulary entries)
- Maximum absolute logit difference: 1.907348633e-05 (required: < 0.001)
- Greedy token IDs matched: 50 of 50; exact match: True.

Run from the repository root after installing the dependencies and downloading the pinned model:

```sh
python tests/test_reference.py --device cuda --steps 50 --write-metrics
```

# Milestone 2 cache correctness and decode throughput

- Run time (UTC): 2026-12-02T05:57:22.535228+00:00
- Hardware: NVIDIA L4 (device: cuda)
- Model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`
- Software: Python 3.12.15, PyTorch 2.11.0+cu128, Transformers 4.51.3, PyTorch CUDA build 12.8.
- Settings: float32; TF32 disabled; no sampling; fixed-length greedy decoding; no EOS early stop; single unpadded request.
- Correctness: 50 generated tokens per prompt; all vocabulary logits checked at each prefix and for whole and chunked prefills. `[newline]` marks a newline in a prompt.

| Correctness prompt | Prompt tokens | Maximum absolute logit difference | Greedy tokens matched |
| --- | ---: | ---: | ---: |
| `Explain in simple terms how a computer stores information.` | 11 | 0.0002288818359 | 50 of 50 |
| `def fibonacci(n): [newline]     """Return the nth Fibonacci number.""" [newline] ` | 12 | 4.196166992e-05 | 50 of 50 |

- Absolute logit tolerance: less than 0.001.
- Benchmark prompt: Explain in simple terms how a computer stores information.
- Prompt tokens: 11; cache capacity: 139 tokens.
- Decode calls timed per run: 128; warm-up pairs: 2; measured pairs: 5.
- Prefill, the first predicted token, cache allocation/reset, and output comparison are outside the timer; each timed call predicts one subsequent token. Both paths use last-position logits. GPU synchronization brackets each timed run, and run order alternates.

| Method | Median decode throughput (tokens/s) | Median timed duration (s) |
| --- | ---: | ---: |
| uncached | 30.720828 | 4.166554 |
| cached | 30.384875 | 4.212622 |

- Why cached is not faster here: Qwen2.5-0.5B in fp32 with an 11-token prompt is bound by Python and kernel-launch overhead, not arithmetic. Recomputing an 11-to-139-token prefix costs about the same as reading it from the cache, so the two paths tie. The cache's advantage should appear as the prompt grows, since uncached decode recomputes the whole prefix every step. The benchmark now takes `--prompt-lengths` to measure that.
- TODO: rerun on the L4 with `--prompt-lengths 11 256 1024` and replace this table.

Run from the repository root after installing dependencies and downloading the model:

```sh
python benchmarks/benchmark_kv_cache.py --device cuda --correctness-steps 50 --decode-steps 128 --warmups 2 --repeats 5 --write-metrics
```

# Milestone 3 paged cache correctness and memory

- Run time (UTC): 2026-12-02T06:09:57.084018+00:00
- Hardware: NVIDIA L4 (device: cuda)
- Model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`
- Software: Python 3.12.15, PyTorch 2.11.0+cu128, Transformers 4.51.3, PyTorch CUDA build 12.8.
- Settings: float32, TF32 disabled, one sequence at a time, block size 16, fixed-length greedy decoding with no EOS early stop; 50 tokens per prompt.
- Correctness compares paged with contiguous-cache logits on whole and chunked prefill and at each decode step; `[newline]` marks a newline in a prompt.

| Prompt | Prompt tokens | Max absolute logit difference | Greedy tokens matched | Final live blocks |
| --- | ---: | ---: | ---: | ---: |
| `Explain in simple terms how a computer stores information.` | 11 | 0 | 50 of 50 | 4 |
| `def fibonacci(n): [newline]     """Return the nth Fibonacci number.""" [newline] ` | 12 | 0 | 50 of 50 | 4 |
| `A language model reads a prompt one token at a time. For every layer it creates keys and values that describe earlier tokens. A cache can keep those values so the model does not need to recompute them. When a sequence grows across a block boundary, the next token uses a new block. A correct implementation must preserve the ordering of all earlier positions.` | 71 | 5.650520325e-05 | 50 of 50 | 8 |

- Required maximum absolute logit difference: less than 0.001.
- Memory prompt: A language model reads a prompt one token at a time. For every layer it creates keys and values that describe earlier tokens. A cache can keep those values so the model does not need to recompute them. When a sequence grows across a block boundary, the next token uses a new block. A correct implementation must preserve the ordering of all earlier positions.
- Memory prompt tokens: 71; physical block tensor bytes: 393216.
- Before each capacity trial, synchronize and empty PyTorch's unused CUDA cache. Allocated delta is measured relative to the model-and-input baseline after outputs are released. Peak allocated delta is the peak during the most recent forward, including all model temporaries and gather buffers, not a measurement of gather buffers alone. Reserved bytes include PyTorch's allocator reserve.

- Capacity 64 baseline: 1986421248 allocated bytes, 2120220672 reserved bytes.
- Capacity 512 baseline: 1986421248 allocated bytes, 2120220672 reserved bytes.

| Capacity | Phase | Tokens | Live blocks | Cache tensor bytes | CUDA allocated delta bytes | Peak allocated delta bytes | CUDA reserved bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | active | 0 | 0 | 0 | 0 | 0 | 2120220672 |
| 64 | active | 1 | 1 | 393216 | 393216 | 1004544 | 2120220672 |
| 64 | active | 15 | 1 | 393216 | 393216 | 1360896 | 2120220672 |
| 64 | active | 16 | 1 | 393216 | 393216 | 1004544 | 2120220672 |
| 64 | active | 17 | 2 | 786432 | 786432 | 1397760 | 2120220672 |
| 64 | active | 31 | 2 | 786432 | 786432 | 1754112 | 2120220672 |
| 64 | active | 32 | 2 | 786432 | 786432 | 1397760 | 2120220672 |
| 64 | active | 33 | 3 | 1179648 | 1179648 | 1790976 | 2120220672 |
| 64 | active | 48 | 3 | 1179648 | 1179648 | 2216448 | 2120220672 |
| 64 | reset | 0 | 0 | 0 | 0 | 0 | 2120220672 |
| 512 | active | 0 | 0 | 0 | 0 | 0 | 2120220672 |
| 512 | active | 1 | 1 | 393216 | 393216 | 1004544 | 2120220672 |
| 512 | active | 15 | 1 | 393216 | 393216 | 1360896 | 2120220672 |
| 512 | active | 16 | 1 | 393216 | 393216 | 1004544 | 2120220672 |
| 512 | active | 17 | 2 | 786432 | 786432 | 1397760 | 2120220672 |
| 512 | active | 31 | 2 | 786432 | 786432 | 1754112 | 2120220672 |
| 512 | active | 32 | 2 | 786432 | 786432 | 1397760 | 2120220672 |
| 512 | active | 33 | 3 | 1179648 | 1179648 | 1790976 | 2120220672 |
| 512 | active | 48 | 3 | 1179648 | 1179648 | 2216448 | 2120220672 |
| 512 | reset | 0 | 0 | 0 | 0 | 0 | 2120220672 |

Run from the repository root after installing dependencies and downloading the model:

```sh
python benchmarks/verify_paged_cache.py --device cuda --steps 50 --small-capacity 64 --large-capacity 512 --write-metrics
```

# Milestone 4 continuous batching correctness

- Run time (UTC): 2026-12-02T06:23:56.446366+00:00
- Hardware: NVIDIA L4 (device: cuda)
- Model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`
- Software: Python 3.12.15, PyTorch 2.11.0+cu128, Transformers 4.51.3, PyTorch CUDA build 12.8.
- Settings: float32; TF32 disabled; greedy decoding without EOS early stop; single-worker packed projections with per-sequence paged attention; references independently recompute each full prefix.
- The concurrent scenario submits its second group after the first group starts decoding. The forced-preemption scenario also verifies rejection of a request that cannot fit alone.

| Scenario | Requests matched | Generated tokens | Prompt token range | Requested token range | Peak outstanding | Iterations | Batch calls | Max batch sequences | Max decode batch | Preemptions | Recomputation completions | Late arrivals admitted | Blocks after |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| concurrent | 50 of 50 | 394 | 4–48 | 4–13 | 50 | 16 | 19 | 47 | 47 | 0 | 0 | 25 of 25 | 0 |
| forced_preemption | 2 of 2 | 8 | 15–15 | 4–4 | 2 | 6 | 7 | 2 | 2 | 1 | 1 | 0 of 0 | 0 |

- concurrent settings: pool 256 blocks; max active 50; prefill token budget 384; chunk size 16.
- forced_preemption settings: pool 2 blocks; max active 2; prefill token budget 32; chunk size 16.

- Event traces: `artifacts/milestone4-concurrent-trace.json` and `artifacts/milestone4-preemption-trace.json` (paths relative to the repository root).

Run from the repository root after installing dependencies and downloading the model:

```sh
python benchmarks/verify_scheduler.py --device cuda --requests 50 --pool-blocks 256 --max-active 50 --prefill-budget 384 --prefill-chunk 16 --max-iterations 400 --write-metrics --write-trace
```

# Milestone 5 completions API correctness (CPU)

- Run time (UTC): 2026-12-02T06:58:47.408009+00:00
- Hardware: GenuineIntel x86_64 virtual CPU (model name unavailable; family 6, model 63) (device: cpu); PyTorch threads: 4.
- Model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`
- Software: Python 3.12.15, PyTorch 2.15.0+cpu, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3, HTTPX 0.28.1.
- Settings: float32; TF32 disabled; greedy decoding; max tokens 4; pool 16 blocks; max active 4; prefill budget 256; prefill chunk 32; event buffer 64; max inflight 128.
- Loopback HTTP used real Qwen weights. Baselines independently recomputed the entire prefix. A test-only gate paused an actual forward to verify early streaming, overlapping submissions and disconnect cleanup.

- Prompt: The capital of France is (prompt tokens: 5; baseline completion tokens: 4; finish reason: length).
- Prompt: A cat says (prompt tokens: 3; baseline completion tokens: 4; finish reason: length).

| Scenario | HTTP requests | Complete responses matched | SSE done markers | Early-stream checks passed | Disconnect cancellations verified | Max batch sequences | Live requests after | Live blocks after |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |
| nonstream | 1 | 1 of 1 | 0 | 0 of 0 | 0 of 0 | 1 | 0 | 0 |
| stream | 1 | 1 of 1 | 1 | 1 of 1 | 0 of 0 | 1 | 0 | 0 |
| concurrent | 2 | 2 of 2 | 0 | 0 of 0 | 0 of 0 | 2 | 0 | 0 |
| disconnect | 1 | 0 of 0 | 0 | 1 of 1 | 1 of 1 | 1 | 0 | 0 |

Run from the repository root after installing dependencies and downloading the model:

```sh
python benchmarks/verify_http_server.py --device cpu --threads 4 --max-tokens 4 --write-metrics
```

# Milestone 5 completions API correctness (CUDA)

- Run time (UTC): 2026-12-02T07:05:30.392170+00:00
- Hardware: NVIDIA L4 (device: cuda); PyTorch threads: 4.
- Model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`
- Software: Python 3.12.15, PyTorch 2.11.0+cu128, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3, HTTPX 0.28.1.
- Settings: float32; TF32 disabled; greedy decoding; max tokens 4; pool 16 blocks; max active 4; prefill budget 256; prefill chunk 32; event buffer 64; max inflight 128.
- Loopback HTTP used real Qwen weights. Baselines independently recomputed the entire prefix. A test-only gate paused an actual forward to verify early streaming, overlapping submissions and disconnect cleanup.

- Prompt: The capital of France is (prompt tokens: 5; baseline completion tokens: 4; finish reason: length).
- Prompt: A cat says (prompt tokens: 3; baseline completion tokens: 4; finish reason: length).

| Scenario | HTTP requests | Complete responses matched | SSE done markers | Early-stream checks passed | Disconnect cancellations verified | Max batch sequences | Live requests after | Live blocks after |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |
| nonstream | 1 | 1 of 1 | 0 | 0 of 0 | 0 of 0 | 1 | 0 | 0 |
| stream | 1 | 1 of 1 | 1 | 1 of 1 | 0 of 0 | 1 | 0 | 0 |
| concurrent | 2 | 2 of 2 | 0 | 0 of 0 | 0 of 0 | 2 | 0 | 0 |
| disconnect | 1 | 0 of 0 | 0 | 1 of 1 | 1 of 1 | 1 | 0 | 0 |

Run from the repository root after installing dependencies and downloading the model:

```sh
python benchmarks/verify_http_server.py --device cuda --threads 4 --max-tokens 4 --write-metrics
```

# Milestone 6 serving benchmark (hf-generate)

For a fresh measurement, choose a new `--output` path and omit `--write-metrics` to preserve the recorded traces and this file. The commands below are the exact commands used for the recorded runs; they refuse to overwrite existing trace files.

- Hardware: NVIDIA L4; NVIDIA driver: 580.178.04; model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Settings: float32, greedy, EOS enabled, prefix caching disabled; one backend on the GPU at a time.
- Reference implementation: one serial `generate()` worker using eager attention, with TF32 disabled.
- Workload: 64 fixed real-text prompts, each 128 tokens; maximum 32 generated tokens; 3 repetitions per concurrency and 4 separate warm-up requests.
- Each backend first passed a per-prompt token-ID and finish-reason check against the Hugging Face greedy reference.
- Throughput is the median of repetition-level output-token counts divided by first-submission-to-last-completion time. TTFT and ITL percentiles are pooled across requests using the nearest-rank definition; ITL excludes the first token. TTFT is client-observed first token arrival. If multiple tokens occur in one HTTPX body chunk, their individual arrival intervals cannot be resolved and ITL percentiles are not reported for that configuration.

| Concurrency | Successful / attempted | Output tokens | Median throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | Observable ITL samples | Grouped token chunks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 192 / 192 | 6096 | 31.394338 | 39.240808 | 43.024991 | 31.266210 | 35.064941 | 192 | 5904 | 0 |
| 8 | 192 / 192 | 6096 | 31.425074 | 7151.031102 | 7226.651886 | 31.332158 | 35.307339 | 192 | 5904 | 0 |
| 32 | 192 / 192 | 6096 | 31.457664 | 31029.373154 | 31626.368505 | 31.279298 | 35.175157 | 192 | 5904 | 0 |
| 64 | 192 / 192 | 6096 | 31.306046 | 31700.505744 | 63871.276240 | 31.470415 | 35.464705 | 192 | 5904 | 0 |

- Server software: PyTorch 2.11.0+cu128, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3, HTTPX 0.28.1.
- Workload file: `data/wikitext2-qwen-128.jsonl`; SHA-256 `74c270dcbbbf54a7b7d8d273a7bd63b7f30a6c18333467a038e5e914a30a0ad5`; gold reference: `artifacts/milestone6-hf-gold.json`.
- Raw traces and per-repetition durations: `artifacts/milestone6-hf-traces.json`.
- Gold reference server command: `python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001`.
- Gold generation command: `python benchmarks/serving_benchmark.py gold --url http://127.0.0.1:8001 --workload data/wikitext2-qwen-128.jsonl --requests 64 --max-tokens 32 --output artifacts/milestone6-hf-gold.json --server-command 'python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001'`.
- Measured server command: `python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001`.

Run from the repository root:

```sh
python benchmarks/serving_benchmark.py run --backend hf-generate --url http://127.0.0.1:8001 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 1 8 32 64 --repeats 3 --warmups 4 --output artifacts/milestone6-hf-traces.json --server-versions 'PyTorch 2.11.0+cu128, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3, HTTPX 0.28.1' --server-command 'python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001' --write-metrics
```

# Milestone 6 serving benchmark (handwritten)

- Hardware: NVIDIA L4; NVIDIA driver: 580.178.04; model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Settings: float32, greedy, EOS enabled, prefix caching disabled; one backend on the GPU at a time.
- Workload: 64 fixed real-text prompts, each 128 tokens; maximum 32 generated tokens; 3 repetitions per concurrency and 4 separate warm-up requests.
- Each backend first passed a per-prompt token-ID and finish-reason check against the Hugging Face greedy reference.
- Throughput is the median of repetition-level output-token counts divided by first-submission-to-last-completion time. TTFT and ITL percentiles are pooled across requests using the nearest-rank definition; ITL excludes the first token. TTFT is client-observed first token arrival. If multiple tokens occur in one HTTPX body chunk, their individual arrival intervals cannot be resolved and ITL percentiles are not reported for that configuration.

| Concurrency | Successful / attempted | Output tokens | Median throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | Observable ITL samples | Grouped token chunks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 192 / 192 | 6096 | 22.482405 | 167.273063 | 182.095445 | 40.015316 | 44.552638 | 192 | 5904 | 0 |
| 8 | 192 / 192 | 6096 | 37.087740 | 947.586131 | 1047.960111 | 189.642307 | 218.585949 | 192 | 5904 | 0 |
| 32 | 192 / 192 | 6096 | 39.963870 | 3478.070133 | 8311.885345 | 706.442345 | 746.073265 | 192 | 5904 | 0 |
| 64 | 192 / 192 | 6096 | 40.160108 | 8208.151623 | 27058.033556 | 1067.091037 | 1431.771664 | 192 | 5904 | 0 |

- Server software: PyTorch 2.11.0+cu128, Transformers 4.51.3 tokenizer, FastAPI 0.115.12, Uvicorn 0.34.3; prefill budget 256, chunk 32.
- Workload file: `data/wikitext2-qwen-128.jsonl`; SHA-256 `74c270dcbbbf54a7b7d8d273a7bd63b7f30a6c18333467a038e5e914a30a0ad5`; gold reference: `artifacts/milestone6-hf-gold.json`.
- Raw traces and per-repetition durations: `artifacts/milestone6-handwritten-traces.json`.
- Gold reference server command: `python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001`.
- Gold generation command: `python benchmarks/serving_benchmark.py gold --url http://127.0.0.1:8001 --workload data/wikitext2-qwen-128.jsonl --requests 64 --max-tokens 32 --output artifacts/milestone6-hf-gold.json --server-command 'python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001'`.
- Measured server command: `python -m inference_server.server --device cuda --host 127.0.0.1 --port 8000 --pool-blocks 640 --max-active 64 --max-output-tokens 32`.

Run from the repository root:

```sh
python benchmarks/serving_benchmark.py run --backend handwritten --url http://127.0.0.1:8000 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 1 8 32 64 --repeats 3 --warmups 4 --output artifacts/milestone6-handwritten-traces.json --server-versions 'PyTorch 2.11.0+cu128, Transformers 4.51.3 tokenizer, FastAPI 0.115.12, Uvicorn 0.34.3; prefill budget 256, chunk 32' --server-command 'python -m inference_server.server --device cuda --host 127.0.0.1 --port 8000 --pool-blocks 640 --max-active 64 --max-output-tokens 32' --write-metrics
```

# Milestone 6 serving benchmark (vllm)

- Hardware: NVIDIA L4; NVIDIA driver: 580.178.04; model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Settings: float32, greedy, EOS enabled, prefix caching disabled; one backend on the GPU at a time.
- Workload: 64 fixed real-text prompts, each 128 tokens; maximum 32 generated tokens; 3 repetitions per concurrency and 4 separate warm-up requests.
- Each backend first passed a per-prompt token-ID and finish-reason check against the Hugging Face greedy reference.
- Throughput is the median of repetition-level output-token counts divided by first-submission-to-last-completion time. TTFT and ITL percentiles are pooled across requests using the nearest-rank definition; ITL excludes the first token. TTFT is client-observed first token arrival. If multiple tokens occur in one HTTPX body chunk, their individual arrival intervals cannot be resolved and ITL percentiles are not reported for that configuration.

| Concurrency | Successful / attempted | Output tokens | Median throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | Observable ITL samples | Grouped token chunks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 192 / 192 | 6096 | 31.994101 | 43.421442 | 47.384029 | 30.767607 | 33.280198 | 192 | 5904 | 0 |
| 8 | 192 / 192 | 6096 | 256.103136 | 84.019640 | 378.754192 | 24.648480 | 95.440602 | 192 | 5904 | 0 |
| 32 | 192 / 192 | 6096 | 461.824382 | 309.572712 | 1683.376870 | 34.636596 | 149.576216 | 192 | 5904 | 0 |
| 64 | 192 / 192 | 6096 | 383.644076 | 1509.535087 | 4329.174717 | 103.943167 | 198.302154 | 192 | 5904 | 0 |

- Server software: vLLM 0.10.2 V1, PyTorch 2.8.0+cu128, Transformers 4.55.2, FastAPI 0.165.0; FlexAttention float32.
- The isolated reference environment's installed package versions are recorded in `artifacts/milestone6-vllm-environment.txt`. Its setup used `python -m venv "$HOME/vllm-0.10.2"`, `"$HOME/vllm-0.10.2/bin/python" -m pip install --no-cache-dir 'vllm==0.10.2' --extra-index-url https://download.pytorch.org/whl/cu128`, followed by `"$HOME/vllm-0.10.2/bin/python" -m pip install 'transformers==4.55.2' 'tokenizers==0.21.1'` and `"$HOME/vllm-0.10.2/bin/python" -m pip uninstall -y kernels`. The final environment passed `pip check`.
- Workload file: `data/wikitext2-qwen-128.jsonl`; SHA-256 `74c270dcbbbf54a7b7d8d273a7bd63b7f30a6c18333467a038e5e914a30a0ad5`; gold reference: `artifacts/milestone6-hf-gold.json`.
- Raw traces and per-repetition durations: `artifacts/milestone6-vllm-traces.json`.
- Gold reference server command: `python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001`.
- Gold generation command: `python benchmarks/serving_benchmark.py gold --url http://127.0.0.1:8001 --workload data/wikitext2-qwen-128.jsonl --requests 64 --max-tokens 32 --output artifacts/milestone6-hf-gold.json --server-command 'python benchmarks/hf_reference_server.py --model-dir models/Qwen2.5-0.5B --device cuda --host 127.0.0.1 --port 8001'`.
- Measured server command: `VLLM_USE_V1=1 $HOME/vllm-0.10.2/bin/vllm serve $PWD/models/Qwen2.5-0.5B --served-model-name Qwen/Qwen2.5-0.5B --dtype float32 --kv-cache-dtype auto --no-enable-prefix-caching --generation-config vllm --max-model-len 1024 --gpu-memory-utilization 0.5 --block-size 16 --num-gpu-blocks-override 640 --max-num-seqs 64 --max-num-batched-tokens 320 --host 127.0.0.1 --port 8002`.

Run from the repository root:

```sh
python benchmarks/serving_benchmark.py run --backend vllm --url http://127.0.0.1:8002 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 1 8 32 64 --repeats 3 --warmups 4 --output artifacts/milestone6-vllm-traces.json --server-versions 'vLLM 0.10.2 V1, PyTorch 2.8.0+cu128, Transformers 4.55.2, FastAPI 0.165.0; FlexAttention float32' --server-command 'VLLM_USE_V1=1 $HOME/vllm-0.10.2/bin/vllm serve $PWD/models/Qwen2.5-0.5B --served-model-name Qwen/Qwen2.5-0.5B --dtype float32 --kv-cache-dtype auto --no-enable-prefix-caching --generation-config vllm --max-model-len 1024 --gpu-memory-utilization 0.5 --block-size 16 --num-gpu-blocks-override 640 --max-num-seqs 64 --max-num-batched-tokens 320 --host 127.0.0.1 --port 8002' --write-metrics
```

# Final regression suite

On the L4 environment, the final `python -m pytest tests -q` run reported 90 passed and 1 deprecation warning in 26.17 seconds. The warning came from Starlette's use of a deprecated AnyIO alias.

# Milestone 7 pooled attention correctness

- Hardware: NVIDIA L4; model: Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Software: PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3; float32 with TF32 disabled.
- The pooled PyTorch and Triton paths use the same model and cache layout; checks cover full prefill logits, packed chunked prefill, decode logits, fragmented physical blocks, and greedy continuation. Prompts are defined in `validate_paged_cache.py`.

| Prompt index | Prompt tokens | Greedy steps | Maximum absolute logit error | Absolute tolerance | Exact greedy IDs | Fragmented tables exercised | Live blocks after reset |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 0 | 11 | 50 | 2.86102294922e-05 | 0.001 | True | True | 0 |
| 1 | 12 | 50 | 2.71797180176e-05 | 0.001 | True | True | 0 |
| 2 | 71 | 50 | 5.55515289307e-05 | 0.001 | True | True | 0 |

- A separate constrained-pool test compares both paths to independent full-prefix greedy outputs and exercises preemption and recomputation.

| Attention | Requests | Prompt tokens each | Generated tokens each | Exact greedy IDs | Preemptions | Recomputation completions | Live blocks after |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| torch | 2 | 15 | 4 | True | 1 | 1 | 0 |
| triton | 2 | 15 | 4 | True | 1 | 1 | 0 |

Run from the repository root:

```sh
python validation/validate_triton_attention.py --steps 50
python validation/validate_triton_preemption.py
```

# Milestone 7 pooled attention serving comparison

For a fresh measurement, choose new output paths for the traces and snapshots to preserve the recorded artifacts. The commands below are the exact commands used for these runs; the benchmark refuses to overwrite an existing trace.

- Hardware: NVIDIA L4; driver 580.178.04; model Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Float32, TF32 disabled, greedy decoding, EOS enabled, prefix caching disabled; 64 real-text prompts of 128 tokens; maximum 32 new tokens; 3 repetitions and 4 sequential warm-up requests.
- Both implementations use the same preallocated pool, scheduler, KV writes and HTTP service; only the attention backend changes. Each service ran alone on the GPU.
- Correctness checks compare prompt IDs, generated token IDs and finish reasons with the independent Hugging Face gold reference before and during timed requests.
- Throughput is the median of repetition-level output tokens divided by elapsed time from first submission through last completion. TTFT and ITL are client-observed pooled nearest-rank percentiles; unresolvable grouped chunks make ITL unreported.
- Reserved bytes are the preallocated key and value tensor sizes, not CUDA allocator reservation or peak process memory. Live blocks are sampled once after each entire backend run, not peak occupancy.

| Attention | Concurrency | Successful / attempted | Output tokens | Throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | ITL samples | Grouped chunks | Pool bytes | Post-run live blocks |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| torch | 1 | 192 / 192 | 6096 | 22.239005 | 166.441416 | 178.122870 | 40.652552 | 45.023611 | 192 | 5904 | 0 | 251658240 | 0 |
| torch | 8 | 192 / 192 | 6096 | 35.000799 | 980.450198 | 1100.852290 | 201.972362 | 229.283139 | 192 | 5904 | 0 | 251658240 | 0 |
| torch | 32 | 192 / 192 | 6096 | 37.954096 | 3632.133087 | 8568.966215 | 746.689169 | 791.037822 | 192 | 5904 | 0 | 251658240 | 0 |
| torch | 64 | 192 / 192 | 6096 | 38.121280 | 8309.955221 | 27902.902467 | 1128.098180 | 1504.583072 | 192 | 5904 | 0 | 251658240 | 0 |
| triton | 1 | 192 / 192 | 6096 | 25.608715 | 152.267273 | 165.133672 | 35.043558 | 38.895355 | 192 | 5904 | 0 | 251658240 | 0 |
| triton | 8 | 192 / 192 | 6096 | 59.447174 | 673.785934 | 702.177536 | 112.378910 | 149.028298 | 192 | 5904 | 0 | 251658240 | 0 |
| triton | 32 | 192 / 192 | 6096 | 72.418107 | 1986.505741 | 4948.587290 | 372.043893 | 424.303827 | 192 | 5904 | 0 | 251658240 | 0 |
| triton | 64 | 192 / 192 | 6096 | 73.892969 | 5238.938709 | 15373.567953 | 573.740626 | 786.029339 | 192 | 5904 | 0 | 251658240 | 0 |

- Workload: `data/wikitext2-qwen-128.jsonl`, SHA-256 `74c270dcbbbf54a7b7d8d273a7bd63b7f30a6c18333467a038e5e914a30a0ad5`; gold reference: `artifacts/milestone6-hf-gold.json`; model and gold-generation details are in milestone 6 above.

## torch reproduction

- Software: PyTorch 2.11.0+cu128, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32.
- Raw request traces: `artifacts/milestone7-torch-traces.json`.
- Post-run cache snapshot: `artifacts/milestone7-torch-cache.json` (UTC 2026-12-02T08:49:17.146812+00:00).

From the repository root, run the server and then the benchmark in another shell:

```sh
python benchmarks/pooled_reference_server.py --attention-backend torch --pool-blocks 640 --max-active 64 --max-output-tokens 32
python benchmarks/serving_benchmark.py run --backend pooled-torch --url http://127.0.0.1:8000 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 1 8 32 64 --repeats 3 --warmups 4 --output artifacts/milestone7-torch-traces.json --server-versions 'PyTorch 2.11.0+cu128, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32' --server-command 'python benchmarks/pooled_reference_server.py --attention-backend torch --pool-blocks 640 --max-active 64 --max-output-tokens 32'
python benchmarks/capture_pooled_cache.py --output artifacts/milestone7-torch-cache.json
```

## triton reproduction

- Software: PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32.
- Raw request traces: `artifacts/milestone7-triton-traces.json`.
- Post-run cache snapshot: `artifacts/milestone7-triton-cache.json` (UTC 2026-12-02T09:01:00.260272+00:00).

From the repository root, run the server and then the benchmark in another shell:

```sh
python benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32
python benchmarks/serving_benchmark.py run --backend pooled-triton --url http://127.0.0.1:8000 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 1 8 32 64 --repeats 3 --warmups 4 --output artifacts/milestone7-triton-traces.json --server-versions 'PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32' --server-command 'python benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32'
python benchmarks/capture_pooled_cache.py --output artifacts/milestone7-triton-cache.json
```
# Milestone 8 scheduler profiling

- Hardware: NVIDIA L4; driver 580.178.04; PyTorch 2.11.0+cu128; model Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Pooled Triton, float32, TF32 disabled, greedy, EOS enabled; 8 real WikiText prompts, each 128 tokens, maximum 32 output tokens; pool 640 blocks, prefill budget 256 and chunk size 32.
- This is a direct scheduler batch, not an HTTP service benchmark: all requests are submitted together, the scheduler limits active sequences, and model loading, tokenizer setup and initial pool creation are excluded. Every run verifies actual token IDs and finish reasons against the independent Hugging Face gold.
- One full warmup per concurrency precedes unprofiled repeats; throughput is the median of generated tokens divided by full batch time, with a CUDA synchronization at each end. CPU time is process CPU time, which can include other threads. Peak allocated bytes are absolute PyTorch GPU allocation during the run, including model and pool; pool bytes are KV tensor storage only.

| Concurrency | Requests | Repeats | Output tokens | Median throughput (tokens/s) | Median wall (s) | Median process CPU (s) | Peak allocated (bytes) | Pool (bytes) | Live blocks after | Correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 3 | 247 | 27.053051 | 9.130209 | 8.850000 | 2240176640 | 251658240 | 0 | True |
| 8 | 8 | 3 | 247 | 54.735653 | 4.512598 | 4.400000 | 2254861824 | 251658240 | 0 | True |

- Phase rows come from a separate diagnostic pass synchronized at each scheduler step, so they are not the unprofiled throughput timing. A mixed step includes both prefill and decode and is not split between them.

| Concurrency | Scheduler step type | Steps | Synchronized wall sum (ms) | Process CPU sum (ms) |
| ---: | --- | ---: | ---: | ---: |
| 1 | decode | 232 | 7789.398641 | 7600.000000 |
| 1 | mixed | 7 | 481.964577 | 480.000000 |
| 1 | prefill | 25 | 888.236103 | 860.000000 |
| 8 | decode | 31 | 3953.839706 | 3850.000000 |
| 8 | prefill | 4 | 593.155621 | 580.000000 |

- The following diagnostic uses PyTorch Profiler on one prefill step and one decode step per concurrency, in another separate run. CPU self times include profiler effects and are not unprofiled timing estimates; GPU operator and kernel entries can overlap or be nested, so they must not be added together.

| Concurrency | Profiled step | `cudaLaunchKernel` calls | CPU self time (µs) |
| ---: | --- | ---: | ---: |
| 1 | decode | 1161 | 9293.473 |
| 1 | prefill | 1281 | 10000.037 |
| 8 | decode | 5075 | 37014.492 |
| 8 | prefill | 5459 | 39367.952 |

- Workload SHA-256: `74c270dcbbbf54a7b7d8d273a7bd63b7f30a6c18333467a038e5e914a30a0ad5`; raw per-run and full operator records: `artifacts/milestone8-scheduler-profile.json`.
- These measurements preceded the packed RoPE integration. They ran on the pre-packed-RoPE code preserved at commit `38a813b`; run the command below from a checkout of that commit with the script path `experiments/milestone8-baseline/benchmarks/profile_scheduler.py` and `--model-dir` pointing at your downloaded weights.
- Fresh runs must use a new output path to avoid overwriting the recorded artifact.

Run from the repository root:

```sh
python benchmarks/profile_scheduler.py --requests 8 --concurrency 1 8 --repeats 3 --output artifacts/milestone8-scheduler-profile.json
```

# Milestone 8 HTTP optimization comparison

- Each row is a separately run L4, float32, pooled Triton service using the pinned Qwen checkpoint and the 64-prompt real WikiText workload from milestone 7; max 32 output tokens, greedy EOS, no prefix caching, concurrency 8, three repeats, four warmups, and one service at a time.
- Each request was checked against the independent gold token IDs and finish reason. Median output throughput is repetition-level token count divided by first-submission-to-last-completion time. Client-observed p99 values use nearest-rank pooling; inter-token latency is not reported if token events coalesce.
- Pool bytes are preallocated KV tensor storage, not peak device or process memory. Trace files include the exact software versions, settings, request outcomes and individual arrival times.
- Source for these runs: the packed-RoPE rows ran on the code that has been at the repository root since commit `5ac0170`. The baseline rows ran on that code with the earlier, pre-packed-RoPE `model.py`, which was kept in `experiments/milestone8-baseline/` at commit `38a813b` and removed later. To rerun the baseline, check out that commit (`git worktree add ../m8-baseline 38a813b`), start the server there, and pass `--model-dir` pointing at your downloaded weights because `models/` is not in git.

| Approach | Output tokens | Throughput (tokens/s) | TTFT p99 (ms) | ITL p99 (ms) | Pool bytes | Correct |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Pooled Triton baseline | 6096 | 61.036802 | 685.241186 | 146.477066 | 251658240 | True |
| Packed RoPE | 6096 | 132.349811 | 413.935278 | 81.939236 | 251658240 | True |
| Baseline repeat | 6096 | 58.746696 | 713.202529 | 150.554274 | 251658240 | True |
| Packed RoPE repeat | 6096 | 136.205572 | 397.015331 | 78.670792 | 251658240 | True |

- For fresh measurements use a new `--output` path to preserve original traces.

## Pooled Triton baseline

- Hardware: NVIDIA L4; raw trace: `artifacts/milestone8-http-baseline.json`.
- Server software: PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32.

| Repetition | Output tokens | Wall time (s) | Throughput (tokens/s) |
| ---: | ---: | ---: | ---: |
| 1 | 2032 | 33.346287 | 60.936320 |
| 2 | 2032 | 33.145131 | 61.306139 |
| 3 | 2032 | 33.291390 | 61.036802 |

- Run the server and then the client in another shell, from the repository root:

```sh
# Server, from a checkout of 38a813b:
python experiments/milestone8-baseline/benchmarks/pooled_reference_server.py --model-dir <path-to>/models/Qwen2.5-0.5B --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32
# Client, from this checkout:
python benchmarks/serving_benchmark.py run --backend pooled-triton-baseline --url http://127.0.0.1:8000 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 8 --repeats 3 --warmups 4 --output artifacts/milestone8-http-baseline.json --server-versions 'PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32' --server-command 'python benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32'
```

## Packed RoPE

- Hardware: NVIDIA L4; raw trace: `artifacts/milestone8-rope-http.json`.
- Server software: PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32.

| Repetition | Output tokens | Wall time (s) | Throughput (tokens/s) |
| ---: | ---: | ---: | ---: |
| 1 | 2032 | 15.402628 | 131.925540 |
| 2 | 2032 | 15.353252 | 132.349811 |
| 3 | 2032 | 15.335402 | 132.503860 |

- Run the server and then the client in another shell, from the repository root:

```sh
python benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32 --port 8000
python benchmarks/serving_benchmark.py run --backend packed-rope --url http://127.0.0.1:8000 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 8 --repeats 3 --warmups 4 --output artifacts/milestone8-rope-http.json --server-versions 'PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32' --server-command 'python benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32 --port 8000'
```

## Baseline repeat

- Hardware: NVIDIA L4; raw trace: `artifacts/milestone8-baseline-repeat-http.json`.
- Server software: PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32.

| Repetition | Output tokens | Wall time (s) | Throughput (tokens/s) |
| ---: | ---: | ---: | ---: |
| 1 | 2032 | 34.600639 | 58.727240 |
| 2 | 2032 | 34.576319 | 58.768546 |
| 3 | 2032 | 34.589179 | 58.746696 |

- Run the server and then the client in another shell, from the repository root:

```sh
# Server, from a checkout of 38a813b:
python experiments/milestone8-baseline/benchmarks/pooled_reference_server.py --model-dir <path-to>/models/Qwen2.5-0.5B --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32
# Client, from this checkout:
python benchmarks/serving_benchmark.py run --backend pooled-triton-baseline-repeat --url http://127.0.0.1:8000 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 8 --repeats 3 --warmups 4 --output artifacts/milestone8-baseline-repeat-http.json --server-versions 'PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32' --server-command 'python experiments/milestone8-baseline/benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32'
```

## Packed RoPE repeat

- Hardware: NVIDIA L4; raw trace: `artifacts/milestone8-rope-verification-http.json`.
- Server software: PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32.

| Repetition | Output tokens | Wall time (s) | Throughput (tokens/s) |
| ---: | ---: | ---: | ---: |
| 1 | 2032 | 14.918626 | 136.205572 |
| 2 | 2032 | 14.920647 | 136.187127 |
| 3 | 2032 | 14.910297 | 136.281656 |

- Run the server and then the client in another shell, from the repository root:

```sh
python benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32
python benchmarks/serving_benchmark.py run --backend packed-rope --url http://127.0.0.1:8000 --workload data/wikitext2-qwen-128.jsonl --gold artifacts/milestone6-hf-gold.json --requests 64 --max-tokens 32 --concurrency 8 --repeats 3 --warmups 4 --output artifacts/milestone8-rope-verification-http.json --server-versions 'PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3, FastAPI 0.115.12, Uvicorn 0.34.3; pooled cache, prefill budget 256, chunk 32' --server-command 'python benchmarks/pooled_reference_server.py --attention-backend triton --pool-blocks 640 --max-active 64 --max-output-tokens 32'
```

# Milestone 8 integrated correctness

- Hardware: NVIDIA L4, PyTorch 2.11.0+cu128, Triton 3.6.0, Transformers 4.51.3; Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`; float32 with TF32 disabled.
- Integrated packed Triton attention is compared with the pooled PyTorch path over full prefill, packed chunked prefill, decode, and fragmented block tables, using the same prompts as milestone 7.

| Prompt index | Prompt tokens | Greedy steps | Maximum absolute logit error | Absolute tolerance | Exact greedy IDs | Fragmentation exercised | Live blocks after reset |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 0 | 11 | 50 | 2.86102294922e-05 | 0.001 | True | True | 0 |
| 1 | 12 | 50 | 2.71797180176e-05 | 0.001 | True | True | 0 |
| 2 | 71 | 50 | 5.55515289307e-05 | 0.001 | True | True | 0 |

- The separate constrained-pool test checks greedy output against independent full-prefix computation.

| Backend | Requests | Prompt tokens each | Generated tokens each | Exact | Preemptions | Recomputation completions | Blocks after |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| torch | 2 | 15 | 4 | True | 1 | 1 | 0 |
| triton | 2 | 15 | 4 | True | 1 | 1 | 0 |

- Earlier isolated-candidate validation compared the modified model directly with the preserved original Triton model:

| Prompts | Prompt token lengths | Greedy steps | Logit comparisons | Max absolute logit error | Tolerance | Exact greedy IDs | Fragmentation exercised | Live blocks after |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 3 | 11, 12, 71 | 50 | 156 | 0 | 0.001 | True | True | 0 |

- Final integrated regression suite: `91 passed, 1 warning in 30.16s` from `python -m pytest tests -q` (the warning is Starlette’s deprecated AnyIO alias).
- The isolated candidate and integrated `model.py` were byte-identical at integration.

Run from the repository root:

```sh
python validation/validate_triton_attention.py --steps 50
python validation/validate_triton_preemption.py
python -m pytest tests -q
```

# v2 fixed-pool default with batched PyTorch attention

- Hardware: NVIDIA L4 on Modal; NVIDIA driver 620.70.06; PyTorch 2.11.0+cu128, Triton 3.6.0; float32, greedy.
- Same workload, gold reference and client settings as the Milestone 6 serving benchmark: 64 prompts of 128 tokens, up to 32 new tokens, 3 repeats, 4 warm-ups. The token-ID correctness gate passed and all 768 timed requests matched the reference.
- Code: fixed pool as the server default; one padded, masked `scaled_dot_product_attention` call per layer; one indexed KV write and gather per layer.
- Raw trace: `artifacts/v2-pooled-default-traces.json`.

| Concurrency | Throughput (tok/s, median) | TTFT p50 (ms) | ITL p50 (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 25.1 | 149 | 35.9 |
| 8 | 135.6 | 385 | 41.5 |
| 32 | 348.1 | 489 | 56.0 |
| 64 | 381.8 | 1760 | 84.5 |

Run from the repository root (requires a Modal account):

```sh
modal run benchmarks/modal_bench.py
```

Server command used inside the container: `python -m inference_server.server --device cuda --host 127.0.0.1 --port 8000 --pool-blocks 640 --max-active 64 --max-output-tokens 32`. PyTorch attention was the default then; the server now picks Triton on CUDA, so `modal_bench.py` passes `--attention-backend torch` explicitly for this configuration.

## v2 Triton attention (same settings)

Same hardware, versions, workload and correctness gate as above, with `--attention-backend triton` added to the server command. Both runs passed the correctness gate and all 768 timed requests matched the reference in each.

Current code (indexed K/V write, kernel metadata built once per packed call). Raw trace: `artifacts/v2-triton-two-forwards-traces.json`.

| Concurrency | Throughput (tok/s, median) | TTFT p50 (ms) | ITL p50 (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 32.3 | 114 | 27.1 |
| 8 | 188.6 | 288 | 30.0 |
| 32 | 485.0 | 360 | 37.9 |
| 64 | 559.9 | 1346 | 47.9 |

Earlier run, before that change (per-sequence Python K/V write and per-layer metadata). Raw trace: `artifacts/v2-triton-before-write-fix-traces.json`.

| Concurrency | Throughput (tok/s, median) | TTFT p50 (ms) | ITL p50 (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 31.5 | 127 | 28.5 |
| 8 | 138.9 | 379 | 42.4 |
| 32 | 255.0 | 640 | 86.7 |
| 64 | 274.0 | 2123 | 129.4 |

```sh
modal run benchmarks/modal_bench.py --attention triton
modal run benchmarks/modal_bench.py --tests   # full test suite on the L4: 93 passed
```

## v2 bf16 with Triton attention

Same hardware, versions, workload and settings as above, with `--attention-backend triton --dtype bfloat16`. Raw trace: `artifacts/v2-pooled-default-triton-bf16-traces.json`.

| Concurrency | Throughput (tok/s, median) | TTFT p50 (ms) | ITL p50 (ms) | Near-tie divergences |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32.8 | 120 | 27.6 | 105 / 192 |
| 8 | 185.1 | 295 | 30.8 | 96 / 192 |
| 32 | 484.9 | 356 | 37.8 | 99 / 192 |
| 64 | 562.8 | 1264 | 47.1 | 95 / 192 |

Correctness check for lower precision:

- The reference is unchanged: Hugging Face fp32 greedy outputs (`artifacts/milestone6-hf-gold.json`).
- `benchmarks/gold_margins.py` teacher-forces each reference continuation through Hugging Face fp32 and records the top-1 minus top-2 logit margin at every position (`artifacts/milestone6-hf-gold-margins.json`; the teacher-forced argmax reproduces every reference token). It ran on CPU.
- A bf16 response must match the reference exactly up to its first differing token. That divergence is accepted only if the reference margin there is at most 0.5 logits; nothing after it is compared, because the contexts differ from then on. The threshold was fixed before the bf16 run: 1.0 would cover 48% of reference positions, 0.5 covers 29%.
- Result: the correctness gate passed. 373 of 768 timed responses matched exactly; 395 diverged, across 48 of the 64 prompts. All divergences were at reference margins between 0.0005 and 0.157 (median 0.035). No response failed. Which responses diverge varies between repeats because batch composition changes the order of floating-point additions.

bf16 throughput is within 2% of fp32 at every concurrency. At c=64 one decode step takes about 47 ms, while reading the ~2 GB of fp32 weights takes about 7 ms at the L4's ~300 GB/s, so the remaining time is per-step overhead rather than memory traffic.

```sh
python benchmarks/gold_margins.py --output artifacts/milestone6-hf-gold-margins.json
modal run benchmarks/modal_bench.py --attention triton --dtype bfloat16
```

## v2 one forward per scheduler step (Triton attention, fp32)

Each scheduler step used to run a decode forward and then a prefill forward. It now runs both in one `forward_packed` call. Same hardware, versions, workload, server command and exact correctness gate as the Triton runs above; the gate passed and all 768 timed requests matched the reference. Raw trace: `artifacts/v2-pooled-default-triton-traces.json`. The previous Triton trace (two forwards per step) is `artifacts/v2-triton-two-forwards-traces.json`.

| Concurrency | Throughput (tok/s, median) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 33.0 | 116 | 128 | 27.4 | 30.4 |
| 8 | 225.1 | 165 | 198 | 30.6 | 37.1 |
| 32 | 606.7 | 246 | 778 | 37.4 | 50.7 |
| 64 | 690.1 | 895 | 1653 | 45.6 | 52.9 |

Two forwards per step, for comparison: 32.3 / 188.6 / 485.0 / 559.9 tok/s; TTFT p99 228 / 301 / 1061 / 2567 ms; ITL p99 41.3 / 60.5 / 74.8 / 96.0 ms.

### Profile behind the change

`benchmarks/profile_decode.py` on the L4 at c=64, Triton attention (`modal run benchmarks/modal_bench.py --run "python benchmarks/profile_decode.py"`):

| Forward | fp32 wall (ms) | fp32 GPU kernel time (ms) | bf16 wall (ms) | bf16 GPU kernel time (ms) | Kernel launches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode, 64 sequences | 32.3 | 14.0 | 34.6 | 7.9 | ~1,060 |
| Prefill, 256 tokens | 33.2 | 23.0 | 33.7 | 8.6 | ~1,060 |

Scheduler replay of the benchmark's closed loop without HTTP (fp32): two forwards per step took 75 ms per step (39 ms decode forward, 30 ms prefill forward, 3 ms scheduler) and produced 784 output tok/s; one forward per step takes 46 ms and produces 1,218 tok/s. Through HTTP the same configuration reaches 690 tok/s. That replay refills slots forever, unlike the benchmark; see the next section for the like-for-like comparison.

## v2 HTTP path: event hand-off, prefill budget, client keep-alive (Triton attention, fp32)

Same hardware, versions, workload and exact correctness gate as above; every run passed the gate and all 768 timed requests matched. The worker now hands each step's token events to the HTTP thread in one thread-safe call instead of one per event (`post_all` in `inference_server/server_worker.py`). The previous trace (one call per event) is `artifacts/v2-triton-per-event-delivery-traces.json`.

| Run | c=1 | c=8 | c=32 | c=64 | c=64 TTFT p99 (ms) | c=64 ITL p99 (ms) | Trace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| One call per event (previous) | 33.0 | 225.1 | 606.7 | 690.1 | 1653 | 52.9 | `v2-triton-per-event-delivery-traces.json` |
| One call per step (default) | 32.5 | 224.0 | 595.1 | 699.0 | 1641 | 53.9 | `v2-pooled-default-triton-traces.json` |
| One call per step, `--prefill-token-budget 1024` | 33.6 | 232.1 | 612.8 | 740.7 | 1376 | 137.9 | `v2-pooled-default-triton-prefill1024-traces.json` |
| One call per step, client `--no-keepalive` | 33.1 | 234.5 | 625.4 | 706.0 | 1607 | 55.3 | `v2-pooled-default-triton-no-keepalive-traces.json` |

Throughput is output tok/s, median of 3 repetitions. The three new runs ran at the same time on separate L4s; earlier profiling saw ~10% step-time differences between L4 instances, so differences of a few percent are within noise. ITL p99 with budget 1024 at c=32 is 88.6 ms (vs 53.4 ms).

### Profile

Burst replay without HTTP (`profile_decode.py --skip-kernels --prefill-budget 256 512 1024 2048`, c=64, 64 prompts submitted at once, run until all finish):

| Prefill budget | Steps | Steps with prefill | Mean step (ms) | Elapsed (s) | Output tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 63 | 32 | 37.9 | 2.39 | 859 |
| 512 | 47 | 16 | 43.8 | 2.06 | 995 |
| 1024 | 39 | 8 | 51.6 | 2.01 | 1,018 |
| 2048 | 35 | 4 | 55.5 | 1.94 | 1,054 |

The steady replay (slots refilled forever, budget 256) gives 1,282 tok/s on the same run.

`benchmarks/profile_http.py` runs the server in-process with `scheduler.step` timed while the benchmark (c=64 only) runs, and cuts each repetition out of the step log by the client's timestamps (both use CLOCK_MONOTONIC). With one call per event, a 2.93 s repetition held 66 steps of 38.7 ms (2.55 s), ~0.2 s of idle time between steps and ~0.16 s before the first step. With one call per step the idle time fell to ~15 ms. Steps under HTTP are about as fast as in the replay (38.7 vs 37.9 ms), so the scheduler thread is not being slowed by the HTTP thread. The server process used 0.88 CPU cores.

Request arrival, seconds after the first request was sent, at the 1st / 32nd / 64th request:

| Repetition | Client sent | Server received | Worker submitted |
| --- | --- | --- | --- |
| 0 (new connections) | 0.000 / 0.014 / 0.031 | 0.032 / 0.085 / 0.132 | 0.033 / 0.107 / 0.155 |
| 1 (reused connections) | 0.000 / 0.063 / 0.134 | 0.137 / 0.593 / 0.799 | 0.140 / 0.607 / 0.824 |

The same spread appears with a no-op ASGI server and no model (httpx 0.28.1, httpcore 1.0.9, uvicorn 0.40.0): reused keep-alive connections delivered 64 requests over 1.4–3.1 s, new connections in about 0.1 s. Tokenizing on the event loop instead of in a thread, and `sys.setswitchinterval(0.001)`, made no difference.

