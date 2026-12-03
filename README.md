# Learning inference serving: Qwen forward pass

## Known limitations / what v2 changes

This is v1. A v2 rebuild addresses what v1's benchmarks showed:

<!-- v2 is public at [batched-llm-inference](https://github.com/Lushenwar/batched-llm-inference). -->

- **Attention loops over sequences in Python.** Packed batches share the projections and MLP, but attention runs one sequence at a time, so throughput levels off around 40 tok/s on an L4 at 32 concurrent requests, while vLLM reaches 462. v2 runs one batched attention call, then a Triton kernel.
- **KV blocks are created when needed by default.** v2 creates one fixed pool at startup and never grows it.
- **Everything runs in fp32, benchmarks included.** v2 benchmarks in bf16 and keeps fp32 for correctness tests.
- **The baseline was serial HF `generate` under closed-loop load.** v2 compares against naive static batching under Poisson arrivals, and benchmarks v1 with the same client.

The numbers in `METRICS.md` measure v1 only.

This project builds an inference server incrementally. The current implementation is an inference-only transformer with contiguous and paged KV caches, a continuous-batching scheduler, and a small OpenAI-compatible completions HTTP endpoint. Its reference implementation is `model.py`; `weights.py` reads safetensors directly. Hugging Face model classes appear only in independent reference verification and benchmark code, never in the handwritten model or loader. Hugging Face's tokenizer is used for the verification and benchmark inputs.

## Design

The checkpoint's `config.json` specifies layer sizes, attention heads, RoPE base, normalization epsilon and whether the input embeddings are tied to the output head. The loader constructs the model on PyTorch's `meta` device, loads tensors directly from `model.safetensors`, converts the checkpoint's stored bfloat16 values to float32, and assigns them by exact name with a strict key and shape check. No Hugging Face model class participates in loading. Tied embeddings are used directly as the final linear projection.

Each decoder layer normalizes its input, projects queries, keys and values, applies rotary position embeddings to queries and keys, then computes explicit causal attention. Grouped-query attention repeats each key/value head for its group of query heads. A second normalization feeds the gated SiLU MLP, with a residual connection around both attention and MLP. The last normalization and tied projection produce a logit for every position and vocabulary entry. Everything uses straightforward PyTorch tensor operations, making the shapes and mask visible at the cost of speed and memory.

Without a cache, the implementation accepts equal-length, unpadded batches and recomputes the full sequence on each call. The contiguous cache supports one sequence and preallocates separate key and value tensors shaped `[layers, KV heads, capacity, head dimension]`. During prefill, each layer writes the prompt's keys and values; each later decode call writes the new token and reads the valid prefix. The RoPE position offset is the cache's current length, and the causal mask uses absolute query and key positions, including for multi-token chunks. KV heads are stored before grouped-query expansion.

The contiguous cache reserves its entire capacity up front. Its `reset()` sets the valid length to zero but keeps that allocation. The paged cache instead uses an allocator with a bounded set of physical block IDs and a block table for each sequence. Each physical block holds 16 token slots for all layers; it is allocated when a sequence first needs it. Its block table maps logical token positions to physical IDs. Attention writes the new slices and gathers the valid prefix in logical order before the usual attention calculation. The gather materializes temporary tensors; it is not a fused paged-attention kernel.

A cache's `length` advances only after all layers and the output projection complete. Paged appends reserve all needed blocks before writing; on an allocation or synchronous forward failure, newly reserved blocks are returned and the prior valid prefix remains usable. `reset()` returns all paged blocks to the allocator and drops their tensor storage. PyTorch may retain freed GPU memory in its own allocator reserve. Allocator ownership checks prevent a stale block ID from freeing another sequence's block after reuse.

`forward_packed` concatenates the tokens of several sequences for shared embedding, projection, normalization, and MLP operations. Each sequence still uses its own RoPE positions, block table and causal attention; attention loops over sequences and gathers their blocks in PyTorch. Block reservations for the packed call are rolled back together if a synchronous failure occurs. This is a clear, runnable batching implementation, not a fused vLLM attention kernel.

`ContinuousScheduler` runs one worker in iterations: decode the current ready sequences, admit waiting requests, and prefill a bounded amount of prompt or recomputation work. On block exhaustion it evicts the youngest active request, releases its blocks, and retries. The request keeps its original priority and token history. When re-admitted, it rebuilds its cache through the token before the last emitted token; the last emitted token is then processed by decode, without being emitted twice. A request whose declared maximum cannot fit alone in the pool is rejected up front, even if it might have stopped early.

The API runs the synchronous scheduler on a single worker thread. Async HTTP handlers send it commands and receive events through per-client bounded queues. Disconnects are cancelled at an iteration boundary and release their blocks; a client whose queue overflows is cancelled instead of blocking other requests. UTF-8 decoding holds incomplete byte sequences until they can be emitted without corrupting the stream. Caching and packed inference require `torch.inference_mode()` or another no-gradient context. The scheduler and allocator are not thread-safe and the scheduler expects exclusive use of its allocator. There is no sampling, fused attention, padding mask, sliding-window attention, scaled RoPE, or support for sequences beyond the configured context limit.

## Using the cache

Given a loaded `model` and unpadded prompt token IDs `input_ids` on the same device:

```python
cache = model.create_cache(capacity=input_ids.shape[1] + 128)
with torch.inference_mode():
    prompt_logits = model(input_ids, cache=cache, last_logits_only=True)  # prefill
    token = prompt_logits.argmax(dim=-1)                                # first token
    next_logits = model(token, cache=cache, last_logits_only=True)      # decode
    next_token = next_logits.argmax(dim=-1)
```

The cache length counts tokens processed by the model. After prefill, the first predicted token is not in the cache until the following decode call processes it. To use paged storage instead, create a shared allocator and a sequence cache, then pass that cache to the same `model(...)` calls:

```python
allocator = model.create_paged_allocator(max_blocks=64)
paged = model.create_paged_cache(allocator, capacity=input_ids.shape[1] + 128)
with torch.inference_mode():
    prompt_logits = model(input_ids, cache=paged, last_logits_only=True)
    token = prompt_logits.argmax(dim=-1)
    next_logits = model(token, cache=paged, last_logits_only=True)
    paged.reset()  # release this sequence's blocks
```

The allocator is a shared pool limit, not a guarantee that every sequence can reach its configured capacity. Direct model calls raise `paged_cache.OutOfBlocks` when the pool cannot satisfy an append; the scheduler handles that condition through preemption and recomputation.

## Using the scheduler

Submit token IDs, then call `step()` repeatedly from one worker. The returned event list includes token, admission, preemption, batch and completion events:

```python
from scheduler import ContinuousScheduler

pool = model.create_paged_allocator(max_blocks=64)
scheduler = ContinuousScheduler(model, pool, max_active=8)
request = scheduler.submit("request-a", input_ids[0].tolist(), max_new_tokens=16)
while request.status != "finished":
    for event in scheduler.step():
        if event["kind"] == "token":
            print(event["request_id"], event["token_id"])
```

A caller can submit more requests between steps. Stop-token IDs are optional and, when provided, are included in the emitted token list. The scheduler does not tokenize text, stream over HTTP, or run a background loop on its own.

## Running the completions server

From this directory, after downloading the pinned model and installing dependencies:

```sh
python server.py --device cpu --host 127.0.0.1 --port 8000
```

Use `--device cuda` on a CUDA machine. In another terminal, request an ordinary completion:

```sh
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

Add `"stream":true` and `curl --no-buffer` for server-sent events. Concatenate the `text` values in the choice chunks; the final choice has a finish reason and the stream ends with `data: [DONE]`. Streaming can buffer partial UTF-8 bytes until they form valid text. The non-streamed response includes prompt, completion and total token usage; special EOS tokens count toward completion usage but are omitted from decoded text. If generation fails after streaming headers have been sent, the stream contains an error object followed by `[DONE]`.

The supported request fields are `model`, a single string `prompt`, `max_tokens`, `temperature`, `n`, `stream`, and the optional `return_token_ids` extension. When enabled, each streamed generated-token event includes its actual token ID, including an EOS token that produces no visible text; the first event includes the prompt token IDs. Only greedy `temperature: 0` and `n: 1` are supported. Omitted temperature defaults to zero here, unlike the OpenAI API's sampling default. Prompt arrays, sampling controls and other unimplemented fields return an explicit error; streaming usage options are not implemented. The server defaults to loopback and has no authentication or TLS, so do not expose it to an untrusted network. Run a single server process: its scheduler, worker and model are intentionally not shared across processes.

## Optional pooled Triton attention

The default server uses lazy KV allocation and PyTorch attention. On CUDA, a fixed, preallocated pool can instead be used with either PyTorch gather attention or the experimental Triton paged-attention kernel:

```sh
python server.py --device cuda --pool-backend pooled --attention-backend triton
# Comparison path: replace `triton` with `torch`.
```

Install a CUDA-compatible Triton package if it is not already provided by the PyTorch environment. The pooled allocator reserves its entire KV tensor at startup, so it does not have the lazy allocator's memory-growth behavior. The Triton kernel handles causal prefill and decode, grouped-query attention, and fragmented page tables; it accumulates softmax in float32. For packed Triton forwards, rotary angles are computed once for all token positions and reused across layers, and the rotations are applied to the packed query and key tensors. The lazy and pooled PyTorch attention paths remain separate. The kernel is a correctness-oriented implementation rather than a tuned production kernel: cache writes and page-table metadata construction remain outside the kernel. The recorded numerical validation covers float32 on the specified device, not every dtype, context length, or GPU.

Run `python validate_triton_attention.py --steps 50 --no-evidence` and `python validate_triton_preemption.py --no-evidence` from this directory to repeat the real-model checks. The `--no-evidence` option avoids adding duplicate rows to the recorded Qualia tables. See `METRICS.md` for the comparison protocol and measured results.

## Files

- `paged_pool.py`: optional fixed-size KV allocator shared by the attention backends.
- `triton_paged_attention.py`: Triton causal paged attention for packed queries.
- `tests/test_triton_paged_attention.py`: pooled attention and integration tests.
- `validate_triton_attention.py`, `validate_triton_preemption.py`: real-model validation.
- `model.py`: RMSNorm, RoPE, attention, MLP and transformer forward pass.
- `kv_cache.py`: fixed-capacity, single-sequence contiguous KV storage.
- `paged_cache.py`: lazy block allocator and per-sequence block tables.
- `scheduler.py`: request lifecycle, packed iterations, cancellation and preemption.
- `server_worker.py`: single-owner scheduler thread and bounded client channels.
- `server.py`: FastAPI completions and SSE endpoint.
- `incremental_decoder.py`: UTF-8-safe incremental Qwen token decoding.
- `weights.py`: config and strict safetensors checkpoint loading.
- `download_model.py`: model download pinned to a specific upstream revision.
- `tests/test_components.py`: small checks for normalization, RoPE and causal masking.
- `tests/test_kv_cache.py`: cache chunking, reset, bounds and invalid usage tests.
- `tests/test_paged_cache.py`: paging, shared blocks, exhaustion and rollback tests.
- `tests/test_packed_forward.py`: ragged batching, isolation and transactional failure tests.
- `tests/test_scheduler.py`: arrival, preemption, recomputation and completion tests.
- `tests/test_incremental_decoder.py`: byte-level and Unicode streaming correctness tests.
- `tests/test_server.py`: completions payload, response and error tests.
- `tests/test_http_streaming.py`: real loopback streaming, disconnect and concurrency tests.
- `tests/test_reference.py`: real-model comparison against Hugging Face.
- `validate_cache.py`: real-model cached versus uncached correctness checks.
- `validate_paged_cache.py`: real-model paged versus contiguous correctness checks.
- `benchmarks/benchmark_kv_cache.py`: paired decode benchmark and correctness runner.
- `benchmarks/verify_paged_cache.py`: paged correctness and GPU-memory experiment.
- `benchmarks/verify_scheduler.py`: mixed-request and forced-preemption validation.
- `benchmarks/verify_http_server.py`: real-model loopback HTTP verification.
- `benchmarks/hf_reference_server.py`: separate serial Hugging Face generate reference.
- `benchmarks/prepare_workload.py`: pinned real-text prompt selection.
- `benchmarks/serving_benchmark.py`: token-aware closed-loop serving benchmark.
- `data/wikitext2-workload.md`: workload provenance and licensing caveat.
- `artifacts/milestone4-*-trace.json`: recorded scheduling and token events.
- `METRICS.md`: recorded results, hardware, settings and exact commands.
- `verification.ipynb`: workspace GPU runtime check.
- `models/`: downloaded weights and tokenizer files, not source code.

## Setup and tests

From this directory, create an environment with PyTorch appropriate for your machine, then install the remaining dependencies and download the pinned public checkpoint:

```sh
python -m pip install -r requirements.txt
python download_model.py
python -m pytest -q tests/test_components.py tests/test_kv_cache.py tests/test_paged_cache.py tests/test_packed_forward.py tests/test_scheduler.py tests/test_incremental_decoder.py tests/test_server.py tests/test_http_streaming.py
python tests/test_reference.py --device cuda --steps 50
python benchmarks/benchmark_kv_cache.py --device cuda --correctness-steps 50 --decode-steps 128 --warmups 2 --repeats 5 --write-metrics
python benchmarks/verify_paged_cache.py --device cuda --steps 50 --small-capacity 64 --large-capacity 512 --write-metrics
python benchmarks/verify_scheduler.py --device cuda --requests 50 --pool-blocks 256 --max-active 50 --prefill-budget 384 --prefill-chunk 16 --max-iterations 400 --write-metrics --write-trace
python benchmarks/verify_http_server.py --device cpu --threads 4 --max-tokens 4 --write-metrics
python benchmarks/verify_http_server.py --device cuda --threads 4 --max-tokens 4 --write-metrics
```

The reference test, contiguous-cache benchmark and scheduler verification also accept `--device cpu`. The paged memory experiment requires CUDA; the unit tests can still run without it. The integration test loads both models in float32, disables TF32, uses the eager Hugging Face attention implementation, and checks *all* logit entries of the prompt against an absolute tolerance. It then decodes with separate, full-prefix model histories and compares every greedy token ID. It deliberately ignores EOS to test the requested fixed number of steps. The checkpoint stores bfloat16 weights; converting them to float32 provides float32 arithmetic but cannot recover precision absent from the checkpoint.

The cache runner compares complete prefill logits, chunked prefill logits, and next-token logits at every greedy step on each test prompt. It verifies the cached and uncached token IDs before measuring speed. Each benchmark pair prefills both paths outside the timer, chooses the first token, and times a fixed number of subsequent decode calls. Both paths project only the final hidden state to logits. The timed loop includes Python dispatch, token selection and the uncached path's growing-prefix concatenation. It excludes prefill, cache allocation and reset, and comparison of outputs. GPU synchronization brackets each timed run; the order of the two paths alternates, and the reported throughput is the median across measured runs. This is single-request decode throughput for the recorded prompt, not end-to-end serving throughput.

The paged runner compares its outputs against the contiguous cache, then measures live block tensor bytes at increasing prompt lengths under two different capacity limits. It also reports the post-forward change in PyTorch CUDA allocated bytes, the CUDA reserved bytes, and the peak allocated change during each most recent forward. The peak includes model activations and gather temporaries, so it is not solely the cache cost. It synchronizes and clears unused PyTorch cached blocks before each capacity trial, reports the model-and-input baseline, and measures again after reset.

The scheduler runner compares each mixed-length request's token IDs with an independently computed, uncached full-prefix greedy reference. It submits a later group after decoding starts, checks batched decode and token-event ordering, and runs a separate deliberately constrained pool to force preemption and recomputation. `--write-trace` saves both event logs for inspection; those traces contain token IDs and scheduling metadata. The runner tests correctness, not serving throughput.

The HTTP runner loads real Qwen weights and starts a loopback server. It compares ordinary, streaming and overlapping completions with independent full-prefix greedy references, checks that streamed text arrives before completion, and verifies cancellation and block release after a disconnect. A test-only gate pauses a real forward to make those ordering checks deterministic; it is not a latency measurement. Recorded HTTP runs cover the workspace CPU and an L4 GPU.

The serving benchmark uses fixed-length prompts selected from the pinned WikiText-2 test split and compares actual generated token IDs. The reference service uses Hugging Face `generate()` outside the learning server. See `data/wikitext2-workload.md` for dataset provenance and its unresolved license-label inconsistency; review the applicable terms before redistributing excerpts. Benchmark measurements and server startup commands are recorded in `METRICS.md`.

The exact commands used for the recorded runs include `--record-evidence`, which also saves the computed values to the Qualia workspace knowledge graph and requires Qualia's runtime client. Omit that flag outside Qualia. Each `--write-metrics` option updates its own milestone section while preserving the other sections; omit it to leave recorded results unchanged.

**Reference warning:** Transformers may warn about sliding-window attention because the checkpoint config contains a window length, even though its `use_sliding_window` flag is false. In this reference version the causal-mask code still consults that length. The tested sequences are shorter than the window, so the window does not remove any otherwise visible positions. Longer-context behavior has not been validated by this test.
