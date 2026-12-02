---
qualia: writeup
---

# Qwen serving benchmark

## Question and scope

This comparison measures closed-loop serving of Qwen/Qwen2.5-0.5B at several levels of client concurrency on NVIDIA L4, using float32 arithmetic and the pinned checkpoint revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. [[claim:C-e16323864ce6]]
The fixed real-text workload uses prompts of 128 tokens and requests up to 32 generated tokens, with greedy decoding and EOS enabled. [[claim:C-e16323864ce6]]
The source, selection method and licensing caveat are documented in [[file:inference-server/data/wikitext2-workload.md]].

## Measurement

Each backend runs alone on the GPU. The Hugging Face reference is a serial `generate()` service with eager attention; the hand-written server uses continuous batching and gathered paged attention. [[claim:C-db165e3ec8d9]] The vLLM process, when available, is an independently installed service. Token-ID checks against the independent reference precede the measured requests.
Throughput is the median across repeated runs of generated tokens divided by the elapsed interval from first submission to last completion. Time to first token (TTFT) runs from client submission to the first token event. Inter-token latency (ITL) uses intervals within each request. Percentiles use the nearest-rank definition; sample counts and grouped token chunks are shown because individual arrival times cannot be recovered from a grouped chunk.

## Results

| Backend | Concurrency | Successful / attempted | Output tokens | Median throughput (tokens/s) | TTFT p50 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p99 (ms) | TTFT samples | Observable ITL samples | Grouped token chunks |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hand-written server | 1 | 192 / 192 | 6096 | 22.482405 | 167.273063 | 182.095445 | 40.015316 | 44.552638 | 192 | 5904 | 0 |
| Hugging Face generate (serial) | 1 | 192 / 192 | 6096 | 31.394338 | 39.240808 | 43.024991 | 31.266210 | 35.064941 | 192 | 5904 | 0 |
| vLLM | 1 | 192 / 192 | 6096 | 31.994101 | 43.421442 | 47.384029 | 30.767607 | 33.280198 | 192 | 5904 | 0 |
| Hand-written server | 8 | 192 / 192 | 6096 | 37.087740 | 947.586131 | 1047.960111 | 189.642307 | 218.585949 | 192 | 5904 | 0 |
| Hugging Face generate (serial) | 8 | 192 / 192 | 6096 | 31.425074 | 7151.031102 | 7226.651886 | 31.332158 | 35.307339 | 192 | 5904 | 0 |
| vLLM | 8 | 192 / 192 | 6096 | 256.103136 | 84.019640 | 378.754192 | 24.648480 | 95.440602 | 192 | 5904 | 0 |
| Hand-written server | 32 | 192 / 192 | 6096 | 39.963870 | 3478.070133 | 8311.885345 | 706.442345 | 746.073265 | 192 | 5904 | 0 |
| Hugging Face generate (serial) | 32 | 192 / 192 | 6096 | 31.457664 | 31029.373154 | 31626.368505 | 31.279298 | 35.175157 | 192 | 5904 | 0 |
| vLLM | 32 | 192 / 192 | 6096 | 461.824382 | 309.572712 | 1683.376870 | 34.636596 | 149.576216 | 192 | 5904 | 0 |
| Hand-written server | 64 | 192 / 192 | 6096 | 40.160108 | 8208.151623 | 27058.033556 | 1067.091037 | 1431.771664 | 192 | 5904 | 0 |
| Hugging Face generate (serial) | 64 | 192 / 192 | 6096 | 31.306046 | 31700.505744 | 63871.276240 | 31.470415 | 35.464705 | 192 | 5904 | 0 |
| vLLM | 64 | 192 / 192 | 6096 | 383.644076 | 1509.535087 | 4329.174717 | 103.943167 | 198.302154 | 192 | 5904 | 0 |

Table: Client-observed serving metrics for the fixed workload. [live] [[claim:C-e16323864ce6]]

Among the measured backends at concurrency 1, vLLM had the highest recorded median throughput. [[claim:C-e16323864ce6]]
Among the measured backends at concurrency 8, vLLM had the highest recorded median throughput. [[claim:C-e16323864ce6]]
Among the measured backends at concurrency 32, vLLM had the highest recorded median throughput. [[claim:C-e16323864ce6]]
Among the measured backends at concurrency 64, vLLM had the highest recorded median throughput. [[claim:C-e16323864ce6]]

## Interpretation and limits

This is a finite closed-loop workload; it does not establish steady-state production capacity. The serial Hugging Face service and the continuously batched services have different scheduling policies, so their differences combine scheduling and model-execution effects. For a grouped token chunk the report leaves ITL percentiles unreported rather than assigning individual token times.
Exact configuration, counts, per-run traces and reproduction commands are in [[file:inference-server/METRICS.md]].
