# 2stroke Benchmarks

Measured on release `v2026.12.01` via `2stroke-serve` over HTTP streaming (`temperature = 0`, `reasoning_effort = "none"`, 128-token completions unless noted). Time to first token (TTFT) is measured end-to-end on the client; prefill tok/s is `prompt_tokens / TTFT`.

Hardware:
- **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB GDDR6)
- **AMD Strix Halo iGPU** (`gfx1151`, 120 GiB unified LPDDR5X)

## AMD Radeon AI PRO R9700 (`gfx1201`)

### Single-user prefill and decode (`B = 1`, `tg128`)

| Model | KV cache | Prompt (`pp`) | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |
|---|---|---|---|---|---|
| **Qwen3.8-27B NVFP4** (plain) | `turbo4` | 507 | 1,237.1 | 32.3 | 409.8 |
| **Qwen3.8-27B NVFP4** (plain) | `turbo4` | 3,891 | 1,036.4 | 31.6 | 3,754.2 |
| **Qwen3.8-27B NVFP4** (MTP `k=3`) | `turbo4` | 507 (prose) | 1,241.1 | 33.4 | 408.5 |
| **Qwen3.8-27B NVFP4** (MTP `k=3`) | `turbo4` | 29 (code) | 326.2 | **51.5** | 88.9 |
| **Qwen3-8B NVFP4** | `fp16` | 506 | **6,787.8** | **93.7** | 74.5 |
| **Qwen3-8B NVFP4** | `fp16` | 3,890 | 5,891.8 | 87.0 | 660.2 |
| **Qwen3-8B NVFP4** | `fp16` | 31,070 | 2,579.9 | 53.4 | 12,043.2 |
| **Qwen3-8B NVFP4** | `turbo4` | 506 | 6,374.7 | 91.2 | 79.4 |
| **Qwen3-8B NVFP4** | `turbo4` | 3,890 | 5,593.6 | 86.3 | 695.4 |
| **Qwen3-8B BF16** | `fp16` | 506 | 6,607.1 | 35.7 | 76.6 |
| **Qwen3-8B BF16** | `fp16` | 3,890 | 6,106.2 | 34.5 | 637.1 |
| **Qwen3-8B BF16** | `fp16` | 31,070 | 2,590.2 | 27.7 | 11,995.4 |
| **Inkling 2 Mini** (premix, plain) | `turbo4` | 512 | 3,319 | 108.7 | 154 |
| **Inkling 2 Mini** (premix, plain) | `turbo4` | 2,048 | **4,046** | 108.7 | 506 |
| **Inkling 2 Mini** (premix, `--spec`) | `turbo4` | code/reasoning | - | **145.4** (117.8-145.4) | - |
| **SenseNova-Loop-9B** (premix, plain) | `turbo4` | 512 | **1,894** | 43.1-46.8 | 270 |
| **SenseNova-Loop-9B** (premix, plain) | `turbo4` | 2,048 | 1,845 | 43.1-46.8 | 1,110 |
| **SenseNova-Loop-9B** (premix, `--spec`) | `turbo4` | code/factual | - | **52.3** (46.4-52.3) | - |
| **Inkling 2 Mini** (plain) | `fp16` | 587 | 2,876.3 | 111.5 | 204.1 |
| **Inkling 2 Mini** (plain) | `fp16` | 4,535 | 3,657.4 | 106.8 | 1,239.9 |
| **Inkling 2 Mini** (spec `k=3`, code `tg256`) | `fp16` | 32 | 389.7 | **125.3** (159.3 CLI) | 82.1 |

### Concurrent throughput (`pp512`, `tg128`)

| Model | KV cache | Users (`B`) | Aggregate (tok/s) | Per user (tok/s) | Mean TTFT (ms) |
|---|---|---|---|---|---|
| **Qwen3-8B NVFP4** | `fp16` | 4 | 255.1 | 63.8 | 197.2 |
| **Qwen3-8B NVFP4** | `fp16` | 8 | **410.6** | 51.3 | 381.9 |
| **Qwen3-8B NVFP4** | `turbo4` | 8 | 399.1 | 49.9 | 419.6 |
| **Qwen3-8B BF16** | `fp16` | 8 | 222.4 | 27.8 | 421.4 |
| **Inkling 2 Mini** | `fp16` | 4 | 177.2 | 44.3 | 840.1 |
| **Inkling 2 Mini** | `fp16` | 8 | 208.0 | 26.0 | 1,368.9 |

## AMD Strix Halo iGPU (`gfx1151`)

### Single-user prefill and decode (`B = 1`, `tg128`)

| Model | KV cache | Prompt (`pp`) | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |
|---|---|---|---|---|---|
| **Qwen3.8-27B NVFP4** (plain) | `turbo4` | 507 | 474.3 | 13.0 | 1,069.0 |
| **Qwen3.8-27B NVFP4** (plain) | `turbo4` | 3,891 | 416.4 | 12.9 | 9,344.0 |
| **Qwen3.8-27B NVFP4** (MTP `k=3`) | `turbo4` | 507 (prose) | 471.9 | 16.8 | 1,074.4 |
| **Qwen3.8-27B NVFP4** (MTP `k=3`) | `turbo4` | 29 (code) | 124.2 | **23.7** | 233.4 |
| **Qwen3-8B NVFP4** | `fp16` | 506 | **2,541.5** | **39.6** | 199.1 |
| **Qwen3-8B NVFP4** | `fp16` | 3,890 | 2,169.1 | 35.9 | 1,793.4 |
| **Qwen3-8B NVFP4** | `fp16` | 31,070 | 956.6 | 21.7 | 32,478.5 |
| **Qwen3-8B NVFP4** | `turbo4` | 506 | 2,486.2 | 38.7 | 203.5 |
| **Qwen3-8B NVFP4** | `turbo4` | 3,890 | 2,016.4 | 35.8 | 1,929.2 |
| **Qwen3-8B BF16** | `fp16` | 506 | 1,490.1 | 13.2 | 339.6 |
| **Qwen3-8B BF16** | `fp16` | 3,890 | 1,596.6 | 12.7 | 2,436.4 |
| **Qwen3-8B BF16** | `fp16` | 31,070 | 788.6 | 10.3 | 39,400.4 |
| **Inkling 2 Mini** (premix, plain) | `turbo4` | 512 | 1,349 | 44.0 | 380 |
| **Inkling 2 Mini** (premix, plain) | `turbo4` | 2,048 | **1,624** | 44.0 | 1,261 |
| **Inkling 2 Mini** (premix, `--spec`) | `turbo4` | code/reasoning | - | **54.8** (45.7-54.8) | - |
| **SenseNova-Loop-9B** (premix, plain) | `turbo4` | 512 | **889** | 19.4-21.1 | 576 |
| **SenseNova-Loop-9B** (premix, plain) | `turbo4` | 2,048 | 861 | 19.4-21.1 | 2,379 |
| **SenseNova-Loop-9B** (premix, `--spec`) | `turbo4` | code/factual | - | **24.5** (20.8-24.5) | - |
| **Gemma 4 31B IT** (NVFP4) | `turbo4` | 581 | **420.1** | **6.2** | 1,383.8 |
| **Inkling 2 Mini** (plain) | `fp16` | 587 | 1,161.2 | 45.0 | 505.5 |
| **Inkling 2 Mini** (plain) | `fp16` | 4,535 | 1,483.0 | 42.6 | 3,058.0 |
| **Inkling 2 Mini** (spec `k=3`, code `tg256`) | `fp16` | 32 | 157.7 | **48.2** (62.8 CLI) | 202.9 |

### Concurrent throughput (`pp512`, `tg128`)

| Model | KV cache | Users (`B`) | Aggregate (tok/s) | Per user (tok/s) | Mean TTFT (ms) |
|---|---|---|---|---|---|
| **Qwen3-8B NVFP4** | `fp16` | 4 | 106.7 | 26.7 | 552.9 |
| **Qwen3-8B NVFP4** | `fp16` | 8 | 142.3 | 17.8 | 1,023.4 |
| **Qwen3-8B NVFP4** | `turbo4` | 8 | **143.7** | 18.0 | 980.9 |
| **Qwen3-8B BF16** | `fp16` | 8 | 55.5 | 6.9 | 1,799.5 |
| **Inkling 2 Mini** | `fp16` | 4 | 62.0 | 15.5 | 2,013.2 |
| **Inkling 2 Mini** | `fp16` | 8 | 81.0 | 10.1 | 3,418.4 |

## Two-hour stability soaks

Continuous 2-hour streaming load with memory sampled every 30 s (`memory-level-1` rule: last-hour host `RssAnon` slope <= 4 MB/h or <= 16 MB/h and <= half first-hour slope; last-hour GPU VRAM+GTT slope <= 16 MB/h).

| GPU | Model | Requests | Last-hour host slope | Last-hour GPU slope | Verdict |
|---|---|---|---|---|---|
| R9700 | Qwen3.8-27B NVFP4 (`turbo4` KV, MTP `k=3`) | 2,864 (0 failed) | 2.72 MB/h | 0.01 MB/h | **LEVEL** |
| Strix Halo | Qwen3-8B NVFP4 (`turbo4` KV) | 4,070 (0 failed) | 1.10 MB/h | 0.00 MB/h | **LEVEL** |
