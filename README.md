# 2stroke

2stroke is Skootr's C++17 LLM inference engine with native backends for **AMD ROCm (HIP)**, **Apple Silicon (Metal)**, and **NVIDIA CUDA**. It serves one model on one GPU through an OpenAI-compatible HTTP API and built-in browser chat UI.

2stroke is open source under the Apache License 2.0.

## Quick start

Install `2stroke` (auto-detects ROCm, Metal, or CUDA and builds from source):

```bash
curl -fsSL https://skootr.ai/2stroke.sh | bash
```

Then run `2stroke` for the interactive menu, or pull and serve a model directly:

```bash
2stroke
# Or from the command line:
2stroke pull SkootrAI/Qwen4-35B-A3B-premix
2stroke serve Qwen4-35B-A3B-premix --port=8080
```

## Supported hardware and models

| Category | Details |
|---|---|
| Backends & GPUs | **AMD ROCm** (HIP-capable Radeon GPUs; tested on Radeon AI PRO R9700 `gfx1201` and Strix Halo `gfx1151`), **Apple Silicon** (Metal; tested on M1 Ultra), **NVIDIA CUDA** (Blackwell `sm_120`/`sm_121` and CUDA 12/13+ GPUs; tested on DGX Spark GB10, RTX PRO 5000, and RTX PRO 6000) |
| Software | Linux (ROCm HIP or CUDA 12/13+) or macOS (Apple Silicon / Xcode CLT); CMake, Ninja, ICU, libpng, libjpeg |
| Skootr Premixes (`.2sw`) | [Qwen4-35B-A3B-Octane-4.0](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-Octane-4.0), [NemoChonk-Nano-95B-A7B-Preview-premix](https://huggingface.co/SkootrAI/NemoChonk-Nano-95B-A7B-Preview-premix), [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix), [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix), [SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix), [MiniCPM5-15B-A2.5B-premix](https://huggingface.co/SkootrAI/MiniCPM5-15B-A2.5B-premix), [Nanbeige4.3-3B-premix](https://huggingface.co/SkootrAI/Nanbeige4.3-3B-premix) |
| Other supported models | Qwen3.8-27B, Qwen3 (8B, 0.6B), Gemma 4. See [docs/MODELS.md](docs/MODELS.md) |
| KV cache codecs | `turbo4` (4-bit TurboQuant), `fp16`, `int4`, `nvfp4`, `fp16+int8`, `int8-pair`, `fp16+int4s`, `fp16+nvfp4s` |

## Performance

Measured through `2stroke serve` (`/v1/chat/completions`, `temperature = 0`, `turbo4` 4-bit KV cache). Hardware rows are ordered alphabetically (AMD, Apple, NVIDIA). Full tables (including MiniCPM5-15B-A2.5B, Nanbeige4.3-3B, Qwen3-8B, and Qwen3-0.6B) live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### [NemoChonk-Nano-95B-A7B-Preview-premix](https://huggingface.co/SkootrAI/NemoChonk-Nano-95B-A7B-Preview-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Strix Halo iGPU** (`gfx1151`, 128 GB unified) | `1,512 tok/s` | `1,831 tok/s` | `45.5 tok/s` | `54.3-57.9 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `537 tok/s` | `521 tok/s` | `64.3 tok/s` | `56.5-66.2 tok/s` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `1,736 tok/s` | `3,548 tok/s` | `46.3 tok/s` | `54.6-57.1 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `9,211 tok/s` | `15,063 tok/s` | `195.4 tok/s` | `250.2-273.9 tok/s` |

### [Qwen4-35B-A3B-Octane-4.0](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-Octane-4.0) (Skootr Octane Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `4,649 tok/s` | `7,794 tok/s` | `125.3 tok/s` | `162.4-172.0 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, 128 GB unified) | `1,172 tok/s` | `1,501 tok/s` | `51.4 tok/s` | `62.6-77.5 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `731 tok/s` | `912 tok/s` | `73.5 tok/s` | `95.2-98.8 tok/s` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `3,596 tok/s` | `4,805 tok/s` | `65.9 tok/s` | `80.8-96.0 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `10,724 tok/s` | `18,748 tok/s` | `229.8 tok/s` | `253.8-327.0 tok/s` |

### [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `2,795 tok/s` | `4,054 tok/s` | `136.5 tok/s` | `160.1-231.1 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,311 tok/s` | `1,983 tok/s` | `67.8 tok/s` | `80.5-112.1 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `799 tok/s` | `895 tok/s` | `90.9 tok/s` | `136.8-150.2 tok/s` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `3,587 tok/s` | `5,061 tok/s` | `75.7 tok/s` | `100.9-128.9 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `14,093 tok/s` | `24,689 tok/s` | `330.3 tok/s` | `418.6-526.8 tok/s` |

### [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `3,553 tok/s` | `4,647 tok/s` | `112.7 tok/s` | `97.6-107.7 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,347 tok/s` | `1,745 tok/s` | `45.2 tok/s` | `39.2-44.4 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `602 tok/s` | `698 tok/s` | `47.6 tok/s` | `39.1-49.9 tok/s` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `2,762 tok/s` | `3,512 tok/s` | `53.2 tok/s` | `44.2-103.6 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `8,297 tok/s` | `13,583 tok/s` | `180.3 tok/s` | `136.8-323.5 tok/s` |

### Qwen3.8-27B NVFP4

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `1,563 tok/s` | `1,548 tok/s` | `29.2 tok/s` | `48.4-48.6 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `547 tok/s` | `553 tok/s` | `11.9 tok/s` | `19.9-20.2 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `169 tok/s` | `175 tok/s` | `24.5 tok/s` | `29.8-33.2 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `8,289 tok/s` | `10,215 tok/s` | `74.1 tok/s` | `160.3-162.4 tok/s` |

### [SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `2,550 tok/s` | `2,779 tok/s` | `48.9 tok/s` | `67.8-75.1 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,065 tok/s` | `1,184 tok/s` | `21.7 tok/s` | `29.5-32.0 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `327 tok/s` | `333 tok/s` | `36.0 tok/s` | `45.5-46.5 tok/s` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `2,973 tok/s` | `3,997 tok/s` | `24.2 tok/s` | `31.2-33.0 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `15,107 tok/s` | `20,508 tok/s` | `109.9 tok/s` | `161.7-188.1 tok/s` |

## Features

- **OpenAI-compatible API & built-in UI:** `POST /v1/chat/completions`, `POST /v1/completions` (streaming and non-streaming), `GET /v1/models`, `GET /health`, `GET /metrics`, plus a browser chat UI on `/`.
- **Continuous batching & KV reservation:** Up to 64 concurrent requests (16 by default) with chunked prefill, per-tenant prefix caching, and upfront KV block reservation.
- **Vision & video inputs:** `image_url` (`data:` PNG/JPEG) and multi-frame video inputs encoded directly on GPU across ROCm, Metal, and CUDA.
- **Reasoning, tools & structured output:** Reasoning channels (`reasoning_content`), streaming tool calls, and token-by-token `json_object` / `json_schema` enforcement.
- **Native MTP speculative decoding & prompt-lookup:** Lossless speculative decoding (`--spec` / `--spec-tokens=auto|1..8`) with adaptive draft length and zero-cost prompt-lookup for verbatim/editing workloads.
- **Long-context sparse prefill (QSA):** Block-4 sparse attention prefill for Qwen4 using native indexer weights (`TS_QWEN4_QSA=1` default on CUDA and ROCm), keeping prefill flat past 32K-64K tokens.
- **Automatic PLE table placement:** Automatic GPU, RAM, or disk placement (`--ngram-offload=auto|gpu|ram|disk`) for large Per-Layer Embedding (PLE) / n-gram tables.

## Documentation

- [docs/QUICKSTART.md](docs/QUICKSTART.md): installing, building from source, pulling models, and serving behind LiteLLM
- [docs/MODELS.md](docs/MODELS.md): supported model families, `.2sw` premixes, and quantization formats
- [docs/SERVING.md](docs/SERVING.md): complete server flag reference (defaults and valid options), scheduler, and API controls
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): full cross-vendor benchmark tables and methodology

## License

2stroke is licensed under the [Apache License 2.0](LICENSE). Keep [NOTICE](NOTICE) with copies and derivatives. Third-party notices are listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). See [TRADEMARKS.md](TRADEMARKS.md) for trademark guidelines.
