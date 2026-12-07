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

| | |
|---|---|
| Backends & GPUs | **AMD ROCm** (HIP-capable Radeon GPUs; tested on Radeon AI PRO R9700 `gfx1201` and Strix Halo `gfx1151`), **Apple Silicon** (Metal; tested on M1 Ultra), **NVIDIA CUDA** (Blackwell `sm_120`/`sm_121` and CUDA 12/13+ GPUs; tested on DGX Spark GB10, RTX PRO 5000, and RTX PRO 6000) |
| Software | Linux (ROCm HIP or CUDA 12/13+) or macOS (Apple Silicon / Xcode CLT); CMake, Ninja, ICU, libpng, libjpeg |
| Skootr Premixes (`.2sw`) | [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix), [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix), [SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix) |
| Other supported models | Qwen3.8-27B, Qwen3 (8B, 0.6B), Gemma 4. See [docs/MODELS.md](docs/MODELS.md) |
| KV cache codecs | `turbo4` (4-bit TurboQuant), `fp16`, `int4`, `nvfp4`, `fp16+int8`, `int8-pair`, `fp16+int4s`, `fp16+nvfp4s` |

## Performance

Measured through `2stroke serve` (`/v1/chat/completions`, `temperature = 0`, `turbo4` 4-bit KV cache). Hardware rows are ordered alphabetically (AMD, Apple, NVIDIA). Full tables (including Qwen3-8B and Qwen3-0.6B) live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `2,947 tok/s` | `3,619 tok/s` | `119.7 tok/s` | `189.5 tok/s` (pk `206.8`) |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,308 tok/s` | `1,821 tok/s` | `60.3 tok/s` | `100.3 tok/s` (pk `106.3`) |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `918 tok/s` | `1,103 tok/s` | `72.0 tok/s` | `115.2 tok/s` (pk `117.2`) |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `3,372 tok/s` | `4,747 tok/s` | `72.7 tok/s` | `123.7 tok/s` (pk `125.1`) |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `14,359 tok/s` | `25,122 tok/s` | `277.3 tok/s` | `384.7 tok/s` (pk `391.6`) |

### [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `3,319 tok/s` | `4,046 tok/s` | `108.7 tok/s` | `145.4 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,349 tok/s` | `1,624 tok/s` | `44.0 tok/s` | `54.8 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `601 tok/s` | `628 tok/s` | `43.1 tok/s` | `46.2 tok/s` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `2,215 tok/s` | `3,300 tok/s` | `51.3-51.4 tok/s` | `54.0-62.0 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `8,529 tok/s` | `13,424 tok/s` | `176.9-178.7 tok/s` | `174.2-209.2 tok/s` |

### Qwen3.8-27B NVFP4

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `1,436 tok/s` | `1,424 tok/s` | `33.9 tok/s` | `-` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `544 tok/s` | `525 tok/s` | `13.4 tok/s` | `-` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `153 tok/s` | `159 tok/s` | `17.9 tok/s` | `-` |
| **NVIDIA RTX PRO 5000 Blackwell** (`sm_120`, 48 GB) | `7,759 tok/s` | `10,044 tok/s` | `-` | `105-124 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `6,299 tok/s` | `11,635 tok/s` | `65.2 tok/s` | `-` |

### [SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `1,894 tok/s` | `1,845 tok/s` | `43.1-46.8 tok/s` | `46.4-52.3 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `889 tok/s` | `861 tok/s` | `19.4-21.1 tok/s` | `20.8-24.5 tok/s` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `2,973 tok/s` | `3,997 tok/s` | `24.0-24.2 tok/s` | `31.2-33.0 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `15,386 tok/s` | `19,577 tok/s` | `105.4-105.5 tok/s` | `150.3-155.4 tok/s` |

## Features

- **OpenAI-compatible API & built-in UI:** `POST /v1/chat/completions`, `POST /v1/completions` (streaming and non-streaming), `GET /v1/models`, `GET /health`, `GET /metrics`, plus a browser chat UI on `/`.
- **Continuous batching & KV reservation:** Up to 64 concurrent requests (16 by default) with chunked prefill, per-tenant prefix caching, and upfront KV block reservation.
- **Vision & video inputs:** `image_url` (`data:` PNG/JPEG) and multi-frame video inputs encoded directly on GPU across ROCm, Metal, and CUDA.
- **Reasoning, tools & structured output:** Reasoning channels (`reasoning_content`), streaming tool calls, and token-by-token `json_object` / `json_schema` enforcement.
- **Native MTP speculative decoding & prompt-lookup:** Lossless speculative decoding (`--spec` / `--spec-tokens=auto|1..8`) with adaptive draft length and zero-cost prompt-lookup for verbatim/editing workloads.
- **Long-context sparse prefill (QSA):** Block-4 sparse attention prefill for Qwen4 using native indexer weights (`TS_QWEN4_QSA=1` default on CUDA and ROCm), keeping prefill flat past 32K-64K tokens.
- **Automatic memory placement:** Automatic GPU/RAM/disk placement for large Per-Layer Embedding (PLE) tables and compressed 4-bit `turbo4` KV cache.

## Documentation

- [docs/QUICKSTART.md](docs/QUICKSTART.md): installing, building from source, pulling models, and serving behind LiteLLM
- [docs/MODELS.md](docs/MODELS.md): supported model families, `.2sw` premixes, and quantization formats
- [docs/SERVING.md](docs/SERVING.md): complete server flag reference (defaults and valid options), scheduler, and API controls
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): full cross-vendor benchmark tables and methodology

## License

2stroke is licensed under the [Apache License 2.0](LICENSE). Keep [NOTICE](NOTICE) with copies and derivatives. Third-party notices are listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). See [TRADEMARKS.md](TRADEMARKS.md) for trademark guidelines.
