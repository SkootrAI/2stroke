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
| Backends & GPUs | **AMD ROCm** (HIP-capable Radeon GPUs; tested on Radeon AI PRO R9700 `gfx1201` and Strix Halo `gfx1151`), **Apple Silicon** (Metal; tested on M1 Ultra), **NVIDIA CUDA** (Blackwell `sm_120` and CUDA 12/13+ GPUs; tested on RTX PRO 6000 and RTX PRO 5000) |
| Software | Linux (ROCm HIP or CUDA 12/13+) or macOS (Apple Silicon / Xcode CLT); CMake, Ninja, ICU, libpng, libjpeg |
| Skootr Premixes (`.2sw`) | [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix), [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix), [SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix) |
| Other supported models | Qwen3.8-27B, Qwen3 (8B, 0.6B), Gemma 4. See [docs/MODELS.md](docs/MODELS.md) |
| KV cache codecs | `turbo4` (4-bit TurboQuant), `fp16`, `int4`, `nvfp4`, `fp16+int8`, `int8-pair`, `fp16+int4s`, `fp16+nvfp4s` |

## Performance

Measured through `2stroke serve` (`/v1/chat/completions`, `temperature = 0`, `turbo4` 4-bit KV cache). Hardware rows are ordered alphabetically (AMD, Apple, NVIDIA). Full tables (including Qwen3-8B and Qwen3-0.6B) live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `2,644 tok/s` | `3,351 tok/s` | `79.1 tok/s` | `117.0 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,307 tok/s` | `1,785 tok/s` | `46.5 tok/s` | `56.6 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `740 tok/s` | `1,020 tok/s` | `59.1 tok/s` | `83.5 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `12,489 tok/s` | `20,230 tok/s` | `234.7 tok/s` | `307.5 tok/s` |

### [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix) (Skootr Premix)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `3,319 tok/s` | `4,046 tok/s` | `108.7 tok/s` | `145.4 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,349 tok/s` | `1,624 tok/s` | `44.0 tok/s` | `54.8 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `601 tok/s` | `628 tok/s` | `43.1 tok/s` | `46.2 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `7,162 tok/s` | `9,414 tok/s` | `-` | `160.1-172.0 tok/s` |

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

## Features

- **OpenAI-compatible API & built-in UI:** `POST /v1/chat/completions`, `POST /v1/completions` (streaming and non-streaming), `GET /v1/models`, `GET /health`, `GET /metrics`, plus a browser chat UI on `/`.
- **Continuous batching & KV reservation:** Up to 64 concurrent requests (16 by default) with chunked prefill, per-tenant prefix caching, and upfront KV block reservation.
- **Vision & video inputs:** `image_url` (`data:` PNG/JPEG) and multi-frame video inputs encoded directly on GPU across ROCm, Metal, and CUDA.
- **Reasoning, tools & structured output:** Reasoning channels (`reasoning_content`), streaming tool calls, and token-by-token `json_object` / `json_schema` enforcement.
- **Native MTP speculative decoding:** Lossless speculative decoding (`--spec` / `--spec-tokens=auto|1..8`) using bundled or native MTP heads.
- **Automatic memory placement:** Automatic GPU/RAM/disk placement for large Per-Layer Embedding (PLE) tables and compressed 4-bit `turbo4` KV cache.

## Documentation

- [docs/QUICKSTART.md](docs/QUICKSTART.md): installing, building from source, pulling models, and serving behind LiteLLM
- [docs/MODELS.md](docs/MODELS.md): supported model families, `.2sw` premixes, and quantization formats
- [docs/SERVING.md](docs/SERVING.md): complete server flag reference (defaults and valid options), scheduler, and API controls
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): full cross-vendor benchmark tables and methodology

## License

2stroke is licensed under the [Apache License 2.0](LICENSE). Keep [NOTICE](NOTICE) with copies and derivatives. Third-party notices are listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). See [TRADEMARKS.md](TRADEMARKS.md) for trademark guidelines.
