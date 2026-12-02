# 2stroke

2stroke is Skootr's native C++17 GPU inference engine for LLMs and VLMs (zero Python). It provides a single CLI (`2stroke`) with an interactive menu, built-in terminal and browser chat, automatic `.2sw` model packing, and an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`). It works directly with standard OpenAI clients or behind gateways such as LiteLLM.

2stroke is open source under the Apache License 2.0.

## Supported hardware and models

- **GPUs:** Currently supports AMD ROCm/HIP on Linux (tested on AMD Radeon AI PRO R9700 `gfx1201` 32 GB and AMD Strix Halo iGPU `gfx1151` unified memory). NVIDIA CUDA and Apple Metal backends are planned.
- **Models:** Inkling 2 Mini (text, vision, MTP), SenseNova-Loop-9B (text, vision, MTP), Qwen3.8-27B (text, vision, MTP), Qwen3-8B, Qwen3-0.6B, and Gemma 4 31B IT (text, vision, video).
- **Model loading:** Every model runs from a self-contained, checksummed `.2sw` weight file. Pass a premix `.2sw` from [huggingface.co/SkootrAI](https://huggingface.co/SkootrAI), a Hugging Face repo/URL, or a local Hugging Face folder - 2stroke automatically packs and verifies non-`.2sw` sources on first load.
- **KV cache formats:** `fp16` (default), `fp16+int8`, `int8-pair`, `int4`, `nvfp4`, and `turbo4` (4-bit Walsh-Hadamard compressed KV, 3.46x smaller than FP16).

## Performance

Peak single-user throughput measured via `2stroke serve` (`temperature = 0`). Full per-prompt, concurrency, and stability soak tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Model | R9700 Prefill | R9700 Decode | Strix Halo Prefill | Strix Halo Decode |
|---|---:|---:|---:|---:|
| **Inkling 2 Mini** (premix) | **4,046 tok/s** | **145.4 tok/s**\* | **1,624 tok/s** | **54.8 tok/s**\* |
| **Qwen3-8B** (NVFP4) | **6,788 tok/s** | **93.7 tok/s** | **2,542 tok/s** | **39.6 tok/s** |
| **SenseNova-Loop-9B** (premix) | **1,894 tok/s** | **52.3 tok/s**\* | **889 tok/s** | **24.5 tok/s**\* |
| **Qwen3.8-27B** (NVFP4) | **1,237 tok/s** | **51.5 tok/s**\* | **474 tok/s** | **23.7 tok/s**\* |

*\*Peak decode with bundled MTP speculative decoding (`--spec`). Plain decode (MTP off): Inkling 2 Mini `108.7` / `44.0 tok/s`, SenseNova-Loop-9B `46.8` / `21.1 tok/s`, Qwen3.8-27B `32.3` / `13.0 tok/s`.*

## Features

- **Unified CLI & quick chat:** Run `2stroke` for an interactive menu (serve, terminal chat, pull from Hugging Face, import local folders, manage models), or use direct subcommands (`serve`, `chat`, `pull`, `catalog`, `pack`, `models`). `2stroke serve` also hosts a lightweight browser chat UI at `http://127.0.0.1:8080/` (disable with `--no-ui`).
- **OpenAI-compatible API:** Streaming and non-streaming `/v1/chat/completions` and `/v1/completions`, tool calls, JSON Schema constrained decoding, vision inputs (PNG/JPEG), and reasoning effort/budget controls.
- **Serving engine:** Continuous batching (up to 64 active sequences), chunked prefill, FlashAttention-2 long-context prefill, and tenant-scoped prefix caching.
- **Memory & speed:** 4-bit and `turbo4` KV cache quantization, native MTP and external drafter speculative decoding, and GPU graph capture.
- **Private by default:** No per-request logs and no prompt or completion text written to disk unless `--debug-log=content` is explicitly enabled.

## Quick start

One-line install (builds and installs `2stroke` to `~/.local/bin`):

```bash
curl -fsSL https://skootr.ai/2stroke.sh | bash
2stroke
```

Or build from source manually:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/usr/lib/llvm-21/bin/clang++ \
      -DCMAKE_HIP_COMPILER=/usr/lib/llvm-21/bin/clang++
ninja -C build 2stroke
cmake --install build --prefix ~/.local

2stroke
```

Or run directly from the command line:

```bash
2stroke serve /path/to/model --device=0 --port=8080
2stroke chat  /path/to/model --device=0
```

See [docs/QUICKSTART.md](docs/QUICKSTART.md) for prerequisites and examples, [docs/SERVING.md](docs/SERVING.md) for CLI flags and API details, and [CHANGELOG.md](CHANGELOG.md) for release notes and known issues.

## License

2stroke is licensed under the [Apache License 2.0](LICENSE). Keep [NOTICE](NOTICE) with copies and derivatives. Third-party notices are listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). See [TRADEMARKS.md](TRADEMARKS.md) for trademark guidelines.
