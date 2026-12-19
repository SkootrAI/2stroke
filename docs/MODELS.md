# Models

2stroke serves one model on one GPU across **AMD ROCm**, **Apple Silicon (Metal)**, and **NVIDIA CUDA**. Models run from single-file `.2sw` packages (with embedded config, tokenizer, and SHA-256 tensor checksums) or from local Hugging Face folders (auto-packed on first load).

## Supported models and Skootr Premixes

| Model | Weight Format | Inputs | Speculative Decoding | Notes |
|---|---|---|---|---|
| **[NemoChonk-Nano-95B-A7B-Preview-premix](https://huggingface.co/SkootrAI/NemoChonk-Nano-95B-A7B-Preview-premix)** | MXFP4 MoE, middle-layer NVFP4, edge/MQA FP8, Q8_0 embed/head/vision (`55.51 GB`) | Text, images | Native 1-layer MTP (`--spec`) | Hybrid GDP + MQA (DSA >2K); fits 64 GB Apple Silicon unified memory |
| **[Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix)** | NVFP4 MoE, per-row FP8 non-MoE, Q8_0 embed, INT4 PLE (`34.53 GB`) | Text, images, video | Native 1-layer MTP (`--spec`) | Automatic GPU/RAM/disk placement for 10.13 GiB PLE n-gram table |
| **[MiniCPM5-15B-A2.5B-premix](https://huggingface.co/SkootrAI/MiniCPM5-15B-A2.5B-premix)** | NF4_g64 routed MoE, group-128 Q8G dense/head, Q4_g32 host-mmap embed (`8.70 GB`) | Text | Bundled 5-layer DSpark block drafter (`--spec`) | Automatic GPU-resident vs NVMe LRU expert cache + LES 2.0 prefetch for 8 GB unified memory |
| **[Nanbeige4.3-3B-premix](https://huggingface.co/SkootrAI/Nanbeige4.3-3B-premix)** | Q6_g128 looped dense layers, Q8G head, BF16 host-mmap embed (`4.67 GB`) | Text | Bundled 5-layer DFlash2 block drafter (`--spec`) | 22 physical layers looped 2x (44 effective layers); fits fully GPU-resident on 8 GB devices |
| **[Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix)** | NVFP4 MoE, group-128 Q8 dense, BF16 vision (`19.11 GB`) | Text, images | Bundled 3-layer MTP (`--spec`) | Tested across AMD, Apple Metal, and NVIDIA |
| **[SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix)** | NVFP4 linear layers, BF16 vision & norms (`9.40 GB`) | Text, images, video | Native 1-layer MTP (`--spec`) | Looped hybrid GDN + attention architecture |
| **Qwen3.8-27B** | BF16 or NVFP4 | Text, images | Native 1-layer MTP (`--spec`) | Hybrid GDN + attention |
| **Qwen3 (8B, 0.6B)** | BF16 or NVFP4 (ModelOpt / compressed-tensors) | Text | None | Standard dense transformer |
| **Gemma 4** | BF16 / NVFP4 | Text, images, video | None | Supported family (use `--allow-untested-model` for custom variants) |

## Pulling, packing, and verifying `.2sw` files

A `.2sw` file stores weights, `config.json`, `generation_config.json`, and tokenizer files in one checksummed archive. `2stroke pack` is lossless and verifies every tensor on read-back.

```bash
# Pull a premix from Hugging Face into ~/.local/share/2stroke/models/
2stroke pull SkootrAI/Qwen4-35B-A3B-premix

# Pack a local Hugging Face folder into .2sw
2stroke pack /path/to/model-folder --out model.2sw

# Verify header, section layout, and every tensor hash
2stroke models verify Qwen4-35B-A3B-premix
```

Pass `--remove-original` (plus `--yes` in non-interactive scripts) to `2stroke pack` to delete the original `.safetensors` files after verification succeeds.

## KV cache formats (`--kv-dtype`)

| Format | Precision | Notes |
|---|---|---|
| `turbo4` (default) | 4-bit TurboQuant (FWHT + INT4) | Default KV format (~3.46x smaller KV pool than FP16, ~0.04 KL on Qwen4) |
| `fp16` | 16-bit K and V | Full baseline accuracy, highest KV memory |
| `int8-pair` / `fp16+int8` | 8-bit K/V or FP16 K + 8-bit V | High accuracy with ~1.3x-2x KV memory savings |
| `int4` / `nvfp4` | 4-bit K and V (pair-scaled) | ~3.5x-4x KV memory savings |
| `fp16+int4s` / `fp16+nvfp4s` | FP16 K + 4-bit V | Conservative compression when preserving full-precision keys |

## PLE n-gram table offload (`--ngram-offload`)

For models with large Per-Layer Embedding (PLE) n-gram tables such as Qwen4-35B-A3B (`10.13 GiB` INT4 table), `--ngram-offload` controls placement:

- `auto` (default): places the table in **GPU VRAM** if at least 8 GiB of headroom remains after active weights; otherwise uses **system RAM** (`mmap` + `MADV_WILLNEED`); otherwise falls back to **disk** (`MADV_RANDOM`).
- `gpu`: force GPU VRAM placement (enables single-graph GPU-resident lookups on CUDA/ROCm).
- `ram`: keep in system RAM (recommended on 32 GB discrete GPUs and 64 GB Apple Silicon Macs).
- `disk`: stream on demand from NVMe with minimal RAM usage.

## Validation and refusals

2stroke checks model structure before loading weights and refuses:
- Unknown model families, unsupported tensor dtypes, or missing required tensors.
- Unrecognized chat templates (override with `--allow-unknown-template` to fall back to the family template).
- Model sizes or configurations outside the tested allowlist (override with `--allow-untested-model`).
- Context lengths exceeding the model's trained maximum (`--max-context`).
