# Changelog

Versions use `YYYY.MM.DD` (with a letter suffix for a second release on the same day).

## v2026.12.05

### Highlights

- **Multi-backend GPU support:** Added NVIDIA CUDA (including Blackwell `sm_120` native FP4/FP8 Tensor Core kernels) and Apple Silicon Metal backends alongside AMD ROCm/HIP.
- **Qwen4-35B-A3B support across all 3 backends:** Full text, vision (27-block ViT + 3-axis mRoPE), native MTP speculative decoding, and Per-Layer Embedding (PLE) / n-gram table offload (`--ngram-offload=auto|gpu|ram|disk`) for fitting on 32 GB GPUs and 64 GB Macs.
- **One-line installer for all platforms:** `tools/install.sh` now auto-detects AMD ROCm, NVIDIA CUDA, and Apple Silicon Metal (with Homebrew dependency handling on macOS).
- **Self-update command:** Added `2stroke update` (with `--check`, `--yes`, and `--force`) to check GitHub for newer releases and rebuild/reinstall automatically.
- **Vision & image pipeline on Metal:** Linked real PNG/JPEG/video decoding on macOS Metal alongside ROCm and CUDA.

## v2026.12.01

Initial public release.

### Highlights

- Unified `2stroke` CLI with interactive menu, `serve`, `chat` (terminal REPL), `pull`, `catalog` (Hugging Face catalog for `SkootrAI`), `pack`, and `models`.
- Built-in zero-dependency browser chat UI on `GET /` (disable with `--no-ui`).
- Universal `.2sw` model format with automatic conversion and checksum verification for Inkling 2 Mini (text + vision + MTP), SenseNova-Loop-9B (text + vision + MTP), Gemma 4 31B IT (text + vision + video), Qwen3.8-27B (text + vision + MTP), Qwen3-8B (BF16 and NVFP4), and Qwen3-0.6B (BF16).
- FlashAttention-2 prefill for long-context prompts up to 262,144 tokens.
- Compressed KV cache formats including `fp16+int8`, `int8-pair`, `int4`, `nvfp4`, and `turbo4`.
- Speculative decoding (native MTP and external drafter), tool calling, JSON Schema constrained decoding, reasoning controls, and tenant-scoped prefix caching.

### Known issues

1. **ROCm 7.1 host memory growth:** ROCm 7.1 retains host memory across decode steps; 2stroke recycles its HIP stream periodically (`TWOSTROKE_STREAM_RECYCLE`, set `0` to disable) to keep host memory level over long runs. Allow ~150 MB of host memory headroom above startup.
2. **Unsupported OpenAI fields/endpoints:** `logit_bias` returns HTTP 400; `/v1/responses` is not implemented (when using LiteLLM, configure the `hosted_vllm/` provider).
