# Changelog

Versions use `YYYY.MM.DD` (with a letter suffix for a second release on the same day).

## v2026.12.07b

### Highlights

- **Dedicated Qwen4 chat format & XML tool calling:** Added `qwen4` chat format matching Qwen4's official template (`Reasoning effort is set to <xhigh|high|low|off>.`, XML `# Tools`, `<|im_start|>tool` results, and `<function=NAME><parameter=KEY>VALUE</parameter></function>` streaming parser with JSON fallback for constrained `tool_choice`).
- **248k-vocab fallback fix:** Fixed `Qwen3ReplyParser` malformed-tool fallback to emit tokenizer-resolved `<tool_call>` / `</tool_call>` tokens instead of hardcoded Qwen3 token IDs.
- **Updated Qwen4 `1207` MTP & QSA benchmarks:** Updated `README.md` and `docs/BENCHMARKS.md` with verified `1207` MTP and long-context QSA numbers across all five tested GPUs.

## v2026.12.07

### Highlights

- **Qwen4 Block-4 Sparse Attention (QSA) long-context prefill:** Activates native `self_attn.indexer` weights (`TS_QWEN4_QSA=1` default on CUDA and ROCm, `TS_QWEN4_QSA=0` to disable) with zero weight changes, delivering up to **+39.5%** faster 32K prefill on RTX PRO 6000 Blackwell (`23,978 tok/s`, staying flat at `22,896 tok/s` through 64K), **+27.8%** at 32K on DGX Spark GB10, and **+12.2%** at 16K on AMD Strix Halo with 100% needle-in-a-haystack recall.
- **Adaptive speculative decoding & prompt-lookup:** Added an online cost-model `--spec-tokens=auto` controller, zero-cost multi-window prompt-lookup (`W = 6, 4`) for lossless verbatim/editing acceleration, a 64K shortlist draft `lm_head` (`TS_DRAFT_HEAD_ROWS`, 100% exact full-vocab target verification), and zero-sync batched `mtp_sync_kv` staging.
- **NVIDIA Blackwell (`sm_120a` / `sm_121a`) & DGX Spark GB10 acceleration:** Enabled native `sm_121a` Tensor Core kernels for DGX Spark GB10, `kBM=128` grouped NVFP4 MoE prefill, `T=2..16` MoE expert deduplication, cached FP8 `cublasLt` plans with `FAST_ACCUM`, auto `prefill_chunk=4096` on >= 48 GiB GPUs, parallel 8-warp `moe_topk_256`, split-K GDN recurrence/WY scan, and reversed-causal FA2 `D=256` prefill.
- **AMD ROCm (`gfx1201` / `gfx1151`) & Apple Silicon (Metal) kernel optimizations:** Added Wave32 sub-wave NVFP4 MoE, `gfx12` FP8 WMMA prefill, fused FP8 `qwen4_hc_silu_up_mix_fp8` across all three backends (eliminating 162 launches/step), Metal `sg16x32`/`sg64` FP8 prefill, and Metal GDN conv1d full-accept commit (pushing M1 Ultra past `100 tok/s` with `--spec`).
- **Hardware detection & build hygiene:** `tools/install.sh` now auto-detects NVIDIA Hopper/Blackwell arch suffixes (`90a`, `100a`, `103a`, `110a`, `120a`, `121a`) and AMD HIP GPU targets (`amdgpu-arch`/`offload-arch`/`rocminfo`), device arch mapping covers `gfx1200`, `gfx1100`, `gfx1101`, `gfx1150`, `sm_100`, and `sm_110`, and NVCC `#128-D` unreachable-loop warnings are silenced.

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
