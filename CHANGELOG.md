# Changelog

## v2026.12.30

### Highlights

- **Octane 4.0 support across AMD ROCm, Apple Silicon (Metal), and NVIDIA CUDA:** Added full native inference support for [Qwen4-35B-A3B-Octane-4.0](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-Octane-4.0) (variable-rate ~4.0 bpw MoE experts, 8-bit `Q8_0` dense layers, 6-bit `INT6` PLE n-gram offload, bundled vision tower, and 1-layer native MTP speculative drafter; verified at `96.17%` QuantMark fidelity / `0.03903` KL vs BF16 with strict FP32 accumulation).
- **Cross-backend Octane 4.0 & `Q8_0` kernel optimizations:**
  - **NVIDIA CUDA (`sm_120`, `sm_121`):** RTX PRO 6000 Blackwell reaches `19,428 tok/s` `pp4096` (`19,523 tok/s` at 16K QSA), `229.8 tok/s` plain decode, up to `327.0 tok/s` `--spec`, and `467.6 / 533.7 tok/s` `4s / 8s`; DGX Spark GB10 reaches `5,210 tok/s` `pp4096` (`5,228 tok/s` at 32K QSA), `65.9 tok/s` plain, up to `96.0 tok/s` `--spec`, and `160.6 / 223.4 tok/s` `4s / 8s`.
  - **AMD ROCm (`gfx1201`, `gfx1151`):** Radeon AI PRO R9700 reaches `8,245 tok/s` `pp4096`, `125.3 tok/s` plain decode, up to `172.0 tok/s` `--spec`, and `286.4 / 319.7 tok/s` `4s / 8s`; Strix Halo iGPU reaches `1,558 tok/s` `pp4096`, `51.4 tok/s` plain, up to `77.5 tok/s` `--spec`, and `131.3 / 154.1 tok/s` `4s / 8s`.
  - **Apple Silicon (Metal):** M1 Ultra reaches `731 / 912 / 801 tok/s` prefill (`pp512 / 2048 / 4096`), `73.5 tok/s` plain decode, up to `98.8 tok/s` `--spec`, and `145.4 / 173.3 tok/s` `4s / 8s`.
- **Memory-aware QSA sparse prefill sizing:** Automatically caps the Qwen4 QSA block index cache to 64K tokens (`~648 MiB`) on 32 GB discrete GPUs (preventing startup out-of-memory errors) and skips QSA allocation when unified-memory headroom is tight on 64 GB Macs (preventing macOS swap thrashing), while retaining the full 1M QSA cache on 96-128 GB systems.
- **API & reasoning improvements:** Added prompt logprobs (`echo=true`, `logprobs`) support in `/v1/completions` for external evaluation harnesses, and added a default graceful reasoning-budget wrap-up message (`--reasoning-budget-message`).

## v2026.12.21

### Highlights

- **All-8-KV-codec NemoChonk DSA across CUDA, ROCm, and Metal:** Extended DeepSeek Sparse Attention (`> 2048` context) to support all 8 KV cache codecs (`turbo4`, `fp16`, `int4`, `nvfp4`, `fp16+int8`, `int8-pair`, `fp16+int4s`, `fp16+nvfp4s`) on every backend.
- **NemoChonk prefill, decode, and speculative speedups across all backends:** Added Blackwell native FP4 Tensor Core `W2` grouped MoE, ROCm `gfx1151` hardware `fdot2` MoE, small-batch NVFP4/FP8/split-`Q8_0` verify kernels, fused Metal MTP norms with `MetalGraph` zero-sync speculative decoding, and improved `AdaptSpec` recovery: AMD Strix Halo (`1,868 tok/s` `pp4096`, `55.2-61.2 tok/s` `--spec`, `152.6 tok/s` `8s`), Apple M1 Ultra (`64.3 tok/s` plain, `56.5-66.2 tok/s` `--spec`, `218.0 tok/s` `8s`), NVIDIA DGX Spark GB10 (`51.4 tok/s` plain, `57.7-70.0 tok/s` `--spec`, `131.6 / 164.8 tok/s` `4s/8s`), and NVIDIA RTX PRO 6000 Blackwell (`16,804 tok/s` `pp2048`, `230.7-304.2 tok/s` `--spec`, `832.7 tok/s` `8s`).
- **64 GB Apple Silicon memory optimizations:** Added activation buffer aliasing, scratch-pool leak fixes, macOS `F_NOCACHE` streaming for large `.2sw` files, opt-in `TS_MTL_MLOCK=1`, and automatic deferral of eager Pixtral vision weight upload on tight-VRAM unified GPUs (`~0.80 GiB` saved; opt in via `TS_NEMOCHONK_VISION=1`).
- **Bug fixes:** Fixed an `sm_121a` FP4 gating issue on NVIDIA DGX Spark GB10, excluded GPU graph-capture latency spikes from `AdaptSpec` tracking, and fixed `prefill_chunk` / KV pool auto-sizing on tight-VRAM Apple Silicon systems.

## v2026.12.18

### Highlights

- **NemoChonk-Nano-95B-A7B-Preview across all three backends:** Added full text, Pixtral vision (`Q8_0`), DeepSeek Sparse Attention (DSA), and 1-layer native MTP speculative decoding support on NVIDIA CUDA (`sm_120a`/`sm_121a`), AMD ROCm (`gfx1151`), and Apple Silicon Metal (`64 GB` unified memory). Verified with the `opt1` premix (`turbo4` KV): RTX PRO 6000 Blackwell (`198.9 tok/s` plain, `230.6-329.5 tok/s` `--spec`, `16,537 tok/s` `pp2048`), NVIDIA DGX Spark GB10 (`50.2 tok/s` plain, `57.5-79.5 tok/s` `--spec`, `3,820 tok/s` `pp2048`), Apple M1 Ultra (`61.2 tok/s` plain, `55.3-77.0 tok/s` `--spec`, `148.6 / 153.2 tok/s` `4s/8s`), and AMD Strix Halo (`44.9 tok/s` plain, `47.7-66.5 tok/s` `--spec`, `1,711 tok/s` `pp4096`).
- **Prefill and decode optimizations:** Added chunked parallel WY-form GDP prefill on CUDA and ROCm, Blackwell native MXFP4 Tensor Core grouped MoE prefill, lossless sparse MXFP4 `W2` zero-skipping, a 32K shortlist MTP draft head, fused CUDA NVFP4 activation quantization, ROCm M-grouped NVFP4 prefill, and 16-byte aligned split `Q8_0` `lm_head` on Metal.
- **Memory-aware DSA & prefill sizing:** Sized the DSA index cache dynamically from context limits and available VRAM, and automatically stepped `prefill_chunk` down to `1024` on tight-VRAM devices so 64 GB Macs run `--spec` cleanly without swapping.

## v2026.12.14

### Highlights

- **Qwen4 decode and prefill speedups across all backends:** Fused Qwen4 GDN, MoE, FP8, and HC kernels across ROCm, CUDA, and Metal deliver faster plain decode, speculative decode, and long-context QSA prefill: RTX PRO 6000 Blackwell (`330.3 tok/s` plain, up to `526.8 tok/s` `--spec`, `28,206 tok/s` at 32K QSA), Apple M1 Ultra (`90.9 tok/s` plain, up to `150.2 tok/s` `--spec`), AMD R9700 (`136.5 tok/s` plain, `4,070 tok/s` `pp4096`), AMD Strix Halo (`67.8 tok/s` plain, `3,284 tok/s` at 32K QSA), and NVIDIA DGX Spark GB10 (`75.7 tok/s` plain, `5,245 tok/s` at 32K QSA).
- **Metal early command-buffer flushing & Linux PLE pre-faulting:** Enabled early command-buffer flushing by default on Metal (`TS_MTL_EARLY_FLUSH=1`) and automatic Linux RAM pre-faulting for the Qwen4 PLE table when sufficient `MemAvailable` exists.
- **Linux unified-memory CUDA fix (DGX Spark GB10):** Updated `CudaDevice::memory_usage()` to account for reclaimable Linux page cache (`MemAvailable`) on integrated/unified-memory CUDA GPUs, preventing false out-of-memory KV pool errors after loading large `.2sw` models.
- **Bug fixes:** Fixed Metal `dense_gpu` FP16 dot-product rounding and input validation, switched Linux `dflash2` page reclaim to non-destructive `MADV_COLD` on interior pages, and fixed an include path in `tools/2stroke-draft/main.cpp`.

## v2026.12.11

### Highlights

- **MiniCPM5-15B-A2.5B & Nanbeige4.3-3B across all three backends:** Added `Q6_g128` decode GEMV + double-buffered 128x128x64 WMMA prefill GEMM and `NF4_g64` grouped WMMA prefill + vectorized decode kernels on AMD ROCm and NVIDIA CUDA alongside Apple Metal, plus DSpark/DFlash2 speculative decoding support.
- **Modular MoE kernel architecture:** Split generic sparse MoE kernels out of `qwen4_ops.hip` into a shared `moe_ops.hip` module (`blocks/moe_ops.h`) used across Qwen4 and MiniCPM5.
- **Factored Inkling-2-Mini draft LM head:** Precomputes `LM_head * W_out` (`Q8_g128`) at load time and batches `LM_head * (y + b_out)` once per draft round (~3.9x less draft LM-head DRAM traffic at `k=7`) across Metal, ROCm, and CUDA.
- **Apple Metal decode optimizations:** Fixed `get_scratch` returning null during Metal graph warmup (unlocking `attn_decode_gqa_k` inside warmed decode graphs), added a 64-block parallel `float4` argmax sampler (`~30x` faster greedy sampling), and added a 64-thread `8x16` simdgroup MMA FP8 kernel (`fp8_gemm_sg8x16_lin_k`) eliminating register spilling at `B=5..8`.
- **Qwen3.8-27B MTP & SenseNova speedups across all backends:** Verified Qwen3.8-27B NVFP4 MTP (`+43%` to `+149%` over plain decode across AMD R9700, AMD Strix Halo, Apple M1 Ultra, and NVIDIA RTX PRO 6000) and updated SenseNova-Loop-9B benchmarks across all three backends including Apple M1 Ultra.
- **Constrained tool calling & streaming reliability:** Fixed constrained `tool_choice: "required"` infinite-loop framing after `</tool_call>` and expanded the smoke test suite (`tools/model_smoke_check.py`) to verify SSE streaming chat, streaming tool calls, multi-turn tool round-trips, and multi-line HTML/code arguments.
- **Hardening & test coverage:** Replaced 81 unchecked GPU API calls with error checks across `.hip` kernels, added catch-all exception handling to all scheduler/worker background threads, fixed `KvPool::init_pool` stream synchronization, added `spec_decode_host` and `metal_ops_gpu` unit test suites, and brought `tools/pre_release_check.sh` to 51/51 passing host tests + fuzz replays.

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
