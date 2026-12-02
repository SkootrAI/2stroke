# Adding a Model Family to 2stroke

A **family** in 2stroke represents a distinct model architecture (different layer topology, normalization pattern, attention geometry, recurrent state, or activation function). All families plug into one unified serving stack:

- `src/weights/` - strict `config.json` detection, quantization checks, and `TensorPlan` construction
- `src/blocks/` - reusable HIP compute blocks (linear, RMSNorm, attention decode/prefill across all KV codecs, GDN, elementwise ops, vision encoders)
- `src/lm/` - `ForwardModel` interface, `StepCore`, `KvPool`, `LmRunner`, and `LmEngine`
- `src/family/` - one pair of files `src/family/<family>.{h,cpp}` per family, registered in `src/family/builtin.cpp`
- `src/text/` - tokenizer pipeline and `ChatFormat` / `ReplyParser`
- `src/serve/` - unified HTTP server, OpenAI API, scheduler, and `.2sw` auto-packing

If the model you want to add shares an existing architecture and only differs in dimensions, quantization, or chat template, see [ADDING_A_MODEL.md](ADDING_A_MODEL.md) instead.

---

## Step 1: Audit the Checkpoint Metadata

Before writing code, inspect the Hugging Face repository's `config.json`, `generation_config.json`, `tokenizer.json`, `chat_template.jinja`, `processor_config.json` (if multimodal), and `model.safetensors.index.json`:

1. **Identity:** Note exact `model_type` and `architectures[0]`.
2. **Layer topology:** Verify layer count, hidden size, FFN size, head counts, head dimensions, sliding vs global attention, recurrent/hybrid layers, looped layers, and whether `tie_word_embeddings` is true.
3. **Norms and activations:** Check `rms_norm_eps`, whether norm weights are direct `w` (`gain_bias = 0.0f`) or centered `1 + w` (`gain_bias = 1.0f`) by inspecting the mean of a real norm tensor in safetensors, activation type (SwiGLU vs GeGLU), and any per-layer scalars or logit softcaps.
4. **Attention details:** Check `score_scale` (`1 / sqrt(head_dim)` vs `1.0` with QK-norm), `v_norm`, `attention_k_eq_v`, `sliding_window`, `rope_theta`, `partial_rotary_factor`, and `rope_type` (`default` vs `proportional`).
5. **Quantization:** Check `quantization_config` / `hf_quant_config.json` and verify actual tensor dtypes (BF16, FP8, NVFP4 ModelOpt or compressed-tensors, Q8_0).
6. **Tokenizer and chat template:** Inspect `tokenizer.json` (`normalizer`, `pre_tokenizer`, `decoder`, `byte_fallback`) and compute `sha256sum chat_template.jinja`.

---

## Step 2: Add Missing Reusable Blocks (`src/blocks/`)

Check whether any compute primitive is missing from `src/blocks/`. Always add new primitives as reusable blocks rather than burying custom kernels inside `src/family/`:

- **Attention extensions:** `src/blocks/attn_decode.{h,cpp,hip}` and `src/blocks/attn_prefill.{cpp,hip}` support head dims 128, 256, and 512 across all KV cache codecs (`fp16`, `fp16+int8`, `int8-pair`, `int4`, `nvfp4`, `turbo4`), optional `v_norm`, optional `sliding_window`, and optional `rope_proportional`.
- **Elementwise / residual / activation ops:** Add small reusable HIP kernels in `src/blocks/<op>.{h,hip}` and register the `.hip` file in `src/blocks/linear.cmake` under `twostroke_blocks_linear` (for example `src/blocks/gemma4_ops.{h,hip}` for GeGLU/softcap/layer scalars, or `src/blocks/mhc.{h,hip}` for 2-stream Sinkhorn mHC routing).
- **Looped-core visits:** `lm::HybridForward` natively supports explicit virtual execution schedules (`HybridModel::visits`) mapping physical layers to per-visit KV and GDN cache slots (populate `attention.pair_scales` per virtual KV visit, not per physical layer).
- **Vision encoders:** Add `src/blocks/<family>_vision.{h,hip}` exposing a grid helper (`<family>_vision_grid` / `<family>_vision_token_count`) and an encoder class with `create(device, tensors, ...)` and `encode(image, rows, merged_h, merged_w)`. Always read `out_dim` dynamically from the projector/merger weight tensor shape rather than hardcoding a single model width. Register it in `src/blocks/linear.cmake`.

---

## Step 3: Add Detection and Tensor Planning (`src/weights/`)

1. **`src/weights/tensor_plan.h`:** Add any new `TensorRole` enum values needed by the architecture (for example `kPreFfnNorm`, `kPostFfnNorm`, `kLayerScalar`).
2. **`src/weights/hf_detect.h`:** Add a `<Family>Config` struct (with `bool present = false;`) and embed it in `HfModel`.
3. **`src/weights/hf_detect.cpp`:**
   - Add the family to `kFamilies` and `detect_family()`.
   - Implement `parse_<family>_config()` to strictly validate all architecture-specific config keys.
   - Implement `<Family>Planner` to map every checkpoint tensor to its `TensorRole`, verify shapes and dtypes via `describe_matrix()`, and mark separately loaded vision/auxiliary tensors in `m_.plan.skipped`. Any unrecognized leftover tensor must be rejected.
   - Add the model's `HfProfile` entry to `kProfiles`.
   - Dispatch `family == "<family>"` in `detect_hf_model()`.

---

## Step 4: Tokenizer and Chat Format (`src/text/` and `src/serve/`)

1. **Tokenizer (`src/text/tokenizer.cpp`):** 2stroke supports GPT-2 ByteLevel BPE (with or without NFC) and SentencePiece BPE with `<0xXX>` ByteFallback. If the family uses a new tokenizer pipeline, add it cleanly in `BpeTokenizer::from_json()`.
2. **Reply framing (`src/engine/reply_format.h`):** Add `inline ReplyFormat <family>_reply_format()` defining `end_of_turn`, `think_open`, `think_close`, `forced_close`, `tool_open`, and `tool_close`.
3. **Chat format (`src/text/<family>_chat.{h,cpp}`):**
   - Subclass `text::ChatFormat`: implement `render()`, `make_parser()`, `tool_name_ids()`, `is_markup()`, `effort_rules()`, `reply_format()`, `image_token_count()`, and `check_tokenizer()`.
   - Add `src/text/<family>_chat.cpp` to `twostroke_text` in `CMakeLists.txt`.
   - Register the SHA-256 hash(es) of `chat_template.jinja` in `kTemplates` in `src/text/qwen3_chat.cpp`.
   - Register the format name in `chat_by_name()` in `src/serve/folder_serve.cpp`.

---

## Step 5: Implement and Register the Family (`src/family/`)

Create exactly two files: `src/family/<family>.h` and `src/family/<family>.cpp`.

1. **Device plan and layout:**
   - `<family>_device_plan(m)` selects the tensors uploaded to device memory.
   - `<family>_layout(m)` packs NVFP4 codes/scales (`blocks::nvfp4::pack_codes` / `pack_scales`) or any fused projection transforms during upload.
2. **Forward model (`<Family>Forward : public lm::ForwardModel`):**
   - Implement `shape()`, `state()`, `allocate()`, `forward()`, and `head()`.
   - If the family supports vision/video, also override `supports_images()`, `image_token_id()`, `embed_width()`, and `encode_images()`. Video inputs (`video_frames` and optional `video_url` via external system `ffmpeg`) automatically expand into frames fed through `encode_images()`.
   - Reuse `lm::BlockAttention` (one instance per distinct attention geometry, sharing one unified `KvPool`), `blocks::linear`, `blocks::rmsnorm`, `blocks::embed`, and `blocks::head`.
3. **`describe_<family>()` and `<family>_family()`:**
   - Populate `ModelSpec` (dimensions, schedule, `lm::kv_layout(...)`, fixed per-sequence state if any) and `ServeSpec` (sampling defaults, `chat_format`, `stop_ids`, `reply`).
   - Upload weights via `lm::upload_plan()`, construct `<Family>Forward`, `lm::BlockSampler`, and `lm::BlockOps`, and return `lm::LmModel`.
4. **Register the family:**
   - Add `src/family/<family>.cpp` to `twostroke_family_builtin` in `src/family/CMakeLists.txt`.
   - Add `<family>_family(o)` to `builtin_families()` in `src/family/builtin.cpp`.

---

## Step 6: Build and Validate

1. Build `2stroke` with Ninja (`ninja -C build 2stroke`) and verify zero warnings or errors.
2. Serve the checkpoint folder directly (`./build/2stroke serve --model=<dir> --kv-dtype=fp16 ...`) so 2stroke auto-packs and verifies the `.2sw` file against the source safetensors.
3. Validate:
   - **Plain and thinking text prompts** with greedy decoding (`temperature: 0`), verifying coherent output, clean reasoning separation, and proper stop tokens.
   - **KV cache formats:** Test at least `fp16` and `turbo4` (and `int8-pair` / `int4` as applicable).
   - **Multimodal (if supported):** Test single-image `image_url`, multi-frame `video_frames`, and `video_url` handling (including graceful error when `--video-decoder=off` or `ffmpeg` is absent).
   - **Target GPUs:** Validate on every target GPU where the model fits in VRAM.
