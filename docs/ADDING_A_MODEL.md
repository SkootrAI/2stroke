# Adding a Model to an Existing Family in 2stroke

Use this guide when the model you want to serve uses an architecture that 2stroke already supports (for example `qwen3`, `qwen3_5`, or `gemma4`), and differs only in size, context length, quantization format, or chat template.

If the model introduces a new architecture (different layer topology, attention geometry, norm placement, or activation), follow [ADDING_A_FAMILY.md](ADDING_A_FAMILY.md) first.

---

## Step 1: Check Compatibility

Inspect `config.json`, `generation_config.json`, `hf_quant_config.json` (if present), and `chat_template.jinja` in the model folder:

1. Confirm `model_type` and `architectures[0]` match an existing family in `src/weights/hf_detect.cpp`.
2. Confirm the weight formats are supported (`BF16`, `F32`, `FP8`, `NVFP4` ModelOpt or compressed-tensors, or `Q8_0`).
3. Compute the chat template hash:
   ```bash
   sha256sum /path/to/model/chat_template.jinja
   ```
   (If the folder has no `chat_template.jinja`, check `tokenizer_config.json`'s `chat_template` field.)

---

## Step 2: Register the Model Profile (`src/weights/hf_detect.cpp`)

In `src/weights/hf_detect.cpp`, add an entry to `kProfiles[]` with the model's exact `Qwen3Config` fields (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `vocab_size`, `max_position_embeddings`, `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`, `bos_token_id`, `eos_token_id`) and tested format bitmask:

```cpp
{"my-model-name", {hidden, layers, heads, kv_heads, head_dim, ffn, vocab, max_pos, eps, theta, tie, bos, eos}, kBf16Nvfp4},
```

Note on `tested_formats`: the check tests the bitwise union of all matrix AND vector formats (`m.formats | m.vector_formats`). If the checkpoint includes FP32 vector or router tensors (for example GDN `A_log`/`dt_bias` or mHC weights), include `format_bit(NumberFormat::kF32)` in the profile's `tested_formats` mask.

If the model is only tested on specific GPU architectures with specific quantization layouts, attach an `HfTestedRun` array to the profile entry.

Note: Before adding a profile, you can test-load any compatible folder immediately with `--allow-untested-model` (and `--allow-unknown-template` if its template hash is not registered yet).

---

## Step 3: Register the Chat Template Hash (If Needed)

If `sha256sum chat_template.jinja` is not already listed in `kTemplates[]` in `src/text/qwen3_chat.cpp`:

1. Verify that the template's turn framing, system block, thinking tags, tool-call format, and media placeholders match the family's existing `ChatFormat`.
2. Add the SHA-256 hex digest to `kTemplates[]` in `src/text/qwen3_chat.cpp` pointing at the family's chat format function (for example `qwen3_chat_format` or `gemma4_chat_format`).
3. If the template uses genuinely different framing or special tokens, add a dedicated `ChatFormat` subclass in `src/text/` instead of aliasing an incompatible one.

---

## Step 4: Verify End-to-End

1. Rebuild `2stroke`:
   ```bash
   ninja -C build 2stroke
   ```
2. Start the server without `--allow-untested-model` or `--allow-unknown-template`:
   ```bash
   ./build/2stroke serve --model=/path/to/model --kv-dtype=turbo4 --port=8080
   ```
3. Confirm the startup log reports `weights tested` and `template known`.
4. Run a plain prompt (`enable_thinking: false`), a thinking prompt (`enable_thinking: true`), and (for multimodal models) an `image_url` and `video_frames` prompt with `temperature: 0` to verify accuracy, stop tokens, and throughput.
