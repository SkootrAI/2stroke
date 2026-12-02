# Held-out text for the KV formats

Four original texts (narrative, technical, dialogue, code with comments), written for this repository and copied from nowhere. They are
ours. They were written after the KV formats were defined and before any of them ran on a device.

Rules:
- The text is for scoring only: a format against FP16 KV on the same weights. No reference logits are needed.
- Nobody tunes on it, and what it shows is not used to change the definition of a format.
- The text is not edited after the first device run. A new need is a new file.

`NAME.ids.npy` (i4 [n]) is the text in the ids of the Qwen3 tokenizer, whole, with no special ids; every position of it is scored. The
test `held_out` says whether the ids are the tokenizer's (with TWOSTROKE_QWEN3_MODEL_DIR; TWOSTROKE_HELD_OUT_WRITE=DIR writes them).
