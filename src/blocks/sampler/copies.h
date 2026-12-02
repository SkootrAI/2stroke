// The shapes with a compiled copy of the sampler: vocabulary V and logits row stride are
// constants in the copy, the ban ids stay values. select() in copies.cpp picks by exact match.
// One line per slot; V = 0: the slot is empty and its model uses the generic build.
#pragma once

#define TS_SAMPLER_SLOT1_V 151669  // Qwen3-8B, Qwen3-0.6B
#define TS_SAMPLER_SLOT1_LD 151936
// Qwen3.8-27B: V (the tokenizer's count) is not settled; its config has 248,320 rows. Set V to fill the slot.
#define TS_SAMPLER_SLOT2_V 0
#define TS_SAMPLER_SLOT2_LD 248320
