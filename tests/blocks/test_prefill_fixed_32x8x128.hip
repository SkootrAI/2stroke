// The prefill attention compiled for exactly 32 query heads, 8 KV heads of 128 (what a build with constants costs). q and k
// norm, eps 1e-6, rows and blocks without padding. Only for the 2 % speed gate, never linked into the engine.
#define TS_PREFILL_FIXED_HQ 32
#define TS_PREFILL_FIXED_HKV 8
#define TS_PREFILL_FIXED_D 128
#define TS_PREFILL_FIXED_NS prefill_fixed_32x8x128
#include "blocks/attn_prefill.hip"
