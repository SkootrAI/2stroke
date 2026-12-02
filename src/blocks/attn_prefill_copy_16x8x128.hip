// The prefill attention compiled for exactly 16 query heads and 8 KV heads of 128: attn_prefill() picks it when everything that
// is constant here is what the step has (attn_prefill_copy()).
#define TS_PREFILL_FIXED_HQ 16
#define TS_PREFILL_FIXED_HKV 8
#define TS_PREFILL_FIXED_D 128
#define TS_PREFILL_FIXED_NS prefill_copy_16x8x128
#include "blocks/attn_prefill.hip"
