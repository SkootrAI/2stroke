// The decode attention compiled for exactly 16 query heads and 8 KV heads of 128: attn_decode() picks it when everything
// that is constant here is what the step has (attn_copy()).
#define TS_ATTN_FIXED_HQ 16
#define TS_ATTN_FIXED_HKV 8
#define TS_ATTN_FIXED_D 128
#define TS_ATTN_FIXED_NS copy_16x8x128
#include "blocks/attn_decode.hip"
