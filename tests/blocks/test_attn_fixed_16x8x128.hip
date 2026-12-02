// The decode attention compiled for exactly 16 query heads, 8 KV heads of 128 (what a build with
// constants costs). q and k norm, eps 1e-6, rows and blocks without padding.
#define TS_ATTN_FIXED_HQ 16
#define TS_ATTN_FIXED_HKV 8
#define TS_ATTN_FIXED_D 128
#define TS_ATTN_FIXED_NS fixed_16x8x128
#include "blocks/attn_decode.hip"
