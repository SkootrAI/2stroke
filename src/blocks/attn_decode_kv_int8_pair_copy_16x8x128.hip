// The decode attention of one KV format (attn_decode_kv_int8_pair.hip) compiled for exactly 16 query heads and 8 KV heads of 128.
#define TS_ATTN_KV KvDevInt8Pair
#define TS_ATTN_FIXED_HQ 16
#define TS_ATTN_FIXED_HKV 8
#define TS_ATTN_FIXED_D 128
#define TS_ATTN_FIXED_NS kv_int8_pair::copy_16x8x128
#include "blocks/attn_decode.hip"
