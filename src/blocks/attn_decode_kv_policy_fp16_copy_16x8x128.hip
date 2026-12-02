// The decode attention of one KV format (attn_decode_kv_policy_fp16.hip) compiled for exactly 16 query heads and 8 KV heads of 128.
#define TS_ATTN_KV KvDevFp16
#define TS_ATTN_FIXED_HQ 16
#define TS_ATTN_FIXED_HKV 8
#define TS_ATTN_FIXED_D 128
#define TS_ATTN_FIXED_NS kv_policy_fp16::copy_16x8x128
#include "blocks/attn_decode.hip"
