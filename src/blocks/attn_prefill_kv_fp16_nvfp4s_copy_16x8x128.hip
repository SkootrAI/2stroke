// The prefill attention of one KV format (attn_prefill_kv_fp16_nvfp4s.hip) compiled for exactly 16 query heads and 8 KV heads of 128.
#define TS_ATTN_KV KvDevFp16Nvfp4s
#define TS_PREFILL_FIXED_HQ 16
#define TS_PREFILL_FIXED_HKV 8
#define TS_PREFILL_FIXED_D 128
#define TS_PREFILL_FIXED_NS kv_fp16_nvfp4s::prefill_copy_16x8x128
#include "blocks/attn_prefill.hip"
