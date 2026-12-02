// The prefill attention with FP16 keys and 4-bit values, a scale byte per 16.
#define TS_ATTN_KV KvDevFp16Int4s
#define TS_ATTN_KV_NS kv_fp16_int4s
#include "blocks/attn_prefill.hip"
