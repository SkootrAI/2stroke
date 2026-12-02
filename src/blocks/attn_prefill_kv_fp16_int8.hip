// The prefill attention with FP16 keys and int8 values.
#define TS_ATTN_KV KvDevFp16Int8
#define TS_ATTN_KV_NS kv_fp16_int8
#include "blocks/attn_prefill.hip"
