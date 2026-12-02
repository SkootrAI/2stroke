// The prefill attention with int8 keys, divided by pair scales, and int8 values.
#define TS_ATTN_KV KvDevInt8Pair
#define TS_ATTN_KV_NS kv_int8_pair
#include "blocks/attn_prefill.hip"
