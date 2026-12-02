#define TS_ATTN_KV KvDevNvfp4
#define TS_PREFILL_FIXED_HQ 32
#define TS_PREFILL_FIXED_HKV 8
#define TS_PREFILL_FIXED_D 128
#define TS_PREFILL_FIXED_NS kv_nvfp4::prefill_copy_32x8x128
#include "blocks/attn_prefill.hip"
