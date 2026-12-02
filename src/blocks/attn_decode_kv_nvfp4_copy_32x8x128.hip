#define TS_ATTN_KV KvDevNvfp4
#define TS_ATTN_FIXED_HQ 32
#define TS_ATTN_FIXED_HKV 8
#define TS_ATTN_FIXED_D 128
#define TS_ATTN_FIXED_NS kv_nvfp4::copy_32x8x128
#include "blocks/attn_decode.hip"
