// The prefill attention with FP16 keys and NVFP4 values, the block scales chosen by least squares.
#define TS_ATTN_KV KvDevFp16Nvfp4s
#define TS_ATTN_KV_NS kv_fp16_nvfp4s
#include "blocks/attn_prefill.hip"
