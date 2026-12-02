// The prefill attention with FP16 through the KV policy (kv_kernel.h): tests only.
#define TS_ATTN_KV KvDevFp16
#define TS_ATTN_KV_NS kv_policy_fp16
#include "blocks/attn_prefill.hip"
