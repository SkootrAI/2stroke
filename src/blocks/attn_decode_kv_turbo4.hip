#define TS_ATTN_KV KvDevTurbo4
#define TS_ATTN_KV_NS kv_turbo4
#if defined(TWOSTROKE_HAVE_HIP)
#define TS_ATTN_PREFETCH
#include "blocks/fp8.h"
#endif
#include "blocks/attn_decode.hip"
