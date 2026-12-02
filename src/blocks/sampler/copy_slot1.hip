// The compiled copy of slot 1 (copies.h).
#include "blocks/sampler/copies.h"
#if TS_SAMPLER_SLOT1_V
#define TS_SAMPLER_FIXED_V TS_SAMPLER_SLOT1_V
#define TS_SAMPLER_FIXED_LD TS_SAMPLER_SLOT1_LD
#define TS_SAMPLER_FIXED_NS slot1
#include "blocks/sampler/sampler.hip"
#endif
