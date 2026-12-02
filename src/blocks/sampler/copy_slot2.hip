// The compiled copy of slot 2 (copies.h).
#include "blocks/sampler/copies.h"
#if TS_SAMPLER_SLOT2_V
#define TS_SAMPLER_FIXED_V TS_SAMPLER_SLOT2_V
#define TS_SAMPLER_FIXED_LD TS_SAMPLER_SLOT2_LD
#define TS_SAMPLER_FIXED_NS slot2
#include "blocks/sampler/sampler.hip"
#endif
