#include "blocks/sampler/copies.h"

#include "blocks/sampler/sampler.h"

namespace ts {
namespace blocks {
namespace sampler {

#if TS_SAMPLER_SLOT1_V
namespace slot1 {
Status sample(backend::Stream& stream, const SamplerArgs& args);
}
#endif
#if TS_SAMPLER_SLOT2_V
namespace slot2 {
Status sample(backend::Stream& stream, const SamplerArgs& args);
}
#endif

Build select(int vocab, int logits_ld) {
#if TS_SAMPLER_SLOT1_V
  if (vocab == TS_SAMPLER_SLOT1_V && logits_ld == TS_SAMPLER_SLOT1_LD) return {"compiled, slot 1", slot1::sample};
#endif
#if TS_SAMPLER_SLOT2_V
  if (vocab == TS_SAMPLER_SLOT2_V && logits_ld == TS_SAMPLER_SLOT2_LD) return {"compiled, slot 2", slot2::sample};
#endif
  (void)vocab;
  (void)logits_ld;
  return {"generic", sample};
}

}  // namespace sampler
}  // namespace blocks
}  // namespace ts
