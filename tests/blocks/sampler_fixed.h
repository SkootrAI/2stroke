// The builds of the sampler for exact shapes (sampler_fixed_*.hip): stride 200064 / 151936 / 248320, the only ban id
// V - 50.
#pragma once

#include "blocks/sampler/sampler.h"

namespace ts {
namespace blocks {
namespace sampler {
namespace fixed_200058 {
Status sample(backend::Stream& stream, const SamplerArgs& args);
}
namespace fixed_151669 {
Status sample(backend::Stream& stream, const SamplerArgs& args);
}
namespace fixed_248320 {
Status sample(backend::Stream& stream, const SamplerArgs& args);
}
namespace trial_248320 {  // no fixed ban id
Status sample(backend::Stream& stream, const SamplerArgs& args);
}
}  // namespace sampler
}  // namespace blocks
}  // namespace ts
