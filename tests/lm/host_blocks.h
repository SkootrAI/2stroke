// The launchers of blocks/sampler/sampler.h and blocks/step_end.h on the host backend: the same argument checks, the work
// queued as one "kernel" that runs the CPU reference. For tests of the adapters (lm/block_sampler.h, lm/block_ops.h)
// without a device; the real kernels have their own tests.
#pragma once

#include <cstdint>

#include "blocks/sampler/sampler.h"

namespace ts {
namespace test_lm {

struct HostBlocksLog {
  int samples = 0, resets = 0, marks = 0;  // launcher calls (captures included)
  blocks::sampler::SamplerArgs last;
};
HostBlocksLog& host_blocks_log();

}  // namespace test_lm
}  // namespace ts
