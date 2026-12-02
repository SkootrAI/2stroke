// The decode attention compiled for one exact shape (test_attn_fixed_*.hip). Same interface.
#pragma once

#include "blocks/attn_decode.h"

namespace ts {
namespace blocks {
#define TS_ATTN_FIXED(ns)                                                                         \
  namespace ns {                                                                                  \
  Status attn_decode(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnArgs&);    \
  }
TS_ATTN_FIXED(fixed_32x8x128)
TS_ATTN_FIXED(fixed_16x8x128)
TS_ATTN_FIXED(four_chains)
#undef TS_ATTN_FIXED
}  // namespace blocks
}  // namespace ts
