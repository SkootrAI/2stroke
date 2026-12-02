// The NVFP4 decode kernel with run-time sizes, built for several numbers of waves a SIMD: what the engine's number is chosen from
// (src/blocks/nvfp4_device.h), for tests and the bench only.
#include "linear_fixed.h"
#include "blocks/decode_copies.h"
#include "blocks/nvfp4_device.h"

namespace ts {
namespace blocks_fixed {
namespace {
template <int W>
struct WavesShape : blocks::dev::RuntimeShape {};
template <bool TURNED>
struct TurnShape : blocks::dev::RuntimeShape {};
}  // namespace
}  // namespace blocks_fixed
namespace blocks {
namespace nvfp4_detail {
template <int W>
struct LoopTune<blocks_fixed::WavesShape<W>> {
  static constexpr int waves(int) { return W; }
  static constexpr bool kTurned = nvfp4_turned();
  TS_DEVICE static void before_loop() {}
};
template <bool TURNED>
struct LoopTune<blocks_fixed::TurnShape<TURNED>> {
  static constexpr int waves(int b) { return nvfp4_waves(b); }
  static constexpr bool kTurned = TURNED;
  TS_DEVICE static void before_loop() {}
};
}  // namespace nvfp4_detail
}  // namespace blocks
namespace blocks_fixed {
namespace {

using namespace blocks;
using namespace nvfp4_detail;

template <class Shape>
Status run_shape(backend::Stream& s, const Nvfp4Args& a, int split) {
  GemvParams p;
  int blocks = 0;
  TS_RETURN_IF_ERROR(plan_gemv_on(s, a, &p, &blocks));
  if (split >= 0) {
    if (split > (a.glu ? 2 : 3) || (p.k / 64) >> split < 1) return invalid_argument("nvfp4: no K split by 2^%d", split);
    split_gemv(split, &p, &blocks);
  }
  switch (a.tokens) {
    case 1: return launch_gemv<1, Shape>(s, p, blocks);
    case 2: return launch_gemv<2, Shape>(s, p, blocks);
    default: return launch_gemv<4, Shape>(s, p, blocks);
  }
}
template <int W>
Status run(backend::Stream& s, const Nvfp4Args& a, int split) {
  return run_shape<WavesShape<W>>(s, a, split);
}

}  // namespace

bool nvfp4_engine_turned(backend::Stream& s) { return nvfp4_split(device_arch(s), 4096) >= 0; }  // both are on on the same device

Status nvfp4_gemv_cut(backend::Stream& s, const Nvfp4Args& a, bool turned, int split) {
  return turned ? run_shape<TurnShape<true>>(s, a, split) : run_shape<TurnShape<false>>(s, a, split);
}

Status nvfp4_gemv_waves(backend::Stream& s, const Nvfp4Args& a, int waves, int split) {
  switch (waves) {
    case 4: return run<4>(s, a, split);
    case 5: return run<5>(s, a, split);
    case 6: return run<6>(s, a, split);
    case 7: return run<7>(s, a, split);
    case 8: return run<8>(s, a, split);
    case 9: return run<9>(s, a, split);
    case 10: return run<10>(s, a, split);
    case 12: return run<12>(s, a, split);
  }
  return invalid_argument("nvfp4: no build for %d waves", waves);
}

}  // namespace blocks_fixed
}  // namespace ts
