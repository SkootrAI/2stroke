// The kernel source is kernels/dense/gemv_device.h with one added line (src/blocks/linear.cmake generates the header): the
// output policy may overwrite the size parameters with constants.
#include <atomic>
#include <climits>
#include <string>

#include "blocks/decode_copies.h"
#include "blocks/decode_split.h"
#include "gemv_device_fixed.h"

namespace ts {
namespace blocks {
namespace {

using namespace kernels::dense;
using namespace kernels::dense::gemv_detail;

constexpr int kRowBatch = 4;

// RES: with a BF16 residual add; without, none.
template <int N, int K, bool RES>
struct CopyShape : StdOut {
  static TS_DEVICE void fix(GemvParams& p) {
    p.n = N;
    p.k = K;
    p.gshift = 30;
    p.ngroups = 1;
    p.seg1 = INT_MAX;
    p.seg2 = INT_MAX;
    p.ldx = K;
    p.y_type = DType::kBF16;
    p.ldy = N;
    p.ep.alpha = 1.0f;
    p.ep.softcap = 0.0f;
    p.ep.act = Activation::kNone;
    p.ep.glu = GluKind::kNone;
    p.ep.mul = nullptr;
    if (!RES) p.ep.residual = nullptr;
    p.ep.ld_aux = N;
    p.lpr_shift = 4;
    p.ks_shift = 0;
    p.glu = 0;
  }
  static bool fits(const GemvArgs& a) {
    return a.w.type == WeightType::kBF16 && a.x_type == DType::kBF16 && a.y_type == DType::kBF16 && a.w.n == N && a.w.k == K && a.ldx == K &&
           a.ldy == N && a.ep.glu == GluKind::kNone && (a.ep.residual != nullptr) == RES && !a.ep.mul && (!RES || a.ep.ld_aux == N) && a.ep.alpha == 1.0f &&
           a.ep.softcap == 0.0f && a.ep.act == Activation::kNone && !a.x_seg[0] && !a.x_seg[1] && a.batch >= 1 && a.batch <= kRowBatch;
  }
};
using AttnOut = CopyShape<4096, 4096, true>;
using Qkv = CopyShape<6144, 4096, false>;

template <class Shape>
Status run(backend::Stream& s, const GemvArgs& a, const GemvConfig& cfg) {
  ScalarPlan pl;
  TS_RETURN_IF_ERROR(plan_scalar(a, cfg, &pl));
  if (pl.p.lpr_shift == 4 && pl.p.ks_shift == 0) {  // the split compiled here
    switch (pl.bt) {
      case 1: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 1, Shape>(s, pl.p, {}, pl.blocks);
      case 2: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 2, Shape>(s, pl.p, {}, pl.blocks);
      case 3: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 3, Shape>(s, pl.p, {}, pl.blocks);
      case 4: return launch_scalar_typed<WeightType::kBF16, DType::kBF16, 4, Shape>(s, pl.p, {}, pl.blocks);
    }
  }
  return gemv(s, a, cfg);
}

// The architecture of the current device, asked once a device: those the blocks treat apart.
constexpr const char* kArchs[] = {"gfx1151", "gfx1201", "gfx1200", "gfx1100", "gfx1101", "gfx1150"};
const char* current_arch() {
#if defined(TS_DEVICE_CUDA)
  constexpr int kMost = 16;
  static std::atomic<int> known[kMost];  // 0 not asked, 1 other, 2 sm_100, 3 sm_110, 4 sm_120+
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMost) return "";
  int v = known[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      if (major >= 12) v = 4;
      else if (major == 11) v = 3;
      else if (major == 10) v = 2;
      else v = 1;
    } else {
      v = 1;
    }
    known[dev].store(v, std::memory_order_relaxed);
  }
  if (v == 4) return "sm_120";
  if (v == 3) return "sm_110";
  if (v == 2) return "sm_100";
  return "";
#else
  constexpr int kMost = 16;
  static std::atomic<int> known[kMost];  // 0 not asked, 1 another, 2 + i kArchs[i]
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMost) return "";
  int v = known[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) return "";
    const std::string name = std::string(p.gcnArchName).substr(0, std::string(p.gcnArchName).find(':'));
    v = 1;
    constexpr int kNumArchs = static_cast<int>(sizeof(kArchs) / sizeof(kArchs[0]));
    for (int i = 0; i < kNumArchs; ++i)
      if (name == kArchs[i]) v = 2 + i;
    known[dev].store(v, std::memory_order_relaxed);
  }
  return v >= 2 ? kArchs[v - 2] : "";
#endif
}

}  // namespace

const char* device_arch(backend::Stream& s) { return s.make_current().is_ok() ? current_arch() : ""; }  // if not, the launch says why

GemvConfig decode_config(backend::Stream& s, const GemvArgs& a) { return decode_split(device_arch(s), a); }

bool has_decode_copy(const GemvArgs& a) { return AttnOut::fits(a) || Qkv::fits(a); }

Status decode(backend::Stream& s, const GemvArgs& a) {
  const GemvConfig cfg = decode_config(s, a);
  if (cfg.ksplit) return decode_split_copy(s, a, cfg);
  if (AttnOut::fits(a)) return run<AttnOut>(s, a, cfg);
  if (Qkv::fits(a)) return run<Qkv>(s, a, cfg);
  return gemv(s, a, cfg);
}

}  // namespace blocks
}  // namespace ts
