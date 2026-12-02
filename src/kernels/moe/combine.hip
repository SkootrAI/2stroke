// Prefill combine (moe.h combine_prefill): y = bf16(sum_j g_j o_j) in ascending expert order, mlp_sconv
// over [conv history, chunk], residual, conv frames. One kernel.
//
// Workgroup = (64 consecutive tokens of one batch row) x (64 channels). It computes y of its tokens and
// of the 3 tokens before them into LDS (taking the history frames for positions before the chunk), then
// the conv and residual. The history frames are read only by the row's first workgroup, and that
// workgroup also writes the row's last 3 frames after its reads, so reads and writes of one frame never
// race between workgroups.
#include "backend/device_compat.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_device.h"

namespace ts {
namespace kernels {
namespace moe {
namespace {

constexpr int kThreads = 256;
constexpr int kTok = 64;
constexpr int kCh = 64;
constexpr int H = model::kHidden;
constexpr int K8 = model::kTopK;

struct CombineParams {
  int rows;
  const int32_t* row_seq;
  const int32_t* row_npast;
  const int32_t* row_ntok;
  const int32_t* row_tok0;
  const float* topk_weight;
  const uint16_t* expert_out;
  uint16_t* conv;
  int slot;
  const float* taps;
  const float* h;
  uint16_t* x_out;
  uint16_t* y;
};

TS_DEVICE float moe_y(const CombineParams& p, int t, int n) {
  float y = 0.0f;
#pragma unroll
  for (int j = 0; j < K8; ++j) {
    const float o = dev::bf16_to_float(p.expert_out[static_cast<size_t>(t * K8 + j) * H + n]);
    y = y + dev::mul_rn(p.topk_weight[t * K8 + j], o);
  }
  return dev::bf16_round(y);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) combine_kernel(CombineParams p) {
  TS_SHARED float ys[kTok + 3][kCh];
  TS_SHARED int sel[2];  // batch row, chunk index
  const int tid = static_cast<int>(ts_thread_x());
  if (tid == 0) {
    int idx = static_cast<int>(ts_block_x()), b = 0;
    sel[0] = -1;
    for (; b < p.rows; ++b) {
      const int nt = p.row_seq[b] >= 0 ? (p.row_ntok[b] + kTok - 1) / kTok : 0;
      if (idx < nt) break;
      idx -= nt;
    }
    if (b < p.rows) sel[0] = b, sel[1] = idx;
  }
  ts_barrier();
  const int b = sel[0];
  if (b < 0) return;
  const int ci = sel[1];
  const int seq = p.row_seq[b];
  const int npast = p.row_npast[b];
  const int T = p.row_ntok[b];
  const int tok0 = p.row_tok0[b];
  const int i0 = ci * kTok;
  const int ni = min(kTok, T - i0);
  const int c = tid % kCh;
  const int n = static_cast<int>(ts_block_y()) * kCh + c;
  const uint16_t* hist = p.conv + model::conv_index(seq, p.slot, 0, model::kConvOffMlp + n);
  for (int r = tid / kCh; r < ni + 3; r += kThreads / kCh) {
    const int i = i0 - 3 + r;  // chunk index of this LDS row
    float v = 0.0f;
    if (i >= 0) {
      v = moe_y(p, tok0 + i, n);
    } else if (npast + i >= 0) {
      v = dev::bf16_to_float(hist[static_cast<size_t>((npast + i) & (model::kConvFrames - 1)) * model::kConvWidth]);
    }
    ys[r][c] = v;
  }
  ts_barrier();
  const float4 tp = *reinterpret_cast<const float4*>(p.taps + static_cast<size_t>(n) * 4);
  for (int r = 3 + tid / kCh; r < ni + 3; r += kThreads / kCh) {
    const int t = tok0 + i0 + r - 3;
    const float yb = ys[r][c];
    float cv = dev::mul_rn(tp.w, ys[r - 3][c]);
    cv = cv + dev::mul_rn(tp.z, ys[r - 2][c]);
    cv = cv + dev::mul_rn(tp.y, ys[r - 1][c]);
    cv = cv + dev::mul_rn(tp.x, yb);
    const float d = dev::bf16_round((cv + yb) / model::kStaticConvDiv);
    const size_t at = static_cast<size_t>(t) * H + n;
    p.x_out[at] = static_cast<uint16_t>(dev::float_to_bf16(p.h[at] + d));
    if (p.y) p.y[at] = static_cast<uint16_t>(dev::float_to_bf16(yb));
  }
  // Frames: positions max(npast, npast + T - kConvFrames) .. npast + T - 1 (every position the frames hold,
  // so a speculative verify chunk can be rolled back), written by the row's first workgroup.
  if (ci == 0 && tid < kCh) {
    uint16_t* hw = p.conv + model::conv_index(seq, p.slot, 0, model::kConvOffMlp + n);
    for (int i = max(0, T - model::kConvFrames); i < T; ++i) {
      const float v = i < ni ? ys[i + 3][c] : moe_y(p, tok0 + i, n);
      hw[static_cast<size_t>((npast + i) & (model::kConvFrames - 1)) * model::kConvWidth] = static_cast<uint16_t>(dev::float_to_bf16(v));
    }
  }
}

}  // namespace

Status combine_prefill(backend::Stream& stream, const CombineArgs& a) {
  if (a.tokens <= 0 || a.rows <= 0 || !a.batch) return invalid_argument("combine_prefill: tokens, rows and batch are required");
  const model::StepBatch& sb = *a.batch;
  if (!sb.row_seq || !sb.row_npast || !sb.row_ntok || !sb.row_tok0) return invalid_argument("combine_prefill: batch arrays are null");
  if (!a.dispatch.topk_weight || !a.expert_out || !a.conv.data || !a.taps || !a.h || !a.x_out)
    return invalid_argument("combine_prefill: a pointer argument is null");
  if (a.slot < 0 || a.slot >= model::kSlots) return invalid_argument("combine_prefill: bad slot %d", a.slot);
  CombineParams p{a.rows, sb.row_seq, sb.row_npast, sb.row_ntok, sb.row_tok0, a.dispatch.topk_weight, a.expert_out,
                  a.conv.data, a.slot, a.taps, a.h, a.x_out, a.y};
  const dim3 grid((a.tokens + kTok - 1) / kTok + a.rows, H / kCh);
  return TS_LAUNCH(combine_kernel, grid, dim3(kThreads), 0, stream, p);
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
