// T16 packing, element decoders and CPU references for the MoE kernels (moe_format.h).
#include "kernels/moe/moe_format.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels/dense/dense_format.h"

namespace ts {
namespace kernels {
namespace moe {

using dense::bf16_bits_to_float;
using dense::float_to_bf16_bits;
using dense::float_to_half_bits;
using dense::half_bits_to_float;

float bf16_round(float f) { return bf16_bits_to_float(float_to_bf16_bits(f)); }
float f16_round(float f) { return half_bits_to_float(float_to_half_bits(f)); }

double bf16_ulp(double v) {
  v = std::fabs(v);
  if (v < 0x1p-126) return 0x1p-133;
  int e = 0;
  std::frexp(v, &e);  // v = m * 2^e, m in [0.5, 1)
  return std::ldexp(1.0, e - 8);
}

float e2m1_to_float(uint8_t nibble) {
  static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = kMag[nibble & 7];
  return (nibble & 8) ? -m : m;
}

float e4m3_to_float(uint8_t v) {
  const int s = v >> 7;
  const int e = (v >> 3) & 15;
  const int m = v & 7;
  float r;
  if (e == 15 && m == 7) {
    r = NAN;
  } else if (e == 0) {
    r = std::ldexp(static_cast<float>(m), -9);
  } else {
    r = std::ldexp(1.0f + m / 8.0f, e - 7);
  }
  return s ? -r : r;
}

float ue8m0_to_float(uint8_t s) {
  if (s == 0xff) return NAN;
  return std::ldexp(1.0f, static_cast<int>(s) - 127);
}

float nvfp4_global_scale(float amax, float denom) { return bf16_round(amax) / bf16_round(denom); }

// ---- T16 ------------------------------------------------------------------------------------------------
namespace {

Status check_shape(ExpertFormat f, int rows, int cols) {
  if (rows <= 0 || rows % 16 != 0) return invalid_argument("T16: rows (%d) must be a positive multiple of 16", rows);
  const int rcb = model::expert_row_code_bytes(f, cols);
  const int rsb = model::expert_row_scale_bytes(f, cols);
  if (cols <= 0 || cols % model::expert_block(f) != 0 || rcb % 16 != 0 || rsb % 4 != 0)
    return invalid_argument("T16: cols (%d) gives %d code / %d scale bytes per row (need multiples of 16 / 4)", cols, rcb,
                            rsb);
  return Status::ok();
}

}  // namespace

Status pack_t16(ExpertFormat f, int rows, int cols, const RowMajorExpert& src, uint8_t* codes_t16, uint8_t* scales_t16) {
  Status st = check_shape(f, rows, cols);
  if (!st.is_ok()) return st;
  if (!src.codes || !src.scales || !codes_t16 || !scales_t16) return invalid_argument("pack_t16: null pointer");
  const int rcb = model::expert_row_code_bytes(f, cols);
  const int rsb = model::expert_row_scale_bytes(f, cols);
  for (int n = 0; n < rows; ++n) {
    for (int c = 0; c < rcb / 16; ++c)
      std::memcpy(codes_t16 + model::t16_code_offset(rcb, n, c), src.codes + static_cast<size_t>(n) * rcb + c * 16, 16);
    for (int w = 0; w < rsb / 4; ++w)
      std::memcpy(scales_t16 + model::t16_scale_offset(rsb, n, w), src.scales + static_cast<size_t>(n) * rsb + w * 4, 4);
  }
  return Status::ok();
}

Status unpack_t16(ExpertFormat f, int rows, int cols, const uint8_t* codes_t16, const uint8_t* scales_t16,
                  uint8_t* codes, uint8_t* scales) {
  Status st = check_shape(f, rows, cols);
  if (!st.is_ok()) return st;
  const int rcb = model::expert_row_code_bytes(f, cols);
  const int rsb = model::expert_row_scale_bytes(f, cols);
  for (int n = 0; n < rows; ++n) {
    for (int c = 0; c < rcb / 16; ++c)
      std::memcpy(codes + static_cast<size_t>(n) * rcb + c * 16, codes_t16 + model::t16_code_offset(rcb, n, c), 16);
    for (int w = 0; w < rsb / 4; ++w)
      std::memcpy(scales + static_cast<size_t>(n) * rsb + w * 4, scales_t16 + model::t16_scale_offset(rsb, n, w), 4);
  }
  return Status::ok();
}

// ---- weights ----------------------------------------------------------------------------------------------
namespace {

uint8_t code_at(const HostExpertMatrix& m, int n, int k) {
  const int rcb = model::expert_row_code_bytes(m.format, m.cols);
  if (m.format == ExpertFormat::kNvfp4) {
    const uint8_t b = m.codes[model::t16_code_offset(rcb, n, k / 32) + (k % 32) / 2];
    return (k & 1) ? (b >> 4) : (b & 15);
  }
  return m.codes[model::t16_code_offset(rcb, n, k / 16) + k % 16];
}

uint8_t scale_at(const HostExpertMatrix& m, int n, int k) {
  const int rsb = model::expert_row_scale_bytes(m.format, m.cols);
  const int blk = k / model::expert_block(m.format);
  return m.scales[model::t16_scale_offset(rsb, n, blk / 4) + blk % 4];
}

}  // namespace

double ref_weight(const HostExpertMatrix& m, int n, int k, RefMode mode) {
  const uint8_t c = code_at(m, n, k);
  const uint8_t s = scale_at(m, n, k);
  if (m.format == ExpertFormat::kNvfp4) {
    const float v = e2m1_to_float(c);
    const float blk = e4m3_to_float(s);
    if (mode == RefMode::kExact) {
      const float w = (v * blk) * m.gs;  // first product exact; one f32 rounding
      return bf16_round(w);
    }
    return static_cast<double>(v) * blk * m.gs;
  }
  // MXFP8: exact in f32 and bf16 in both modes.
  return static_cast<double>(e4m3_to_float(c)) * ue8m0_to_float(s);
}

void ref_weight_row(const HostExpertMatrix& m, int n, RefMode mode, double* out) {
  for (int k = 0; k < m.cols; ++k) out[k] = ref_weight(m, n, k, mode);
}

float ref_swiglu(float gate, float up) {
  const float g = gate, u = up;
  const float a = (model::kGateCap * std::tanh(g / model::kGateCap)) * (1.0f / (1.0f + std::exp(-g))) *
                  (model::kUpCap * std::tanh(u / model::kUpCap));
  return bf16_round(a);
}

void ref_expert(const HostExpertMatrix& w13, const HostExpertMatrix& w2, const float* x, RefMode mode, float* gate_up,
                float* act, float* o, double* abs_gu, double* abs_o, const float* act_in) {
  const int H = w13.cols;   // 2304
  const int R13 = w13.rows; // 2304 (stored order)
  const int I = w2.cols;    // 1152
  std::vector<double> xin(H), row(std::max(H, I));
  for (int k = 0; k < H; ++k) xin[k] = mode == RefMode::kKernel ? f16_round(x[k]) : x[k];
  std::vector<float> gu(R13), a(I);
  for (int n = 0; n < R13; ++n) {
    ref_weight_row(w13, n, mode, row.data());
    double s = 0.0, as = 0.0;
    for (int k = 0; k < H; ++k) {
      s += row[k] * xin[k];
      as += std::fabs(row[k] * xin[k]);
    }
    gu[n] = bf16_round(static_cast<float>(s));
    if (abs_gu) abs_gu[n] = as;
  }
  for (int i = 0; i < I; ++i) a[i] = ref_swiglu(gu[2 * i], gu[2 * i + 1]);
  if (gate_up) std::memcpy(gate_up, gu.data(), sizeof(float) * R13);
  if (act) std::memcpy(act, a.data(), sizeof(float) * I);
  if (!o && !abs_o) return;
  const float* ain = act_in ? act_in : a.data();
  std::vector<double> ad(I);
  // The decode kernels feed W2 with fp16(act * 2^8) (moe.h).
  for (int i = 0; i < I; ++i) ad[i] = mode == RefMode::kKernel ? f16_round(ain[i] * 256.0f) / 256.0 : ain[i];
  for (int n = 0; n < w2.rows; ++n) {
    ref_weight_row(w2, n, mode, row.data());
    double s = 0.0, as = 0.0;
    for (int k = 0; k < I; ++k) {
      s += row[k] * ad[k];
      as += std::fabs(row[k] * ad[k]);
    }
    if (o) o[n] = bf16_round(static_cast<float>(s));
    if (abs_o) abs_o[n] = as;
  }
}

// ---- router ---------------------------------------------------------------------------------------------------
RouteResult ref_route(const float* x, const uint16_t* router, const float* bias) {
  constexpr int E = model::kExperts, H = model::kHidden, K = model::kTopK;
  double s[E], key[E];
  int idx[E];
  for (int e = 0; e < E; ++e) {
    double d = 0.0;
    for (int c = 0; c < H; ++c) d += static_cast<double>(x[c]) * bf16_bits_to_float(router[static_cast<size_t>(e) * H + c]);
    const float lf = static_cast<float>(d);
    s[e] = 1.0f / (1.0f + std::exp(-lf));
    key[e] = static_cast<double>(static_cast<float>(s[e]) + bias[e]);
    idx[e] = e;
  }
  std::sort(idx, idx + E, [&](int a, int b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });
  RouteResult r;
  r.gap = key[idx[K - 1]] - key[idx[K]];
  std::sort(idx, idx + K);
  float sum = 0.0f;
  for (int j = 0; j < K; ++j) sum += static_cast<float>(s[idx[j]]);
  for (int j = 0; j < K; ++j) {
    r.expert[j] = idx[j];
    r.weight[j] = model::kRouteScale * (static_cast<float>(s[idx[j]]) / (sum + model::kRouteNormEps));
  }
  return r;
}

// ---- dispatch -------------------------------------------------------------------------------------------------
HostDispatch ref_dispatch(const int32_t* topk, const float* weights, int tokens, int tile_tokens) {
  constexpr int E = model::kExperts, K = model::kTopK;
  HostDispatch d;
  d.topk_expert.assign(topk, topk + static_cast<size_t>(tokens) * K);
  d.topk_weight.assign(weights, weights + static_cast<size_t>(tokens) * K);
  d.expert_count.assign(E, 0);
  d.expert_offset.assign(E + 1, 0);
  d.sorted_pair.assign(static_cast<size_t>(tokens) * K, -1);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < K; ++j)
      if (topk[t * K + j] >= 0) ++d.expert_count[topk[t * K + j]];
  for (int e = 0; e < E; ++e) d.expert_offset[e + 1] = d.expert_offset[e] + d.expert_count[e];
  std::vector<int> cursor(d.expert_offset.begin(), d.expert_offset.end() - 1);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < K; ++j) {
      const int e = topk[t * K + j];
      if (e >= 0) d.sorted_pair[cursor[e]++] = t * K + j;
    }
  for (int e = 0; e < E; ++e)
    for (int b = 0; b < d.expert_count[e]; b += tile_tokens) {
      d.tile_expert.push_back(e);
      d.tile_begin.push_back(d.expert_offset[e] + b);
      d.tile_len.push_back(std::min(tile_tokens, d.expert_count[e] - b));
    }
  d.num_tiles = static_cast<int>(d.tile_expert.size());
  return d;
}

// ---- combine ---------------------------------------------------------------------------------------------------
void ref_weighted_sum(const float* const* o, const float* g, int k, int n, float* y) {
  for (int c = 0; c < n; ++c) {
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) acc += g[j] * o[j][c];
    y[c] = bf16_round(acc);
  }
}

float ref_conv_residual(float y, const float hist[3], const float taps[4], float h, float* d_out) {
  // Reference order: w0 z[t-3] + w1 z[t-2] + w2 z[t-1] + w3 z[t], with taps in lag order (taps[lag] = w[3 - lag]).
  float c = taps[3] * hist[2];
  c += taps[2] * hist[1];
  c += taps[1] * hist[0];
  c += taps[0] * y;
  const float d = bf16_round((c + y) / model::kStaticConvDiv);
  if (d_out) *d_out = d;
  return bf16_round(h + d);
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
