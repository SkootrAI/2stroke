#include "kernels/dense/dense_format.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>

#include "core/thread_pool.h"

namespace ts {
namespace kernels {
namespace dense {

size_t dtype_size(DType t) { return t == DType::kF32 ? 4 : 2; }

const char* dtype_name(DType t) {
  switch (t) {
    case DType::kF32: return "f32";
    case DType::kF16: return "f16";
    case DType::kBF16: return "bf16";
  }
  return "?";
}

const char* weight_type_name(WeightType t) {
  switch (t) {
    case WeightType::kQ8: return "q8";
    case WeightType::kBF16: return "bf16";
    case WeightType::kF32: return "f32";
    case WeightType::kNvfp4: return "nvfp4";
    case WeightType::kQ6: return "Q6";
  }
  return "?";
}

// ---- conversions ------------------------------------------------------------------------------------

uint16_t float_to_half_bits(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t ax = x & 0x7fffffffu;
  if (ax >= 0x7f800000u) return static_cast<uint16_t>(sign | (ax > 0x7f800000u ? 0x7e00u : 0x7c00u));
  if (ax >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);  // >= 65536: infinity
  if (ax < 0x38800000u) {
    // Below the smallest normal half (2^-14): a subnormal half is an integer multiple of 2^-24.
    // Scaling by 2^24 is exact in float; nearbyint rounds to nearest even.
    float a;
    std::memcpy(&a, &ax, 4);
    return static_cast<uint16_t>(sign | static_cast<uint32_t>(std::nearbyint(a * 16777216.0f)));
  }
  const uint32_t exp = (ax >> 23) - 127 + 15;
  const uint32_t mant = ax & 0x7fffffu;
  uint32_t h = (exp << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // a carry correctly bumps the exponent
  return static_cast<uint16_t>(sign | h);
}

float half_bits_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  uint32_t x;
  if (exp == 0x1f) {
    x = sign | 0x7f800000u | (mant << 13);
  } else if (exp == 0) {
    const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);  // mant * 2^-24, exact
    std::memcpy(&x, &v, 4);
    x |= sign;
  } else {
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

uint16_t float_to_bf16_bits(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  if ((x & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((x >> 16) | 0x40u);  // quiet NaN
  x += 0x7fffu + ((x >> 16) & 1u);
  return static_cast<uint16_t>(x >> 16);
}

float bf16_bits_to_float(uint16_t b) {
  const uint32_t x = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

float round_to(DType t, float f) {
  switch (t) {
    case DType::kF32: return f;
    case DType::kF16: return half_bits_to_float(float_to_half_bits(f));
    case DType::kBF16: return bf16_bits_to_float(float_to_bf16_bits(f));
  }
  return f;
}

void store_as(DType t, void* base, size_t i, float v) {
  switch (t) {
    case DType::kF32: static_cast<float*>(base)[i] = v; break;
    case DType::kF16: static_cast<uint16_t*>(base)[i] = float_to_half_bits(v); break;
    case DType::kBF16: static_cast<uint16_t*>(base)[i] = float_to_bf16_bits(v); break;
  }
}

float load_as(DType t, const void* base, size_t i) {
  switch (t) {
    case DType::kF32: return static_cast<const float*>(base)[i];
    case DType::kF16: return half_bits_to_float(static_cast<const uint16_t*>(base)[i]);
    case DType::kBF16: return bf16_bits_to_float(static_cast<const uint16_t*>(base)[i]);
  }
  return 0.0f;
}

// ---- quantizer --------------------------------------------------------------------------------------

std::vector<float> HostQ8Weights::dequantize() const {
  std::vector<float> out(static_cast<size_t>(n) * k);
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < k; ++c) out[static_cast<size_t>(r) * k + c] = dequant(r, c);
  return out;
}

Status check_q8_shape(int n, int k, int group) {
  if (n <= 0 || k <= 0) return invalid_argument("dense weight shape %d x %d: sizes must be positive", n, k);
  if (k % 16 != 0) return invalid_argument("dense weight K = %d must be a multiple of 16", k);
  if (group != 0 && (group < 16 || (group & (group - 1)) != 0))
    return invalid_argument("group size %d must be 0 (per row) or a power of two >= 16", group);
  return Status::ok();
}

namespace {

// Quantizes one group with a given scale into [-qmax, qmax]; returns the squared error. q may be null.
double quantize_group(const float* w, int len, float scale, int8_t* q, int qmax = 127) {
  double sse = 0.0;
  float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
  // A subnormal scale (group max below ~1e-36) overflows 1 / scale to infinity, and 0 * inf would
  // turn zero weights into NaN (clamped to -qmax). Divide instead in that case.
  const bool divide = std::isinf(inv);
  if (divide) inv = 0.0f;
  const float qmax_f = static_cast<float>(qmax);
  for (int i = 0; i < len; ++i) {
    const float v = std::nearbyint(divide ? w[i] / scale : w[i] * inv);
    const float qc = std::min(qmax_f, std::max(-qmax_f, v));
    if (q) q[i] = static_cast<int8_t>(qc);
    const double e = static_cast<double>(w[i]) - static_cast<double>(qc) * scale;
    sse += e * e;
  }
  return sse;
}

// Squared error of a fixed q with a given scale.
double group_sse(const float* w, const int8_t* q, int len, float scale) {
  double sse = 0.0;
  for (int i = 0; i < len; ++i) {
    const double e = static_cast<double>(w[i]) - static_cast<double>(q[i]) * scale;
    sse += e * e;
  }
  return sse;
}

float choose_scale(const float* w, int len, QuantMethod method, int8_t* scratch, int qmax = 127) {
  float amax = 0.0f;
  for (int i = 0; i < len; ++i) amax = std::max(amax, std::fabs(w[i]));
  if (amax == 0.0f) return 0.0f;
  const float qmax_f = static_cast<float>(qmax);
  float best = amax / qmax_f;
  if (method == QuantMethod::kAbsMax) return best;

  double best_sse = quantize_group(w, len, best, nullptr, qmax);
  constexpr int kSteps = 50;  // clip ratios 1.00, 0.99, ..., 0.51
  for (int s = 1; s < kSteps; ++s) {
    const float c = 1.0f - 0.01f * static_cast<float>(s);
    const float scale = c * amax / qmax_f;
    const double sse = quantize_group(w, len, scale, nullptr, qmax);
    if (sse < best_sse) {
      best_sse = sse;
      best = scale;
    }
  }
  // Least-squares refinement for the chosen q: argmin_s |w - s q|^2 = <w,q> / <q,q>.
  quantize_group(w, len, best, scratch, qmax);
  double wq = 0.0, qq = 0.0;
  for (int i = 0; i < len; ++i) {
    wq += static_cast<double>(w[i]) * scratch[i];
    qq += static_cast<double>(scratch[i]) * scratch[i];
  }
  if (qq > 0.0) {
    const float ls = static_cast<float>(wq / qq);
    // Keep it only if it is better both for the fixed q and after re-rounding with it.
    if (ls > 0.0f && group_sse(w, scratch, len, ls) < best_sse &&
        quantize_group(w, len, ls, nullptr, qmax) < best_sse)
      best = ls;
  }
  return best;
}

Result<HostQ8Weights> quantize_impl(int n, int k, int group, QuantMethod method, int threads,
                                    const std::function<void(int row, float* out)>& load_row) {
  TS_RETURN_IF_ERROR(check_q8_shape(n, k, group));
  HostQ8Weights out;
  out.n = n;
  out.k = k;
  out.group = group;
  out.q.resize(static_cast<size_t>(n) * k);
  out.scales.resize(static_cast<size_t>(n) * out.groups());
  const int g = effective_group(k, group);
  const int ng = out.groups();
  // Non-finite weights (a corrupt or hostile checkpoint) have no int8 encoding: NaN would be
  // clamped to -127 and an infinity would make its group's scale infinite. Reject them.
  std::atomic<long long> bad_row{-1};
  ThreadPool pool(threads > 0 ? static_cast<size_t>(threads) : 0);
  const size_t grain = std::max<size_t>(1, static_cast<size_t>(n) / (pool.size() * 8 + 1));
  pool.parallel_for(
      0, static_cast<size_t>(n),
      [&](size_t row) {
        std::vector<float> w(k);
        std::vector<int8_t> scratch(g);
        load_row(static_cast<int>(row), w.data());
        for (int i = 0; i < k; ++i) {
          if (!std::isfinite(w[i])) {
            bad_row.store(static_cast<long long>(row), std::memory_order_relaxed);
            return;
          }
        }
        for (int gi = 0; gi < ng; ++gi) {
          const int begin = gi * g;
          const int len = std::min(g, k - begin);
          const float s = choose_scale(w.data() + begin, len, method, scratch.data());
          out.scales[row * ng + gi] = s;
          quantize_group(w.data() + begin, len, s, out.q.data() + row * k + begin);
        }
      },
      grain);
  if (bad_row.load() >= 0)
    return invalid_argument("quantize_q8: non-finite weight in row %lld", bad_row.load());
  return out;
}

}  // namespace

Result<HostQ8Weights> quantize_q8(const float* w, int n, int k, int group, QuantMethod method, int threads) {
  return quantize_impl(n, k, group, method, threads, [&](int row, float* out) {
    std::memcpy(out, w + static_cast<size_t>(row) * k, sizeof(float) * k);
  });
}

Result<HostQ8Weights> quantize_q8_bf16(const uint16_t* w, int n, int k, int group, QuantMethod method,
                                       int threads) {
  return quantize_impl(n, k, group, method, threads, [&](int row, float* out) {
    const uint16_t* src = w + static_cast<size_t>(row) * k;
    for (int i = 0; i < k; ++i) out[i] = bf16_bits_to_float(src[i]);
  });
}

QuantError quant_error(const float* w, const HostQ8Weights& qw) {
  QuantError e;
  double se = 0.0, sw = 0.0;
  for (int r = 0; r < qw.n; ++r) {
    for (int c = 0; c < qw.k; ++c) {
      const double v = w[static_cast<size_t>(r) * qw.k + c];
      const double d = v - static_cast<double>(qw.dequant(r, c));
      se += d * d;
      sw += v * v;
      e.max_abs = std::max(e.max_abs, std::fabs(d));
    }
  }
  e.rel_rms = sw > 0.0 ? std::sqrt(se / sw) : 0.0;
  return e;
}

// ---- Q6_g128 format and quantizer -------------------------------------------------------------------

void pack_q6_g128(const int8_t* q, uint8_t* dst) {
  uint8_t u[kQ6Group];
  for (int i = 0; i < kQ6Group; ++i) {
    const int qi = std::max(-31, std::min(31, static_cast<int>(q[i])));
    u[i] = static_cast<uint8_t>(qi + 32);
  }
  uint8_t* ql = dst;
  uint8_t* qh = dst + 64;
  for (int j = 0; j < 64; ++j) {
    ql[j] = static_cast<uint8_t>((u[2 * j] & 0xFu) | ((u[2 * j + 1] & 0xFu) << 4));
  }
  for (int j = 0; j < 32; ++j) {
    qh[j] = static_cast<uint8_t>(((u[4 * j] >> 4) & 3u) | (((u[4 * j + 1] >> 4) & 3u) << 2) |
                                 (((u[4 * j + 2] >> 4) & 3u) << 4) | (((u[4 * j + 3] >> 4) & 3u) << 6));
  }
}

void unpack_q6_g128(const uint8_t* src, int8_t* q) {
  const uint8_t* ql = src;
  const uint8_t* qh = src + 64;
  for (int i = 0; i < kQ6Group; ++i) {
    const uint32_t lo = (ql[i >> 1] >> ((i & 1) * 4)) & 0xFu;
    const uint32_t hi = (qh[i >> 2] >> ((i & 3) * 2)) & 0x3u;
    const uint32_t u = lo | (hi << 4);
    q[i] = static_cast<int8_t>(static_cast<int>(u) - 32);
  }
}

void dequantize_q6_g128(const uint8_t* src, float scale, float* dst) {
  const uint8_t* ql = src;
  const uint8_t* qh = src + 64;
  for (int i = 0; i < kQ6Group; ++i) {
    const uint32_t lo = (ql[i >> 1] >> ((i & 1) * 4)) & 0xFu;
    const uint32_t hi = (qh[i >> 2] >> ((i & 3) * 2)) & 0x3u;
    const uint32_t u = lo | (hi << 4);
    dst[i] = static_cast<float>(static_cast<int>(u) - 32) * scale;
  }
}

int8_t HostQ6Weights::q_at(int row, int col) const {
  const int g = col / kQ6Group;
  const int i = col - g * kQ6Group;
  const uint8_t* blk = data.data() + (static_cast<size_t>(row) * groups() + g) * kQ6BytesPerGroup;
  const uint32_t lo = (blk[i >> 1] >> ((i & 1) * 4)) & 0xFu;
  const uint32_t hi = (blk[64 + (i >> 2)] >> ((i & 3) * 2)) & 0x3u;
  return static_cast<int8_t>(static_cast<int>(lo | (hi << 4)) - 32);
}

std::vector<float> HostQ6Weights::dequantize() const {
  std::vector<float> out(static_cast<size_t>(n) * k);
  const int ng = groups();
  for (int r = 0; r < n; ++r) {
    for (int g = 0; g < ng; ++g) {
      const uint8_t* blk = data.data() + (static_cast<size_t>(r) * ng + g) * kQ6BytesPerGroup;
      const float sc = scales[static_cast<size_t>(r) * ng + g];
      dequantize_q6_g128(blk, sc, out.data() + static_cast<size_t>(r) * k + static_cast<size_t>(g) * kQ6Group);
    }
  }
  return out;
}

Status check_q6_shape(int n, int k, int group) {
  if (n <= 0 || k <= 0) return invalid_argument("dense q6 weight shape %d x %d: sizes must be positive", n, k);
  if (k % kQ6Group != 0) return invalid_argument("dense q6 weight K = %d must be a multiple of %d", k, kQ6Group);
  if (group != kQ6Group) return invalid_argument("dense q6 group size %d must be %d", group, kQ6Group);
  return Status::ok();
}

namespace {

Result<HostQ6Weights> quantize_q6_impl(int n, int k, QuantMethod method, int threads,
                                       const std::function<void(int row, float* out)>& load_row) {
  TS_RETURN_IF_ERROR(check_q6_shape(n, k, kQ6Group));
  HostQ6Weights out;
  out.n = n;
  out.k = k;
  out.group = kQ6Group;
  const int ng = out.groups();
  out.data.resize(static_cast<size_t>(n) * ng * kQ6BytesPerGroup);
  out.scales.resize(static_cast<size_t>(n) * ng);

  std::atomic<long long> bad_row{-1};
  ThreadPool pool(threads > 0 ? static_cast<size_t>(threads) : 0);
  const size_t grain = std::max<size_t>(1, static_cast<size_t>(n) / (pool.size() * 8 + 1));
  pool.parallel_for(
      0, static_cast<size_t>(n),
      [&](size_t row) {
        std::vector<float> w(k);
        int8_t scratch[kQ6Group];
        int8_t qgrp[kQ6Group];
        load_row(static_cast<int>(row), w.data());
        for (int i = 0; i < k; ++i) {
          if (!std::isfinite(w[i])) {
            bad_row.store(static_cast<long long>(row), std::memory_order_relaxed);
            return;
          }
        }
        for (int gi = 0; gi < ng; ++gi) {
          const int begin = gi * kQ6Group;
          const float s = choose_scale(w.data() + begin, kQ6Group, method, scratch, 31);
          out.scales[row * ng + gi] = s;
          quantize_group(w.data() + begin, kQ6Group, s, qgrp, 31);
          pack_q6_g128(qgrp, out.data.data() + (row * ng + gi) * kQ6BytesPerGroup);
        }
      },
      grain);
  if (bad_row.load() >= 0)
    return invalid_argument("quantize_q6: non-finite weight in row %lld", bad_row.load());
  return out;
}

}  // namespace

Result<HostQ6Weights> quantize_q6(const float* w, int n, int k, QuantMethod method, int threads) {
  return quantize_q6_impl(n, k, method, threads, [&](int row, float* out) {
    std::memcpy(out, w + static_cast<size_t>(row) * k, sizeof(float) * k);
  });
}

Result<HostQ6Weights> quantize_q6_bf16(const uint16_t* w, int n, int k, QuantMethod method, int threads) {
  return quantize_q6_impl(n, k, method, threads, [&](int row, float* out) {
    const uint16_t* src = w + static_cast<size_t>(row) * k;
    for (int i = 0; i < k; ++i) out[i] = bf16_bits_to_float(src[i]);
  });
}

QuantError quant_error(const float* w, const HostQ6Weights& qw) {
  QuantError e;
  double se = 0.0, sw = 0.0;
  const std::vector<float> dq = qw.dequantize();
  const size_t total = static_cast<size_t>(qw.n) * qw.k;
  for (size_t i = 0; i < total; ++i) {
    const double v = w[i];
    const double d = v - static_cast<double>(dq[i]);
    se += d * d;
    sw += v * v;
    e.max_abs = std::max(e.max_abs, std::fabs(d));
  }
  e.rel_rms = sw > 0.0 ? std::sqrt(se / sw) : 0.0;
  return e;
}

// ---- references -------------------------------------------------------------------------------------

namespace {
double softcap(double v, double c) { return c * std::tanh(v / c); }
double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
}  // namespace

double ref_epilogue(const Epilogue& ep, double acc, double acc_up, double mul, double residual) {
  double y;
  if (ep.glu != GluKind::kNone) {
    const double g = ep.alpha * acc;
    const double u = ep.alpha * acc_up;
    if (ep.glu == GluKind::kSilu)
      y = g * sigmoid(g) * u;
    else
      y = softcap(g, ep.gate_cap) * sigmoid(g) * softcap(u, ep.up_cap);
  } else {
    y = ep.alpha * acc;
    if (ep.softcap > 0.0f) y = softcap(y, ep.softcap);
    if (ep.act == Activation::kSigmoid) y = sigmoid(y);
    if (ep.act == Activation::kSilu) y = y * sigmoid(y);
  }
  if (ep.mul) y *= mul;
  if (ep.residual) y += residual;
  return y;
}

void ref_dense(const float* w, const float* w_up, int n, int k, const float* x, int ldx, int batch,
               const Epilogue& ep, DType y_type, void* y, int ldy, std::vector<double>* abs_sum) {
  if (abs_sum) abs_sum->assign(static_cast<size_t>(batch) * n, 0.0);
  const bool glu = ep.glu != GluKind::kNone;
  for (int b = 0; b < batch; ++b) {
    const float* xb = x + static_cast<size_t>(b) * ldx;
    for (int r = 0; r < n; ++r) {
      double acc = 0.0, acc_up = 0.0, asum = 0.0;
      const float* wr = w + static_cast<size_t>(r) * k;
      for (int i = 0; i < k; ++i) {
        const double p = static_cast<double>(wr[i]) * xb[i];
        acc += p;
        asum += std::fabs(p);
      }
      if (glu) {
        const float* ur = w_up + static_cast<size_t>(r) * k;
        for (int i = 0; i < k; ++i) {
          const double p = static_cast<double>(ur[i]) * xb[i];
          acc_up += p;
          asum += std::fabs(p);
        }
      }
      const size_t aux = static_cast<size_t>(b) * ep.ld_aux + r;
      const double mul = ep.mul ? load_as(y_type, ep.mul, aux) : 1.0;
      const double res = ep.residual ? load_as(y_type, ep.residual, aux) : 0.0;
      const double v = ref_epilogue(ep, acc, acc_up, mul, res);
      store_as(y_type, y, static_cast<size_t>(b) * ldy + r, static_cast<float>(v));
      if (abs_sum) (*abs_sum)[static_cast<size_t>(b) * n + r] = asum;
    }
  }
}

// ---- rng --------------------------------------------------------------------------------------------

uint64_t Rng::next_u64() {
  uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

double Rng::uniform() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }

double Rng::normal() {
  // Box-Muller; u1 in (0, 1].
  const double u1 = 1.0 - uniform();
  const double u2 = uniform();
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

double Rng::student_t(int nu) {
  double chi2 = 0.0;
  for (int i = 0; i < nu; ++i) {
    const double z = normal();
    chi2 += z * z;
  }
  return normal() / std::sqrt(chi2 / nu);
}

}  // namespace dense
}  // namespace kernels
}  // namespace ts
