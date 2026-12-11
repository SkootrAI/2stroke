// The 2stroke dense weight format, its CPU quantizer, and CPU float references for the dense
// kernels. Host-only code (no device headers), so it also builds and runs under the sanitizers.
//
// Format "Q8G": a dense weight W [N][K] (output rows x input elements) is stored as
//   q      int8   [N][K]           row-major, symmetric, values in [-127, 127] (never -128)
//   scales float32 [N][ceil(K/G)]  row-major, one scale per output row per group of G input elements
//   w[n][k] = q[n][k] * scales[n][k / G]
// G = group size along K; G = 0 means "per row" (one group of K elements). K must be a multiple of
// 16 (one 16-byte load = 16 weights), and G a power of two >= 16. The group that holds the last
// elements of a row may be shorter than G (when K % G != 0, e.g. K = 64 < G = 128).
//
// Format "Q6" (group=128): a dense weight W [N][K] (K % 128 == 0) is stored as packed 6-bit
// symmetric integers in [-31, 31], biased u[i] = q[i] + 32 in [1, 63], with 96 bytes per 128-weight
// group (ql[0..63] holding low 4-bit nibbles, qh[0..31] holding high 2-bit pairs) plus one FP32
// scale per group: w[n][g*128 + i] = float(int(u[i]) - 32) * scales[n * (K/128) + g].
//
// Small float weights that are kept unquantized (router, controllers) use the same row-major
// [N][K] layout as plain FP32 or BF16 with no scales.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/status.h"

namespace ts {
namespace kernels {
namespace dense {

// Default group size, chosen by measurement (see tools/bench_dense quant).
constexpr int kDefaultGroup = 128;
constexpr int kQ6Group = 128;
constexpr int kQ6BytesPerGroup = 96;

enum class WeightType : int {
  kQ8 = 0,    // int8 + FP32 group scales (the format above)
  kBF16 = 1,  // bfloat16, no scales
  kF32 = 2,   // float32, no scales
  kNvfp4 = 3, // T16 NVFP4 codes + E4M3 block scales + FP32 global scale (blocks/nvfp4.h)
  kQ6 = 4,    // packed 6-bit symmetric [-31, 31], group=128, FP32 group scales
};

// Element type of activations (x) and of outputs / auxiliary inputs (y, residual, mul).
enum class DType : int {
  kF32 = 0,
  kF16 = 1,
  kBF16 = 2,
};

size_t dtype_size(DType t);
const char* dtype_name(DType t);
const char* weight_type_name(WeightType t);

// Number of scales per row for K input elements and group size `group` (0 = per row).
inline int groups_per_row(int k, int group) { return group <= 0 ? 1 : (k + group - 1) / group; }
// The group length actually used (per row -> K).
inline int effective_group(int k, int group) { return group <= 0 ? k : group; }

// ---- host scalar conversions (round to nearest even; NaN stays NaN) ------------------------------
uint16_t float_to_half_bits(float f);
float half_bits_to_float(uint16_t h);
uint16_t float_to_bf16_bits(float f);
float bf16_bits_to_float(uint16_t b);
// Round a float to the given dtype and back (identity for kF32).
float round_to(DType t, float f);
// Store / load one element of dtype `t` at index i of a raw array.
void store_as(DType t, void* base, size_t i, float v);
float load_as(DType t, const void* base, size_t i);

// ---- quantizer -------------------------------------------------------------------------------------
enum class QuantMethod : int {
  // scale = max|w| / 127 over the group, q = round(w / scale).
  kAbsMax = 0,
  // Searches a clip ratio c in [0.5, 1] per group (scale = c * max|w| / 127, values beyond are
  // clamped) and keeps the scale with the smallest squared error, then refines the scale once by
  // least squares for the chosen q (scale = <w, q> / <q, q>). Never worse than kAbsMax.
  kMinMse = 1,
};

// A Q8G weight in host memory.
struct HostQ8Weights {
  int n = 0;
  int k = 0;
  int group = kDefaultGroup;  // 0 = per row
  std::vector<int8_t> q;      // n * k
  std::vector<float> scales;  // n * groups_per_row(k, group)

  int groups() const { return groups_per_row(k, group); }
  float scale(int row, int col) const { return scales[static_cast<size_t>(row) * groups() + col / effective_group(k, group)]; }
  float dequant(int row, int col) const { return q[static_cast<size_t>(row) * k + col] * scale(row, col); }
  // The dequantized matrix as floats, [n][k].
  std::vector<float> dequantize() const;
};

// Validates the shape rules above (k % 16 == 0, group 0 or a power of two >= 16, positive sizes).
Status check_q8_shape(int n, int k, int group);

// Quantizes a row-major [n][k] FP32 matrix. Uses `threads` host threads (0 = all cores).
Result<HostQ8Weights> quantize_q8(const float* w, int n, int k, int group, QuantMethod method, int threads = 0);
// Same from BF16 (raw bit patterns as stored in safetensors).
Result<HostQ8Weights> quantize_q8_bf16(const uint16_t* w, int n, int k, int group, QuantMethod method,
                                       int threads = 0);

// Error statistics of a quantization against the original weights.
struct QuantError {
  double rel_rms = 0.0;  // sqrt(sum (w - wq)^2 / sum w^2)
  double max_abs = 0.0;  // max |w - wq|
};
QuantError quant_error(const float* w, const HostQ8Weights& qw);

// ---- Q6_g128 format and quantizer ------------------------------------------------------------------
// Packs 128 signed 6-bit integers q[0..127] (clamped to [-31, 31]) into 96 bytes at dst:
//   u[i]  = uint8_t(q[i] + 32) in [1, 63]
//   ql[j] = (u[2*j] & 0xFu) | ((u[2*j + 1] & 0xFu) << 4)                         for j = 0..63
//   qh[j] = ((u[4*j] >> 4) & 3u) | (((u[4*j+1] >> 4) & 3u) << 2) |
//           (((u[4*j+2] >> 4) & 3u) << 4) | (((u[4*j+3] >> 4) & 3u) << 6)        for j = 0..31
void pack_q6_g128(const int8_t* q, uint8_t* dst);
// Unpacks one 96-byte group-128 block into 128 signed integers q[0..127] in [-32, 31].
void unpack_q6_g128(const uint8_t* src, int8_t* q);
// Dequantizes one 96-byte group-128 block into 128 floats: dst[i] = float(int(u[i]) - 32) * scale.
void dequantize_q6_g128(const uint8_t* src, float scale, float* dst);

// A Q6_g128 weight in host memory.
struct HostQ6Weights {
  int n = 0;
  int k = 0;
  int group = kQ6Group;       // always 128
  std::vector<uint8_t> data;  // n * (k / 128) * 96
  std::vector<float> scales;  // n * (k / 128)

  int groups() const { return k / kQ6Group; }
  float scale(int row, int col) const {
    return scales[static_cast<size_t>(row) * groups() + col / kQ6Group];
  }
  int8_t q_at(int row, int col) const;
  float dequant(int row, int col) const { return static_cast<float>(q_at(row, col)) * scale(row, col); }
  // The dequantized matrix as floats, [n][k].
  std::vector<float> dequantize() const;
};

// Validates Q6_g128 shape rules (positive n and k, k % 128 == 0, group == 128).
Status check_q6_shape(int n, int k, int group = kQ6Group);

// Quantizes a row-major [n][k] FP32 matrix to Q6_g128. Uses `threads` host threads (0 = all cores).
Result<HostQ6Weights> quantize_q6(const float* w, int n, int k, QuantMethod method, int threads = 0);
// Same from BF16 (raw bit patterns as stored in safetensors).
Result<HostQ6Weights> quantize_q6_bf16(const uint16_t* w, int n, int k, QuantMethod method, int threads = 0);

QuantError quant_error(const float* w, const HostQ6Weights& qw);

// ---- CPU float references for the kernels ----------------------------------------------------------
enum class Activation : int {
  kNone = 0,
  kSigmoid = 1,  // 1 / (1 + exp(-y))
  kSilu = 2,     // y * sigmoid(y)
};

enum class GluKind : int {
  kNone = 0,
  // out = silu(g) * u
  kSilu = 1,
  // out = softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap) with softcap(v, c) = c * tanh(v / c).
  // The sigmoid sees the raw gate .
  kSoftcapSwiGlu = 2,
};

// Elementwise epilogue applied to every output y[b][n], in this order:
//   1. y = alpha * acc                       (GLU: g = alpha * acc_gate, u = alpha * acc_up, y = glu(g, u))
//   2. if softcap > 0: y = softcap * tanh(y / softcap)        (not with GLU)
//   3. y = act(y)                                              (not with GLU)
//   4. if mul:      y = y * mul[b * ld_aux + n]
//   5. if residual: y = y + residual[b * ld_aux + n]
//   6. round to the output dtype.
// mul and residual have the output dtype and leading dimension ld_aux (elements). residual may
// alias y (in-place residual add).
struct Epilogue {
  float alpha = 1.0f;
  float softcap = 0.0f;
  Activation act = Activation::kNone;
  GluKind glu = GluKind::kNone;
  float gate_cap = 4.0f;  // kSoftcapSwiGlu only
  float up_cap = 25.0f;   // kSoftcapSwiGlu only
  const void* mul = nullptr;
  const void* residual = nullptr;
  int ld_aux = 0;
};

// The epilogue for one output (steps 1-5, without the final rounding), in double precision.
double ref_epilogue(const Epilogue& ep, double acc, double acc_up, double mul, double residual);

// y[b][n] = epilogue( sum_k w[n][k] * x[b][k] ) for b < batch, in double, then rounded to y_type.
// w and w_up are dequantized float weights [n][k] (w_up only for GLU). x is [batch][ldx] floats
// (already rounded to the activation dtype by the caller). mul/residual in ep point to host
// arrays of y_type. y is a host array of y_type with leading dimension ldy.
// If abs_sum is not null it receives sum_k |w[n][k] * x[b][k]| (gate and up added) per output,
// [batch][n], for tolerances.
void ref_dense(const float* w, const float* w_up, int n, int k, const float* x, int ldx, int batch,
               const Epilogue& ep, DType y_type, void* y, int ldy, std::vector<double>* abs_sum = nullptr);

// ---- deterministic test data ------------------------------------------------------------------------
// A small fast PRNG (splitmix64) for test and benchmark data.
class Rng {
 public:
  explicit Rng(uint64_t seed) : state_(seed) {}
  uint64_t next_u64();
  double uniform();          // [0, 1)
  double normal();           // N(0, 1)
  double student_t(int nu);  // heavy-tailed, nu degrees of freedom

 private:
  uint64_t state_;
};

}  // namespace dense
}  // namespace kernels
}  // namespace ts
