// Clean-room Gated DeltaNet (GDN) GPU kernels: causal depthwise conv1d + SiLU, and register-resident
// delta-rule state update + gated RMSNorm.
#include "blocks/gdn.h"

#include <mutex>

#include "blocks/block_device.h"
#include "blocks/wmma_tile.h"
#if defined(TS_DEVICE_HIP)
#include <cstring>

#include "blocks/decode_copies.h"
#include "blocks/fp8.h"
#endif
#include "core/log.h"

namespace ts {
namespace blocks {
namespace gdn_detail {

// Preserve the forward pass's FP32 operands until the accepted prefix has
// been replayed. Rounding either operand early changes the final BF16 state.
struct alignas(16) ReplayRecord {
  float key[128];
  float delta[128];
  float decay;
};
constexpr int kMaxReplaySteps = 6;  // Five draft tokens plus the anchor.
static_assert(kMaxReplaySteps * sizeof(ReplayRecord) <= 128 * 128 * sizeof(uint16_t));

struct Params {
  const int32_t *row_seq, *row_ntok, *row_tok0;
  uint32_t* error;
  int max_seqs, rows;
  uint8_t* fixed_base;
  size_t fixed_stride;
  size_t conv_offset;
  size_t ssm_offset;
  uint8_t* save_steps;
  size_t save_step_stride;
  int save_max_steps;

  const uint16_t* conv_weight;
  const uint16_t* a_log_bf16;
  const float* a_log;
  const uint16_t* dt_bias;
  const float* dt_bias_f32;
  const uint16_t* norm_weight;
  const float* norm_weight_f32;

  uint16_t* qkv;
  int qkv_ld;
  const uint16_t* z;
  int z_ld;
  const uint16_t* a;
  int a_ld;
  const uint16_t* b;
  int b_ld;
  uint16_t* out;
  int out_ld;

  int k_heads, v_heads, head_dim, conv_kernel, qkv_dim;
  float rms_eps;
  int gate_sigmoid;
};

static constexpr float kLog2E = 1.4426950408889634f;

TS_DEVICE float fast_expf(float x) { return exp2f(x * kLog2E); }

TS_DEVICE float fast_silu(float v) { return v * (1.0f / (1.0f + exp2f(-v * kLog2E))); }

TS_DEVICE float gdn_gate_act(float z, int gate_sigmoid) {
  return gate_sigmoid ? (1.0f / (1.0f + expf(-z))) : dev::silu(z);
}

TS_DEVICE float gdn_gate_act_fast(float z, int gate_sigmoid) {
  return gate_sigmoid ? (1.0f / (1.0f + exp2f(-z * kLog2E))) : fast_silu(z);
}

// Branchless round-to-nearest-even FP32 -> BF16 for finite values (bit-exact with dev::to_bf16 for all finite floats).
TS_DEVICE uint32_t to_bf16_rne(float f) {
  uint32_t x = __float_as_uint(f);
  x += 0x7fffu + ((x >> 16) & 1u);
  return x >> 16;
}

TS_DEVICE uint32_t pack_bf16x2_rne(float a, float b) {
  uint32_t xa = __float_as_uint(a);
  uint32_t xb = __float_as_uint(b);
  xa += 0x7fffu + ((xa >> 16) & 1u);
  xb += 0x7fffu + ((xb >> 16) & 1u);
  return (xa >> 16) | (xb & 0xffff0000u);
}

TS_DEVICE dev::u32x4 pack_bf16x8_rne(const float* src) {
  dev::u32x4 out;
  out[0] = pack_bf16x2_rne(src[0], src[1]);
  out[1] = pack_bf16x2_rne(src[2], src[3]);
  out[2] = pack_bf16x2_rne(src[4], src[5]);
  out[3] = pack_bf16x2_rne(src[6], src[7]);
  return out;
}

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

TS_DEVICE void load_bf16x8(dev::u32x4 v, float* dst) {
  dst[0] = __uint_as_float(v[0] << 16);
  dst[1] = __uint_as_float(v[0] & 0xffff0000u);
  dst[2] = __uint_as_float(v[1] << 16);
  dst[3] = __uint_as_float(v[1] & 0xffff0000u);
  dst[4] = __uint_as_float(v[2] << 16);
  dst[5] = __uint_as_float(v[2] & 0xffff0000u);
  dst[6] = __uint_as_float(v[3] << 16);
  dst[7] = __uint_as_float(v[3] & 0xffff0000u);
}

TS_DEVICE dev::u32x4 pack_bf16x8(const float* src) {
  dev::u32x4 out;
  out[0] = static_cast<uint32_t>(dev::to_bf16(src[0])) | (static_cast<uint32_t>(dev::to_bf16(src[1])) << 16);
  out[1] = static_cast<uint32_t>(dev::to_bf16(src[2])) | (static_cast<uint32_t>(dev::to_bf16(src[3])) << 16);
  out[2] = static_cast<uint32_t>(dev::to_bf16(src[4])) | (static_cast<uint32_t>(dev::to_bf16(src[5])) << 16);
  out[3] = static_cast<uint32_t>(dev::to_bf16(src[6])) | (static_cast<uint32_t>(dev::to_bf16(src[7])) << 16);
  return out;
}

TS_DEVICE void nt_store_u32x4(dev::u32x4* dst, dev::u32x4 v) {
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_nontemporal_store(v, dst);
#else
  *dst = v;
#endif
}

// Depthwise causal conv1d (kernel = 4) + SiLU, updating the 3-frame ring state per sequence in-place.
// Grid: (div_up(qkv_dim, 256), rows), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(64) gdn_conv1d_silu_kernel(Params p) {
  const int c = static_cast<int>(ts_block_x()) * 64 + static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_y());
  if (c >= p.qkv_dim || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  uint16_t* state = reinterpret_cast<uint16_t*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.conv_offset);
  const uint2 wv = *reinterpret_cast<const uint2*>(p.conv_weight + static_cast<size_t>(c) * 4);
  const float w0 = __uint_as_float(wv.x << 16);
  const float w1 = __uint_as_float(wv.x & 0xffff0000u);
  const float w2 = __uint_as_float(wv.y << 16);
  const float w3 = __uint_as_float(wv.y & 0xffff0000u);

  // conv_state is stored [3][qkv_dim] (oldest at 0, newest at 2).
  uint16_t s0_b = state[0 * p.qkv_dim + c];
  uint16_t s1_b = state[1 * p.qkv_dim + c];
  uint16_t s2_b = state[2 * p.qkv_dim + c];
  float s0 = load_bf16(s0_b);
  float s1 = load_bf16(s1_b);
  float s2 = load_bf16(s2_b);

  for (int t = 0; t < ntok; ++t) {
    uint16_t* dst = p.qkv + static_cast<size_t>(tok0 + t) * p.qkv_ld + c;
    const uint16_t x_b = *dst;
    const float x = load_bf16(x_b);
    const float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
    *dst = static_cast<uint16_t>(dev::to_bf16(dev::silu(y)));
    s0 = s1;
    s1 = s2;
    s2 = x;
    s0_b = s1_b;
    s1_b = s2_b;
    s2_b = x_b;
    if (p.save_steps && t < p.save_max_steps) {
      uint16_t* ckpt = reinterpret_cast<uint16_t*>(
          p.save_steps + static_cast<size_t>(row * p.save_max_steps + t) * p.save_step_stride + p.conv_offset);
      ckpt[0 * p.qkv_dim + c] = s0_b;
      ckpt[1 * p.qkv_dim + c] = s1_b;
      ckpt[2 * p.qkv_dim + c] = s2_b;
    }
  }

  state[0 * p.qkv_dim + c] = s0_b;
  state[1 * p.qkv_dim + c] = s1_b;
  state[2 * p.qkv_dim + c] = s2_b;
}

// Zero-copy parallel prefill causal conv1d + SiLU (CUDA + ROCm, rows == 1, !save_steps):
// Pass 1 saves only the 3 halo tokens per time chunk (and updates conv_state from the last 3 raw tokens).
// Pass 2 walks each chunk in reverse order in-place using a 4-tap shift register (1 read + 1 write per token, zero memcpy).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
gdn_conv1d_save_halo_kernel(Params p, uint16_t* halo, int chunk_len, int n_chunks) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int ck = static_cast<int>(ts_block_y());
  if (c >= p.qkv_dim || ck >= n_chunks) return;
  const int seq = p.row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[0];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[0];
  uint16_t* state = reinterpret_cast<uint16_t*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.conv_offset);
  const uint16_t old0 = state[0 * p.qkv_dim + c];
  const uint16_t old1 = state[1 * p.qkv_dim + c];
  const uint16_t old2 = state[2 * p.qkv_dim + c];
  auto get_raw = [&](int ti) -> uint16_t {
    if (ti >= 0) return p.qkv[static_cast<size_t>(tok0 + ti) * p.qkv_ld + c];
    return (ti == -3) ? old0 : ((ti == -2) ? old1 : old2);
  };
  const int t_start = ck * chunk_len;
  halo[static_cast<size_t>(ck * 3 + 0) * p.qkv_dim + c] = get_raw(t_start - 3);
  halo[static_cast<size_t>(ck * 3 + 1) * p.qkv_dim + c] = get_raw(t_start - 2);
  halo[static_cast<size_t>(ck * 3 + 2) * p.qkv_dim + c] = get_raw(t_start - 1);
  if (ck == n_chunks - 1) {
    state[0 * p.qkv_dim + c] = get_raw(ntok - 3);
    state[1 * p.qkv_dim + c] = get_raw(ntok - 2);
    state[2 * p.qkv_dim + c] = get_raw(ntok - 1);
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
gdn_conv1d_silu_prefill_rev_kernel(Params p, const uint16_t* halo, int chunk_len, int n_chunks) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int ck = static_cast<int>(ts_block_y());
  if (c >= p.qkv_dim || ck >= n_chunks) return;
  const int seq = p.row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[0];
  const int t_start = ck * chunk_len;
  if (t_start >= ntok) return;
  const int t_end = min(t_start + chunk_len, ntok);
  const int tok0 = p.row_tok0[0];

  const uint2 wv = *reinterpret_cast<const uint2*>(p.conv_weight + static_cast<size_t>(c) * 4);
  const float w0 = __uint_as_float(wv.x << 16);
  const float w1 = __uint_as_float(wv.x & 0xffff0000u);
  const float w2 = __uint_as_float(wv.y << 16);
  const float w3 = __uint_as_float(wv.y & 0xffff0000u);

  const float h0 = load_bf16(halo[static_cast<size_t>(ck * 3 + 0) * p.qkv_dim + c]);
  const float h1 = load_bf16(halo[static_cast<size_t>(ck * 3 + 1) * p.qkv_dim + c]);
  const float h2 = load_bf16(halo[static_cast<size_t>(ck * 3 + 2) * p.qkv_dim + c]);

  auto get_in = [&](int ti) -> float {
    if (ti >= t_start) return load_bf16(p.qkv[static_cast<size_t>(tok0 + ti) * p.qkv_ld + c]);
    const int d = ti - (t_start - 3);
    return (d == 0) ? h0 : ((d == 1) ? h1 : h2);
  };

  float x3 = get_in(t_end - 1);
  float x2 = get_in(t_end - 2);
  float x1 = get_in(t_end - 3);
  for (int t = t_end - 1; t >= t_start; --t) {
    const float x0 = get_in(t - 3);
    const float y = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
    p.qkv[static_cast<size_t>(tok0 + t) * p.qkv_ld + c] = static_cast<uint16_t>(dev::to_bf16(dev::silu(y)));
    x3 = x2;
    x2 = x1;
    x1 = x0;
  }
}

// Fused 128-bit vectorized causal conv1d + SiLU + Q/K L2-norm for prefill (head_dim == 128, rows == 1, !save_steps).
// 16 lanes/head (8 BF16 channels/lane via uint4), 8 heads/block, zero barriers. Eliminates the separate Q/K L2-norm
// pass and its HBM roundtrip while matching unfused conv1d + qk_l2norm bit-for-bit.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128)
gdn_conv1d_silu_qk_l2norm_prefill_kernel(Params p, const uint16_t* halo, int chunk_len, int n_chunks) {
  constexpr int D = 128;
  const int tid = static_cast<int>(ts_thread_x());
  const int sub_w = tid >> 4;   // 0..7 (8 heads per 128-thread block)
  const int lane16 = tid & 15;  // 0..15 (8 channels per lane -> 128 channels/head)
  const int head = static_cast<int>(ts_block_x()) * 8 + sub_w;
  const int ck = static_cast<int>(ts_block_y());
  const int total_heads = 2 * p.k_heads + p.v_heads;
  if (head >= total_heads || ck >= n_chunks) return;
  const int seq = p.row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[0];
  const int t_start = ck * chunk_len;
  if (t_start >= ntok) return;
  const int t_end = min(t_start + chunk_len, ntok);
  const int tok0 = p.row_tok0[0];

  const int c0 = head * D + lane16 * 8;
  const bool is_qk = (head < 2 * p.k_heads);
  const float qk_scale = (head < p.k_heads) ? 0.08838834764831845f : 1.0f;

  float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint2 wv = *reinterpret_cast<const uint2*>(p.conv_weight + static_cast<size_t>(c0 + i) * 4);
    w0[i] = __uint_as_float(wv.x << 16);
    w1[i] = __uint_as_float(wv.x & 0xffff0000u);
    w2[i] = __uint_as_float(wv.y << 16);
    w3[i] = __uint_as_float(wv.y & 0xffff0000u);
  }

  auto get_raw = [&](int ti) -> uint4 {
    if (ti >= t_start) {
      return *reinterpret_cast<const uint4*>(p.qkv + static_cast<size_t>(tok0 + ti) * p.qkv_ld + c0);
    }
    const int d = ti - (t_start - 3);
    return *reinterpret_cast<const uint4*>(halo + static_cast<size_t>(ck * 3 + d) * p.qkv_dim + c0);
  };
  auto get_in = [&](int ti, float dst[8]) {
    const uint4 raw = get_raw(ti);
    load_bf16x8(dev::u32x4{raw.x, raw.y, raw.z, raw.w}, dst);
  };

  float x3[8], x2[8], x1[8];
  get_in(t_end - 1, x3);
  get_in(t_end - 2, x2);
  get_in(t_end - 3, x1);
  uint4 raw_cur = get_raw(t_end - 4);

  for (int t = t_end - 1; t >= t_start; --t) {
    float x0[8];
    load_bf16x8(dev::u32x4{raw_cur.x, raw_cur.y, raw_cur.z, raw_cur.w}, x0);
    if (t > t_start) raw_cur = get_raw(t - 4);
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      y[i] = fast_silu(fmaf(w0[i], x0[i], fmaf(w1[i], x1[i], fmaf(w2[i], x2[i], w3[i] * x3[i]))));
    }
    dev::u32x4 ov = pack_bf16x8_rne(y);
    if (is_qk) {
      load_bf16x8(ov, y);
      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) sq = fmaf(y[i], y[i], sq);
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sq += ts_shfl_xor(sq, off);
      const float inv = rsqrtf(sq + 1e-6f) * qk_scale;
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] *= inv;
      ov = pack_bf16x8_rne(y);
    }
    *reinterpret_cast<uint4*>(p.qkv + static_cast<size_t>(tok0 + t) * p.qkv_ld + c0) =
        make_uint4(ov[0], ov[1], ov[2], ov[3]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x3[i] = x2[i];
      x2[i] = x1[i];
      x1[i] = x0[i];
    }
  }
}

int gdn_current_device() {
  int dev = 0;
#if defined(TS_DEVICE_CUDA)
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
#else
  if (hipGetDevice(&dev) != hipSuccess) return -1;
#endif
  return (dev >= 0 && dev < 16) ? dev : -1;
}

bool gdn_stream_is_capturing(backend::Stream& s) {
#if defined(TS_DEVICE_CUDA)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(static_cast<cudaStream_t>(s.native_handle()), &cap) != cudaSuccess ||
         cap != cudaStreamCaptureStatusNone;
#else
  hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
  return hipStreamIsCapturing(static_cast<hipStream_t>(s.native_handle()), &cap) != hipSuccess ||
         cap != hipStreamCaptureStatusNone;
#endif
}

void* gdn_dev_malloc_relaxed(size_t bytes) {
  void* ptr = nullptr;
#if defined(TS_DEVICE_CUDA)
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
  if (ex_err != cudaSuccess) {
    TS_LOG_WARN("gdn_dev_malloc_relaxed: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                cudaGetErrorString(ex_err));
  }
  const cudaError_t alloc_err = cudaMalloc(&ptr, bytes);
  if (alloc_err != cudaSuccess) {
    TS_LOG_WARN("gdn_dev_malloc_relaxed: cudaMalloc(%zu) failed: %s", bytes, cudaGetErrorString(alloc_err));
    ptr = nullptr;
  }
  if (ex_err == cudaSuccess) {
    const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (res_err != cudaSuccess) {
      TS_LOG_WARN("gdn_dev_malloc_relaxed: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                  cudaGetErrorString(res_err));
    }
  }
#else
  hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
  const hipError_t ex_err = hipThreadExchangeStreamCaptureMode(&mode);
  if (ex_err != hipSuccess) {
    TS_LOG_WARN("gdn_dev_malloc_relaxed: hipThreadExchangeStreamCaptureMode enter failed: %s",
                hipGetErrorString(ex_err));
  }
  const hipError_t alloc_err = hipMalloc(&ptr, bytes);
  if (alloc_err != hipSuccess) {
    TS_LOG_WARN("gdn_dev_malloc_relaxed: hipMalloc(%zu) failed: %s", bytes, hipGetErrorString(alloc_err));
    ptr = nullptr;
  }
  if (ex_err == hipSuccess) {
    const hipError_t res_err = hipThreadExchangeStreamCaptureMode(&mode);
    if (res_err != hipSuccess) {
      TS_LOG_WARN("gdn_dev_malloc_relaxed: hipThreadExchangeStreamCaptureMode restore failed: %s",
                  hipGetErrorString(res_err));
    }
  }
#endif
  return ptr;
}

uint16_t* get_gdn_conv_scratch(backend::Stream& s, size_t need_bytes) {
  static constexpr size_t kCapBytes = 256u * 1024u * 1024u;
  if (need_bytes > kCapBytes) return nullptr;
  static std::mutex mu;
  static uint16_t* slots[16] = {};
  const int dev = gdn_current_device();
  if (dev < 0) return nullptr;
  if (slots[dev]) return slots[dev];
  if (gdn_stream_is_capturing(s)) return nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (!slots[dev]) {
    slots[dev] = static_cast<uint16_t*>(gdn_dev_malloc_relaxed(kCapBytes));
  }
  return slots[dev];
}

// Register-resident delta-rule recurrence + fused gated RMSNorm for head_dim == 128.
// Grid: (v_heads, rows), Block: 128 (4 warps; thread dv owns column dv of S[128][128]).
// Spill-free 512-thread GDN recurrence (CUDA + ROCm): 4 lanes share each column dv (32 floats of S per lane,
// zero register spills, 2-shuffle reductions for v_pred and y_val, 3 barriers per token).
// Gives +43% SenseNova-Loop-9B prefill on Blackwell and +25% on AMD R9700 (gfx1201).
#if 1
TS_GLOBAL void TS_LAUNCH_BOUNDS(512) gdn_recurrence_128_kernel(Params p) {
  constexpr int D = 128;
  constexpr int kWarps = 16;
  TS_SHARED __attribute__((aligned(16))) float q_s[D];
  TS_SHARED __attribute__((aligned(16))) float k_s[D];
  TS_SHARED float red_q[kWarps];
  TS_SHARED float red_k[kWarps];
  TS_SHARED float red_y[kWarps];
  TS_SHARED float dec_s;
  TS_SHARED float bet_s;

  const int hv = static_cast<int>(ts_block_x());
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31, warp = tid >> 5;
  const int dv = tid >> 2;        // 0..127
  const int sub = tid & 3;        // 0..3
  const int dk0 = sub * 32;       // 0, 32, 64, 96
  if (hv >= p.v_heads || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);
  const float norm_w = p.norm_weight_f32 ? p.norm_weight_f32[dv] : load_bf16(p.norm_weight[dv]);
  const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

  // Coalesced BF16 SSM layout: 16384 BF16 elems/head = 2048 u32x4 (4 vectors/thread across 512 threads).
  dev::u32x4* s_v4 =
      reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
      static_cast<size_t>(hv) * (D * D / 8);

  float S[32];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#if defined(TS_DEVICE_CUDA)
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(&s_v4[g * 512 + tid]));
    load_bf16x8(dev::u32x4{v.x, v.y, v.z, v.w}, &S[g * 8]);
#else
    load_bf16x8(s_v4[g * 512 + tid], &S[g * 8]);
#endif
  }

  for (int t = 0; t < ntok; ++t) {
    const size_t ti = static_cast<size_t>(tok0 + t);
    const uint16_t* qkv_t = p.qkv + ti * p.qkv_ld;
    const float q_raw = sub == 0 ? load_bf16(qkv_t[q_base + dv]) : 0.0f;
    const float k_raw = sub == 0 ? load_bf16(qkv_t[k_base + dv]) : 0.0f;
    const float v_val = load_bf16(qkv_t[v_base + dv]);

    float q_sq = ts_warp_sum(q_raw * q_raw);
    float k_sq = ts_warp_sum(k_raw * k_raw);
    if (lane == 0) {
      red_q[warp] = q_sq;
      red_k[warp] = k_sq;
    }
    ts_barrier();
    if (sub == 0) {
      float q_tot = 0.0f, k_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        q_tot += red_q[w];
        k_tot += red_k[w];
      }
      q_s[dv] = q_raw * (rsqrtf(q_tot + 1e-6f) * q_scale);
      k_s[dv] = k_raw * rsqrtf(k_tot + 1e-6f);
    }
    if (tid == 0) {
      const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
      const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
      dec_s = expf(neg_exp_a * sp);
      const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
      bet_s = 1.0f / (1.0f + expf(-b_in));
    }
    ts_barrier();

    const float decay = dec_s;
    const float beta = bet_s;
    const float4* ks4 = reinterpret_cast<const float4*>(k_s + dk0);
    const float4* qs4 = reinterpret_cast<const float4*>(q_s + dk0);

    float v_pred = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = ks4[g];
      S[g * 4 + 0] *= decay; v_pred = fmaf(S[g * 4 + 0], kv.x, v_pred);
      S[g * 4 + 1] *= decay; v_pred = fmaf(S[g * 4 + 1], kv.y, v_pred);
      S[g * 4 + 2] *= decay; v_pred = fmaf(S[g * 4 + 2], kv.z, v_pred);
      S[g * 4 + 3] *= decay; v_pred = fmaf(S[g * 4 + 3], kv.w, v_pred);
    }
    v_pred += ts_shfl_xor(v_pred, 1);
    v_pred += ts_shfl_xor(v_pred, 2);

    const float delta = beta * (v_val - v_pred);
    float y_val = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = ks4[g];
      const float4 qv = qs4[g];
      S[g * 4 + 0] = fmaf(kv.x, delta, S[g * 4 + 0]); y_val = fmaf(S[g * 4 + 0], qv.x, y_val);
      S[g * 4 + 1] = fmaf(kv.y, delta, S[g * 4 + 1]); y_val = fmaf(S[g * 4 + 1], qv.y, y_val);
      S[g * 4 + 2] = fmaf(kv.z, delta, S[g * 4 + 2]); y_val = fmaf(S[g * 4 + 2], qv.z, y_val);
      S[g * 4 + 3] = fmaf(kv.w, delta, S[g * 4 + 3]); y_val = fmaf(S[g * 4 + 3], qv.w, y_val);
    }
    y_val += ts_shfl_xor(y_val, 1);
    y_val += ts_shfl_xor(y_val, 2);

    float y_sq = ts_warp_sum(sub == 0 ? (y_val * y_val) : 0.0f);
    if (lane == 0) red_y[warp] = y_sq;
    ts_barrier();
    if (sub == 0) {
      float y_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) y_tot += red_y[w];
      const float y_inv = rsqrtf(y_tot * (1.0f / static_cast<float>(D)) + p.rms_eps);
      const float z_val = load_bf16(p.z[ti * p.z_ld + hv * D + dv]);
      const float gated = (y_val * y_inv * norm_w) * gdn_gate_act(z_val, p.gate_sigmoid);
      p.out[ti * p.out_ld + hv * D + dv] = static_cast<uint16_t>(dev::to_bf16(gated));
    }
    if (p.save_steps && t <= p.save_max_steps) {
      if (sub == 0) {
        auto* records = reinterpret_cast<ReplayRecord*>(
            p.save_steps + static_cast<size_t>(row * p.save_max_steps) * p.save_step_stride + p.ssm_offset);
        auto& rec = records[static_cast<size_t>(hv) * (p.save_max_steps + 1) + t];
        rec.key[dv] = k_s[dv];
        rec.delta[dv] = delta;
        if (dv == 0) rec.decay = decay;
      }
    }
  }

  if (!p.save_steps) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const dev::u32x4 v = pack_bf16x8(&S[g * 8]);
#if defined(TS_DEVICE_CUDA)
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :: "l"(s_v4 + g * 512 + tid), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
#else
      s_v4[g * 512 + tid] = v;
#endif
    }
  }
}

// Row-split decode/verify GDN recurrence for small batch (rows <= 2, tokens < 8):
// Splits the 128 independent dv rows across kDvSplit CTAs per head (e.g. kDvSplit=8 -> 256 CTAs for 32 heads,
// 64 threads/CTA; kDvSplit=4 -> 128-256 CTAs, 128 threads/CTA) with zero cross-CTA communication or atomics.
// Writes raw y_val to p.out; followed by gdn_out_norm_gate_kernel for fused RMSNorm + gate.
template <int kDvSplit>
TS_GLOBAL void TS_LAUNCH_BOUNDS(512 / kDvSplit) gdn_recurrence_128_split_kernel(Params p) {
  constexpr int D = 128;
  constexpr int kThreads = 512 / kDvSplit;
  constexpr int kDvPerBlk = D / kDvSplit;
  constexpr int kWarps = (kThreads + TS_WARP_SIZE - 1) / TS_WARP_SIZE;
  constexpr int kElemsPerThr = D / kThreads;

  TS_SHARED __attribute__((aligned(16))) float q_s[D];
  TS_SHARED __attribute__((aligned(16))) float k_s[D];
  TS_SHARED float red_q[kWarps];
  TS_SHARED float red_k[kWarps];
  TS_SHARED float dec_s;
  TS_SHARED float bet_s;

  const int bx = static_cast<int>(ts_block_x());
  const int hv = bx / kDvSplit;
  const int dv_blk = bx % kDvSplit;
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int tid_512 = dv_blk * kThreads + tid;
  const int dv_local = tid >> 2;
  const int dv = dv_blk * kDvPerBlk + dv_local;
  const int sub = tid & 3;
  const int dk0 = sub * 32;
  if (hv >= p.v_heads || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);
  const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

  dev::u32x4* s_v4 =
      reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
      static_cast<size_t>(hv) * (D * D / 8);

  float S[32];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#if defined(TS_DEVICE_CUDA)
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(&s_v4[g * 512 + tid_512]));
    load_bf16x8(dev::u32x4{v.x, v.y, v.z, v.w}, &S[g * 8]);
#else
    load_bf16x8(s_v4[g * 512 + tid_512], &S[g * 8]);
#endif
  }

  for (int t = 0; t < ntok; ++t) {
    const size_t ti = static_cast<size_t>(tok0 + t);
    const uint16_t* qkv_t = p.qkv + ti * p.qkv_ld;

    float q_raw[kElemsPerThr];
    float k_raw[kElemsPerThr];
    float q_sq_local = 0.0f;
    float k_sq_local = 0.0f;
#pragma unroll
    for (int e = 0; e < kElemsPerThr; ++e) {
      const int d = tid + e * kThreads;
      q_raw[e] = load_bf16(qkv_t[q_base + d]);
      k_raw[e] = load_bf16(qkv_t[k_base + d]);
      q_sq_local = fmaf(q_raw[e], q_raw[e], q_sq_local);
      k_sq_local = fmaf(k_raw[e], k_raw[e], k_sq_local);
    }
    const float v_val = load_bf16(qkv_t[v_base + dv]);

    float q_tot = ts_warp_sum(q_sq_local);
    float k_tot = ts_warp_sum(k_sq_local);
    if (tid == 0) {
      const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
      const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
      dec_s = expf(neg_exp_a * sp);
      const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
      bet_s = 1.0f / (1.0f + expf(-b_in));
    }
    if constexpr (kWarps > 1) {
      const int lane = tid % TS_WARP_SIZE;
      const int warp = tid / TS_WARP_SIZE;
      if (lane == 0) {
        red_q[warp] = q_tot;
        red_k[warp] = k_tot;
      }
      ts_barrier();
      q_tot = 0.0f;
      k_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        q_tot += red_q[w];
        k_tot += red_k[w];
      }
    }
    const float q_inv = rsqrtf(q_tot + 1e-6f) * q_scale;
    const float k_inv = rsqrtf(k_tot + 1e-6f);
#pragma unroll
    for (int e = 0; e < kElemsPerThr; ++e) {
      const int d = tid + e * kThreads;
      q_s[d] = q_raw[e] * q_inv;
      k_s[d] = k_raw[e] * k_inv;
    }
    ts_barrier();

    const float decay = dec_s;
    const float beta = bet_s;
    const float4* ks4 = reinterpret_cast<const float4*>(k_s + dk0);
    const float4* qs4 = reinterpret_cast<const float4*>(q_s + dk0);

    float v_pred = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = ks4[g];
      S[g * 4 + 0] *= decay; v_pred = fmaf(S[g * 4 + 0], kv.x, v_pred);
      S[g * 4 + 1] *= decay; v_pred = fmaf(S[g * 4 + 1], kv.y, v_pred);
      S[g * 4 + 2] *= decay; v_pred = fmaf(S[g * 4 + 2], kv.z, v_pred);
      S[g * 4 + 3] *= decay; v_pred = fmaf(S[g * 4 + 3], kv.w, v_pred);
    }
    v_pred += ts_shfl_xor(v_pred, 1);
    v_pred += ts_shfl_xor(v_pred, 2);

    const float delta = beta * (v_val - v_pred);
    float y_val = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = ks4[g];
      const float4 qv = qs4[g];
      S[g * 4 + 0] = fmaf(kv.x, delta, S[g * 4 + 0]); y_val = fmaf(S[g * 4 + 0], qv.x, y_val);
      S[g * 4 + 1] = fmaf(kv.y, delta, S[g * 4 + 1]); y_val = fmaf(S[g * 4 + 1], qv.y, y_val);
      S[g * 4 + 2] = fmaf(kv.z, delta, S[g * 4 + 2]); y_val = fmaf(S[g * 4 + 2], qv.z, y_val);
      S[g * 4 + 3] = fmaf(kv.w, delta, S[g * 4 + 3]); y_val = fmaf(S[g * 4 + 3], qv.w, y_val);
    }
    y_val += ts_shfl_xor(y_val, 1);
    y_val += ts_shfl_xor(y_val, 2);

    if (sub == 0) {
      p.out[ti * p.out_ld + hv * D + dv] = static_cast<uint16_t>(dev::to_bf16(y_val));
    }
    if (p.save_steps && t <= p.save_max_steps) {
      if (sub == 0) {
        auto* records = reinterpret_cast<ReplayRecord*>(
            p.save_steps + static_cast<size_t>(row * p.save_max_steps) * p.save_step_stride + p.ssm_offset);
        auto& rec = records[static_cast<size_t>(hv) * (p.save_max_steps + 1) + t];
        rec.key[dv] = k_s[dv];
        rec.delta[dv] = delta;
        if (dv == 0) rec.decay = decay;
      }
    }
    if (t + 1 < ntok) ts_barrier();
  }

  if (!p.save_steps) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const dev::u32x4 v = pack_bf16x8(&S[g * 8]);
#if defined(TS_DEVICE_CUDA)
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :: "l"(s_v4 + g * 512 + tid_512), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
#else
      s_v4[g * 512 + tid_512] = v;
#endif
    }
  }
}

#if defined(TS_DEVICE_HIP)
// Preserve the split<8> normalization and four-lane recurrence order for each head.
// With convolution, one block owns a Q/K head and both V heads that consume it.
template <bool FuseConv, bool EarlyGate = false>
TS_DEVICE void gdn_recur_norm(Params p) {
  static_assert(TS_WARP_SIZE == 32);
  constexpr int D = 128, kThreads = 64, kWarps = 2, kElemsPerThr = 2;
  constexpr size_t ti = 0;
  constexpr int heads = FuseConv ? 2 : 1;
  TS_SHARED __attribute__((aligned(16))) uint16_t convolved[FuseConv ? 256 : 1];
  TS_SHARED __attribute__((aligned(16))) float q_s[D], k_s[D];
  TS_SHARED __attribute__((aligned(16))) uint16_t raw_pair[heads][D];
  TS_SHARED float red_q[kWarps], red_k[kWarps], decay_pair[heads], beta_pair[heads];
  const int thread = static_cast<int>(ts_thread_x());
  const int side = FuseConv ? (thread >> 9) : 0;
  const int hv = heads * static_cast<int>(ts_block_x()) + side;
  const int tid = FuseConv ? (thread & 511) : thread;
  uint16_t* raw = raw_pair[side];
  float &dec_s = decay_pair[side], &bet_s = beta_pair[side];
  const int lane = tid % TS_WARP_SIZE;
  if (hv >= p.v_heads) return;
  const int seq = p.row_seq[0];
  // A live T1 row owns token zero. Do not touch any state for a padded row.
  const bool active = seq >= 0 && seq < p.max_seqs && p.row_ntok[0] == 1 && p.row_tok0[0] == 0;
  // One wave per V head reads four channels per lane. Only the prefetch
  // kernel overlaps the gate inputs with the recurrence and the gate with state writes.
  const int d4 = lane * 4;
  float w0, w1, w2, w3;
  uint2 zv;
  float act0, act1, act2, act3;
  auto read_z = [&]() {
    const uint16_t* zp = p.z + static_cast<size_t>(ti) * p.z_ld + hv * D + d4;
    zv = *reinterpret_cast<const uint2*>(zp);
  };
  auto read_norm = [&]() {
    if (p.norm_weight_f32) {
      const float4 wf = *reinterpret_cast<const float4*>(p.norm_weight_f32 + d4);
      w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
    } else {
      const uint2 wb = *reinterpret_cast<const uint2*>(p.norm_weight + d4);
      w0 = __uint_as_float(wb.x << 16); w1 = __uint_as_float(wb.x & 0xffff0000u);
      w2 = __uint_as_float(wb.y << 16); w3 = __uint_as_float(wb.y & 0xffff0000u);
    }
  };
  auto activate = [&]() {
    const float z0 = __uint_as_float(zv.x << 16), z1 = __uint_as_float(zv.x & 0xffff0000u);
    const float z2 = __uint_as_float(zv.y << 16), z3 = __uint_as_float(zv.y & 0xffff0000u);
    act0 = gdn_gate_act_fast(z0, p.gate_sigmoid);
    act1 = gdn_gate_act_fast(z1, p.gate_sigmoid);
    act2 = gdn_gate_act_fast(z2, p.gate_sigmoid);
    act3 = gdn_gate_act_fast(z3, p.gate_sigmoid);
  };

  if (active) {
    const int dv = tid >> 2;
    const int sub = tid & 3;
    const int dk0 = sub * 32;
    const int hk = FuseConv ? (hv >> 1) : hv / (p.v_heads / p.k_heads);

    const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
    const float neg_exp_a = -expf(a_log_val);
    const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

    dev::u32x4* s_v4 =
        reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
        static_cast<size_t>(hv) * (D * D / 8);

    float S[32];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      load_bf16x8(s_v4[g * 512 + tid], &S[g * 8]);
    }

    float q_raw[kElemsPerThr], k_raw[kElemsPerThr];
    auto set_gates = [&]() {
      const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
      const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
      dec_s = expf(neg_exp_a * sp);
      const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
      bet_s = 1.0f / (1.0f + expf(-b_in));
    };
    // Write every Q, K and V channel once. The history stores the original BF16
    // input. Both heads use the same rounded convolution result as the separate pass.
    if constexpr (FuseConv) {
      auto conv = [&](int c) -> uint16_t {
        uint16_t* state = reinterpret_cast<uint16_t*>(
            p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.conv_offset);
        const uint2 wv = *reinterpret_cast<const uint2*>(p.conv_weight + static_cast<size_t>(c) * 4);
        const float w0 = __uint_as_float(wv.x << 16);
        const float w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16);
        const float w3 = __uint_as_float(wv.y & 0xffff0000u);
        const uint16_t b0 = state[c], b1 = state[8192 + c], b2 = state[16384 + c], bx = p.qkv[c];
        const float s0 = load_bf16(b0), s1 = load_bf16(b1), s2 = load_bf16(b2), x = load_bf16(bx);
        const float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        const uint16_t value = static_cast<uint16_t>(dev::to_bf16(fast_silu(y)));
        state[c] = b1;
        state[8192 + c] = b2;
        state[16384 + c] = bx;
        p.qkv[c] = value;
        return value;
      };
      if (tid == 384) set_gates();
      // Two waves per Q or K vector retain the original (d, d+64) lane order.
      // Both V heads read the same normalized pair after the second barrier.
      if (thread < 128) {
        const bool key = thread >= 64;
        const int start = (hk + (key ? 16 : 0)) * D + (thread & 63);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerThr; ++i) {
          q_raw[i] = load_bf16(conv(start + i * kThreads));
          ss = fmaf(q_raw[i], q_raw[i], ss);
        }
        const float sum = ts_warp_sum(ss);
        if (lane == 0) (key ? red_k : red_q)[(thread >> 5) & 1] = sum;
      } else if (thread < 384) {
        const int i = thread - 128;
        convolved[i] = conv((32 + 2 * hk) * D + i);
      }
    }
    float v_val;
    if constexpr (!FuseConv) {
      const int q_base = hk * D;
      const int k_base = (p.k_heads + hk) * D;
      const int v_base = (2 * p.k_heads + hv) * D;
      v_val = load_bf16(p.qkv[v_base + dv]);
      if (tid < kThreads) {
        float q_sq_local = 0.0f;
        float k_sq_local = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerThr; ++e) {
          const int d = tid + e * kThreads;
          q_raw[e] = load_bf16(p.qkv[q_base + d]);
          k_raw[e] = load_bf16(p.qkv[k_base + d]);
          q_sq_local = fmaf(q_raw[e], q_raw[e], q_sq_local);
          k_sq_local = fmaf(k_raw[e], k_raw[e], k_sq_local);
        }
        float q_tot = ts_warp_sum(q_sq_local);
        float k_tot = ts_warp_sum(k_sq_local);
        if (tid == 0) set_gates();
        if (lane == 0) {
          red_q[tid / TS_WARP_SIZE] = q_tot;
          red_k[tid / TS_WARP_SIZE] = k_tot;
        }
      }
    }
    ts_barrier();
    if constexpr (FuseConv) {
      if (thread < 128) {
        const bool key = thread >= 64;
        const float* partial = key ? red_k : red_q;
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) total += partial[w];
        const float inv = key ? rsqrtf(total + 1e-6f) : rsqrtf(total + 1e-6f) * q_scale;
        float* dst = key ? k_s : q_s;
        const int d = thread & 63;
        // XOR-swizzle each 32-float strip by (strip * 8) so the 4 recurrence lanes (sub = 0..3) hit disjoint LDS banks.
        dst[d ^ ((d >> 5) * 8)] = q_raw[0] * inv;
        const int d1 = d + 64;
        dst[d1 ^ ((d1 >> 5) * 8)] = q_raw[1] * inv;
      }
    } else if (tid < kThreads) {
      float q_tot = 0.0f, k_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        q_tot += red_q[w];
        k_tot += red_k[w];
      }
      const float q_inv = rsqrtf(q_tot + 1e-6f) * q_scale;
      const float k_inv = rsqrtf(k_tot + 1e-6f);
#pragma unroll
      for (int e = 0; e < kElemsPerThr; ++e) {
        const int d = tid + e * kThreads;
        const int ds = d ^ ((d >> 5) * 8);
        q_s[ds] = q_raw[e] * q_inv;
        k_s[ds] = k_raw[e] * k_inv;
      }
    }
    ts_barrier();
    if constexpr (FuseConv) v_val = load_bf16(convolved[side * D + dv]);
    const float decay = dec_s;
    const float beta = bet_s;
    const float4* ks4 = reinterpret_cast<const float4*>(k_s + dk0);
    const float4* qs4 = reinterpret_cast<const float4*>(q_s + dk0);
    const int sub_swiz = sub * 2;
    if (EarlyGate && tid < TS_WARP_SIZE) {
      read_z();
      read_norm();
    }
    float v_pred = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = ks4[g ^ sub_swiz];
      S[g * 4 + 0] *= decay; v_pred = fmaf(S[g * 4 + 0], kv.x, v_pred);
      S[g * 4 + 1] *= decay; v_pred = fmaf(S[g * 4 + 1], kv.y, v_pred);
      S[g * 4 + 2] *= decay; v_pred = fmaf(S[g * 4 + 2], kv.z, v_pred);
      S[g * 4 + 3] *= decay; v_pred = fmaf(S[g * 4 + 3], kv.w, v_pred);
    }
    v_pred += ts_shfl_xor(v_pred, 1);
    v_pred += ts_shfl_xor(v_pred, 2);

    const float delta = beta * (v_val - v_pred);
    float y_val = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = ks4[g ^ sub_swiz];
      const float4 qv = qs4[g ^ sub_swiz];
      S[g * 4 + 0] = fmaf(kv.x, delta, S[g * 4 + 0]); y_val = fmaf(S[g * 4 + 0], qv.x, y_val);
      S[g * 4 + 1] = fmaf(kv.y, delta, S[g * 4 + 1]); y_val = fmaf(S[g * 4 + 1], qv.y, y_val);
      S[g * 4 + 2] = fmaf(kv.z, delta, S[g * 4 + 2]); y_val = fmaf(S[g * 4 + 2], qv.z, y_val);
      S[g * 4 + 3] = fmaf(kv.w, delta, S[g * 4 + 3]); y_val = fmaf(S[g * 4 + 3], qv.w, y_val);
    }
    y_val += ts_shfl_xor(y_val, 1);
    y_val += ts_shfl_xor(y_val, 2);

    if (sub == 0) raw[dv] = static_cast<uint16_t>(dev::to_bf16(y_val));
#pragma unroll
    for (int g = 0; g < 4; ++g) nt_store_u32x4(&s_v4[g * 512 + tid], pack_bf16x8(&S[g * 8]));
    if (EarlyGate && tid < TS_WARP_SIZE) activate();
    ts_barrier();
  }
  // As in the standalone pass, even an inactive slot receives the norm of its old output.
  if (tid >= TS_WARP_SIZE) return;
  auto pack2 = [](float a, float b) -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
  };
  uint16_t* op = p.out + static_cast<size_t>(ti) * p.out_ld + hv * D + d4;
  const uint2 yv = active ? *reinterpret_cast<const uint2*>(raw + d4) : *reinterpret_cast<const uint2*>(op);
  if (!EarlyGate || !active) read_z();
  const float y0 = __uint_as_float(yv.x << 16), y1 = __uint_as_float(yv.x & 0xffff0000u);
  const float y2 = __uint_as_float(yv.y << 16), y3 = __uint_as_float(yv.y & 0xffff0000u);
  const float y_tot = ts_warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
  const float y_inv = rsqrtf(y_tot * (1.0f / static_cast<float>(D)) + p.rms_eps);
  if (!EarlyGate || !active) {
    read_norm();
    activate();
  }
  *reinterpret_cast<uint2*>(op) =
      make_uint2(pack2((y0 * y_inv * w0) * act0,
                       (y1 * y_inv * w1) * act1),
                 pack2((y2 * y_inv * w2) * act2,
                       (y3 * y_inv * w3) * act3));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(512) gdn_recur_norm_kernel(Params p) {
  gdn_recur_norm<false>(p);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(1024) gdn_fused_step_kernel(Params p) {
  gdn_recur_norm<true>(p);
}

// Extra blocks each read one 16 KiB stripe (four rows). They never touch the
// recurrent state. Cache residency is only a hint for the next stream launch.
TS_GLOBAL void TS_LAUNCH_BOUNDS(1024) gdn_prefetch_kernel(Params p, const void* weights) {
  const unsigned b = ts_block_x();
  if (b < 16) {
    gdn_recur_norm<true, true>(p);
    return;
  }
#if defined(__HIP_DEVICE_COMPILE__)
  const auto* src = static_cast<const dev::u32x4*>(weights) + (b - 16) * 1024 + ts_thread_x();
  const dev::u32x4 a = src[0];
  __asm__ volatile("" : : "v"(a) : "memory");
#else
  (void)weights;
#endif
}

// Fused B=2..6 spec-verify conv1d+SiLU + Q/K L2-norm + recurrence + gated RMSNorm on gfx1201
// (rows == 1, save_steps != nullptr, k_heads == 16, v_heads == 32, head_dim == 128, conv_kernel == 4, gate_sigmoid).
// Grid: (16), Block: 1024 (32 wave32s, 1 block per K head owning both V heads hv = 2*hk and 2*hk+1).
// Eliminates the separate gdn_conv1d_silu_kernel launch (-30 launches/verify) and the p.qkv HBM roundtrip while
// keeping conv_state, save_steps conv checkpoints, ReplayRecord checkpoints, and p.out bit-exact with unfused passes.
TS_GLOBAL void TS_LAUNCH_BOUNDS(1024) gdn_verify_recur_norm_gfx12_kernel(Params p, int total_tokens) {
  static_assert(TS_WARP_SIZE == 32);
  constexpr int D = 128;

  TS_SHARED __attribute__((aligned(16))) float q_c[kMaxReplaySteps][D];
  TS_SHARED __attribute__((aligned(16))) float k_c[kMaxReplaySteps][D];
  TS_SHARED __attribute__((aligned(16))) float v_c[2][kMaxReplaySteps][D];
  TS_SHARED __attribute__((aligned(16))) uint16_t y_raw[2][kMaxReplaySteps][D];
  TS_SHARED float dec_c[2][kMaxReplaySteps];
  TS_SHARED float bet_c[2][kMaxReplaySteps];
  TS_SHARED float q_sq_s[kMaxReplaySteps][4];
  TS_SHARED float k_sq_s[kMaxReplaySteps][4];

  const int hk = static_cast<int>(ts_block_x());
  const int thread = static_cast<int>(ts_thread_x());
  const int side = thread >> 9;   // 0 or 1 (two V heads per K head)
  const int tid = thread & 511;   // 0..511 within V head
  const int hv = (hk << 1) + side;
  const int warp = tid >> 5;      // 0..15 within V head
  const int lane = tid & 31;
  if (hk >= p.k_heads) return;

  const int seq = p.row_seq[0];
  const int ntok = p.row_ntok[0];
  const int tok0 = p.row_tok0[0];
  const bool active = (seq >= 0 && seq < p.max_seqs && ntok > 0 && ntok <= kMaxReplaySteps);

  if (active) {
    const int dv = tid >> 2;
    const int sub = tid & 3;
    const int dk0 = sub * 32;
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

    // Preload S[32] for both V heads into registers while side 0 runs conv1d+SiLU and side 1 computes gates.
    dev::u32x4* s_v4 =
        reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
        static_cast<size_t>(hv) * (D * D / 8);
    float S[32];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      load_bf16x8(s_v4[g * 512 + tid], &S[g * 8]);
    }

    // Threads 0..511 run exact causal depthwise conv1d (k=4) + SiLU for Q_hk, K_hk, V_{2*hk}, V_{2*hk+1}
    // (1 channel/thread, 100% coalesced, zero inter-block sharing on conv_state or save_steps).
    if (side == 0) {
      const int group = tid >> 7;  // 0: Q_hk, 1: K_hk, 2: V_{2*hk}, 3: V_{2*hk+1}
      const int d = tid & 127;
      const int c = (group == 0)   ? (hk * D + d)
                    : (group == 1) ? ((p.k_heads + hk) * D + d)
                                   : ((2 * p.k_heads + (hk << 1) + (group - 2)) * D + d);

      uint16_t* state =
          reinterpret_cast<uint16_t*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.conv_offset);
      const uint2 wv = *reinterpret_cast<const uint2*>(p.conv_weight + static_cast<size_t>(c) * 4);
      const float w0 = __uint_as_float(wv.x << 16);
      const float w1 = __uint_as_float(wv.x & 0xffff0000u);
      const float w2 = __uint_as_float(wv.y << 16);
      const float w3 = __uint_as_float(wv.y & 0xffff0000u);

      uint16_t s0_b = state[0 * p.qkv_dim + c];
      uint16_t s1_b = state[1 * p.qkv_dim + c];
      uint16_t s2_b = state[2 * p.qkv_dim + c];
      float s0 = load_bf16(s0_b);
      float s1 = load_bf16(s1_b);
      float s2 = load_bf16(s2_b);

      for (int t = 0; t < ntok; ++t) {
        uint16_t* dst = p.qkv + static_cast<size_t>(tok0 + t) * p.qkv_ld + c;
        const uint16_t x_b = *dst;
        const float x = load_bf16(x_b);
        const float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        const uint16_t val_b = static_cast<uint16_t>(dev::to_bf16(dev::silu(y)));
        *dst = val_b;
        const float val = load_bf16(val_b);

        if (group == 0) {
          q_c[t][d] = val;
          const float wsum = ts_warp_sum(val * val);
          if (lane == 0) q_sq_s[t][warp] = wsum;
        } else if (group == 1) {
          k_c[t][d] = val;
          const float wsum = ts_warp_sum(val * val);
          if (lane == 0) k_sq_s[t][warp - 4] = wsum;
        } else {
          v_c[group - 2][t][d] = val;
        }

        s0 = s1;
        s1 = s2;
        s2 = x;
        s0_b = s1_b;
        s1_b = s2_b;
        s2_b = x_b;
        if (t < p.save_max_steps) {
          uint16_t* ckpt = reinterpret_cast<uint16_t*>(
              p.save_steps + static_cast<size_t>(t) * p.save_step_stride + p.conv_offset);
          ckpt[0 * p.qkv_dim + c] = s0_b;
          ckpt[1 * p.qkv_dim + c] = s1_b;
          ckpt[2 * p.qkv_dim + c] = s2_b;
        }
      }

      state[0 * p.qkv_dim + c] = s0_b;
      state[1 * p.qkv_dim + c] = s1_b;
      state[2 * p.qkv_dim + c] = s2_b;
    } else if (warp == 0) {
      // Compute decay and beta for both V heads (lanes 0..ntok-1 -> hv0, lanes 16..16+ntok-1 -> hv1).
      const int s_idx = lane >> 4;
      const int t = lane & 15;
      if (t < ntok) {
        const int hv_g = (hk << 1) + s_idx;
        const size_t ti = static_cast<size_t>(tok0 + t);
        const float a_log_val = p.a_log ? p.a_log[hv_g] : load_bf16(p.a_log_bf16[hv_g]);
        const float neg_exp_a = -expf(a_log_val);
        const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv_g] : load_bf16(p.dt_bias[hv_g]);
        const float a_in = load_bf16(p.a[ti * p.a_ld + hv_g]) + dt_b;
        const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
        dec_c[s_idx][t] = expf(neg_exp_a * sp);
        const float b_in = load_bf16(p.b[ti * p.b_ld + hv_g]);
        bet_c[s_idx][t] = 1.0f / (1.0f + expf(-b_in));
      }
    }
    ts_barrier();

    // Parallel Q/K L2-norm in LDS (zero HBM reads): side 0 warps 0..ntok-1 normalize Q, side 1 warps 0..ntok-1 normalize K.
    // XOR-swizzle each 32-float strip by (strip * 8) so the 4 recurrence lanes (sub = 0..3) hit distinct LDS banks.
    if (warp < ntok) {
      const int t = warp;
      const int d4 = lane * 4;
      const int d4_swiz = d4 ^ ((d4 >> 5) * 8);
      if (side == 0) {
        const float q_tot = q_sq_s[t][0] + q_sq_s[t][1] + q_sq_s[t][2] + q_sq_s[t][3];
        const float qs = rsqrtf(q_tot + 1e-6f) * q_scale;
        float4 qv = *reinterpret_cast<const float4*>(&q_c[t][d4]);
        ts_wave_barrier();
        *reinterpret_cast<float4*>(&q_c[t][d4_swiz]) = float4{qv.x * qs, qv.y * qs, qv.z * qs, qv.w * qs};
      } else {
        const float k_tot = k_sq_s[t][0] + k_sq_s[t][1] + k_sq_s[t][2] + k_sq_s[t][3];
        const float ks = rsqrtf(k_tot + 1e-6f);
        float4 kv = *reinterpret_cast<const float4*>(&k_c[t][d4]);
        ts_wave_barrier();
        *reinterpret_cast<float4*>(&k_c[t][d4_swiz]) = float4{kv.x * ks, kv.y * ks, kv.z * ks, kv.w * ks};
      }
    }
    ts_barrier();

    // Exact 4-lane recurrence across all ntok tokens for both V heads simultaneously with zero intra-loop barriers.
    auto* records = reinterpret_cast<ReplayRecord*>(p.save_steps + p.ssm_offset);
    const int sub_swiz = sub * 2;
    const int dv_swiz = dv ^ ((dv >> 5) * 8);
    for (int t = 0; t < ntok; ++t) {
      const float v_val = v_c[side][t][dv];
      const float decay = dec_c[side][t];
      const float beta = bet_c[side][t];
      const float4* ks4 = reinterpret_cast<const float4*>(k_c[t] + dk0);
      const float4* qs4 = reinterpret_cast<const float4*>(q_c[t] + dk0);

      float v_pred = 0.0f;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const float4 kv = ks4[g ^ sub_swiz];
        S[g * 4 + 0] *= decay; v_pred = fmaf(S[g * 4 + 0], kv.x, v_pred);
        S[g * 4 + 1] *= decay; v_pred = fmaf(S[g * 4 + 1], kv.y, v_pred);
        S[g * 4 + 2] *= decay; v_pred = fmaf(S[g * 4 + 2], kv.z, v_pred);
        S[g * 4 + 3] *= decay; v_pred = fmaf(S[g * 4 + 3], kv.w, v_pred);
      }
      v_pred += ts_shfl_xor(v_pred, 1);
      v_pred += ts_shfl_xor(v_pred, 2);

      const float delta = beta * (v_val - v_pred);
      float y_val = 0.0f;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const float4 kv = ks4[g ^ sub_swiz];
        const float4 qv = qs4[g ^ sub_swiz];
        S[g * 4 + 0] = fmaf(kv.x, delta, S[g * 4 + 0]); y_val = fmaf(S[g * 4 + 0], qv.x, y_val);
        S[g * 4 + 1] = fmaf(kv.y, delta, S[g * 4 + 1]); y_val = fmaf(S[g * 4 + 1], qv.y, y_val);
        S[g * 4 + 2] = fmaf(kv.z, delta, S[g * 4 + 2]); y_val = fmaf(S[g * 4 + 2], qv.z, y_val);
        S[g * 4 + 3] = fmaf(kv.w, delta, S[g * 4 + 3]); y_val = fmaf(S[g * 4 + 3], qv.w, y_val);
      }
      y_val += ts_shfl_xor(y_val, 1);
      y_val += ts_shfl_xor(y_val, 2);

      if (sub == 0) {
        y_raw[side][t][dv] = static_cast<uint16_t>(dev::to_bf16(y_val));
        if (t <= p.save_max_steps) {
          auto& rec = records[static_cast<size_t>(hv) * (p.save_max_steps + 1) + t];
          rec.key[dv] = k_c[t][dv_swiz];
          rec.delta[dv] = delta;
          if (dv == 0) rec.decay = decay;
        }
      }
    }
    ts_barrier();
  }

  // Fused gated RMSNorm across all total_tokens in parallel for both V heads (1 warp/token, bit-exact with gdn_out_norm_gate_kernel).
  if (warp >= total_tokens) return;
  const int ti = warp;
  const int d4 = lane * 4;
  uint16_t* op = p.out + static_cast<size_t>(ti) * p.out_ld + hv * D + d4;
  const uint16_t* zp = p.z + static_cast<size_t>(ti) * p.z_ld + hv * D + d4;
  const bool from_lds = active && ti >= tok0 && ti < tok0 + ntok;
  const uint2 yv = from_lds ? *reinterpret_cast<const uint2*>(&y_raw[side][ti - tok0][d4])
                            : *reinterpret_cast<const uint2*>(op);
  const uint2 zv = *reinterpret_cast<const uint2*>(zp);
  const float y0 = __uint_as_float(yv.x << 16), y1 = __uint_as_float(yv.x & 0xffff0000u);
  const float y2 = __uint_as_float(yv.y << 16), y3 = __uint_as_float(yv.y & 0xffff0000u);
  const float z0 = __uint_as_float(zv.x << 16), z1 = __uint_as_float(zv.x & 0xffff0000u);
  const float z2 = __uint_as_float(zv.y << 16), z3 = __uint_as_float(zv.y & 0xffff0000u);
  const float y_tot = ts_warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
  const float y_inv = rsqrtf(y_tot * (1.0f / static_cast<float>(D)) + p.rms_eps);
  float w0, w1, w2, w3;
  if (p.norm_weight_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(p.norm_weight_f32 + d4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const uint2 wb = *reinterpret_cast<const uint2*>(p.norm_weight + d4);
    w0 = __uint_as_float(wb.x << 16); w1 = __uint_as_float(wb.x & 0xffff0000u);
    w2 = __uint_as_float(wb.y << 16); w3 = __uint_as_float(wb.y & 0xffff0000u);
  }
  auto pack2 = [](float a, float b) -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
  };
  *reinterpret_cast<uint2*>(op) =
      make_uint2(pack2((y0 * y_inv * w0) * gdn_gate_act(z0, p.gate_sigmoid),
                       (y1 * y_inv * w1) * gdn_gate_act(z1, p.gate_sigmoid)),
                 pack2((y2 * y_inv * w2) * gdn_gate_act(z2, p.gate_sigmoid),
                       (y3 * y_inv * w3) * gdn_gate_act(z3, p.gate_sigmoid)));
}
#endif

// Prefill/verify pre-pass: L2-normalize Q (* 1/sqrt(128)) and K in-place in p.qkv (1 wave/head-tok, vectorized, zero barriers).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdn_qk_l2norm_kernel(Params p, int total_tokens) {
  constexpr int D = 128;
  constexpr int kWarpsPerBlk = 128 / TS_WARP_SIZE;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid & (TS_WARP_SIZE - 1);
  const int item = static_cast<int>(ts_block_x()) * kWarpsPerBlk + warp;
  const int total = p.k_heads * total_tokens;
  if (item >= total) return;
  const int ti = item / p.k_heads;
  const int hk = item - ti * p.k_heads;
  uint16_t* qkv_t = p.qkv + static_cast<size_t>(ti) * p.qkv_ld;
  auto pack2 = [](float a, float b) -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
  };
  if constexpr (TS_WARP_SIZE == 32) {
    const int d4 = lane * 4;
    uint16_t* qp = qkv_t + hk * D + d4;
    uint16_t* kp = qkv_t + (p.k_heads + hk) * D + d4;
    const uint2 qv = *reinterpret_cast<const uint2*>(qp);
    const uint2 kv = *reinterpret_cast<const uint2*>(kp);
    const float q0 = __uint_as_float(qv.x << 16), q1 = __uint_as_float(qv.x & 0xffff0000u);
    const float q2 = __uint_as_float(qv.y << 16), q3 = __uint_as_float(qv.y & 0xffff0000u);
    const float k0 = __uint_as_float(kv.x << 16), k1 = __uint_as_float(kv.x & 0xffff0000u);
    const float k2 = __uint_as_float(kv.y << 16), k3 = __uint_as_float(kv.y & 0xffff0000u);
    const float q_tot = ts_warp_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3))));
    const float k_tot = ts_warp_sum(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
    const float qs = rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f;
    const float ks = rsqrtf(k_tot + 1e-6f);
    *reinterpret_cast<uint2*>(qp) = make_uint2(pack2(q0 * qs, q1 * qs), pack2(q2 * qs, q3 * qs));
    *reinterpret_cast<uint2*>(kp) = make_uint2(pack2(k0 * ks, k1 * ks), pack2(k2 * ks, k3 * ks));
  } else {
    const int d2 = lane * 2;
    uint16_t* qp = qkv_t + hk * D + d2;
    uint16_t* kp = qkv_t + (p.k_heads + hk) * D + d2;
    const uint32_t qv = *reinterpret_cast<const uint32_t*>(qp);
    const uint32_t kv = *reinterpret_cast<const uint32_t*>(kp);
    const float q0 = __uint_as_float(qv << 16), q1 = __uint_as_float(qv & 0xffff0000u);
    const float k0 = __uint_as_float(kv << 16), k1 = __uint_as_float(kv & 0xffff0000u);
    const float q_tot = ts_warp_sum(fmaf(q0, q0, q1 * q1));
    const float k_tot = ts_warp_sum(fmaf(k0, k0, k1 * k1));
    const float qs = rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f;
    const float ks = rsqrtf(k_tot + 1e-6f);
    *reinterpret_cast<uint32_t*>(qp) = pack2(q0 * qs, q1 * qs);
    *reinterpret_cast<uint32_t*>(kp) = pack2(k0 * ks, k1 * ks);
  }
}

// 128-bit vectorized Q/K L2-norm for head_dim == 128 (16 lanes/item, 8 items/block, uint4 loads/stores).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdn_qk_l2norm_vec4_kernel(Params p, int total_tokens) {
  constexpr int D = 128;
  const int tid = static_cast<int>(ts_thread_x());
  const int sub_w = tid >> 4;
  const int lane16 = tid & 15;
  const int item = static_cast<int>(ts_block_x()) * 8 + sub_w;
  const int total = p.k_heads * total_tokens;
  const bool valid = (item < total);
  uint16_t* qp = nullptr;
  uint16_t* kp = nullptr;
  float q[8], k[8];
  float q_sq = 0.0f, k_sq = 0.0f;
  if (valid) {
    const int ti = item / p.k_heads;
    const int hk = item - ti * p.k_heads;
    uint16_t* qkv_t = p.qkv + static_cast<size_t>(ti) * p.qkv_ld;
    const int d8 = lane16 * 8;
    qp = qkv_t + hk * D + d8;
    kp = qkv_t + (p.k_heads + hk) * D + d8;
    const uint4 qv = *reinterpret_cast<const uint4*>(qp);
    const uint4 kv = *reinterpret_cast<const uint4*>(kp);
    load_bf16x8(dev::u32x4{qv.x, qv.y, qv.z, qv.w}, q);
    load_bf16x8(dev::u32x4{kv.x, kv.y, kv.z, kv.w}, k);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q_sq = fmaf(q[i], q[i], q_sq);
      k_sq = fmaf(k[i], k[i], k_sq);
    }
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    q_sq += ts_shfl_xor(q_sq, off);
    k_sq += ts_shfl_xor(k_sq, off);
  }
  if (!valid) return;
  const float qs = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f;
  const float ks = rsqrtf(k_sq + 1e-6f);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q[i] *= qs;
    k[i] *= ks;
  }
  const dev::u32x4 qo = pack_bf16x8(q);
  const dev::u32x4 ko = pack_bf16x8(k);
  *reinterpret_cast<uint4*>(qp) = make_uint4(qo[0], qo[1], qo[2], qo[3]);
  *reinterpret_cast<uint4*>(kp) = make_uint4(ko[0], ko[1], ko[2], ko[3]);
}

// Chunked zero-barrier recurrence templated on kDvSplit (1, 2, 4, or 8):
// - kDvSplit=1 (512 threads/CTA) for batched decode/verify (rows >= 4): zero redundant Q/K loads.
// - kDvSplit=8 (64 threads/CTA -> 384 CTAs on 1 seq) for prefill: saturates all SMs with low wave tail.
// - kDvSplit=4, kChunk=8 (128 threads/CTA -> 1,536 CTAs on 8 seqs, 8 KB smem) for batched MTP verify.
template <int kDvSplit, int kChunk = 16, bool kNoReplay = false, bool kSwizzle = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(512 / kDvSplit) gdn_recurrence_128_prefill_kernel(Params p) {
  static_assert(!kSwizzle || kNoReplay, "Replay reads require linear K storage");
  constexpr int D = 128;
  constexpr int kThreads = 512 / kDvSplit;
  constexpr int kDvPerBlk = D / kDvSplit;
  TS_SHARED __attribute__((aligned(16))) float q_c[kChunk][D];
  TS_SHARED __attribute__((aligned(16))) float k_c[kChunk][D];
  TS_SHARED __attribute__((aligned(16))) float v_c[kChunk][kDvPerBlk];
  TS_SHARED float dec_c[kChunk];
  TS_SHARED float bet_c[kChunk];

  const int bx = static_cast<int>(ts_block_x());
  const int hv = bx / kDvSplit;
  const int dv_blk = bx % kDvSplit;
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int tid_512 = dv_blk * kThreads + tid;
  const int dv_local = tid >> 2;
  const int dv = dv_blk * kDvPerBlk + dv_local;
  const int sub = tid & 3;
  const int dk0 = sub * 32;
  if (hv >= p.v_heads || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);

  dev::u32x4* s_v4 =
      reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
      static_cast<size_t>(hv) * (D * D / 8);

  float S[32];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#if defined(TS_DEVICE_CUDA)
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(&s_v4[g * 512 + tid_512]));
    load_bf16x8(dev::u32x4{v.x, v.y, v.z, v.w}, &S[g * 8]);
#else
    load_bf16x8(s_v4[g * 512 + tid_512], &S[g * 8]);
#endif
  }

  for (int t0 = 0; t0 < ntok; t0 += kChunk) {
    const int nc = (t0 + kChunk <= ntok) ? kChunk : (ntok - t0);
    // Vectorized 16-byte (8x bf16) cooperative load of Q and K into LDS.
    for (int idx8 = tid; idx8 < nc * (D / 8); idx8 += kThreads) {
      const int c = idx8 >> 4;
      const int d8 = (idx8 & 15) * 8;
      // Four lanes consume consecutive 32-float strips. Shift each strip's
      // 8-float groups to distinct LDS banks and undo the XOR on float4 reads.
      const int lds8 = kSwizzle ? (d8 ^ ((d8 >> 5) * 8)) : d8;
      const uint16_t* qkv_t = p.qkv + static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld;
      float qtmp[8], ktmp[8];
      load_bf16x8(*reinterpret_cast<const dev::u32x4*>(qkv_t + q_base + d8), qtmp);
      load_bf16x8(*reinterpret_cast<const dev::u32x4*>(qkv_t + k_base + d8), ktmp);
      *reinterpret_cast<float4*>(&q_c[c][lds8]) = float4{qtmp[0], qtmp[1], qtmp[2], qtmp[3]};
      *reinterpret_cast<float4*>(&q_c[c][lds8 + 4]) = float4{qtmp[4], qtmp[5], qtmp[6], qtmp[7]};
      *reinterpret_cast<float4*>(&k_c[c][lds8]) = float4{ktmp[0], ktmp[1], ktmp[2], ktmp[3]};
      *reinterpret_cast<float4*>(&k_c[c][lds8 + 4]) = float4{ktmp[4], ktmp[5], ktmp[6], ktmp[7]};
    }
    // Cooperative preload of V[nc][kDvPerBlk] into LDS (eliminates per-token global stall).
    for (int idx = tid; idx < nc * kDvPerBlk; idx += kThreads) {
      const int c = idx / kDvPerBlk;
      const int dvl = idx % kDvPerBlk;
      const size_t ti = static_cast<size_t>(tok0 + t0 + c);
      v_c[c][dvl] = load_bf16(p.qkv[ti * p.qkv_ld + v_base + dv_blk * kDvPerBlk + dvl]);
    }
    if (tid < nc) {
      const size_t ti = static_cast<size_t>(tok0 + t0 + tid);
      const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
      const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
      dec_c[tid] = expf(neg_exp_a * sp);
      const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
      bet_c[tid] = 1.0f / (1.0f + expf(-b_in));
    }
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const size_t ti = static_cast<size_t>(tok0 + t0 + c);
      const float v_val = v_c[c][dv_local];
      const float decay = dec_c[c];
      const float beta = bet_c[c];
      const float4* ks4 = reinterpret_cast<const float4*>(k_c[c] + dk0);
      const float4* qs4 = reinterpret_cast<const float4*>(q_c[c] + dk0);

      float v_pred = 0.0f;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const float4 kv = ks4[kSwizzle ? (g ^ (sub * 2)) : g];
        S[g * 4 + 0] *= decay; v_pred = fmaf(S[g * 4 + 0], kv.x, v_pred);
        S[g * 4 + 1] *= decay; v_pred = fmaf(S[g * 4 + 1], kv.y, v_pred);
        S[g * 4 + 2] *= decay; v_pred = fmaf(S[g * 4 + 2], kv.z, v_pred);
        S[g * 4 + 3] *= decay; v_pred = fmaf(S[g * 4 + 3], kv.w, v_pred);
      }
      v_pred += ts_shfl_xor(v_pred, 1);
      v_pred += ts_shfl_xor(v_pred, 2);

      const float delta = beta * (v_val - v_pred);
      float y_val = 0.0f;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const float4 kv = ks4[kSwizzle ? (g ^ (sub * 2)) : g];
        const float4 qv = qs4[kSwizzle ? (g ^ (sub * 2)) : g];
        S[g * 4 + 0] = fmaf(kv.x, delta, S[g * 4 + 0]); y_val = fmaf(S[g * 4 + 0], qv.x, y_val);
        S[g * 4 + 1] = fmaf(kv.y, delta, S[g * 4 + 1]); y_val = fmaf(S[g * 4 + 1], qv.y, y_val);
        S[g * 4 + 2] = fmaf(kv.z, delta, S[g * 4 + 2]); y_val = fmaf(S[g * 4 + 2], qv.z, y_val);
        S[g * 4 + 3] = fmaf(kv.w, delta, S[g * 4 + 3]); y_val = fmaf(S[g * 4 + 3], qv.w, y_val);
      }
      y_val += ts_shfl_xor(y_val, 1);
      y_val += ts_shfl_xor(y_val, 2);

      if (sub == 0) {
        p.out[ti * p.out_ld + hv * D + dv] = static_cast<uint16_t>(dev::to_bf16(y_val));
      }
      const int t = t0 + c;
      if (!kNoReplay && p.save_steps && t <= p.save_max_steps) {
        if (sub == 0) {
          auto* records = reinterpret_cast<ReplayRecord*>(
              p.save_steps + static_cast<size_t>(row * p.save_max_steps) * p.save_step_stride + p.ssm_offset);
          auto& rec = records[static_cast<size_t>(hv) * (p.save_max_steps + 1) + t];
          rec.key[dv] = k_c[c][dv];
          rec.delta[dv] = delta;
          if (dv == 0) rec.decay = decay;
        }
      }
    }
    if (t0 + kChunk < ntok) ts_barrier();
  }

  if (kNoReplay || !p.save_steps) {
#pragma unroll
    for (int g = 0; g < 4; ++g) s_v4[g * 512 + tid_512] = pack_bf16x8(&S[g * 8]);
  }
}

// Chunkwise WY-representation Tensor Core GDN prefill (C=32, D=128, 4-way dv-split = 192 CTAs/seq).
// Uses sm_80+ BF16 mma.sync.aligned.m16n8k16 to turn 32 sequential rank-1 delta-rule updates into
// chunk-level GEMMs (T = (I + tril(beta * exp(G_t - G_j) * K K^T))^{-1}), reducing sequential steps 32x.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdn_wy_prefill_kernel(Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 128;
  constexpr int C = 32;
  constexpr int kDvPerBlk = 32;

  TS_SHARED uint16_t q_s[C][D + 8];
  TS_SHARED uint16_t k_s[C][D + 8];
  TS_SHARED uint16_t w_s[C][D + 8];
  TS_SHARED uint16_t s_s[kDvPerBlk][D + 8];
  TS_SHARED uint16_t v_s[C][kDvPerBlk + 8];
  TS_SHARED uint16_t u_s[C][kDvPerBlk + 8];
  TS_SHARED float A_s[C][C + 2];
  TS_SHARED uint16_t T_s[C][C + 8];
  TS_SHARED float G_s[C];
  TS_SHARED float bet_s[C];

  const int bx = static_cast<int>(ts_block_x());
  const int hv = bx >> 2;
  const int dv_blk = bx & 3;
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;  // 0..7
  const int t4_lane = lane & 3;  // 0..3
  const int tid_512 = dv_blk * 128 + tid;
  if (hv >= p.v_heads || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D + dv_blk * kDvPerBlk;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);

  auto pack2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  };
  auto mma16x8x16 = [](float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  };
  auto ldm_x4 = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 15) * stride + (lane >> 4) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
  };
  auto ldm_x2 = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1) {
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 7) * stride + ((lane >> 3) & 1) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
  };
  auto ldm_x4_t = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const int m = lane >> 3;
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(base + ((m >> 1) * 8 + (lane & 7)) * stride + (m & 1) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
  };
  auto ldm_x2_t = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 15) * stride));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
  };

  // Load initial BF16 state S [32 dv][128 dk] from s_v4 into s_s and FP32 registers S_f[2][4][4].
  dev::u32x4* s_v4 =
      reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
      static_cast<size_t>(hv) * (D * D / 8);
  {
    const int dv_l = tid >> 2;
    const int dk0 = (tid & 3) * 32;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const dev::u32x4 v = s_v4[g * 512 + tid_512];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        s_s[dv_l][dk0 + g * 8 + 2 * i] = static_cast<uint16_t>(v[i] & 0xffffu);
        s_s[dv_l][dk0 + g * 8 + 2 * i + 1] = static_cast<uint16_t>(v[i] >> 16);
      }
    }
  }
  ts_barrier();

  float S_f[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = mt * 16 + g_lane;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = warp * 32 + nt * 8 + 2 * t4_lane;
      S_f[mt][nt][0] = load_bf16(s_s[r0][c0]);
      S_f[mt][nt][1] = load_bf16(s_s[r0][c0 + 1]);
      S_f[mt][nt][2] = load_bf16(s_s[r1][c0]);
      S_f[mt][nt][3] = load_bf16(s_s[r1][c0 + 1]);
    }
  }

  for (int t0 = 0; t0 < ntok; t0 += C) {
    const int nc = (t0 + C <= ntok) ? C : (ntok - t0);

    // 1. Load Q [32, 128], K [32, 128], V [32, 32], and compute cumulative log-decay G_s & bet_s.
    for (int idx = tid; idx < C * D; idx += 128) {
      const int c = idx >> 7;
      const int d = idx & 127;
      if (c < nc) {
        const uint16_t* qkv_t = p.qkv + static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld;
        q_s[c][d] = qkv_t[q_base + d];
        k_s[c][d] = qkv_t[k_base + d];
      } else {
        q_s[c][d] = 0u;
        k_s[c][d] = 0u;
      }
    }
    for (int idx = tid; idx < C * kDvPerBlk; idx += 128) {
      const int c = idx >> 5;
      const int d = idx & 31;
      v_s[c][d] = (c < nc) ? p.qkv[static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld + v_base + d] : 0u;
    }
    if (warp == 0) {
      float gv = 0.0f;
      float bv = 0.0f;
      if (lane < nc) {
        const size_t ti = static_cast<size_t>(tok0 + t0 + lane);
        const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
        const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
        gv = neg_exp_a * sp;
        const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
        bv = 1.0f / (1.0f + expf(-b_in));
      }
      // Inclusive prefix sum across 32 lanes.
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, gv, off);
        if (lane >= off) gv += up;
      }
      G_s[lane] = gv;
      bet_s[lane] = bv;
    }
    ts_barrier();

    // 2. A_s = strictly lower-triangular beta_t * exp(G_t - G_j) * (K * K^T) via Tensor Cores.
    {
      const int nt = warp;  // warp w computes cols [w*8 .. w*8+7] for both M-tiles (0..15 and 16..31)
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0 = mt * 16 + g_lane;
        const int r1 = r0 + 8;
        const int br = nt * 8 + g_lane;
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&k_s[r0][kk + 2 * t4_lane]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&k_s[r1][kk + 2 * t4_lane]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&k_s[r0][kk + 8 + 2 * t4_lane]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&k_s[r1][kk + 8 + 2 * t4_lane]);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_s[br][kk + 2 * t4_lane]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_s[br][kk + 8 + 2 * t4_lane]);
          mma16x8x16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int c0 = nt * 8 + 2 * t4_lane;
        const int c1 = c0 + 1;
        A_s[r0][c0] = (c0 < r0) ? (bet_s[r0] * expf(G_s[r0] - G_s[c0]) * d0) : 0.0f;
        A_s[r0][c1] = (c1 < r0) ? (bet_s[r0] * expf(G_s[r0] - G_s[c1]) * d1) : 0.0f;
        A_s[r1][c0] = (c0 < r1) ? (bet_s[r1] * expf(G_s[r1] - G_s[c0]) * d2) : 0.0f;
        A_s[r1][c1] = (c1 < r1) ? (bet_s[r1] * expf(G_s[r1] - G_s[c1]) * d3) : 0.0f;
      }
    }
    ts_barrier();

    // 3. Invert T = (I + A)^{-1} in-place in A_s (unit lower-triangular, 1 warp, 31 syncwarps).
    if (warp == 0) {
      const int j = lane;
      // Row 0: T[0, 0] = 1, T[0, j>0] = 0.
      A_s[0][j] = (j == 0) ? 1.0f : 0.0f;
      __syncwarp();
      for (int i = 1; i < C; ++i) {
        float val = 0.0f;
        if (j == i) {
          val = 1.0f;
        } else if (j < i) {
          float sum = -A_s[i][j];
          for (int m = j + 1; m < i; ++m) sum = fmaf(-A_s[i][m], A_s[m][j], sum);
          val = sum;
        }
        __syncwarp();
        A_s[i][j] = val;
        __syncwarp();
      }
    }
    ts_barrier();

    // 4a. Build T_w[t, j] = T[t, j] * bet_s[j] * exp(G_s[j]) in T_s (BF16), then W = T_w * K -> w_s [32, 128].
    for (int idx = tid; idx < C * C; idx += 128) {
      const int i = idx >> 5;
      const int j = idx & 31;
      const float tw = (j <= i) ? (A_s[i][j] * bet_s[j] * expf(G_s[j])) : 0.0f;
      T_s[i][j] = static_cast<uint16_t>(dev::to_bf16(tw));
    }
    ts_barrier();
    {
      // W [32, 128] = T_s [32, 32] @ k_s [32, 128]: warp w owns 4 N-tiles (cols w*32 .. w*32+31).
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + g_lane;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          const int col = warp * 32 + nt * 8 + g_lane;
#pragma unroll
          for (int kk = 0; kk < C; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&T_s[r0][kk + 2 * t4_lane]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&T_s[r1][kk + 2 * t4_lane]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&T_s[r0][kk + 8 + 2 * t4_lane]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&T_s[r1][kk + 8 + 2 * t4_lane]);
            const uint32_t b0 = pack2(k_s[kk + 2 * t4_lane][col], k_s[kk + 2 * t4_lane + 1][col]);
            const uint32_t b1 = pack2(k_s[kk + 8 + 2 * t4_lane][col], k_s[kk + 8 + 2 * t4_lane + 1][col]);
            mma16x8x16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          }
          const int c0 = warp * 32 + nt * 8 + 2 * t4_lane;
          w_s[r0][c0] = static_cast<uint16_t>(dev::to_bf16(d0));
          w_s[r0][c0 + 1] = static_cast<uint16_t>(dev::to_bf16(d1));
          w_s[r1][c0] = static_cast<uint16_t>(dev::to_bf16(d2));
          w_s[r1][c0 + 1] = static_cast<uint16_t>(dev::to_bf16(d3));
        }
      }
    }
    ts_barrier();

    // 4b. Build T_u[t, j] = T[t, j] * bet_s[j] in T_s (BF16), then U = T_u * V - W * S^T -> u_s [32, 32].
    for (int idx = tid; idx < C * C; idx += 128) {
      const int i = idx >> 5;
      const int j = idx & 31;
      const float tu = (j <= i) ? (A_s[i][j] * bet_s[j]) : 0.0f;
      T_s[i][j] = static_cast<uint16_t>(dev::to_bf16(tu));
    }
    ts_barrier();
    {
      const int nt = warp;
      const int col = nt * 8 + g_lane;
      const int c0 = nt * 8 + 2 * t4_lane;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + g_lane;
        const int r1 = r0 + 8;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < C; kk += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&T_s[r0][kk + 2 * t4_lane]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&T_s[r1][kk + 2 * t4_lane]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&T_s[r0][kk + 8 + 2 * t4_lane]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&T_s[r1][kk + 8 + 2 * t4_lane]);
          const uint32_t b0 = pack2(v_s[kk + 2 * t4_lane][col], v_s[kk + 2 * t4_lane + 1][col]);
          const uint32_t b1 = pack2(v_s[kk + 8 + 2 * t4_lane][col], v_s[kk + 8 + 2 * t4_lane + 1][col]);
          mma16x8x16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
        }
        float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w_s[r0][kk + 2 * t4_lane]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w_s[r1][kk + 2 * t4_lane]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w_s[r0][kk + 8 + 2 * t4_lane]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w_s[r1][kk + 8 + 2 * t4_lane]);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_s[col][kk + 2 * t4_lane]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_s[col][kk + 8 + 2 * t4_lane]);
          mma16x8x16(ws0, ws1, ws2, ws3, a0, a1, a2, a3, b0, b1);
        }
        u_s[r0][c0] = static_cast<uint16_t>(dev::to_bf16(u0 - ws0));
        u_s[r0][c0 + 1] = static_cast<uint16_t>(dev::to_bf16(u1 - ws1));
        u_s[r1][c0] = static_cast<uint16_t>(dev::to_bf16(u2 - ws2));
        u_s[r1][c0 + 1] = static_cast<uint16_t>(dev::to_bf16(u3 - ws3));
      }
    }
    ts_barrier();

    // 5. Compute M_qk = tril(exp(G_t - G_j) * (Q * K^T)) in T_s (BF16), and Y = Q_dec * S^T + M_qk * U -> p.out.
    {
      const int nt = warp;
      const int br = nt * 8 + g_lane;
      const int c0 = nt * 8 + 2 * t4_lane;
      const int c1 = c0 + 1;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + g_lane;
        const int r1 = r0 + 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_s[r0][kk + 2 * t4_lane]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_s[r1][kk + 2 * t4_lane]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_s[r0][kk + 8 + 2 * t4_lane]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_s[r1][kk + 8 + 2 * t4_lane]);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_s[br][kk + 2 * t4_lane]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_s[br][kk + 8 + 2 * t4_lane]);
          mma16x8x16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        T_s[r0][c0] = static_cast<uint16_t>(dev::to_bf16((c0 <= r0) ? (expf(G_s[r0] - G_s[c0]) * d0) : 0.0f));
        T_s[r0][c1] = static_cast<uint16_t>(dev::to_bf16((c1 <= r0) ? (expf(G_s[r0] - G_s[c1]) * d1) : 0.0f));
        T_s[r1][c0] = static_cast<uint16_t>(dev::to_bf16((c0 <= r1) ? (expf(G_s[r1] - G_s[c0]) * d2) : 0.0f));
        T_s[r1][c1] = static_cast<uint16_t>(dev::to_bf16((c1 <= r1) ? (expf(G_s[r1] - G_s[c1]) * d3) : 0.0f));
      }
    }
    ts_barrier();
    {
      const int nt = warp;
      const int col = nt * 8 + g_lane;
      const int c0 = nt * 8 + 2 * t4_lane;
      const int dv0 = dv_blk * kDvPerBlk + c0;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + g_lane;
        const int r1 = r0 + 8;
        float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_s[r0][kk + 2 * t4_lane]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_s[r1][kk + 2 * t4_lane]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_s[r0][kk + 8 + 2 * t4_lane]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_s[r1][kk + 8 + 2 * t4_lane]);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_s[col][kk + 2 * t4_lane]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_s[col][kk + 8 + 2 * t4_lane]);
          mma16x8x16(qs0, qs1, qs2, qs3, a0, a1, a2, a3, b0, b1);
        }
        const float er0 = expf(G_s[r0]);
        const float er1 = expf(G_s[r1]);
        float y0 = qs0 * er0, y1 = qs1 * er0, y2 = qs2 * er1, y3 = qs3 * er1;
#pragma unroll
        for (int kk = 0; kk < C; kk += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&T_s[r0][kk + 2 * t4_lane]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&T_s[r1][kk + 2 * t4_lane]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&T_s[r0][kk + 8 + 2 * t4_lane]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&T_s[r1][kk + 8 + 2 * t4_lane]);
          const uint32_t b0 = pack2(u_s[kk + 2 * t4_lane][col], u_s[kk + 2 * t4_lane + 1][col]);
          const uint32_t b1 = pack2(u_s[kk + 8 + 2 * t4_lane][col], u_s[kk + 8 + 2 * t4_lane + 1][col]);
          mma16x8x16(y0, y1, y2, y3, a0, a1, a2, a3, b0, b1);
        }
        if (r0 < nc) {
          const size_t ti0 = static_cast<size_t>(tok0 + t0 + r0);
          p.out[ti0 * p.out_ld + hv * D + dv0] = static_cast<uint16_t>(dev::to_bf16(y0));
          p.out[ti0 * p.out_ld + hv * D + dv0 + 1] = static_cast<uint16_t>(dev::to_bf16(y1));
        }
        if (r1 < nc) {
          const size_t ti1 = static_cast<size_t>(tok0 + t0 + r1);
          p.out[ti1 * p.out_ld + hv * D + dv0] = static_cast<uint16_t>(dev::to_bf16(y2));
          p.out[ti1 * p.out_ld + hv * D + dv0 + 1] = static_cast<uint16_t>(dev::to_bf16(y3));
        }
      }
    }
    ts_barrier();

    // 6. Scale K_dec[j, d] = exp(G_{nc-1} - G_j) * k_s[j, d] in-place in k_s, then S = exp(G_{nc-1}) * S + U^T * K_dec.
    const float g_end = G_s[nc - 1];
    const float exp_end = expf(g_end);
    for (int idx = tid; idx < C * D; idx += 128) {
      const int c = idx >> 7;
      const int d = idx & 127;
      const float sc = (c < nc) ? expf(g_end - G_s[c]) : 0.0f;
      k_s[c][d] = static_cast<uint16_t>(dev::to_bf16(load_bf16(k_s[c][d]) * sc));
    }
    ts_barrier();
    {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + g_lane;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = warp * 32 + nt * 8 + g_lane;
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
          for (int kk = 0; kk < C; kk += 16) {
            const uint32_t a0 = pack2(u_s[kk + 2 * t4_lane][r0], u_s[kk + 2 * t4_lane + 1][r0]);
            const uint32_t a1 = pack2(u_s[kk + 2 * t4_lane][r1], u_s[kk + 2 * t4_lane + 1][r1]);
            const uint32_t a2 = pack2(u_s[kk + 8 + 2 * t4_lane][r0], u_s[kk + 8 + 2 * t4_lane + 1][r0]);
            const uint32_t a3 = pack2(u_s[kk + 8 + 2 * t4_lane][r1], u_s[kk + 8 + 2 * t4_lane + 1][r1]);
            const uint32_t b0 = pack2(k_s[kk + 2 * t4_lane][col], k_s[kk + 2 * t4_lane + 1][col]);
            const uint32_t b1 = pack2(k_s[kk + 8 + 2 * t4_lane][col], k_s[kk + 8 + 2 * t4_lane + 1][col]);
            mma16x8x16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          }
          S_f[mt][nt][0] = fmaf(exp_end, S_f[mt][nt][0], d0);
          S_f[mt][nt][1] = fmaf(exp_end, S_f[mt][nt][1], d1);
          S_f[mt][nt][2] = fmaf(exp_end, S_f[mt][nt][2], d2);
          S_f[mt][nt][3] = fmaf(exp_end, S_f[mt][nt][3], d3);
          const int c0 = warp * 32 + nt * 8 + 2 * t4_lane;
          s_s[r0][c0] = static_cast<uint16_t>(dev::to_bf16(S_f[mt][nt][0]));
          s_s[r0][c0 + 1] = static_cast<uint16_t>(dev::to_bf16(S_f[mt][nt][1]));
          s_s[r1][c0] = static_cast<uint16_t>(dev::to_bf16(S_f[mt][nt][2]));
          s_s[r1][c0 + 1] = static_cast<uint16_t>(dev::to_bf16(S_f[mt][nt][3]));
        }
      }
    }
    ts_barrier();
  }

  // Write final BF16 state back to s_v4 in exact 512-thread layout.
  {
    const int dv_l = tid >> 2;
    const int dk0 = (tid & 3) * 32;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      dev::u32x4 v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = pack2(s_s[dv_l][dk0 + g * 8 + 2 * i], s_s[dv_l][dk0 + g * 8 + 2 * i + 1]);
      }
      s_v4[g * 512 + tid_512] = v;
    }
  }
#else
  (void)p;
#endif
}

// 2-Pass Parallel Chunkwise WY Prefill (C=32, D=128, rows == 1, !save_steps):
// Pass 1: Parallel across all (v_heads, nchunks) -> computes G, T=(I+A)^{-1}, W=T_w*K, U_raw=T_u*V, M_qk.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128)
gdn_wy_prep_kernel(Params p, int nchunks, uint16_t* W_buf, uint16_t* U_buf, uint16_t* M_buf, float* G_buf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 128;
  constexpr int C = 32;

  // Alias q_s and v_s into qv_s -> total static smem = 24.0 KB (2 CTAs/SM -> 2x occupancy!).
  TS_SHARED uint16_t qv_s[C][D + 8];
  TS_SHARED uint16_t k_s[C][D + 8];
  TS_SHARED float A_s[C][C + 2];
  TS_SHARED uint16_t T_s[C][C + 8];
  TS_SHARED float G_s[C];
  TS_SHARED float bet_s[C];
  TS_SHARED float bet_exp_g_s[C];

  const int hv = static_cast<int>(ts_block_x());
  const int ch = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  if (hv >= p.v_heads || ch >= nchunks) return;
  const int seq = p.row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[0];
  const int t0 = ch * C;
  if (t0 >= ntok) return;
  const int nc = (t0 + C <= ntok) ? C : (ntok - t0);
  const int tok0 = p.row_tok0[0];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);

  auto pack2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  };
  auto mma16x8x16 = [](float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  };
  auto ldm_x4 = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 15) * stride + (lane >> 4) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
  };
  auto ldm_x2 = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1) {
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 7) * stride + ((lane >> 3) & 1) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
  };
  auto ldm_x2_t = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 15) * stride));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
  };

#pragma unroll
  for (int vidx = tid; vidx < (C * D) / 8; vidx += 128) {
    const int c = vidx >> 4;
    const int d = (vidx & 15) * 8;
    if (c < nc) {
      const uint16_t* qkv_t = p.qkv + static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld;
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][d]) = *reinterpret_cast<const dev::u32x4*>(qkv_t + q_base + d);
      *reinterpret_cast<dev::u32x4*>(&k_s[c][d]) = *reinterpret_cast<const dev::u32x4*>(qkv_t + k_base + d);
    } else {
      const dev::u32x4 z{0, 0, 0, 0};
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][d]) = z;
      *reinterpret_cast<dev::u32x4*>(&k_s[c][d]) = z;
    }
  }
  const size_t chunk_id = static_cast<size_t>(hv) * nchunks + ch;
  if (warp == 0) {
    float gv = 0.0f, bv = 0.0f;
    if (lane < nc) {
      const size_t ti = static_cast<size_t>(tok0 + t0 + lane);
      const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
      const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));
      gv = neg_exp_a * sp;
      const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
      bv = 1.0f / (1.0f + expf(-b_in));
    }
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float up = __shfl_up_sync(0xffffffffu, gv, off);
      if (lane >= off) gv += up;
    }
    G_s[lane] = gv;
    bet_s[lane] = bv;
    bet_exp_g_s[lane] = bv * expf(gv);
    G_buf[chunk_id * C + lane] = gv;
  }
  ts_barrier();

  // A_s = tril(beta_t * exp(G_t - G_j) * K * K^T) and M_qk = tril(exp(G_t - G_j) * Q * K^T)
  // Skip strictly upper-triangular tiles (mt == 0 && nt >= 2).
  {
    uint16_t* m_dst = M_buf + chunk_id * (C * C);
    const int nt = warp;
    const int c0 = nt * 8 + 2 * t4_lane;
    const int c1 = c0 + 1;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = mt * 16 + g_lane;
      const int r1 = r0 + 8;
      if (mt == 0 && nt >= 2) {
        A_s[r0][c0] = 0.0f;
        A_s[r0][c1] = 0.0f;
        A_s[r1][c0] = 0.0f;
        A_s[r1][c1] = 0.0f;
        *reinterpret_cast<uint32_t*>(&m_dst[r0 * C + c0]) = 0u;
        *reinterpret_cast<uint32_t*>(&m_dst[r1 * C + c0]) = 0u;
        continue;
      }
      float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
      float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
#pragma unroll
      for (int kk = 0; kk < D; kk += 16) {
        uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3, b0, b1;
        ldm_x2(&k_s[nt * 8][kk], D + 8, b0, b1);
        ldm_x4(&k_s[mt * 16][kk], D + 8, ka0, ka1, ka2, ka3);
        mma16x8x16(dk0, dk1, dk2, dk3, ka0, ka1, ka2, ka3, b0, b1);
        ldm_x4(&qv_s[mt * 16][kk], D + 8, qa0, qa1, qa2, qa3);
        mma16x8x16(dq0, dq1, dq2, dq3, qa0, qa1, qa2, qa3, b0, b1);
      }
      const float e00 = (c0 <= r0) ? expf(G_s[r0] - G_s[c0]) : 0.0f;
      const float e01 = (c1 <= r0) ? expf(G_s[r0] - G_s[c1]) : 0.0f;
      const float e10 = (c0 <= r1) ? expf(G_s[r1] - G_s[c0]) : 0.0f;
      const float e11 = (c1 <= r1) ? expf(G_s[r1] - G_s[c1]) : 0.0f;
      A_s[r0][c0] = (c0 < r0) ? (bet_s[r0] * e00 * dk0) : 0.0f;
      A_s[r0][c1] = (c1 < r0) ? (bet_s[r0] * e01 * dk1) : 0.0f;
      A_s[r1][c0] = (c0 < r1) ? (bet_s[r1] * e10 * dk2) : 0.0f;
      A_s[r1][c1] = (c1 < r1) ? (bet_s[r1] * e11 * dk3) : 0.0f;
      *reinterpret_cast<uint32_t*>(&m_dst[r0 * C + c0]) =
          pack2(static_cast<uint16_t>(dev::to_bf16(e00 * dq0)), static_cast<uint16_t>(dev::to_bf16(e01 * dq1)));
      *reinterpret_cast<uint32_t*>(&m_dst[r1 * C + c0]) =
          pack2(static_cast<uint16_t>(dev::to_bf16(e10 * dq2)), static_cast<uint16_t>(dev::to_bf16(e11 * dq3)));
    }
  }
  ts_barrier();

  // Invert T = (I + A)^{-1} in-place in A_s via 4-warp 3-level block recursion (8x8 -> 16x16 -> 32x32).
  // Uses the unused upper-right quadrant A_s[0..15][16..31] as scratch (consumers only read j <= i).
  {
    const int base = warp * 8;
    if (lane < 8) A_s[base][base + lane] = (lane == 0) ? 1.0f : 0.0f;
    __syncwarp();
    for (int i = 1; i < 8; ++i) {
      float val = 0.0f;
      if (lane == i) {
        val = 1.0f;
      } else if (lane < i) {
        float sum = -A_s[base + i][base + lane];
        for (int m = lane + 1; m < i; ++m) sum = fmaf(-A_s[base + i][base + m], A_s[base + m][base + lane], sum);
        val = sum;
      }
      __syncwarp();
      if (lane < 8) A_s[base + i][base + lane] = val;
      __syncwarp();
    }
  }
  ts_barrier();
  {
    const int blk = tid >> 6;
    const int local = tid & 63;
    const int r = local >> 3;
    const int c = local & 7;
    const int row_base = blk * 16 + 8;
    const int col_base = blk * 16;
    float x_val = A_s[row_base + r][col_base + c];
    for (int k = c + 1; k < 8; ++k) {
      x_val = fmaf(A_s[row_base + r][col_base + k], A_s[col_base + k][col_base + c], x_val);
    }
    A_s[blk * 8 + r][16 + c] = x_val;
    ts_barrier();
    float t_val = A_s[blk * 8 + r][16 + c];
    for (int k = 0; k < r; ++k) {
      t_val = fmaf(A_s[row_base + r][row_base + k], A_s[blk * 8 + k][16 + c], t_val);
    }
    A_s[row_base + r][col_base + c] = -t_val;
  }
  ts_barrier();
  {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 128 + tid;
      const int r = idx >> 4;
      const int c = idx & 15;
      float x_val = A_s[16 + r][c];
      for (int k = c + 1; k < 16; ++k) {
        x_val = fmaf(A_s[16 + r][k], A_s[k][c], x_val);
      }
      A_s[r][16 + c] = x_val;
    }
    ts_barrier();
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 128 + tid;
      const int r = idx >> 4;
      const int c = idx & 15;
      float t_val = A_s[r][16 + c];
      for (int k = 0; k < r; ++k) {
        t_val = fmaf(A_s[16 + r][16 + k], A_s[k][16 + c], t_val);
      }
      A_s[16 + r][c] = -t_val;
    }
  }
  ts_barrier();

  // W = T_w * K -> W_buf [32, 128] (skip upper-triangular kt=1 for mt=0)
  for (int idx = tid; idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    T_s[i][j] = static_cast<uint16_t>(dev::to_bf16((j <= i) ? (A_s[i][j] * bet_exp_g_s[j]) : 0.0f));
  }
  ts_barrier();
  {
    uint16_t* w_dst = W_buf + chunk_id * (C * D);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = mt * 16 + g_lane, r1 = r0 + 8;
      uint32_t ta0[2], ta1[2], ta2[2], ta3[2];
      ldm_x4(&T_s[mt * 16][0], C + 8, ta0[0], ta1[0], ta2[0], ta3[0]);
      if (mt == 1) ldm_x4(&T_s[mt * 16][16], C + 8, ta0[1], ta1[1], ta2[1], ta3[1]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_blk = warp * 32 + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t b0, b1;
        ldm_x2_t(&k_s[0][c_blk], D + 8, b0, b1);
        mma16x8x16(d0, d1, d2, d3, ta0[0], ta1[0], ta2[0], ta3[0], b0, b1);
        if (mt == 1) {
          ldm_x2_t(&k_s[16][c_blk], D + 8, b0, b1);
          mma16x8x16(d0, d1, d2, d3, ta0[1], ta1[1], ta2[1], ta3[1], b0, b1);
        }
        const int c0 = c_blk + 2 * t4_lane;
        *reinterpret_cast<uint32_t*>(&w_dst[r0 * D + c0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(d0)), static_cast<uint16_t>(dev::to_bf16(d1)));
        *reinterpret_cast<uint32_t*>(&w_dst[r1 * D + c0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(d2)), static_cast<uint16_t>(dev::to_bf16(d3)));
      }
    }
  }
  ts_barrier();

  // Load V into qv_s (q_s is dead) and build T_u -> U_raw = T_u * V -> U_buf [32, 128]
#pragma unroll
  for (int vidx = tid; vidx < (C * D) / 8; vidx += 128) {
    const int c = vidx >> 4;
    const int d = (vidx & 15) * 8;
    if (c < nc) {
      const uint16_t* qkv_t = p.qkv + static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld;
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][d]) = *reinterpret_cast<const dev::u32x4*>(qkv_t + v_base + d);
    } else {
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][d]) = dev::u32x4{0, 0, 0, 0};
    }
  }
  for (int idx = tid; idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    T_s[i][j] = static_cast<uint16_t>(dev::to_bf16((j <= i) ? (A_s[i][j] * bet_s[j]) : 0.0f));
  }
  ts_barrier();
  {
    uint16_t* u_dst = U_buf + chunk_id * (C * D);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = mt * 16 + g_lane, r1 = r0 + 8;
      uint32_t ta0[2], ta1[2], ta2[2], ta3[2];
      ldm_x4(&T_s[mt * 16][0], C + 8, ta0[0], ta1[0], ta2[0], ta3[0]);
      if (mt == 1) ldm_x4(&T_s[mt * 16][16], C + 8, ta0[1], ta1[1], ta2[1], ta3[1]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_blk = warp * 32 + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t b0, b1;
        ldm_x2_t(&qv_s[0][c_blk], D + 8, b0, b1);
        mma16x8x16(d0, d1, d2, d3, ta0[0], ta1[0], ta2[0], ta3[0], b0, b1);
        if (mt == 1) {
          ldm_x2_t(&qv_s[16][c_blk], D + 8, b0, b1);
          mma16x8x16(d0, d1, d2, d3, ta0[1], ta1[1], ta2[1], ta3[1], b0, b1);
        }
        const int c0 = c_blk + 2 * t4_lane;
        *reinterpret_cast<uint32_t*>(&u_dst[r0 * D + c0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(d0)), static_cast<uint16_t>(dev::to_bf16(d1)));
        *reinterpret_cast<uint32_t*>(&u_dst[r1 * D + c0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(d2)), static_cast<uint16_t>(dev::to_bf16(d3)));
      }
    }
  }
#else
  (void)p; (void)nchunks; (void)W_buf; (void)U_buf; (void)M_buf; (void)G_buf;
#endif
}

// Pass 2: 8-warp (256-thread) C=32 state scan with kDvSplit=4 (kDvPerBlk=32, 128 CTAs for 32 heads / 192 CTAs for
// 48 heads -> 2x SM utilization on 188-SM Blackwell, 2x fewer MMAs/warp, half S_f registers, 39.1 KB static smem).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
gdn_wy_scan_kernel(Params p, int nchunks, const uint16_t* W_buf, const uint16_t* U_buf, const uint16_t* M_buf,
                   const float* G_buf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 128;
  constexpr int C = 32;
  constexpr int kDvPerBlk = 32;

  TS_SHARED __attribute__((aligned(16))) uint16_t q_s[C][D + 8];
  TS_SHARED __attribute__((aligned(16))) uint16_t k_s[C][D + 8];
  TS_SHARED __attribute__((aligned(16))) uint16_t w_s[C][D + 8];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_s[kDvPerBlk][D + 8];
  TS_SHARED __attribute__((aligned(16))) uint16_t u_s[C][kDvPerBlk + 8];
  TS_SHARED __attribute__((aligned(16))) uint16_t M_s[C][C + 8];
  TS_SHARED float exp_g_s[C];

  const int bx = static_cast<int>(ts_block_x());
  const int hv = bx >> 2;
  const int dv_blk = bx & 3;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  if (hv >= p.v_heads) return;
  const int seq = p.row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[0];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[0];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;

  auto pack2 = [](uint16_t lo, uint16_t hi) -> uint32_t {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  };
  auto mma16x8x16 = [](float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  };
  auto ldm_x4 = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 15) * stride + (lane >> 4) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
  };
  auto ldm_x2 = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1) {
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 7) * stride + ((lane >> 3) & 1) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
  };
  auto ldm_x4_t = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const int m = lane >> 3;
    const uint32_t addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(base + ((m >> 1) * 8 + (lane & 7)) * stride + (m & 1) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
  };
  auto ldm_x2_t = [&](const uint16_t* base, int stride, uint32_t& r0, uint32_t& r1) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(base + (lane & 15) * stride));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
  };

  // Vectorized 128-bit load of initial BF16 state S [32 dv][128 dk] from 512-thread s_v4 layout.
  dev::u32x4* s_v4 =
      reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
      static_cast<size_t>(hv) * (D * D / 8);
  {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * 256 + tid;
      const int g = idx >> 7;
      const int t128 = idx & 127;
      const int tid_512 = dv_blk * 128 + t128;
      const int dv_l = t128 >> 2;
      const int dk0 = (t128 & 3) * 32;
      *reinterpret_cast<dev::u32x4*>(&s_s[dv_l][dk0 + g * 8]) = s_v4[g * 512 + tid_512];
    }
  }
  ts_barrier();

  const int w_mt = warp >> 2;  // 0..1 (owns 1 M-tile of 16 -> 16 dv rows for S, or 16 time rows for U/Y)
  const int w_nt = warp & 3;   // 0..3 (owns 32 dk cols for S, or 8 dv cols for U/Y)
  float S_f[4][4];
  {
    const int r0 = w_mt * 16 + g_lane, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = w_nt * 32 + nt * 8 + 2 * t4_lane;
      S_f[nt][0] = load_bf16(s_s[r0][c0]);
      S_f[nt][1] = load_bf16(s_s[r0][c0 + 1]);
      S_f[nt][2] = load_bf16(s_s[r1][c0]);
      S_f[nt][3] = load_bf16(s_s[r1][c0 + 1]);
    }
  }

  for (int ch = 0; ch < nchunks; ++ch) {
    const int t0 = ch * C;
    const int nc = (t0 + C <= ntok) ? C : (ntok - t0);
    const size_t chunk_id = static_cast<size_t>(hv) * nchunks + ch;
    const uint16_t* w_src = W_buf + chunk_id * (C * D);
    const uint16_t* u_src = U_buf + chunk_id * (C * D) + dv_blk * kDvPerBlk;
    const uint16_t* m_src = M_buf + chunk_id * (C * C);
    const float g_end = G_buf[chunk_id * C + (nc - 1)];
    if (tid < C) {
      const float gt = (tid < nc) ? G_buf[chunk_id * C + tid] : 0.0f;
      exp_g_s[tid] = (tid < nc) ? expf(gt) : 0.0f;
    }

#pragma unroll
    for (int vidx = tid; vidx < (C * D) / 8; vidx += 256) {
      const int c = vidx >> 4;
      const int d = (vidx & 15) * 8;
      *reinterpret_cast<dev::u32x4*>(&w_s[c][d]) = *reinterpret_cast<const dev::u32x4*>(w_src + c * D + d);
      // Hoist expf(g_end - G[c]) to 1 call per 16 lanes (once per row c) via warp shuffle.
      float ed = 0.0f;
      if ((lane & 15) == 0 && c < nc) {
        ed = expf(g_end - G_buf[chunk_id * C + c]);
      }
      ed = __shfl_sync(0xffffffffu, ed, lane & 16);
      if (c < nc) {
        const uint16_t* qkv_t = p.qkv + static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld;
        *reinterpret_cast<dev::u32x4*>(&q_s[c][d]) = *reinterpret_cast<const dev::u32x4*>(qkv_t + q_base + d);
        const dev::u32x4 kv = *reinterpret_cast<const dev::u32x4*>(qkv_t + k_base + d);
        dev::u32x4 kd;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float k0 = __uint_as_float(kv[i] << 16) * ed;
          const float k1 = __uint_as_float(kv[i] & 0xffff0000u) * ed;
          kd[i] = pack2(static_cast<uint16_t>(dev::to_bf16(k0)), static_cast<uint16_t>(dev::to_bf16(k1)));
        }
        *reinterpret_cast<dev::u32x4*>(&k_s[c][d]) = kd;
      } else {
        const dev::u32x4 z{0, 0, 0, 0};
        *reinterpret_cast<dev::u32x4*>(&q_s[c][d]) = z;
        *reinterpret_cast<dev::u32x4*>(&k_s[c][d]) = z;
      }
    }
    // Load M_s [32, 32] (threads 0..127) and u_s [32, 32] (threads 128..255) in parallel.
    if (tid < 128) {
      const int c = tid >> 2;
      const int j = (tid & 3) * 8;
      *reinterpret_cast<dev::u32x4*>(&M_s[c][j]) = *reinterpret_cast<const dev::u32x4*>(m_src + c * C + j);
    } else {
      const int t128 = tid - 128;
      const int c = t128 >> 2;
      const int j = (t128 & 3) * 8;
      *reinterpret_cast<dev::u32x4*>(&u_s[c][j]) = *reinterpret_cast<const dev::u32x4*>(u_src + c * D + j);
    }
    ts_barrier();

    const float exp_end = exp_g_s[nc - 1];

    // U = U_raw - W * S^T -> u_s [32, 32] (8 warps: w_mt=0..1 [16 rows], w_nt=0..3 [1 tile of 8 cols])
    {
      const int r0 = w_mt * 16 + g_lane, r1 = r0 + 8;
      float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
#pragma unroll
      for (int kk = 0; kk < D; kk += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ldm_x4(&w_s[w_mt * 16][kk], D + 8, a0, a1, a2, a3);
        ldm_x2(&s_s[w_nt * 8][kk], D + 8, b0, b1);
        mma16x8x16(ws0, ws1, ws2, ws3, a0, a1, a2, a3, b0, b1);
      }
      const int c0 = w_nt * 8 + 2 * t4_lane;
      const uint32_t ur0 = *reinterpret_cast<const uint32_t*>(&u_s[r0][c0]);
      const uint32_t ur1 = *reinterpret_cast<const uint32_t*>(&u_s[r1][c0]);
      *reinterpret_cast<uint32_t*>(&u_s[r0][c0]) =
          pack2(static_cast<uint16_t>(dev::to_bf16(__uint_as_float(ur0 << 16) - ws0)),
                static_cast<uint16_t>(dev::to_bf16(__uint_as_float(ur0 & 0xffff0000u) - ws1)));
      *reinterpret_cast<uint32_t*>(&u_s[r1][c0]) =
          pack2(static_cast<uint16_t>(dev::to_bf16(__uint_as_float(ur1 << 16) - ws2)),
                static_cast<uint16_t>(dev::to_bf16(__uint_as_float(ur1 & 0xffff0000u) - ws3)));
    }
    ts_barrier();

    // Y = exp(G) * (Q * S^T) + M_qk * U -> p.out (8 warps: w_mt=0..1 [16 rows], w_nt=0..3 [8 cols])
    {
      const int r0 = w_mt * 16 + g_lane, r1 = r0 + 8;
      float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
#pragma unroll
      for (int kk = 0; kk < D; kk += 16) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ldm_x4(&q_s[w_mt * 16][kk], D + 8, a0, a1, a2, a3);
        ldm_x2(&s_s[w_nt * 8][kk], D + 8, b0, b1);
        mma16x8x16(qs0, qs1, qs2, qs3, a0, a1, a2, a3, b0, b1);
      }
      const float er0 = exp_g_s[r0], er1 = exp_g_s[r1];
      float y0 = qs0 * er0, y1 = qs1 * er0, y2 = qs2 * er1, y3 = qs3 * er1;
      uint32_t ma0, ma1, ma2, ma3, b0, b1;
      ldm_x4(&M_s[w_mt * 16][0], C + 8, ma0, ma1, ma2, ma3);
      ldm_x2_t(&u_s[0][w_nt * 8], kDvPerBlk + 8, b0, b1);
      mma16x8x16(y0, y1, y2, y3, ma0, ma1, ma2, ma3, b0, b1);
      if (w_mt == 1) {
        ldm_x4(&M_s[16][16], C + 8, ma0, ma1, ma2, ma3);
        ldm_x2_t(&u_s[16][w_nt * 8], kDvPerBlk + 8, b0, b1);
        mma16x8x16(y0, y1, y2, y3, ma0, ma1, ma2, ma3, b0, b1);
      }
      const int dv0 = dv_blk * kDvPerBlk + w_nt * 8 + 2 * t4_lane;
      if (r0 < nc) {
        const size_t ti0 = static_cast<size_t>(tok0 + t0 + r0);
        *reinterpret_cast<uint32_t*>(&p.out[ti0 * p.out_ld + hv * D + dv0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(y0)), static_cast<uint16_t>(dev::to_bf16(y1)));
      }
      if (r1 < nc) {
        const size_t ti1 = static_cast<size_t>(tok0 + t0 + r1);
        *reinterpret_cast<uint32_t*>(&p.out[ti1 * p.out_ld + hv * D + dv0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(y2)), static_cast<uint16_t>(dev::to_bf16(y3)));
      }
    }
    ts_barrier();

    // S = exp_end * S + U^T * K_dec (8 warps: each warp owns 1 M-tile [16 dv rows] x 4 N-tiles [32 dk cols])
    {
      const int r0 = w_mt * 16 + g_lane, r1 = r0 + 8;
      uint32_t ua0[2], ua1[2], ua2[2], ua3[2];
      ldm_x4_t(&u_s[0][w_mt * 16], kDvPerBlk + 8, ua0[0], ua1[0], ua2[0], ua3[0]);
      ldm_x4_t(&u_s[16][w_mt * 16], kDvPerBlk + 8, ua0[1], ua1[1], ua2[1], ua3[1]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_blk = w_nt * 32 + nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t kb0, kb1;
        ldm_x2_t(&k_s[0][c_blk], D + 8, kb0, kb1);
        mma16x8x16(d0, d1, d2, d3, ua0[0], ua1[0], ua2[0], ua3[0], kb0, kb1);
        ldm_x2_t(&k_s[16][c_blk], D + 8, kb0, kb1);
        mma16x8x16(d0, d1, d2, d3, ua0[1], ua1[1], ua2[1], ua3[1], kb0, kb1);
        S_f[nt][0] = fmaf(exp_end, S_f[nt][0], d0);
        S_f[nt][1] = fmaf(exp_end, S_f[nt][1], d1);
        S_f[nt][2] = fmaf(exp_end, S_f[nt][2], d2);
        S_f[nt][3] = fmaf(exp_end, S_f[nt][3], d3);
        const int c0 = c_blk + 2 * t4_lane;
        *reinterpret_cast<uint32_t*>(&s_s[r0][c0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(S_f[nt][0])),
                  static_cast<uint16_t>(dev::to_bf16(S_f[nt][1])));
        *reinterpret_cast<uint32_t*>(&s_s[r1][c0]) =
            pack2(static_cast<uint16_t>(dev::to_bf16(S_f[nt][2])),
                  static_cast<uint16_t>(dev::to_bf16(S_f[nt][3])));
      }
    }
    ts_barrier();
  }

  // Vectorized 128-bit store of final BF16 state back to 512-thread s_v4 layout.
  {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * 256 + tid;
      const int g = idx >> 7;
      const int t128 = idx & 127;
      const int tid_512 = dv_blk * 128 + t128;
      const int dv_l = t128 >> 2;
      const int dk0 = (t128 & 3) * 32;
      s_v4[g * 512 + tid_512] = *reinterpret_cast<const dev::u32x4*>(&s_s[dv_l][dk0 + g * 8]);
    }
  }
#else
  (void)p; (void)nchunks; (void)W_buf; (void)U_buf; (void)M_buf; (void)G_buf;
#endif
}

// ---------------------------------------------------------------------------------------------------
// RDNA4 (gfx12, wave32) ports of the 2-pass chunkwise WY prefill (C=32, D=128, rows == 1, !save_steps).
// ---------------------------------------------------------------------------------------------------
#if defined(TS_TILE_GFX12)
TS_DEVICE tile::Operand gdn_wy_operand_t_swiz(const uint16_t (*src)[128], int row0, int col0, int lane) {
  const int col = col0 + (lane & 15);
  const int d8 = col >> 3;
  const int d_in = col & 7;
  const int k0 = row0 + (lane >> 4) * 8;
  tile::Operand o;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = k0 + e;
    o[e] = static_cast<short>(src[r][(d8 ^ (r & 7)) * 8 + d_in]);
  }
  return o;
}

TS_DEVICE void gdn_wy_lds8(const uint16_t* src, tile::float8& dst) {
  float t[8];
  load_bf16x8(*reinterpret_cast<const dev::u32x4*>(src), t);
  dst = tile::float8{t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]};
}
TS_DEVICE void gdn_wy_sts8(uint16_t* dst, const tile::float8& src) {
  const float t[8] = {src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]};
  *reinterpret_cast<dev::u32x4*>(dst) = pack_bf16x8_rne(t);
}
TS_DEVICE tile::Operand gdn_wy_f8_to_op(const tile::float8& src) {
  return tile::Operand{
      static_cast<short>(dev::to_bf16(src[0])), static_cast<short>(dev::to_bf16(src[1])),
      static_cast<short>(dev::to_bf16(src[2])), static_cast<short>(dev::to_bf16(src[3])),
      static_cast<short>(dev::to_bf16(src[4])), static_cast<short>(dev::to_bf16(src[5])),
      static_cast<short>(dev::to_bf16(src[6])), static_cast<short>(dev::to_bf16(src[7]))};
}
#endif

// Pass 1 (gfx12): 4 wave32 waves per (v_head, chunk). Grid: (v_heads, nchunks), Block: 128.
// Uses XOR-swizzled qv_s/k_s and aliases T_s into dead qv_s/k_s -> 20.6 KB LDS (3 CTAs/WGP!).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128)
gdn_wy_prep_gfx12_kernel(Params p, int nchunks, uint16_t* W_buf, uint16_t* U_buf, uint16_t* M_buf, float* G_buf) {
#if defined(TS_TILE_GFX12)
  constexpr int D = 128;
  constexpr int C = 32;

  TS_SHARED __attribute__((aligned(16))) uint16_t qv_s[C][D];
  TS_SHARED __attribute__((aligned(16))) uint16_t k_s[C][D];
  TS_SHARED float A_s[C][C + 2];
  TS_SHARED float G_s[C];
  TS_SHARED float bet_s[C];
  TS_SHARED float bet_exp_g_s[C];

  const int hv = static_cast<int>(ts_block_x());
  const int ch = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (hv >= p.v_heads || ch >= nchunks) return;
  const int seq = p.row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[0];
  const int t0 = ch * C;
  if (t0 >= ntok) return;
  const int nc = (t0 + C <= ntok) ? C : (ntok - t0);
  const int tok0 = p.row_tok0[0];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -fast_expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);

  // Pre-issue p.a and p.b loads for warp 0 so their latency overlaps with the Q/K cooperative loads.
  uint16_t a_raw = 0u, b_raw = 0u;
  if (warp == 0 && lane < nc) {
    const size_t ti = static_cast<size_t>(tok0 + t0 + lane);
    a_raw = p.a[ti * p.a_ld + hv];
    b_raw = p.b[ti * p.b_ld + hv];
  }

#pragma unroll
  for (int vidx = tid; vidx < (C * D) / 8; vidx += 128) {
    const int c = vidx >> 4;
    const int d8 = vidx & 15;
    const int sd8 = d8 ^ (c & 7);
    if (c < nc) {
      const uint16_t* qkv_t = p.qkv + static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld;
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][sd8 * 8]) = *reinterpret_cast<const dev::u32x4*>(qkv_t + q_base + d8 * 8);
      *reinterpret_cast<dev::u32x4*>(&k_s[c][sd8 * 8]) = *reinterpret_cast<const dev::u32x4*>(qkv_t + k_base + d8 * 8);
    } else {
      const dev::u32x4 z{0, 0, 0, 0};
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][sd8 * 8]) = z;
      *reinterpret_cast<dev::u32x4*>(&k_s[c][sd8 * 8]) = z;
    }
  }
  const size_t chunk_id = static_cast<size_t>(hv) * nchunks + ch;
  if (warp == 0) {
    float gv = 0.0f, bv = 0.0f;
    if (lane < nc) {
      const float a_in = load_bf16(a_raw) + dt_b;
      const float sp = a_in > 20.0f ? a_in : log1pf(fast_expf(a_in));
      gv = neg_exp_a * sp;
      const float b_in = load_bf16(b_raw);
      bv = 1.0f / (1.0f + fast_expf(-b_in));
    }
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float up = ts_shfl_up(gv, static_cast<unsigned>(off));
      if (lane >= off) gv += up;
    }
    G_s[lane] = gv;
    bet_s[lane] = bv;
    bet_exp_g_s[lane] = bv * fast_expf(gv);
    G_buf[chunk_id * C + lane] = gv;
  }
  ts_barrier();

  // A_s = tril(beta_t * exp(G_t - G_j) * K * K^T), M_qk = tril(exp(G_t - G_j) * Q * K^T).
  {
    uint16_t* m_dst = M_buf + chunk_id * (C * C);
    const int mt = warp >> 1;
    const int nt = warp & 1;
    tile::float8 dk = {0, 0, 0, 0, 0, 0, 0, 0};
    tile::float8 dq = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool skip = (mt == 0 && nt == 1);
    if (!skip) {
      const int row_a = mt * 16 + (lane & 15);
      const int row_b = nt * 16 + (lane & 15);
      const int sw_a = row_a & 7;
      const int sw_b = row_b & 7;
      const int half = lane >> 4;
#pragma unroll
      for (int kk8 = 0; kk8 < 16; kk8 += 2) {
        const int d8 = kk8 + half;
        const tile::Operand kb = *reinterpret_cast<const tile::Operand*>(&k_s[row_b][(d8 ^ sw_b) * 8]);
        dk = tile::mul_add(*reinterpret_cast<const tile::Operand*>(&k_s[row_a][(d8 ^ sw_a) * 8]), kb, dk);
        dq = tile::mul_add(*reinterpret_cast<const tile::Operand*>(&qv_s[row_a][(d8 ^ sw_a) * 8]), kb, dq);
      }
    }
    const int c = nt * 16 + (lane & 15);
    const int rbase = mt * 16 + 8 * (lane >> 4);
    if (!skip) {
      const float gc_log2 = G_s[c] * kLog2E;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = rbase + e;
        const float ee = (c < r) ? exp2f(fmaf(G_s[r], kLog2E, -gc_log2)) : ((c == r) ? 1.0f : 0.0f);
        A_s[r][c] = (c < r) ? (bet_s[r] * ee * dk[e]) : 0.0f;
        m_dst[r * C + c] = static_cast<uint16_t>(to_bf16_rne(ee * dq[e]));
      }
    }
  }
  ts_barrier();

  // Invert T = (I + A)^{-1} in-place in A_s via 4-warp 3-level block recursion (8x8 -> 16x16 -> 32x32).
  {
    const int base = warp * 8;
    if (lane < 8) A_s[base][base + lane] = (lane == 0) ? 1.0f : 0.0f;
    ts_wave_barrier();
    for (int i = 1; i < 8; ++i) {
      float val = 0.0f;
      if (lane == i) {
        val = 1.0f;
      } else if (lane < i) {
        float sum = -A_s[base + i][base + lane];
        for (int m = lane + 1; m < i; ++m) sum = fmaf(-A_s[base + i][base + m], A_s[base + m][base + lane], sum);
        val = sum;
      }
      ts_wave_barrier();
      if (lane < 8) A_s[base + i][base + lane] = val;
      ts_wave_barrier();
    }
  }
  ts_barrier();
  {
    const int blk = tid >> 6;
    const int local = tid & 63;
    const int r = local >> 3;
    const int c = local & 7;
    const int row_base = blk * 16 + 8;
    const int col_base = blk * 16;
    float x_val = A_s[row_base + r][col_base + c];
    for (int k = c + 1; k < 8; ++k) {
      x_val = fmaf(A_s[row_base + r][col_base + k], A_s[col_base + k][col_base + c], x_val);
    }
    A_s[blk * 8 + r][16 + c] = x_val;
    ts_barrier();
    float t_val = A_s[blk * 8 + r][16 + c];
    for (int k = 0; k < r; ++k) {
      t_val = fmaf(A_s[row_base + r][row_base + k], A_s[blk * 8 + k][16 + c], t_val);
    }
    A_s[row_base + r][col_base + c] = -t_val;
  }
  ts_barrier();
  {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 128 + tid;
      const int r = idx >> 4;
      const int c = idx & 15;
      float x_val = A_s[16 + r][c];
      for (int k = c + 1; k < 16; ++k) {
        x_val = fmaf(A_s[16 + r][k], A_s[k][c], x_val);
      }
      A_s[r][16 + c] = x_val;
    }
    ts_barrier();
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 128 + tid;
      const int r = idx >> 4;
      const int c = idx & 15;
      float t_val = A_s[r][16 + c];
      for (int k = 0; k < r; ++k) {
        t_val = fmaf(A_s[16 + r][16 + k], A_s[k][16 + c], t_val);
      }
      A_s[16 + r][c] = -t_val;
    }
  }
  ts_barrier();

  // Per-warp 16x16 staging tile in dead tail of qv_s (offset 2,560 B, size 2,048 B -> fits in 8,192 B qv_s)
  // so W_buf writes use coalesced 128-bit stores instead of 32 scalar 16-bit stores per lane.
  uint16_t (*w_stage)[16][16] = reinterpret_cast<uint16_t (*)[16][16]>(&qv_s[10][0]);
  auto tm_mul = [&](const uint16_t (*tsrc)[C + 8], const uint16_t (*bsrc)[D], uint16_t* dst, bool transpose_out) {
    const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const tile::Operand ta00 = tile::load_a(&tsrc[0][0], C + 8, lane);
    const tile::Operand ta10 = tile::load_a(&tsrc[16][0], C + 8, lane);
    const tile::Operand ta11 = tile::load_a(&tsrc[16][16], C + 8, lane);
    const int lane_lo = lane & 15;
    const int rb = 8 * (lane >> 4);
    const int sr = lane >> 1;
    const int sc = (lane & 1) * 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int dc = (warp * 2 + j) * 16;
      const tile::Operand kb0 = gdn_wy_operand_t_swiz(bsrc, 0, dc, lane);
      const tile::Operand kb1 = gdn_wy_operand_t_swiz(bsrc, 16, dc, lane);
      tile::float8 r0 = tile::mul_add(ta00, kb0, zero8);
      tile::float8 r1 = tile::mul_add(ta10, kb0, zero8);
      r1 = tile::mul_add(ta11, kb1, r1);
      if (transpose_out) {
        const int dcol = dc + lane_lo;
        gdn_wy_sts8(&dst[dcol * C + rb], r0);
        gdn_wy_sts8(&dst[dcol * C + 16 + rb], r1);
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) w_stage[warp][rb + e][lane_lo] = static_cast<uint16_t>(to_bf16_rne(r0[e]));
        ts_wave_barrier();
        *reinterpret_cast<dev::u32x4*>(&dst[sr * D + dc + sc]) =
            *reinterpret_cast<const dev::u32x4*>(&w_stage[warp][sr][sc]);
        ts_wave_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) w_stage[warp][rb + e][lane_lo] = static_cast<uint16_t>(to_bf16_rne(r1[e]));
        ts_wave_barrier();
        *reinterpret_cast<dev::u32x4*>(&dst[(16 + sr) * D + dc + sc]) =
            *reinterpret_cast<const dev::u32x4*>(&w_stage[warp][sr][sc]);
        if (j == 0) ts_wave_barrier();
      }
    }
  };

  // W = T_w * K -> W_buf [32, 128] (alias T_w into dead qv_s).
  uint16_t (*T_w_s)[C + 8] = reinterpret_cast<uint16_t (*)[C + 8]>(&qv_s[0][0]);
  for (int idx = tid; idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    T_w_s[i][j] = static_cast<uint16_t>(to_bf16_rne((j <= i) ? (A_s[i][j] * bet_exp_g_s[j]) : 0.0f));
  }
  ts_barrier();
  tm_mul(T_w_s, k_s, W_buf + chunk_id * (C * D), false);
  ts_barrier();

  // Load V into qv_s and build T_u into dead k_s -> U_raw^T = (T_u * V)^T -> U_buf [128, 32] (128-bit coalesced).
#pragma unroll
  for (int vidx = tid; vidx < (C * D) / 8; vidx += 128) {
    const int c = vidx >> 4;
    const int d8 = vidx & 15;
    const int sd8 = d8 ^ (c & 7);
    if (c < nc) {
      const uint16_t* qkv_t = p.qkv + static_cast<size_t>(tok0 + t0 + c) * p.qkv_ld;
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][sd8 * 8]) = *reinterpret_cast<const dev::u32x4*>(qkv_t + v_base + d8 * 8);
    } else {
      *reinterpret_cast<dev::u32x4*>(&qv_s[c][sd8 * 8]) = dev::u32x4{0, 0, 0, 0};
    }
  }
  uint16_t (*T_u_s)[C + 8] = reinterpret_cast<uint16_t (*)[C + 8]>(&k_s[0][0]);
  for (int idx = tid; idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    T_u_s[i][j] = static_cast<uint16_t>(to_bf16_rne((j <= i) ? (A_s[i][j] * bet_s[j]) : 0.0f));
  }
  ts_barrier();
  tm_mul(T_u_s, qv_s, U_buf + chunk_id * (D * C), true);
#else
  (void)p; (void)nchunks; (void)W_buf; (void)U_buf; (void)M_buf; (void)G_buf;
#endif
}


// Pass 2 (gfx12, C=32): 2 wave32 waves, kDvSplit = 8 (kDvPerBlk = 16). Grid: (v_heads * 8, 1), Block: 64.
// Uses 7,424 B LDS (8 CTAs/WGP = all 256 CTAs active in 1 single CTA wave = 4 waves/SIMD on gfx1201!).
// Streams W, Q, M directly via 128-bit global loads (zero reuse across warps -> eliminates 10 KB LDS and 2 barriers/chunk),
// reads transposed U_buf [D][C] with a single 128-bit load, and uses a bank-free 2 KB per-warp kt_s[2][16][C] transpose.
#if defined(TS_DEVICE_HIP)
TS_GLOBAL void __launch_bounds__(64, 4)
#else
TS_GLOBAL void TS_LAUNCH_BOUNDS(64)
#endif
gdn_wy_scan_gfx12_kernel(Params p, int nchunks, const uint16_t* W_buf, const uint16_t* U_buf, const uint16_t* M_buf,
                         const float* G_buf) {
#if defined(TS_TILE_GFX12)
  constexpr int D = 128;
  constexpr int C = 32;
  constexpr int kDvPerBlk = 16;

  TS_SHARED __attribute__((aligned(16))) uint16_t s_s[kDvPerBlk][D];   // 4,096 B
  TS_SHARED __attribute__((aligned(16))) uint16_t kt_s[2][16][C];      // 2,048 B (per-warp 16-row K^T tile)
  TS_SHARED __attribute__((aligned(16))) uint16_t ut_s[kDvPerBlk][C];  // 1,024 B
  TS_SHARED float exp_g_s[C];                                          //   128 B
  TS_SHARED float exp_dec_s[C];                                        //   128 B

  const int bx = static_cast<int>(ts_block_x());
  const int hv = bx >> 3;
  const int dv_blk = bx & 7;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int half = lane >> 4;
  if (hv >= p.v_heads) return;
  const int seq = p.row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[0];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[0];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;

  dev::u32x4* s_v4 =
      reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
      static_cast<size_t>(hv) * (D * D / 8);

  // Load initial S[16][128] into XOR-swizzled s_s[dv_l][dk] (256 u32x4s -> 4 per thread).
  {
#pragma nounroll
    for (int i = 0; i < 4; ++i) {
      const int idx = i * 64 + tid;
      const int dv_l = idx >> 4;
      const int dk8 = idx & 15;
      *reinterpret_cast<dev::u32x4*>(&s_s[dv_l][(dk8 ^ (dv_l & 7)) * 8]) =
          s_v4[static_cast<size_t>(dk8 & 3) * 512 + static_cast<size_t>(dv_blk) * 64 + static_cast<size_t>(dv_l) * 4 +
               (dk8 >> 2)];
    }
  }
  ts_barrier();

  // Each warp holds half of dk (warp 0: dk=0..63, warp 1: dk=64..127) in 4 FP32 WMMA tiles (32 VGPRs/lane).
  const int dk_base = warp * 64;
  tile::float8 S_f[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int dk8 = (dk_base >> 3) + j * 2 + half;
    gdn_wy_lds8(&s_s[lane_lo][(dk8 ^ (lane_lo & 7)) * 8], S_f[j]);
  }

  const int sw_b = lane_lo & 7;
  const int sw_u = (lane_lo >> 1) & 3;
  const int sw_kr = (((lane_lo >> 3) << 1) ^ (lane_lo >> 1)) & 3;
  const int d8_in2 = lane & 1;
  const int c_in16 = lane >> 1;
  const int is_odd_c = c_in16 & 1;
  const int c_in2 = c_in16 & 6;
  const int c8_lo = c_in16 >> 3;

#pragma nounroll
  for (int ch = 0; ch < nchunks; ++ch) {
    const int t0 = ch * C;
    const int nc = (t0 + C <= ntok) ? C : (ntok - t0);
    const size_t chunk_id = static_cast<size_t>(hv) * nchunks + ch;
    const uint16_t* w_src = W_buf + chunk_id * (C * D);
    const uint16_t* u_src = U_buf + chunk_id * (D * C) + dv_blk * kDvPerBlk * C;
    const uint16_t* m_src = M_buf + chunk_id * (C * C);

    // Pre-issue G_buf load for warp 0 so its latency overlaps with Step 1's W * S^T WMMAs.
    float gt_reg = 0.0f;
    if (tid < C && tid < nc) {
      gt_reg = G_buf[chunk_id * C + tid];
    }

    // Step 1: U = U_raw - W * S^T -> ut_s[dv_l][c] (2-step lookahead on W & s_s, pre-issued U_raw load).
    {
      const int mt = warp;
      const int row_a = mt * 16 + lane_lo;
      const int r0 = mt * 16 + 8 * half;
      const uint16_t* w_row = w_src + row_a * D;
      const dev::u32x4 u_raw = *reinterpret_cast<const dev::u32x4*>(u_src + lane_lo * C + r0);
      tile::float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
      tile::Operand a0 = *reinterpret_cast<const tile::Operand*>(w_row + half * 8);
      tile::Operand a1 = *reinterpret_cast<const tile::Operand*>(w_row + (2 + half) * 8);
      tile::Operand b0 = *reinterpret_cast<const tile::Operand*>(&s_s[lane_lo][(half ^ sw_b) * 8]);
      tile::Operand b1 = *reinterpret_cast<const tile::Operand*>(&s_s[lane_lo][((2 + half) ^ sw_b) * 8]);
#pragma unroll
      for (int kk8 = 0; kk8 < 12; kk8 += 2) {
        const int d8_next = (kk8 + 4) + half;
        const tile::Operand a_next = *reinterpret_cast<const tile::Operand*>(w_row + d8_next * 8);
        const tile::Operand b_next = *reinterpret_cast<const tile::Operand*>(&s_s[lane_lo][(d8_next ^ sw_b) * 8]);
        acc = tile::mul_add(a0, b0, acc);
        a0 = a1;
        a1 = a_next;
        b0 = b1;
        b1 = b_next;
      }
      acc = tile::mul_add(a0, b0, acc);
      acc = tile::mul_add(a1, b1, acc);
      float t[8];
      load_bf16x8(u_raw, t);
#pragma unroll
      for (int e = 0; e < 8; ++e) t[e] -= acc[e];
      const int u8 = (r0 >> 3) ^ sw_u;
      *reinterpret_cast<dev::u32x4*>(&ut_s[lane_lo][u8 * 8]) = pack_bf16x8_rne(t);
    }
    if (tid < C) {
      const float g_end = __shfl(gt_reg, nc - 1);
      const bool valid_t = (tid < nc);
      exp_g_s[tid] = valid_t ? fast_expf(gt_reg) : 0.0f;
      exp_dec_s[tid] = valid_t ? fast_expf(g_end - gt_reg) : 0.0f;
    }
    ts_barrier();

    const float exp_end = exp_g_s[nc - 1];

    // Step 2: Y = exp(G) * (Q * S^T) + M_qk * U -> p.out (2-step lookahead on Q, pre-issued M_qk loads).
    tile::Operand ub0, ub1;
    float ed0, ed1;
    const uint16_t* qkv_k0;
    const uint16_t* qkv_k1;
    dev::u32x4 kv0_cur, kv1_cur;
    {
      const int mt = warp;
      const int row_a = mt * 16 + lane_lo;
      const int row_q = (row_a < nc) ? row_a : (nc - 1);
      const uint16_t* q_row = p.qkv + static_cast<size_t>(tok0 + t0 + row_q) * p.qkv_ld + q_base;
      const uint16_t* m_row = m_src + row_a * C;
      const tile::Operand ma0 = *reinterpret_cast<const tile::Operand*>(m_row + half * 8);
      tile::Operand ma1;
      if (mt == 1) {
        ma1 = *reinterpret_cast<const tile::Operand*>(m_row + (2 + half) * 8);
      }
      tile::float8 y = {0, 0, 0, 0, 0, 0, 0, 0};
      tile::Operand a0 = *reinterpret_cast<const tile::Operand*>(q_row + half * 8);
      tile::Operand a1 = *reinterpret_cast<const tile::Operand*>(q_row + (2 + half) * 8);
      tile::Operand b0 = *reinterpret_cast<const tile::Operand*>(&s_s[lane_lo][(half ^ sw_b) * 8]);
      tile::Operand b1 = *reinterpret_cast<const tile::Operand*>(&s_s[lane_lo][((2 + half) ^ sw_b) * 8]);
#pragma unroll
      for (int kk8 = 0; kk8 < 12; kk8 += 2) {
        const int d8_next = (kk8 + 4) + half;
        const tile::Operand a_next = *reinterpret_cast<const tile::Operand*>(q_row + d8_next * 8);
        const tile::Operand b_next = *reinterpret_cast<const tile::Operand*>(&s_s[lane_lo][(d8_next ^ sw_b) * 8]);
        y = tile::mul_add(a0, b0, y);
        a0 = a1;
        a1 = a_next;
        b0 = b1;
        b1 = b_next;
      }
      y = tile::mul_add(a0, b0, y);
      y = tile::mul_add(a1, b1, y);
      // Load U operands once from ut_s (overlapped with exp_g_s scaling) and reuse across Step 2 & Step 3a.
      ub0 = *reinterpret_cast<const tile::Operand*>(&ut_s[lane_lo][(half ^ sw_u) * 8]);
      ub1 = *reinterpret_cast<const tile::Operand*>(&ut_s[lane_lo][((2 + half) ^ sw_u) * 8]);
      const int r0 = mt * 16 + 8 * half;
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] *= exp_g_s[r0 + e];
      y = tile::mul_add(ma0, ub0, y);
      if (mt == 1) {
        y = tile::mul_add(ma1, ub1, y);
      }
      // Pre-issue Step 3a's j=0 K loads so their latency overlaps with p.out stores.
      ed0 = (c_in16 < nc) ? exp_dec_s[c_in16] : 0.0f;
      ed1 = (16 + c_in16 < nc) ? exp_dec_s[16 + c_in16] : 0.0f;
      const int c0_clamped = (c_in16 < nc) ? c_in16 : (nc - 1);
      const int c1_clamped = (16 + c_in16 < nc) ? (16 + c_in16) : (nc - 1);
      qkv_k0 = p.qkv + static_cast<size_t>(tok0 + t0 + c0_clamped) * p.qkv_ld + k_base;
      qkv_k1 = p.qkv + static_cast<size_t>(tok0 + t0 + c1_clamped) * p.qkv_ld + k_base;
      const int d8_0 = (dk_base >> 3) + d8_in2;
      kv0_cur = *reinterpret_cast<const dev::u32x4*>(qkv_k0 + d8_0 * 8);
      kv1_cur = *reinterpret_cast<const dev::u32x4*>(qkv_k1 + d8_0 * 8);
      const int dv = dv_blk * kDvPerBlk + lane_lo;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = r0 + e;
        if (r < nc) {
          const size_t ti = static_cast<size_t>(tok0 + t0 + r);
          p.out[ti * p.out_ld + hv * D + dv] = static_cast<uint16_t>(to_bf16_rne(y[e]));
        }
      }
    }

    // Step 3a: S^T = exp_end * S^T + K_dec^T * U in registers via bank-free per-warp kt_s[warp][16][C].
    // Software-pipelines K loads across j=0..3 and fuses exp_end * S_f[j] directly into WMMA accumulators.
    {
      auto store_k_half = [&](const dev::u32x4& kv, float ed, int c16) {
        const int c8 = c16 * 2 + c8_lo;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint16_t a = static_cast<uint16_t>(to_bf16_rne(__uint_as_float(kv[i] << 16) * ed));
          const uint16_t b = static_cast<uint16_t>(to_bf16_rne(__uint_as_float(kv[i] & 0xffff0000u) * ed));
          const uint32_t send_v = is_odd_c ? a : b;
          const uint16_t recv_v = static_cast<uint16_t>(ts_shfl_xor(send_v, 2));
          const uint32_t packed = is_odd_c ? (static_cast<uint32_t>(recv_v) | (static_cast<uint32_t>(b) << 16))
                                           : (static_cast<uint32_t>(a) | (static_cast<uint32_t>(recv_v) << 16));
          const int dk_l = d8_in2 * 8 + 2 * i + is_odd_c;
          const int sw_kw = ((d8_in2 << 1) ^ i) & 3;
          const int sc = ((c8 ^ sw_kw) * 8) + c_in2;
          *reinterpret_cast<uint32_t*>(&kt_s[warp][dk_l][sc]) = packed;
        }
      };
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dev::u32x4 kv0_next, kv1_next;
        if (j < 3) {
          const int d8_next = (dk_base >> 3) + (j + 1) * 2 + d8_in2;
          kv0_next = *reinterpret_cast<const dev::u32x4*>(qkv_k0 + d8_next * 8);
          kv1_next = *reinterpret_cast<const dev::u32x4*>(qkv_k1 + d8_next * 8);
        }
        store_k_half(kv0_cur, ed0, 0);
        store_k_half(kv1_cur, ed1, 1);
        ts_wave_barrier();
        const tile::Operand ka0 = *reinterpret_cast<const tile::Operand*>(&kt_s[warp][lane_lo][(half ^ sw_kr) * 8]);
        const tile::Operand ka1 =
            *reinterpret_cast<const tile::Operand*>(&kt_s[warp][lane_lo][((2 + half) ^ sw_kr) * 8]);
#pragma unroll
        for (int e = 0; e < 8; ++e) S_f[j][e] *= exp_end;
        S_f[j] = tile::mul_add(ka0, ub0, S_f[j]);
        S_f[j] = tile::mul_add(ka1, ub1, S_f[j]);
        if (j < 3) {
          ts_wave_barrier();
          kv0_cur = kv0_next;
          kv1_cur = kv1_next;
        }
      }
    }
    ts_barrier();

    // Step 3b: Commit updated S_f[0..3] to s_s for next chunk's Step 1 (or final s_v4 store).
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int dk8 = (dk_base >> 3) + j * 2 + half;
      gdn_wy_sts8(&s_s[lane_lo][(dk8 ^ sw_b) * 8], S_f[j]);
    }
    ts_barrier();
  }

  // Store final BF16 state from s_s back to s_v4 layout.
  {
#pragma nounroll
    for (int i = 0; i < 4; ++i) {
      const int idx = i * 64 + tid;
      const int dv_l = idx >> 4;
      const int dk8 = idx & 15;
      s_v4[static_cast<size_t>(dk8 & 3) * 512 + static_cast<size_t>(dv_blk) * 64 + static_cast<size_t>(dv_l) * 4 +
           (dk8 >> 2)] = *reinterpret_cast<const dev::u32x4*>(&s_s[dv_l][(dk8 ^ (dv_l & 7)) * 8]);
    }
  }
#else
  (void)p; (void)nchunks; (void)W_buf; (void)U_buf; (void)M_buf; (void)G_buf;
#endif
}


// Prefill/verify/split-decode post-pass: RMSNorm(y) * norm_w * gate(z) in-place (1 wave/head-tok, vectorized, zero barriers).
template <int kBlkThreads = 128>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlkThreads) gdn_out_norm_gate_kernel(Params p, int total_tokens) {
  constexpr int D = 128;
  constexpr int kWavesPerBlk = kBlkThreads / TS_WARP_SIZE;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int item = static_cast<int>(ts_block_x()) * kWavesPerBlk + warp;
  const int total = p.v_heads * total_tokens;
  if (item >= total) return;
  const int ti = item / p.v_heads;
  const int hv = item - ti * p.v_heads;
  auto pack2 = [](float a, float b) -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
  };
#if TS_WARP_SIZE == 32
  const int d4 = lane * 4;
  uint16_t* op = p.out + static_cast<size_t>(ti) * p.out_ld + hv * D + d4;
  const uint16_t* zp = p.z + static_cast<size_t>(ti) * p.z_ld + hv * D + d4;
  const uint2 yv = *reinterpret_cast<const uint2*>(op);
  const uint2 zv = *reinterpret_cast<const uint2*>(zp);
  const float y0 = __uint_as_float(yv.x << 16), y1 = __uint_as_float(yv.x & 0xffff0000u);
  const float y2 = __uint_as_float(yv.y << 16), y3 = __uint_as_float(yv.y & 0xffff0000u);
  const float z0 = __uint_as_float(zv.x << 16), z1 = __uint_as_float(zv.x & 0xffff0000u);
  const float z2 = __uint_as_float(zv.y << 16), z3 = __uint_as_float(zv.y & 0xffff0000u);
  const float y_tot = ts_warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
  const float y_inv = rsqrtf(y_tot * (1.0f / static_cast<float>(D)) + p.rms_eps);
  float w0, w1, w2, w3;
  if (p.norm_weight_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(p.norm_weight_f32 + d4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const uint2 wb = *reinterpret_cast<const uint2*>(p.norm_weight + d4);
    w0 = __uint_as_float(wb.x << 16); w1 = __uint_as_float(wb.x & 0xffff0000u);
    w2 = __uint_as_float(wb.y << 16); w3 = __uint_as_float(wb.y & 0xffff0000u);
  }
  *reinterpret_cast<uint2*>(op) =
      make_uint2(pack2((y0 * y_inv * w0) * gdn_gate_act(z0, p.gate_sigmoid),
                       (y1 * y_inv * w1) * gdn_gate_act(z1, p.gate_sigmoid)),
                 pack2((y2 * y_inv * w2) * gdn_gate_act(z2, p.gate_sigmoid),
                       (y3 * y_inv * w3) * gdn_gate_act(z3, p.gate_sigmoid)));
#else
  const int d2 = lane * 2;
  uint16_t* op = p.out + static_cast<size_t>(ti) * p.out_ld + hv * D + d2;
  const uint16_t* zp = p.z + static_cast<size_t>(ti) * p.z_ld + hv * D + d2;
  const uint32_t yv = *reinterpret_cast<const uint32_t*>(op);
  const uint32_t zv = *reinterpret_cast<const uint32_t*>(zp);
  const float y0 = __uint_as_float(yv << 16), y1 = __uint_as_float(yv & 0xffff0000u);
  const float z0 = __uint_as_float(zv << 16), z1 = __uint_as_float(zv & 0xffff0000u);
  const float y_tot = ts_warp_sum(fmaf(y0, y0, y1 * y1));
  const float y_inv = rsqrtf(y_tot * (1.0f / static_cast<float>(D)) + p.rms_eps);
  float w0, w1;
  if (p.norm_weight_f32) {
    w0 = p.norm_weight_f32[d2];
    w1 = p.norm_weight_f32[d2 + 1];
  } else {
    const uint32_t wb = *reinterpret_cast<const uint32_t*>(p.norm_weight + d2);
    w0 = __uint_as_float(wb << 16); w1 = __uint_as_float(wb & 0xffff0000u);
  }
  *reinterpret_cast<uint32_t*>(op) = pack2((y0 * y_inv * w0) * gdn_gate_act(z0, p.gate_sigmoid),
                                           (y1 * y_inv * w1) * gdn_gate_act(z1, p.gate_sigmoid));
#endif
}

// 128-bit vectorized RMSNorm(y) * norm_w * gate(z) for head_dim == 128 (16 lanes/item, 8 items/block, uint4 loads/stores).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdn_out_norm_gate_vec4_kernel(Params p, int total_tokens) {
  constexpr int D = 128;
  const int tid = static_cast<int>(ts_thread_x());
  const int sub_w = tid >> 4;
  const int lane16 = tid & 15;
  const int item = static_cast<int>(ts_block_x()) * 8 + sub_w;
  const int total = p.v_heads * total_tokens;
  const bool valid = (item < total);
  const int d8 = lane16 * 8;
  uint16_t* op = nullptr;
  float y[8], z[8];
  float y_sq = 0.0f;
  if (valid) {
    const int ti = item / p.v_heads;
    const int hv = item - ti * p.v_heads;
    op = p.out + static_cast<size_t>(ti) * p.out_ld + hv * D + d8;
    const uint16_t* zp = p.z + static_cast<size_t>(ti) * p.z_ld + hv * D + d8;
    const uint4 yv = *reinterpret_cast<const uint4*>(op);
    const uint4 zv = *reinterpret_cast<const uint4*>(zp);
    load_bf16x8(dev::u32x4{yv.x, yv.y, yv.z, yv.w}, y);
    load_bf16x8(dev::u32x4{zv.x, zv.y, zv.z, zv.w}, z);
#pragma unroll
    for (int i = 0; i < 8; ++i) y_sq = fmaf(y[i], y[i], y_sq);
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) y_sq += ts_shfl_xor(y_sq, off);
  if (!valid) return;
  const float y_inv = rsqrtf(y_sq * (1.0f / static_cast<float>(D)) + p.rms_eps);
  float w[8];
  if (p.norm_weight_f32) {
    const float4 w0 = *reinterpret_cast<const float4*>(p.norm_weight_f32 + d8);
    const float4 w1 = *reinterpret_cast<const float4*>(p.norm_weight_f32 + d8 + 4);
    w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
    w[4] = w1.x; w[5] = w1.y; w[6] = w1.z; w[7] = w1.w;
  } else {
    const uint4 wb = *reinterpret_cast<const uint4*>(p.norm_weight + d8);
    load_bf16x8(dev::u32x4{wb.x, wb.y, wb.z, wb.w}, w);
  }
  float out_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out_f[i] = (y[i] * y_inv * w[i]) * gdn_gate_act_fast(z[i], p.gate_sigmoid);
  }
  const dev::u32x4 ov = pack_bf16x8_rne(out_f);
  *reinterpret_cast<uint4*>(op) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
#else
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdn_recurrence_128_kernel(Params p) {
  constexpr int D = 128;
  constexpr int kWarps = D / TS_WARP_SIZE;
  TS_SHARED float q_s[D];
  TS_SHARED float k_s[D];
  TS_SHARED float red[kWarps];

  const int hv = static_cast<int>(ts_block_x());
  const int row = static_cast<int>(ts_block_y());
  const int dv = static_cast<int>(ts_thread_x());
  const int lane = dv & 31, warp = dv >> 5;
  if (hv >= p.v_heads || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);
  const float norm_w = p.norm_weight_f32 ? p.norm_weight_f32[dv] : load_bf16(p.norm_weight[dv]);
  const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

  float* s_ptr = reinterpret_cast<float*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
                 static_cast<size_t>(hv) * D * D;

  // Load column dv of S[128][128] once into registers.
  float S[D];
#pragma unroll 8
  for (int dk = 0; dk < D; ++dk) S[dk] = s_ptr[dk * D + dv];

  for (int t = 0; t < ntok; ++t) {
    const size_t ti = static_cast<size_t>(tok0 + t);
    const uint16_t* qkv_t = p.qkv + ti * p.qkv_ld;
    const float q_raw = load_bf16(qkv_t[q_base + dv]);
    const float k_raw = load_bf16(qkv_t[k_base + dv]);
    const float v_val = load_bf16(qkv_t[v_base + dv]);

    // L2-normalize q and k across the 128 channels.
    float q_sq = ts_warp_sum(q_raw * q_raw);
    if (lane == 0) red[warp] = q_sq;
    ts_barrier();
    float q_tot = red[0] + red[1] + red[2] + red[3];
    const float q_inv = rsqrtf(q_tot + 1e-6f) * q_scale;
    ts_barrier();

    float k_sq = ts_warp_sum(k_raw * k_raw);
    if (lane == 0) red[warp] = k_sq;
    ts_barrier();
    float k_tot = red[0] + red[1] + red[2] + red[3];
    const float k_inv = rsqrtf(k_tot + 1e-6f);

    q_s[dv] = q_raw * q_inv;
    k_s[dv] = k_raw * k_inv;
    ts_barrier();

    const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
    const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));  // numerically stable softplus
    const float decay = expf(neg_exp_a * sp);
    const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
    const float beta = 1.0f / (1.0f + expf(-b_in));

    float v_pred = 0.0f;
#pragma unroll 8
    for (int dk = 0; dk < D; ++dk) {
      S[dk] *= decay;
      v_pred = fmaf(S[dk], k_s[dk], v_pred);
    }

    const float delta = beta * (v_val - v_pred);
    float y_val = 0.0f;
#pragma unroll 8
    for (int dk = 0; dk < D; ++dk) {
      S[dk] = fmaf(k_s[dk], delta, S[dk]);
      y_val = fmaf(S[dk], q_s[dk], y_val);
    }

    // Fused Gated RMSNorm: RMSNorm(y) * norm_weight * silu(z).
    float y_sq = ts_warp_sum(y_val * y_val);
    if (lane == 0) red[warp] = y_sq;
    ts_barrier();
    const float y_tot = red[0] + red[1] + red[2] + red[3];
    const float y_inv = rsqrtf(y_tot * (1.0f / static_cast<float>(D)) + p.rms_eps);
    const float z_val = load_bf16(p.z[ti * p.z_ld + hv * D + dv]);
    const float gated = (y_val * y_inv * norm_w) * gdn_gate_act(z_val, p.gate_sigmoid);
    p.out[ti * p.out_ld + hv * D + dv] = static_cast<uint16_t>(dev::to_bf16(gated));
    if (p.save_steps && t < p.save_max_steps) {
      float* ckpt = reinterpret_cast<float*>(
                        p.save_steps + static_cast<size_t>(row * p.save_max_steps + t) * p.save_step_stride + p.ssm_offset) +
                    static_cast<size_t>(hv) * D * D;
#pragma unroll 8
      for (int dk = 0; dk < D; ++dk) ckpt[dk * D + dv] = S[dk];
    }
    ts_barrier();
  }

  // Write updated column dv of S[128][128] back once.
#pragma unroll 8
  for (int dk = 0; dk < D; ++dk) s_ptr[dk * D + dv] = S[dk];
}
#endif

struct GateParams {
  uint16_t* y;
  int ldy;
  const uint16_t* gate;
  int ldg;
  int tokens;
  int width;
};

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) silu_gate_kernel(GateParams p) {
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (i >= p.width || t >= p.tokens) return;
  uint16_t* yp = p.y + static_cast<size_t>(t) * p.ldy + i;
  const float yv = load_bf16(*yp);
  const float gv = load_bf16(p.gate[static_cast<size_t>(t) * p.ldg + i]);
  const float sig = 1.0f / (1.0f + exp2f(-gv * kLog2E));
  *yp = static_cast<uint16_t>(dev::to_bf16(yv * sig));
}

template <int kThreads>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) silu_gate_vec8_kernel(GateParams p) {
  const int v = static_cast<int>(ts_block_x()) * kThreads + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  const int width8 = p.width >> 3;
  if (v >= width8 || t >= p.tokens) return;
  dev::u32x4* yp = reinterpret_cast<dev::u32x4*>(p.y + static_cast<size_t>(t) * p.ldy) + v;
  const dev::u32x4* gp = reinterpret_cast<const dev::u32x4*>(p.gate + static_cast<size_t>(t) * p.ldg) + v;
  float yv[8], gv[8], ov[8];
  load_bf16x8(*yp, yv);
  load_bf16x8(*gp, gv);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ov[k] = yv[k] * (1.0f / (1.0f + exp2f(-gv[k] * kLog2E)));
  }
  *yp = pack_bf16x8(ov);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
argmax_f32_part_kernel(const float* logits, int ld, int n, int chunks, float* part_v, int32_t* part_i) {
  constexpr int kWarps = 256 / TS_WARP_SIZE;
  TS_SHARED float s_val[kWarps];
  TS_SHARED int32_t s_idx[kWarps];
  const int chunk = static_cast<int>(ts_block_x());
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid % TS_WARP_SIZE, warp = tid / TS_WARP_SIZE;
  const float* src = logits + static_cast<size_t>(row) * ld;

  const int n4 = n >> 2;
  const int per = (n4 + chunks - 1) / chunks;
  const int beg4 = chunk * per;
  const int end4 = min(n4, beg4 + per);
  const float4* src4 = reinterpret_cast<const float4*>(src);

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = beg4 + tid; i < end4; i += 256) {
#if defined(TS_DEVICE_CUDA)
    const float4 v = __ldcs(src4 + i);
#else
    const float4 v = src4[i];
#endif
    const int base = i << 2;
    if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
    if (v.y > best_v || (v.y == best_v && base + 1 < best_i)) { best_v = v.y; best_i = base + 1; }
    if (v.z > best_v || (v.z == best_v && base + 2 < best_i)) { best_v = v.z; best_i = base + 2; }
    if (v.w > best_v || (v.w == best_v && base + 3 < best_i)) { best_v = v.w; best_i = base + 3; }
  }
  if (chunk == chunks - 1) {
    for (int i = (n4 << 2) + tid; i < n; i += 256) {
      const float v = src[i];
      if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
  }
  for (int off = TS_WARP_SIZE >> 1; off > 0; off >>= 1) {
    const float ov = ts_shfl_xor(best_v, off);
    const int32_t oi = ts_shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
  ts_barrier();
  if (warp == 0) {
    float fv = lane < kWarps ? s_val[lane] : -INFINITY;
    int32_t fi = lane < kWarps ? s_idx[lane] : 0;
    for (int off = kWarps >> 1; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(fv, off);
      const int32_t oi = ts_shfl_xor(fi, off);
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) {
      part_v[row * chunks + chunk] = fv;
      part_i[row * chunks + chunk] = fi;
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(TS_WARP_SIZE)
argmax_f32_final_kernel(const float* part_v, const int32_t* part_i, int chunks, int32_t* out_ids) {
  const int row = static_cast<int>(ts_block_x());
  const int lane = static_cast<int>(ts_thread_x());
  float fv = lane < chunks ? part_v[row * chunks + lane] : -INFINITY;
  int32_t fi = lane < chunks ? part_i[row * chunks + lane] : 0;
  for (int off = TS_WARP_SIZE >> 1; off > 0; off >>= 1) {
    const float ov = ts_shfl_xor(fv, off);
    const int32_t oi = ts_shfl_xor(fi, off);
    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
  }
  if (lane == 0) out_ids[row] = fi;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(1024) argmax_f32_rows_kernel(const float* logits, int ld, int n, int32_t* out_ids) {
  TS_SHARED float s_val[32];
  TS_SHARED int32_t s_idx[32];
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31, warp = tid >> 5;
  const float* src = logits + static_cast<size_t>(row) * ld;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  const int n4 = n >> 2;
  const float4* src4 = reinterpret_cast<const float4*>(src);
  for (int i = tid; i < n4; i += 1024) {
    const float4 v = src4[i];
    const int base = i << 2;
    if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
    if (v.y > best_v || (v.y == best_v && base + 1 < best_i)) { best_v = v.y; best_i = base + 1; }
    if (v.z > best_v || (v.z == best_v && base + 2 < best_i)) { best_v = v.z; best_i = base + 2; }
    if (v.w > best_v || (v.w == best_v && base + 3 < best_i)) { best_v = v.w; best_i = base + 3; }
  }
  for (int i = (n4 << 2) + tid; i < n; i += 1024) {
    const float v = src[i];
    if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = ts_shfl_xor(best_v, off);
    const int32_t oi = ts_shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  ts_barrier();
  if (warp == 0) {
    float fv = s_val[lane];
    int32_t fi = s_idx[lane];
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(fv, off);
      const int32_t oi = ts_shfl_xor(fi, off);
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) out_ids[row] = fi;
  }
}

#if defined(TS_DEVICE_CUDA)
template <int kSplitK>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) bf16_tiny_n_mma_kernel(const uint16_t* w, const uint16_t* x, int ldx, uint16_t* y,
                                                            float* part, int ldy, int m, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = 8;
  TS_SHARED float red[kWarps - 1][16][8];
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const int n0 = static_cast<int>(ts_block_x()) * 8;
  const int m0 = static_cast<int>(ts_block_y()) * 16;
  const int ks = static_cast<int>(ts_block_z());

  const int wr = n0 + g_lane;
  const uint16_t* wptr = w + static_cast<size_t>(wr < n ? wr : (n - 1)) * k;
  const int r0 = m0 + g_lane;
  const int r1 = r0 + 8;
  const uint16_t* xptr0 = r0 < m ? (x + static_cast<size_t>(r0) * ldx) : nullptr;
  const uint16_t* xptr1 = r1 < m ? (x + static_cast<size_t>(r1) * ldx) : nullptr;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const int steps = k / 32;
  const int per_ks = (steps + kSplitK - 1) / kSplitK;
  const int st_beg = ks * per_ks;
  const int st_end = min(steps, st_beg + per_ks);
  const int k_off = t4_lane * 8;
  for (int st = st_beg + warp; st < st_end; st += kWarps) {
    const int k0 = st * 32 + k_off;
    const uint4 bw = __ldcs(reinterpret_cast<const uint4*>(wptr + k0));
    const dev::u32x4 av0 = xptr0 ? *reinterpret_cast<const dev::u32x4*>(xptr0 + k0) : dev::u32x4{0, 0, 0, 0};
    const dev::u32x4 av1 = xptr1 ? *reinterpret_cast<const dev::u32x4*>(xptr1 + k0) : dev::u32x4{0, 0, 0, 0};
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(av0[0]), "r"(av1[0]), "r"(av0[1]), "r"(av1[1]), "r"(bw.x), "r"(bw.y));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(av0[2]), "r"(av1[2]), "r"(av0[3]), "r"(av1[3]), "r"(bw.z), "r"(bw.w));
  }

  const int c = 2 * t4_lane;
  if (warp > 0) {
    red[warp - 1][g_lane][c] = d0;
    red[warp - 1][g_lane][c + 1] = d1;
    red[warp - 1][g_lane + 8][c] = d2;
    red[warp - 1][g_lane + 8][c + 1] = d3;
  }
  ts_barrier();
  if (warp != 0) return;
#pragma unroll
  for (int w = 0; w < kWarps - 1; ++w) {
    d0 += red[w][g_lane][c];
    d1 += red[w][g_lane][c + 1];
    d2 += red[w][g_lane + 8][c];
    d3 += red[w][g_lane + 8][c + 1];
  }
  const int col = n0 + c;
  if constexpr (kSplitK == 1) {
    if (r0 < m && col < n) y[static_cast<size_t>(r0) * ldy + col] = static_cast<uint16_t>(dev::to_bf16(d0));
    if (r0 < m && col + 1 < n) y[static_cast<size_t>(r0) * ldy + col + 1] = static_cast<uint16_t>(dev::to_bf16(d1));
    if (r1 < m && col < n) y[static_cast<size_t>(r1) * ldy + col] = static_cast<uint16_t>(dev::to_bf16(d2));
    if (r1 < m && col + 1 < n) y[static_cast<size_t>(r1) * ldy + col + 1] = static_cast<uint16_t>(dev::to_bf16(d3));
  } else {
    float* pks = part + static_cast<size_t>(ks) * m * n;
    if (r0 < m && col < n) pks[static_cast<size_t>(r0) * n + col] = d0;
    if (r0 < m && col + 1 < n) pks[static_cast<size_t>(r0) * n + col + 1] = d1;
    if (r1 < m && col < n) pks[static_cast<size_t>(r1) * n + col] = d2;
    if (r1 < m && col + 1 < n) pks[static_cast<size_t>(r1) * n + col + 1] = d3;
  }
#else
  (void)w; (void)x; (void)ldx; (void)y; (void)part; (void)ldy; (void)m; (void)n; (void)k;
#endif
}

template <int kSplitK>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
bf16_tiny_n_reduce_kernel(const float* part, uint16_t* y, int ldy, int m, int n) {
  const int idx = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int total = m * n;
  if (idx >= total) return;
  const int r = idx / n;
  const int c = idx - r * n;
  float sum = 0.0f;
#pragma unroll
  for (int ks = 0; ks < kSplitK; ++ks) sum += part[static_cast<size_t>(ks) * total + idx];
  y[static_cast<size_t>(r) * ldy + c] = static_cast<uint16_t>(dev::to_bf16(sum));
}
#endif

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) transpose_i32_kernel(const int32_t* src, int32_t* dst, int rows, int cols) {
  const int idx = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int total = rows * cols;
  if (idx >= total) return;
  const int r = idx / cols;
  const int c = idx % cols;
  dst[c * rows + r] = src[idx];
}

}  // namespace gdn_detail

#if defined(TS_DEVICE_HIP)
static Status gdn_forward_impl(backend::Stream& stream, const GdnArgs& a, bool fuse_norm,
                               const void* prefetch = nullptr) {
#else
Status gdn_forward(backend::Stream& stream, const GdnArgs& a) {
#endif
  const GdnShape& s = a.shape;
  if (s.head_dim != 128 || s.conv_kernel != 4 || s.k_heads < 1 || s.v_heads < 1 || s.v_heads % s.k_heads != 0)
    return unimplemented("gdn: supported head_dim=128, conv_kernel=4, v_heads multiple of k_heads");
  if (!a.fixed_data || !a.conv_weight || (!a.a_log && !a.a_log_bf16) || (!a.dt_bias && !a.dt_bias_f32) ||
      (!a.norm_weight && !a.norm_weight_f32) || !a.qkv || !a.z || !a.a || !a.b || !a.out)
    return invalid_argument("gdn: missing required buffer");
  if (a.step.rows < 1 || a.step.tokens < 1) return invalid_argument("gdn: empty step");

  if (a.save_steps && (a.save_max_steps < 1 || a.save_max_steps >= gdn_detail::kMaxReplaySteps))
    return invalid_argument("gdn: invalid replay capacity");

  gdn_detail::Params p{};
  p.row_seq = a.step.row_seq;
  p.row_ntok = a.step.row_ntok;
  p.row_tok0 = a.step.row_tok0;
  p.error = a.seqs.error;
  p.max_seqs = a.seqs.max_seqs;
  p.rows = a.step.rows;
  p.fixed_base = static_cast<uint8_t*>(a.fixed_data);
  p.fixed_stride = a.fixed_stride;
  p.conv_offset = a.layer_state_offset;
  p.ssm_offset = a.layer_state_offset + ((s.conv_state_bytes() + 255) / 256 * 256);
  p.save_steps = static_cast<uint8_t*>(a.save_steps);
  p.save_step_stride = a.save_step_stride;
  p.save_max_steps = a.save_max_steps;
  p.conv_weight = a.conv_weight;
  p.a_log_bf16 = a.a_log_bf16;
  p.a_log = a.a_log;
  p.dt_bias = a.dt_bias;
  p.dt_bias_f32 = a.dt_bias_f32;
  p.norm_weight = a.norm_weight;
  p.norm_weight_f32 = a.norm_weight_f32;
  p.qkv = a.qkv;
  p.qkv_ld = a.qkv_ld;
  p.z = a.z;
  p.z_ld = a.z_ld;
  p.a = a.a;
  p.a_ld = a.a_ld;
  p.b = a.b;
  p.b_ld = a.b_ld;
  p.out = a.out;
  p.out_ld = a.out_ld;
  p.k_heads = s.k_heads;
  p.v_heads = s.v_heads;
  p.head_dim = s.head_dim;
  p.conv_kernel = s.conv_kernel;
  p.qkv_dim = s.qkv_dim();
  p.rms_eps = s.rms_eps;
  p.gate_sigmoid = s.gate_sigmoid ? 1 : 0;

#if defined(TS_DEVICE_HIP)
  // try_gdn_recur_norm already checked T1 decode, 16 K / 32 V heads, four taps,
  // sigmoid gating, state bounds, pitches and absence of speculative checkpoints.
  if (fuse_norm) {
    const char* arch = device_arch(stream);
    if (std::strcmp(arch, "gfx1151") == 0 || std::strcmp(arch, "gfx1201") == 0) {
      if (prefetch)
        return TS_LAUNCH(gdn_detail::gdn_prefetch_kernel, dim3(16 + kOutputPrefetchRows / 4), dim3(1024),
                         0, stream, p, prefetch);
      return TS_LAUNCH(gdn_detail::gdn_fused_step_kernel, dim3(16), dim3(1024), 0, stream, p);
    }
  }
  if (p.rows == 1 && a.save_steps && a.step.tokens >= 2 && a.step.tokens <= gdn_detail::kMaxReplaySteps &&
      p.k_heads == 16 && p.v_heads == 32 && p.head_dim == 128 && p.conv_kernel == 4 && p.gate_sigmoid &&
      std::strcmp(device_arch(stream), "gfx1201") == 0) {
    return TS_LAUNCH(gdn_detail::gdn_verify_recur_norm_gfx12_kernel, dim3(16), dim3(1024), 0, stream, p, a.step.tokens);
  }
#endif

  const int conv_nchunks = (p.rows == 1 && !a.save_steps && a.step.tokens >= 64)
                               ? std::min(32, backend::div_up(a.step.tokens, 64))
                               : 0;
  const size_t halo_bytes = static_cast<size_t>(conv_nchunks) * 3u * static_cast<size_t>(p.qkv_dim) * sizeof(uint16_t);
  uint16_t* halo_buf = conv_nchunks > 0 ? gdn_detail::get_gdn_conv_scratch(stream, halo_bytes) : nullptr;
  const bool fuse_conv_qk = (halo_buf != nullptr) && (a.step.tokens >= 8) && (TS_WARP_SIZE == 32) &&
                            ((p.k_heads & 1) == 0) && ((p.v_heads & 1) == 0) &&
                            ((reinterpret_cast<uintptr_t>(p.qkv) & 15u) == 0) && ((p.qkv_ld & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(halo_buf) & 15u) == 0) && ((p.qkv_dim & 7) == 0);
  if (halo_buf) {
    const int chunk_len = backend::div_up(a.step.tokens, conv_nchunks);
    const unsigned cb256 = static_cast<unsigned>(backend::div_up(p.qkv_dim, 256));
    TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_conv1d_save_halo_kernel,
                                 dim3(cb256, static_cast<unsigned>(conv_nchunks)), dim3(256), 0, stream, p, halo_buf,
                                 chunk_len, conv_nchunks));
    if (fuse_conv_qk) {
      const unsigned head_blocks = static_cast<unsigned>(backend::div_up(2 * p.k_heads + p.v_heads, 8));
      TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_conv1d_silu_qk_l2norm_prefill_kernel,
                                   dim3(head_blocks, static_cast<unsigned>(conv_nchunks)), dim3(128), 0, stream, p,
                                   halo_buf, chunk_len, conv_nchunks));
    } else {
      TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_conv1d_silu_prefill_rev_kernel,
                                   dim3(cb256, static_cast<unsigned>(conv_nchunks)), dim3(256), 0, stream, p, halo_buf,
                                   chunk_len, conv_nchunks));
    }
  } else {
    const unsigned conv_blocks = static_cast<unsigned>(backend::div_up(p.qkv_dim, 64));
    TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_conv1d_silu_kernel, dim3(conv_blocks, static_cast<unsigned>(p.rows)),
                                 dim3(64), 0, stream, p));
  }
  if (a.step.tokens >= 8) {
    constexpr int kWavesPerBlk = 128 / TS_WARP_SIZE;
    if (!fuse_conv_qk) {
      const bool qk_vec4 = (TS_WARP_SIZE == 32) && ((reinterpret_cast<uintptr_t>(p.qkv) & 15u) == 0) &&
                           ((p.qkv_ld & 7) == 0);
      if (qk_vec4) {
        const unsigned qk_blocks = static_cast<unsigned>(backend::div_up(p.k_heads * a.step.tokens, 8));
        TS_RETURN_IF_ERROR(
            TS_LAUNCH(gdn_detail::gdn_qk_l2norm_vec4_kernel, dim3(qk_blocks), dim3(128), 0, stream, p, a.step.tokens));
      } else {
        const unsigned qk_blocks = static_cast<unsigned>(backend::div_up(p.k_heads * a.step.tokens, kWavesPerBlk));
        TS_RETURN_IF_ERROR(
            TS_LAUNCH(gdn_detail::gdn_qk_l2norm_kernel, dim3(qk_blocks), dim3(128), 0, stream, p, a.step.tokens));
      }
    }
#if defined(TS_DEVICE_CUDA)
    if (p.rows == 1 && !a.save_steps && a.step.tokens >= 64) {
      const int nchunks = backend::div_up(a.step.tokens, 32);
      const size_t w_bytes = static_cast<size_t>(p.v_heads) * nchunks * 32 * 128 * sizeof(uint16_t);
      const size_t u_bytes = w_bytes;
      const size_t m_bytes = static_cast<size_t>(p.v_heads) * nchunks * 32 * 32 * sizeof(uint16_t);
      const size_t g_bytes = static_cast<size_t>(p.v_heads) * nchunks * 32 * sizeof(float);
      uint8_t* wy_ws = reinterpret_cast<uint8_t*>(gdn_detail::get_gdn_conv_scratch(stream, w_bytes + u_bytes + m_bytes + g_bytes));
      if (wy_ws) {
        uint16_t* W_buf = reinterpret_cast<uint16_t*>(wy_ws);
        uint16_t* U_buf = reinterpret_cast<uint16_t*>(wy_ws + w_bytes);
        uint16_t* M_buf = reinterpret_cast<uint16_t*>(wy_ws + w_bytes + u_bytes);
        float* G_buf = reinterpret_cast<float*>(wy_ws + w_bytes + u_bytes + m_bytes);
        TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_wy_prep_kernel,
                                     dim3(static_cast<unsigned>(p.v_heads), static_cast<unsigned>(nchunks)), dim3(128), 0,
                                     stream, p, nchunks, W_buf, U_buf, M_buf, G_buf));
        TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_wy_scan_kernel,
                                     dim3(static_cast<unsigned>(p.v_heads * 4), 1), dim3(256), 0, stream, p, nchunks,
                                     W_buf, U_buf, M_buf, G_buf));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_wy_prefill_kernel,
                                     dim3(static_cast<unsigned>(p.v_heads * 4), static_cast<unsigned>(p.rows)), dim3(128), 0,
                                     stream, p));
      }
    } else if (p.rows <= 2 && !a.save_steps && a.step.tokens >= 64) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_wy_prefill_kernel,
                                   dim3(static_cast<unsigned>(p.v_heads * 4), static_cast<unsigned>(p.rows)), dim3(128), 0, stream, p));
    } else
#endif
#if defined(TS_DEVICE_HIP)
    if (p.rows == 1 && !a.save_steps && a.step.tokens >= 64 && std::strcmp(device_arch(stream), "gfx1201") == 0) {
      constexpr int wy_c = 32;
      const int nchunks = backend::div_up(a.step.tokens, wy_c);
      const size_t w_bytes = static_cast<size_t>(p.v_heads) * nchunks * wy_c * 128 * sizeof(uint16_t);
      const size_t u_bytes = w_bytes;
      const size_t m_bytes = static_cast<size_t>(p.v_heads) * nchunks * wy_c * wy_c * sizeof(uint16_t);
      const size_t g_bytes = static_cast<size_t>(p.v_heads) * nchunks * wy_c * sizeof(float);
      uint8_t* wy_ws = reinterpret_cast<uint8_t*>(
          gdn_detail::get_gdn_conv_scratch(stream, w_bytes + u_bytes + m_bytes + g_bytes));
      if (wy_ws) {
        uint16_t* W_buf = reinterpret_cast<uint16_t*>(wy_ws);
        uint16_t* U_buf = reinterpret_cast<uint16_t*>(wy_ws + w_bytes);
        uint16_t* M_buf = reinterpret_cast<uint16_t*>(wy_ws + w_bytes + u_bytes);
        float* G_buf = reinterpret_cast<float*>(wy_ws + w_bytes + u_bytes + m_bytes);
        TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_wy_prep_gfx12_kernel,
                                     dim3(static_cast<unsigned>(p.v_heads), static_cast<unsigned>(nchunks)), dim3(128),
                                     0, stream, p, nchunks, W_buf, U_buf, M_buf, G_buf));
        TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_wy_scan_gfx12_kernel,
                                     dim3(static_cast<unsigned>(p.v_heads * 8), 1), dim3(64), 0, stream, p, nchunks,
                                     W_buf, U_buf, M_buf, G_buf));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::gdn_recurrence_128_prefill_kernel<8>),
                                     dim3(static_cast<unsigned>(p.v_heads * 8), static_cast<unsigned>(p.rows)),
                                     dim3(64), 0, stream, p));
      }
    } else if (p.rows == 1 && !a.save_steps && a.step.tokens == 4096 &&
        p.k_heads == 16 && p.v_heads == 32 && std::strcmp(device_arch(stream), "gfx1151") == 0) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::gdn_recurrence_128_prefill_kernel<4, 8, true, true>),
                                   dim3(static_cast<unsigned>(p.v_heads * 4)), dim3(128), 0, stream, p));
    } else
#endif
    if (p.rows <= 2 && !a.save_steps) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::gdn_recurrence_128_prefill_kernel<8>),
                                   dim3(static_cast<unsigned>(p.v_heads * 8), static_cast<unsigned>(p.rows)), dim3(64), 0, stream, p));
    } else if (a.save_steps) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::gdn_recurrence_128_prefill_kernel<4, 8>),
                                   dim3(static_cast<unsigned>(p.v_heads * 4), static_cast<unsigned>(p.rows)), dim3(128), 0, stream, p));
    } else {
      TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::gdn_recurrence_128_prefill_kernel<1>),
                                   dim3(static_cast<unsigned>(p.v_heads), static_cast<unsigned>(p.rows)), dim3(512), 0, stream, p));
    }
    const uintptr_t norm_w_addr = p.norm_weight_f32 ? reinterpret_cast<uintptr_t>(p.norm_weight_f32)
                                                    : reinterpret_cast<uintptr_t>(p.norm_weight);
    const bool ng_vec4 = (TS_WARP_SIZE == 32) &&
                         (((reinterpret_cast<uintptr_t>(p.out) | reinterpret_cast<uintptr_t>(p.z) | norm_w_addr) & 15u) == 0) &&
                         ((p.out_ld & 7) == 0) && ((p.z_ld & 7) == 0);
    if (ng_vec4) {
      const unsigned ng_blocks = static_cast<unsigned>(backend::div_up(p.v_heads * a.step.tokens, 8));
      return TS_LAUNCH(gdn_detail::gdn_out_norm_gate_vec4_kernel, dim3(ng_blocks), dim3(128), 0, stream, p, a.step.tokens);
    }
    const unsigned ng_blocks = static_cast<unsigned>(backend::div_up(p.v_heads * a.step.tokens, kWavesPerBlk));
    return TS_LAUNCH((gdn_detail::gdn_out_norm_gate_kernel<128>), dim3(ng_blocks), dim3(128), 0, stream, p, a.step.tokens);
  }
#if defined(TS_DEVICE_HIP)
  if (fuse_norm)
    return TS_LAUNCH(gdn_detail::gdn_recur_norm_kernel, dim3(32), dim3(512), 0, stream, p);
#endif
  if (p.rows <= 2 && p.v_heads * p.rows <= 64) {
    if (p.rows == 1 && p.v_heads <= 32) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::gdn_recurrence_128_split_kernel<8>),
                                   dim3(static_cast<unsigned>(p.v_heads * 8), static_cast<unsigned>(p.rows)), dim3(64),
                                   0, stream, p));
    } else {
      TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::gdn_recurrence_128_split_kernel<4>),
                                   dim3(static_cast<unsigned>(p.v_heads * 4), static_cast<unsigned>(p.rows)), dim3(128),
                                   0, stream, p));
    }
    const int ng_total = p.v_heads * a.step.tokens;
    if (ng_total <= 128) {
      return TS_LAUNCH((gdn_detail::gdn_out_norm_gate_kernel<TS_WARP_SIZE>), dim3(static_cast<unsigned>(ng_total)),
                       dim3(TS_WARP_SIZE), 0, stream, p, a.step.tokens);
    }
    constexpr int kWavesPerBlk = 128 / TS_WARP_SIZE;
    const unsigned ng_blocks = static_cast<unsigned>(backend::div_up(ng_total, kWavesPerBlk));
    return TS_LAUNCH((gdn_detail::gdn_out_norm_gate_kernel<128>), dim3(ng_blocks), dim3(128), 0, stream, p, a.step.tokens);
  }
  return TS_LAUNCH(gdn_detail::gdn_recurrence_128_kernel, dim3(static_cast<unsigned>(p.v_heads), static_cast<unsigned>(p.rows)), dim3(512), 0, stream, p);
}

#if defined(TS_DEVICE_HIP)
static Status try_gdn_recur_norm_impl(backend::Stream& stream, const GdnArgs& a, bool& launched,
                                      const void* prefetch) {
  launched = false;
  const auto& sh = a.shape;
  if (!a.step.decode || a.step.tokens != 1 || a.step.rows != 1 || a.save_steps ||
      sh.k_heads != 16 || sh.v_heads != 32 || sh.head_dim != 128 || sh.conv_kernel != 4 || !sh.gate_sigmoid)
    return Status::ok();
  const char* arch = device_arch(stream);
  if (std::strcmp(arch, "gfx1151") != 0 && std::strcmp(arch, "gfx1201") != 0) return Status::ok();
  if (!a.step.row_seq || !a.step.row_ntok || !a.step.row_tok0 || a.seqs.max_seqs < 1 ||
      a.qkv_ld < sh.qkv_dim() || a.z_ld < sh.v_dim() || a.a_ld < sh.v_heads || a.b_ld < sh.v_heads ||
      a.out_ld < sh.v_dim() || a.layer_state_offset > a.fixed_stride ||
      sh.layer_state_bytes() > a.fixed_stride - a.layer_state_offset)
    return invalid_argument("gdn: invalid T1 row, strides or fixed state");
  TS_RETURN_IF_ERROR(gdn_forward_impl(stream, a, true, prefetch));
  launched = true;
  return Status::ok();
}

Status try_gdn_recur_norm(backend::Stream& stream, const GdnArgs& a, bool& launched) {
  return try_gdn_recur_norm_impl(stream, a, launched, nullptr);
}

Status try_gdn_prefetch(backend::Stream& stream, const GdnArgs& a, const MatrixDesc& w,
                        uint16_t* y, int ldy, bool& launched) {
  launched = false;
  if (w.format != MatrixFormat::kFP8 || w.n != 2048 || w.k != 4096 || !w.data || !w.scales ||
      !a.out || a.out_ld < 4096 || (a.out_ld & 7) || !y || ldy < 2048 ||
      ((reinterpret_cast<uintptr_t>(w.data) | reinterpret_cast<uintptr_t>(a.out)) & 15u) ||
      std::strcmp(device_arch(stream), "gfx1151") != 0)
    return Status::ok();
  // Reject overlap before the recurrence updates its history. Only the first row is live.
  const auto input = reinterpret_cast<uintptr_t>(a.out);
  const auto output = reinterpret_cast<uintptr_t>(y);
  if (input <= output ? output - input < 4096 * sizeof(uint16_t) : input - output < 2048 * sizeof(uint16_t))
    return invalid_argument("gdn prefetch: projection input and output overlap");
  TS_RETURN_IF_ERROR(check_matrix(w, "gdn out_proj"));
  TS_RETURN_IF_ERROR(try_gdn_recur_norm_impl(stream, a, launched, w.data));
  if (!launched) return Status::ok();
  Fp8Args proj;
  proj.w = w;
  proj.x = a.out;
  proj.ldx = a.out_ld;
  proj.tokens = 1;
  proj.y = y;
  proj.ldy = ldy;
  proj.output_prefetched = true;
  return fp8_gemv(stream, proj);
}

Status gdn_forward(backend::Stream& stream, const GdnArgs& a) {
  bool launched = false;
  TS_RETURN_IF_ERROR(try_gdn_recur_norm(stream, a, launched));
  if (launched) return Status::ok();
  return gdn_forward_impl(stream, a, false);
}
#endif

Status apply_silu_gate(backend::Stream& stream, uint16_t* y, int ldy, const uint16_t* gate, int ldg, int tokens, int width) {
  if (!y || !gate || tokens < 1 || width < 1 || ldy < width || ldg < width)
    return invalid_argument("apply_silu_gate: bad arguments");
  const gdn_detail::GateParams p{y, ldy, gate, ldg, tokens, width};
  const bool vec8 = (((reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(gate)) & 15u) == 0) &&
                    ((width & 7) == 0) && ((ldy & 7) == 0) && ((ldg & 7) == 0);
  if (vec8) {
    const int width8 = width >> 3;
    if (tokens <= 8) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(width8, TS_WARP_SIZE));
      return TS_LAUNCH((gdn_detail::silu_gate_vec8_kernel<TS_WARP_SIZE>),
                       dim3(bx, static_cast<unsigned>(tokens)), dim3(TS_WARP_SIZE), 0, stream, p);
    }
    const unsigned bx = static_cast<unsigned>(backend::div_up(width8, 256));
    return TS_LAUNCH((gdn_detail::silu_gate_vec8_kernel<256>),
                     dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream, p);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, 256));
  return TS_LAUNCH(gdn_detail::silu_gate_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream, p);
}

Status argmax_f32(backend::Stream& stream, const float* logits, int n, int32_t* out_id) {
  return argmax_f32_rows(stream, logits, 1, n, n, out_id);
}

Status argmax_f32_rows(backend::Stream& stream, const float* logits, int rows, int ld, int n, int32_t* out_ids) {
  if (!logits || rows < 1 || ld < n || n < 1 || !out_ids) return invalid_argument("argmax_f32_rows: bad arguments");
  if (n >= 65536 && rows <= 64) {
    constexpr int kChunks = 16;
    static std::mutex am_mu;
    static uint8_t* am_buf[16] = {};
    const int dev = gdn_detail::gdn_current_device();
    if (dev >= 0) {
      if (!am_buf[dev]) {
        std::lock_guard<std::mutex> lock(am_mu);
        if (!am_buf[dev]) {
          void* ptr = gdn_detail::gdn_dev_malloc_relaxed(64 * kChunks * 8);
          if (ptr) am_buf[dev] = static_cast<uint8_t*>(ptr);
        }
      }
      if (am_buf[dev]) {
        float* pv = reinterpret_cast<float*>(am_buf[dev]);
        int32_t* pi = reinterpret_cast<int32_t*>(am_buf[dev] + 64 * kChunks * 4);
        TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::argmax_f32_part_kernel, dim3(kChunks, static_cast<unsigned>(rows)),
                                     dim3(256), 0, stream, logits, ld, n, kChunks, pv, pi));
        return TS_LAUNCH(gdn_detail::argmax_f32_final_kernel, dim3(static_cast<unsigned>(rows)), dim3(TS_WARP_SIZE), 0,
                         stream, pv, pi, kChunks, out_ids);
      }
    }
  }
  return TS_LAUNCH(gdn_detail::argmax_f32_rows_kernel, dim3(1, static_cast<unsigned>(rows)), dim3(1024), 0, stream, logits, ld, n, out_ids);
}

Status bf16_tiny_n_mma(backend::Stream& stream, const uint16_t* w, const uint16_t* x, int ldx, uint16_t* y, int ldy,
                       int m, int n, int k) {
#if defined(TS_DEVICE_CUDA)
  if (!w || !x || !y || m < 1 || n < 1 || k < 32 || (k % 32 != 0))
    return invalid_argument("bf16_tiny_n_mma: bad arguments");
  const unsigned gx = static_cast<unsigned>(backend::div_up(n, 8));
  const unsigned gy = static_cast<unsigned>(backend::div_up(m, 16));
  if (k >= 2048 && m <= 64 && n <= 256) {
    constexpr int kSplitK = 4;
    static std::mutex sk_mu;
    static float* sk_buf[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
      if (!sk_buf[dev]) {
        std::lock_guard<std::mutex> lock(sk_mu);
        if (!sk_buf[dev]) {
          cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
          const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
          if (ex_err != cudaSuccess) {
            TS_LOG_WARN("bf16_tiny_n_mma: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                        cudaGetErrorString(ex_err));
          }
          void* ptr = nullptr;
          const cudaError_t alloc_err = cudaMalloc(&ptr, kSplitK * 64 * 256 * sizeof(float));
          if (alloc_err == cudaSuccess) {
            sk_buf[dev] = static_cast<float*>(ptr);
          } else {
            TS_LOG_WARN("bf16_tiny_n_mma: cudaMalloc failed: %s", cudaGetErrorString(alloc_err));
          }
          if (ex_err == cudaSuccess) {
            const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
            if (res_err != cudaSuccess) {
              TS_LOG_WARN("bf16_tiny_n_mma: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                          cudaGetErrorString(res_err));
            }
          }
        }
      }
      if (sk_buf[dev]) {
        TS_RETURN_IF_ERROR(TS_LAUNCH((gdn_detail::bf16_tiny_n_mma_kernel<kSplitK>), dim3(gx, gy, kSplitK), dim3(256), 0,
                                     stream, w, x, ldx, y, sk_buf[dev], ldy, m, n, k));
        return TS_LAUNCH((gdn_detail::bf16_tiny_n_reduce_kernel<kSplitK>),
                         dim3(static_cast<unsigned>(backend::div_up(m * n, 256))), dim3(256), 0, stream, sk_buf[dev], y,
                         ldy, m, n);
      }
    }
  }
  return TS_LAUNCH((gdn_detail::bf16_tiny_n_mma_kernel<1>), dim3(gx, gy, 1), dim3(256), 0, stream, w, x, ldx, y, nullptr,
                   ldy, m, n, k);
#else
  (void)stream; (void)w; (void)x; (void)ldx; (void)y; (void)ldy; (void)m; (void)n; (void)k;
  return unimplemented("bf16_tiny_n_mma: CUDA only");
#endif
}

namespace gdn_detail {

struct CommitReplayParams {
  uint8_t* fixed_base;
  size_t fixed_stride;
  const uint8_t* save_steps;
  size_t save_step_stride;
  size_t layer_state_bytes;
  size_t ssm_offset;
  size_t conv_bytes;
  int num_gdn_layers;
  int v_heads;
  int save_max_steps;
  int seqs[8];
  int m_steps[8];
};

TS_GLOBAL void TS_LAUNCH_BOUNDS(512) gdn_commit_replay_kernel(CommitReplayParams p) {
  constexpr int D = 128;
  TS_SHARED float k_s[kMaxReplaySteps][D];
  TS_SHARED float dec_s[kMaxReplaySteps];

  const int bx = static_cast<int>(ts_block_x());
  const int by = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int row = by / p.num_gdn_layers;
  const int layer = by - row * p.num_gdn_layers;
  const int seq = p.seqs[row];
  const int m = p.m_steps[row];
  if (seq < 0 || m <= 0) return;

  const size_t layer_off = static_cast<size_t>(layer) * p.layer_state_bytes;

  if (bx == p.v_heads) {
    if (m - 1 < p.save_max_steps) {
      const dev::u32x4* src = reinterpret_cast<const dev::u32x4*>(
          p.save_steps + static_cast<size_t>(row * p.save_max_steps + (m - 1)) * p.save_step_stride + layer_off);
      dev::u32x4* dst = reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + layer_off);
      const size_t nvec = p.conv_bytes >> 4;
      for (size_t i = tid; i < nvec; i += 512) dst[i] = src[i];
    }
    return;
  }

  const int hv = bx;
  const int dv = tid >> 2;
  const int dk0 = (tid & 3) * 32;
  dev::u32x4* s_v4 =
      reinterpret_cast<dev::u32x4*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + layer_off + p.ssm_offset) +
      static_cast<size_t>(hv) * (D * D / 8);

  const int max_t = p.save_max_steps + 1;
  const auto* records = reinterpret_cast<const ReplayRecord*>(
      p.save_steps + static_cast<size_t>(row * p.save_max_steps) * p.save_step_stride + layer_off + p.ssm_offset) +
      static_cast<size_t>(hv) * max_t;

  // Preload all m steps of k_s[t][0..127] and dec_s[t] in parallel -> 1 single barrier for the whole kernel!
  for (int idx = tid; idx < m * D; idx += 512) {
    const int t = idx >> 7;
    const int d = idx & 127;
    k_s[t][d] = records[t].key[d];
    if (d == 0) dec_s[t] = records[t].decay;
  }

  float S[32];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#if defined(TS_DEVICE_CUDA)
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(s_v4 + g * 512 + tid));
    load_bf16x8(dev::u32x4{v.x, v.y, v.z, v.w}, &S[g * 8]);
#else
    load_bf16x8(s_v4[g * 512 + tid], &S[g * 8]);
#endif
  }
  ts_barrier();

  for (int t = 0; t < m; ++t) {
    const float delta = records[t].delta[dv];
    const float decay = dec_s[t];
    const float* ks = k_s[t] + dk0;
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = fmaf(ks[i], delta, S[i] * decay);
  }

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const dev::u32x4 v = pack_bf16x8(&S[g * 8]);
#if defined(TS_DEVICE_CUDA)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(s_v4 + g * 512 + tid), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
#else
    s_v4[g * 512 + tid] = v;
#endif
  }
}

}  // namespace gdn_detail

bool gdn_supports_commit_replay() { return true; }

Status gdn_commit_replay(backend::Stream& stream, const GdnCommitArgs& a) {
  if (!a.fixed_data || !a.save_steps || a.batch < 1 || a.batch > 8 || a.num_gdn_layers < 1 || a.shape.head_dim != 128)
    return invalid_argument("gdn_commit_replay: bad arguments");
  if (a.save_max_steps < 1 || a.save_max_steps >= gdn_detail::kMaxReplaySteps)
    return invalid_argument("gdn_commit_replay: invalid replay capacity");
  gdn_detail::CommitReplayParams p{};
  p.fixed_base = static_cast<uint8_t*>(a.fixed_data);
  p.fixed_stride = a.fixed_stride;
  p.save_steps = static_cast<const uint8_t*>(a.save_steps);
  p.save_step_stride = a.save_step_stride;
  p.layer_state_bytes = a.shape.layer_state_bytes();
  p.ssm_offset = (a.shape.conv_state_bytes() + 255) / 256 * 256;
  p.conv_bytes = a.shape.conv_state_bytes();
  p.num_gdn_layers = a.num_gdn_layers;
  p.v_heads = a.shape.v_heads;
  p.save_max_steps = a.save_max_steps;
  for (int i = 0; i < a.batch; ++i) {
    if (a.m_steps[i] > a.save_max_steps + 1)
      return invalid_argument("gdn_commit_replay: accepted prefix exceeds replay capacity");
    p.seqs[i] = a.seqs[i];
    p.m_steps[i] = a.m_steps[i];
  }
  return TS_LAUNCH(gdn_detail::gdn_commit_replay_kernel,
                   dim3(static_cast<unsigned>(a.shape.v_heads + 1), static_cast<unsigned>(a.batch * a.num_gdn_layers)),
                   dim3(512), 0, stream, p);
}

Status transpose_i32(backend::Stream& stream, const int32_t* src, int32_t* dst, int rows, int cols) {
  if (!src || !dst || rows < 1 || cols < 1) return invalid_argument("transpose_i32: bad arguments");
  const unsigned blocks = static_cast<unsigned>(backend::div_up(rows * cols, 256));
  return TS_LAUNCH(gdn_detail::transpose_i32_kernel, dim3(blocks), dim3(256), 0, stream, src, dst, rows, cols);
}

}  // namespace blocks
}  // namespace ts
