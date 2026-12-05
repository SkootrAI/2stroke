// Vision self-attention: per head, O = softmax(Q K^T * 0.125) V over the whole image
// segment, non-causal, no mask. Flash style: a block of 4 warps owns 64 queries of one head and walks the
// keys in tiles of 64 staged in LDS; each warp keeps 16 queries.
//
// The scores are computed transposed, S^T = K Q^T (A = K rows from LDS, B = Q^T columns kept in
// registers), so the WMMA result holds one query per lane column: the online-softmax state (running max,
// partial sum, the rescale of O) is per lane, and on gfx12 the score accumulator already has the layout
// of the B operand of the next product, O^T += V^T P^T (gfx11 needs one lane exchange with lane ^ 16).
// Q K^T: BF16 WMMA. P V: FP16 WMMA (P in [0, 1] keeps 3 more mantissa bits in FP16 than in BF16; V is
// converted from BF16 with saturation). Softmax statistics, exp and the accumulators are FP32.
#include "backend/device_compat.h"
#include "kernels/dense/wmma_arch.h"
#include "vision/bf16.h"
#include "vision/vision_kernels.h"

namespace ts {
namespace vision {
namespace kern {
namespace {

using ts::kernels::dense::wmma::float8_t;
using ts::kernels::dense::wmma::half16_t;
using ts::kernels::dense::wmma::half8_t;
using ts::kernels::dense::wmma::short16_t;
using ts::kernels::dense::wmma::short8_t;
using ts::kernels::dense::wmma::u32x4_t;

constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;
constexpr int kQ = 16 * kWarps;  // queries per block
constexpr int kKT = 64;          // keys per tile
constexpr int kHD = 64;
constexpr int kLd = 3072;        // packed QKV row
constexpr int kKs = kHD + 8;     // LDS row strides (144 bytes)
constexpr int kVs = kKT + 8;

TS_DEVICE ts_f16 to_half_sat(uint16_t b) {
  float f = bf16_to_f32(b);
  f = fminf(fmaxf(f, -65504.0f), 65504.0f);
  return static_cast<ts_f16>(f);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) attention_kernel(const uint16_t* qkv, int L, uint16_t* out) {
  __shared__ __attribute__((aligned(16))) uint16_t ks[kKT * kKs];   // K tile [key][dim], bf16
  __shared__ __attribute__((aligned(16))) ts_f16 vt[kHD * kVs];   // V tile transposed [dim][key], fp16
  const int t = static_cast<int>(ts_thread_x());
  const int lane = t & 31, warp = t >> 5;
  const int head = static_cast<int>(ts_block_y());
  const int q0 = static_cast<int>(ts_block_x()) * kQ + warp * 16;
  const int qi = q0 + (lane & 15);
  const int hi = lane >> 4;

  // Q^T as the B operand, 4 chunks of 16 dims.
#if defined(TS_WMMA_GFX12) || defined(TS_WMMA_CUDA)
  short8_t qb[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    qb[c] = short8_t{0, 0, 0, 0, 0, 0, 0, 0};
    if (qi < L) qb[c] = *reinterpret_cast<const short8_t*>(qkv + static_cast<size_t>(qi) * kLd + head * kHD + c * 16 + hi * 8);
  }
#elif defined(TS_WMMA_GFX11)
  short16_t qb[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    short8_t lo = short8_t{0, 0, 0, 0, 0, 0, 0, 0}, hh = lo;
    if (qi < L) {
      const uint16_t* src = qkv + static_cast<size_t>(qi) * kLd + head * kHD + c * 16;
      lo = *reinterpret_cast<const short8_t*>(src);
      hh = *reinterpret_cast<const short8_t*>(src + 8);
    }
    qb[c] = __builtin_shufflevector(lo, hh, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  }
#endif

  float8_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
  float mrun = -INFINITY, lsum = 0.0f;

  const int lk = t >> 1, ld = (t & 1) * 32;  // this thread stages key lk, dims ld..ld+31
  for (int k0 = 0; k0 < L; k0 += kKT) {
    {
      const int key = k0 + lk;
      const bool ok = key < L;
      const uint16_t* kp = qkv + static_cast<size_t>(ok ? key : 0) * kLd + 1024 + head * kHD + ld;
      const uint16_t* vp = kp + 1024;
      const u32x4_t zero = u32x4_t{0, 0, 0, 0};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const u32x4_t kv = ok ? reinterpret_cast<const u32x4_t*>(kp)[c] : zero;
        *reinterpret_cast<u32x4_t*>(&ks[lk * kKs + ld + c * 8]) = kv;
        const u32x4_t vv = ok ? reinterpret_cast<const u32x4_t*>(vp)[c] : zero;
        const uint32_t w[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          vt[(ld + c * 8 + 2 * e) * kVs + lk] = to_half_sat(static_cast<uint16_t>(w[e] & 0xffffu));
          vt[(ld + c * 8 + 2 * e + 1) * kVs + lk] = to_half_sat(static_cast<uint16_t>(w[e] >> 16));
        }
      }
    }
    ts_barrier();

    // S^T for 4 key sub-tiles of 16.
    float8_t s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s[j] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
#if defined(TS_WMMA_GFX12) || defined(TS_WMMA_CUDA)
        const short8_t a = *reinterpret_cast<const short8_t*>(&ks[(j * 16 + (lane & 15)) * kKs + c * 16 + hi * 8]);
#if defined(TS_WMMA_CUDA)
        s[j] = ts_wmma_bf16_16x16x16(a, qb[c], s[j]);
#else
        s[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, qb[c], s[j]);
#endif
#elif defined(TS_WMMA_GFX11)
        const uint16_t* src = &ks[(j * 16 + (lane & 15)) * kKs + c * 16];
        const short8_t lo = *reinterpret_cast<const short8_t*>(src), hh = *reinterpret_cast<const short8_t*>(src + 8);
        const short16_t a = __builtin_shufflevector(lo, hh, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        s[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, qb[c], s[j]);
#endif
      }
    }

    // Scale, mask, online softmax. Element e of s[j] is key k0 + 16 j + (gfx12) 8 hi + e / (gfx11) 2 e + hi.
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
#if defined(TS_WMMA_GFX12) || defined(TS_WMMA_CUDA)
        const int key = k0 + 16 * j + 8 * hi + e;
#else
        const int key = k0 + 16 * j + 2 * e + hi;
#endif
        const float v = key < L ? s[j][e] * 0.125f : -INFINITY;
        s[j][e] = v;
        mx = fmaxf(mx, v);
      }
    mx = fmaxf(mx, ts_shfl_xor(mx, 16));
    const float mnew = fmaxf(mrun, mx);
    const float corr = expf(mrun - mnew);
    mrun = mnew;
    float psum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float pv = expf(s[j][e] - mnew);
        s[j][e] = pv;
        psum += pv;
      }
    lsum = lsum * corr + psum;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) o[i][e] *= corr;

    // O^T += V^T P^T.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#if defined(TS_WMMA_GFX12) || defined(TS_WMMA_CUDA)
      half8_t pb;
#pragma unroll
      for (int e = 0; e < 8; ++e) pb[e] = static_cast<ts_f16>(s[j][e]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const half8_t a = *reinterpret_cast<const half8_t*>(&vt[(i * 16 + (lane & 15)) * kVs + j * 16 + hi * 8]);
#if defined(TS_WMMA_CUDA)
        o[i] = ts_wmma_f16_16x16x16(a, pb, o[i]);
#else
        o[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, pb, o[i]);
#endif
      }
#elif defined(TS_WMMA_GFX11)
      half8_t own;
#pragma unroll
      for (int e = 0; e < 8; ++e) own[e] = static_cast<ts_f16>(s[j][e]);
      const u32x4_t ow = __builtin_bit_cast(u32x4_t, own);
      const u32x4_t pw = u32x4_t{ts_shfl_xor(ow.x, 16), ts_shfl_xor(ow.y, 16), ts_shfl_xor(ow.z, 16), ts_shfl_xor(ow.w, 16)};
      const half8_t other = __builtin_bit_cast(half8_t, pw);
      const half8_t ev = hi ? other : own;  // keys 2e
      const half8_t od = hi ? own : other;  // keys 2e + 1
      const half16_t pb = __builtin_shufflevector(ev, od, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const ts_f16* src = &vt[(i * 16 + (lane & 15)) * kVs + j * 16];
        const half8_t lo = *reinterpret_cast<const half8_t*>(src), hh = *reinterpret_cast<const half8_t*>(src + 8);
        const half16_t a = __builtin_shufflevector(lo, hh, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        o[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, pb, o[i]);
      }
#endif
    }
    ts_barrier();
  }

  lsum += ts_shfl_xor(lsum, 16);
  if (qi >= L) return;
  uint16_t* dst = out + static_cast<size_t>(qi) * 1024 + head * kHD;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(TS_WMMA_GFX12) || defined(TS_WMMA_CUDA)
      const int d = i * 16 + 8 * hi + e;
#else
      const int d = i * 16 + 2 * e + hi;
#endif
      dst[d] = f32_to_bf16(o[i][e] / lsum);
    }
}

}  // namespace

Status attention(backend::Stream& stream, const uint16_t* qkv, int seq, uint16_t* out) {
  if (!qkv || !out || seq <= 0) return invalid_argument("vision attention: bad arguments");
  const dim3 grid((seq + kQ - 1) / kQ, 16);
  return TS_LAUNCH(attention_kernel, grid, dim3(kThreads), 0, stream, qkv, seq, out);
}

}  // namespace kern
}  // namespace vision
}  // namespace ts
