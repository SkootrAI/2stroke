// Clean-room Apple Metal implementation of the Pixtral-style 30-layer Vision Transformer encoder.
#include "blocks/pixtral_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "backend/metal/metal_backend.h"
#include "blocks/gemm_bf16.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;

constexpr const char* kPixtralVisionLib = "ts_metal_pixtral_vision";

constexpr const char* kPixtralVisionMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t u) {
  return as_type<float>(uint32_t(u) << 16);
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

// RMSNorm: y[r, c] = x[r, c] * rsqrt(mean(x^2) + eps) * w[c]. Safe for in-place (y == x).
struct PixtralRmsNormParams {
  int32_t rows;
  int32_t width;
  float eps;
};

kernel void pixtral_rmsnorm_bf16_k(device const uint16_t* x [[buffer(0)]],
                                   device const uint16_t* w [[buffer(1)]],
                                   device uint16_t* y [[buffer(2)]],
                                   constant PixtralRmsNormParams& p [[buffer(3)]],
                                   uint tid [[thread_position_in_threadgroup]],
                                   uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float s_sq[8];
  const int r = int(bid);
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  if (r >= p.rows) return;

  device const uint16_t* xr = x + size_t(r) * size_t(p.width);
  float sq = 0.0f;
  for (int c = int(tid); c < p.width; c += 256) {
    const float v = bf16_to_f32(xr[c]);
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  if (lane == 0u) s_sq[warp] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += s_sq[i];
  const float inv = rsqrt(tot / float(p.width) + p.eps);

  device uint16_t* yr = y + size_t(r) * size_t(p.width);
  for (int c = int(tid); c < p.width; c += 256) {
    const float v = bf16_to_f32(xr[c]) * inv * bf16_to_f32(w[c]);
    yr[c] = f32_to_bf16(v);
  }
}

// In-place 2D RoPE on adjacent interleaved pairs (2*i, 2*i+1) for both Q and K [N_p, heads, head_dim].
struct PixtralRope2dParams {
  int32_t n_patches;
  int32_t heads;
  int32_t head_dim;
};

kernel void pixtral_rope2d_interleaved_k(device uint16_t* q [[buffer(0)]],
                                         device uint16_t* k [[buffer(1)]],
                                         device const float* cos_tab [[buffer(2)]],
                                         device const float* sin_tab [[buffer(3)]],
                                         constant PixtralRope2dParams& p [[buffer(4)]],
                                         uint2 gid [[thread_position_in_grid]]) {
  const int half_d = p.head_dim / 2;
  const int idx = int(gid.x);
  const int patch = int(gid.y);
  const int per_tensor = p.heads * half_d;
  if (idx >= 2 * per_tensor || patch >= p.n_patches) return;

  const int is_k = idx / per_tensor;
  const int rem = idx - is_k * per_tensor;
  const int h = rem / half_d;
  const int i = rem - h * half_d;

  const float c = cos_tab[size_t(patch) * size_t(half_d) + size_t(i)];
  const float s = sin_tab[size_t(patch) * size_t(half_d) + size_t(i)];
  device uint16_t* base = (is_k ? k : q) + (size_t(patch) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
  const float x0 = bf16_to_f32(base[2 * i]);
  const float x1 = bf16_to_f32(base[2 * i + 1]);
  base[2 * i] = f32_to_bf16(x0 * c - x1 * s);
  base[2 * i + 1] = f32_to_bf16(x0 * s + x1 * c);
}

// Single-pass online-softmax bidirectional multi-head self-attention (head_dim <= 128).
// Grid: (n_patches, heads), Threadgroup: 128 (4 SIMD groups).
struct PixtralAttnParams {
  int32_t n_patches;
  int32_t heads;
  int32_t head_dim;
  float scale;
};

kernel void pixtral_bidir_attn_k(device const uint16_t* q [[buffer(0)]],
                                 device const uint16_t* k [[buffer(1)]],
                                 device const uint16_t* v [[buffer(2)]],
                                 device uint16_t* out [[buffer(3)]],
                                 constant PixtralAttnParams& p [[buffer(4)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float q_s[128];
  threadgroup float scores[128];
  threadgroup float red_max[4];
  threadgroup float red_sum[4];

  const uint tid = tid2.x;
  const int q_pos = int(bid.x);
  const int h = int(bid.y);
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  if (q_pos >= p.n_patches || h >= p.heads) return;

  const size_t q_off = (size_t(q_pos) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
  if (int(tid) < p.head_dim) q_s[tid] = bf16_to_f32(q[q_off + size_t(tid)]) * p.scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_cur = -INFINITY;
  float l_cur = 0.0f;
  float o_val = 0.0f;

  for (int k0 = 0; k0 < p.n_patches; k0 += 128) {
    const int ki = k0 + int(tid);
    float sc = -INFINITY;
    if (ki < p.n_patches) {
      device const uint16_t* k_ptr = k + (size_t(ki) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
      float dot = 0.0f;
      for (int d = 0; d < p.head_dim; ++d) dot = fma(q_s[d], bf16_to_f32(k_ptr[d]), dot);
      sc = dot;
    }

    const float wm = simd_max(sc);
    if (lane == 0u) red_max[warp] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float blk_max = max(max(red_max[0], red_max[1]), max(red_max[2], red_max[3]));
    const float m_new = max(m_cur, blk_max);
    const float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
    const float pv = (ki < p.n_patches) ? exp(sc - m_new) : 0.0f;
    scores[tid] = pv;

    const float ws = simd_sum(pv);
    if (lane == 0u) red_sum[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float blk_sum = red_sum[0] + red_sum[1] + red_sum[2] + red_sum[3];

    if (int(tid) < p.head_dim) {
      o_val *= alpha;
      const int kend = min(128, p.n_patches - k0);
      for (int j = 0; j < kend; ++j) {
        device const uint16_t* v_ptr = v + (size_t(k0 + j) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
        o_val = fma(scores[j], bf16_to_f32(v_ptr[tid]), o_val);
      }
    }
    l_cur = l_cur * alpha + blk_sum;
    m_cur = m_new;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(tid) < p.head_dim) {
    out[q_off + size_t(tid)] = f32_to_bf16(o_val / l_cur);
  }
}

// Elementwise SwiGLU in-place into gate: gate[i] = SiLU(gate[i]) * up[i].
struct PixtralElemParams {
  uint64_t count;
};

kernel void pixtral_swiglu_bf16_k(device uint16_t* gate [[buffer(0)]],
                                  device const uint16_t* up [[buffer(1)]],
                                  constant PixtralElemParams& p [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint grid_size [[threads_per_grid]]) {
  for (uint64_t i = uint64_t(gid); i < p.count; i += uint64_t(grid_size)) {
    const float g = bf16_to_f32(gate[i]);
    const float u = bf16_to_f32(up[i]);
    const float silu = g / (1.0f + exp(-g));
    gate[i] = f32_to_bf16(silu * u);
  }
}

// Channel-major spatial unfold: [h_tok * merge, w_tok * merge, hidden] -> [h_tok * w_tok, hidden * merge * merge].
// For each channel d, the merge x merge spatial entries (0,0), (0,1), (1,0), (1,1) are contiguous.
struct PixtralUnfoldParams {
  int32_t h_tok;
  int32_t w_tok;
  int32_t hidden;
  int32_t merge;
};

kernel void pixtral_unfold_channel_major_k(device const uint16_t* x [[buffer(0)]],
                                           device uint16_t* y [[buffer(1)]],
                                           constant PixtralUnfoldParams& p [[buffer(2)]],
                                           uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.hidden || t >= p.h_tok * p.w_tok) return;

  const int tr = t / p.w_tok;
  const int tc = t - tr * p.w_tok;
  const int w_patches = p.w_tok * p.merge;
  const int m2 = p.merge * p.merge;
  device uint16_t* dst = y + (size_t(t) * size_t(p.hidden) + size_t(d)) * size_t(m2);
  for (int dr = 0; dr < p.merge; ++dr) {
    for (int dc = 0; dc < p.merge; ++dc) {
      const int patch = (tr * p.merge + dr) * w_patches + (tc * p.merge + dc);
      dst[dr * p.merge + dc] = x[size_t(patch) * size_t(p.hidden) + size_t(d)];
    }
  }
}

// Elementwise GELU_tanh in-place: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
kernel void pixtral_gelu_tanh_bf16_k(device uint16_t* x [[buffer(0)]],
                                     constant PixtralElemParams& p [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]],
                                     uint grid_size [[threads_per_grid]]) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  for (uint64_t i = uint64_t(gid); i < p.count; i += uint64_t(grid_size)) {
    const float v = bf16_to_f32(x[i]);
    const float inner = clamp(kSqrt2OverPi * (v + 0.044715f * v * v * v), -20.0f, 20.0f);
    x[i] = f32_to_bf16(0.5f * v * (1.0f + tanh(inner)));
  }
}

// Dequantize GGML Q8_0 (2-byte FP16 scale + 32 x int8 per block) into contiguous BF16 [num_blocks * 32].
struct PixtralDequantQ8Params {
  uint64_t num_blocks;
};

kernel void pixtral_dequant_q8_0_to_bf16_k(device const uint8_t* src [[buffer(0)]],
                                           device uint16_t* dst [[buffer(1)]],
                                           constant PixtralDequantQ8Params& p [[buffer(2)]],
                                           uint gid [[thread_position_in_grid]],
                                           uint grid_size [[threads_per_grid]]) {
  const uint64_t total_elems = p.num_blocks * 32u;
  for (uint64_t elem = uint64_t(gid); elem < total_elems; elem += uint64_t(grid_size)) {
    const uint64_t blk = elem >> 5;
    const uint32_t lane = uint32_t(elem & 31u);
    device const uint8_t* bp = src + blk * 34u;
    const uint16_t d16 = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
    const float sc = float(as_type<half>(d16));
    const int8_t q = int8_t(bp[2u + lane]);
    dst[elem] = f32_to_bf16(sc * float(q));
  }
}
)msl";

uint16_t host_f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// Separable 2-pass INTER_AREA resize (exact box-area average on downscale axes, bilinear on upscale axes)
// followed by CLIP RGB normalization.
void resize_area_clip_normalize(const uint8_t* rgb, int src_w, int src_h, int dst_w, int dst_h,
                                std::vector<float>* out_rgb) {
  // Pass 1: horizontal resample [src_h, src_w, 3] -> [src_h, dst_w, 3] in [0, 255] FP32.
  std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3);
  const double sx = static_cast<double>(src_w) / static_cast<double>(dst_w);
  if (dst_w == src_w) {
    for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = static_cast<float>(rgb[i]);
  } else if (dst_w < src_w) {
    for (int y = 0; y < src_h; ++y) {
      const uint8_t* src_row = rgb + static_cast<size_t>(y) * src_w * 3;
      float* dst_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
      for (int dx = 0; dx < dst_w; ++dx) {
        const double x0 = static_cast<double>(dx) * sx;
        const double x1 = static_cast<double>(dx + 1) * sx;
        const int ix0 = std::max(0, static_cast<int>(std::floor(x0)));
        const int ix1 = std::min(src_w, static_cast<int>(std::ceil(x1)));
        double wsum = 0.0, a0 = 0.0, a1 = 0.0, a2 = 0.0;
        for (int ix = ix0; ix < ix1; ++ix) {
          const double w = std::min(static_cast<double>(ix + 1), x1) - std::max(static_cast<double>(ix), x0);
          if (w > 0.0) {
            const uint8_t* p = src_row + static_cast<size_t>(ix) * 3;
            a0 += w * p[0];
            a1 += w * p[1];
            a2 += w * p[2];
            wsum += w;
          }
        }
        const double inv = wsum > 0.0 ? (1.0 / wsum) : 0.0;
        dst_row[static_cast<size_t>(dx) * 3 + 0] = static_cast<float>(a0 * inv);
        dst_row[static_cast<size_t>(dx) * 3 + 1] = static_cast<float>(a1 * inv);
        dst_row[static_cast<size_t>(dx) * 3 + 2] = static_cast<float>(a2 * inv);
      }
    }
  } else {
    for (int y = 0; y < src_h; ++y) {
      const uint8_t* src_row = rgb + static_cast<size_t>(y) * src_w * 3;
      float* dst_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
      for (int dx = 0; dx < dst_w; ++dx) {
        const double fx = std::clamp((dx + 0.5) * sx - 0.5, 0.0, static_cast<double>(src_w - 1));
        const int x0 = static_cast<int>(std::floor(fx));
        const int x1 = std::min(x0 + 1, src_w - 1);
        const float wx = static_cast<float>(fx - x0);
        const uint8_t* p0 = src_row + static_cast<size_t>(x0) * 3;
        const uint8_t* p1 = src_row + static_cast<size_t>(x1) * 3;
        for (int c = 0; c < 3; ++c) {
          dst_row[static_cast<size_t>(dx) * 3 + c] = p0[c] * (1.0f - wx) + p1[c] * wx;
        }
      }
    }
  }

  // Pass 2: vertical resample [src_h, dst_w, 3] -> [dst_h, dst_w, 3] + CLIP normalization.
  constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float kInvStd[3] = {1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f};
  constexpr float kInv255 = 1.0f / 255.0f;

  out_rgb->resize(static_cast<size_t>(dst_h) * dst_w * 3);
  const double sy = static_cast<double>(src_h) / static_cast<double>(dst_h);
  if (dst_h == src_h) {
    for (int y = 0; y < dst_h; ++y) {
      const float* src_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
      float* dst_row = out_rgb->data() + static_cast<size_t>(y) * dst_w * 3;
      for (int x = 0; x < dst_w; ++x) {
        for (int c = 0; c < 3; ++c) {
          dst_row[static_cast<size_t>(x) * 3 + c] =
              (src_row[static_cast<size_t>(x) * 3 + c] * kInv255 - kMean[c]) * kInvStd[c];
        }
      }
    }
  } else if (dst_h < src_h) {
    for (int dy = 0; dy < dst_h; ++dy) {
      const double y0 = static_cast<double>(dy) * sy;
      const double y1 = static_cast<double>(dy + 1) * sy;
      const int iy0 = std::max(0, static_cast<int>(std::floor(y0)));
      const int iy1 = std::min(src_h, static_cast<int>(std::ceil(y1)));
      float* dst_row = out_rgb->data() + static_cast<size_t>(dy) * dst_w * 3;
      for (int x = 0; x < dst_w; ++x) {
        double wsum = 0.0, a0 = 0.0, a1 = 0.0, a2 = 0.0;
        for (int iy = iy0; iy < iy1; ++iy) {
          const double w = std::min(static_cast<double>(iy + 1), y1) - std::max(static_cast<double>(iy), y0);
          if (w > 0.0) {
            const float* p = tmp.data() + (static_cast<size_t>(iy) * dst_w + x) * 3;
            a0 += w * p[0];
            a1 += w * p[1];
            a2 += w * p[2];
            wsum += w;
          }
        }
        const double inv = wsum > 0.0 ? (1.0 / wsum) : 0.0;
        const float v[3] = {static_cast<float>(a0 * inv), static_cast<float>(a1 * inv), static_cast<float>(a2 * inv)};
        for (int c = 0; c < 3; ++c) {
          dst_row[static_cast<size_t>(x) * 3 + c] = (v[c] * kInv255 - kMean[c]) * kInvStd[c];
        }
      }
    }
  } else {
    for (int dy = 0; dy < dst_h; ++dy) {
      const double fy = std::clamp((dy + 0.5) * sy - 0.5, 0.0, static_cast<double>(src_h - 1));
      const int y0 = static_cast<int>(std::floor(fy));
      const int y1 = std::min(y0 + 1, src_h - 1);
      const float wy = static_cast<float>(fy - y0);
      const float* r0 = tmp.data() + static_cast<size_t>(y0) * dst_w * 3;
      const float* r1 = tmp.data() + static_cast<size_t>(y1) * dst_w * 3;
      float* dst_row = out_rgb->data() + static_cast<size_t>(dy) * dst_w * 3;
      for (int x = 0; x < dst_w; ++x) {
        for (int c = 0; c < 3; ++c) {
          const float v = r0[static_cast<size_t>(x) * 3 + c] * (1.0f - wy) + r1[static_cast<size_t>(x) * 3 + c] * wy;
          dst_row[static_cast<size_t>(x) * 3 + c] = (v * kInv255 - kMean[c]) * kInvStd[c];
        }
      }
    }
  }
}

}  // namespace

struct PixtralVisionEncoder::Impl {
  backend::Device* device = nullptr;
  PixtralVisionConfig cfg;
  int head_dim = 128;
  int patch_dim = 588;      // 3 * patch_size * patch_size
  int patch_dim_pad = 640;  // patch_dim rounded up to multiple of kGemmInputStep (64)
  int merge_in_dim = 8192;  // hidden_size * spatial_merge_size^2

  struct WeightMat {
    const void* ptr = nullptr;
    bool q8_0 = false;
  };

  backend::Buffer weights;
  bool has_q8_0 = false;
  const uint16_t* patch_conv_w = nullptr;     // [hidden_size, patch_dim_pad]
  const uint16_t* ln_pre_w = nullptr;         // [hidden_size]
  const uint16_t* pre_proj_norm_w = nullptr;  // [hidden_size]
  WeightMat merging_w;                        // [hidden_size, merge_in_dim]
  WeightMat adapter_in_w;                     // [out_dim, hidden_size]
  WeightMat adapter_out_w;                    // [out_dim, out_dim]

  struct Layer {
    const uint16_t* attn_norm = nullptr;
    WeightMat wq;
    WeightMat wk;
    WeightMat wv;
    WeightMat wo;
    const uint16_t* ffn_norm = nullptr;
    WeightMat w1;
    WeightMat w2;
    WeightMat w3;
  };
  std::vector<Layer> layers;
};

PixtralVisionEncoder::PixtralVisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
PixtralVisionEncoder::~PixtralVisionEncoder() = default;
const PixtralVisionConfig& PixtralVisionEncoder::config() const { return impl_->cfg; }
int PixtralVisionEncoder::out_dim() const { return impl_->cfg.out_dim; }

Result<std::unique_ptr<PixtralVisionEncoder>> PixtralVisionEncoder::create(backend::Device& device,
                                                                           backend::Stream& stream,
                                                                           const weights::TensorList& tensors,
                                                                           const PixtralVisionConfig& cfg) {
  if (cfg.hidden_size <= 0 || (cfg.hidden_size % kGemmInputStep) != 0)
    return invalid_argument("pixtral_vision: hidden_size (%d) must be a positive multiple of %d", cfg.hidden_size,
                            kGemmInputStep);
  if (cfg.intermediate_size <= 0 || (cfg.intermediate_size % kGemmInputStep) != 0)
    return invalid_argument("pixtral_vision: intermediate_size (%d) must be a positive multiple of %d",
                            cfg.intermediate_size, kGemmInputStep);
  if (cfg.num_layers <= 0 || cfg.num_heads <= 0 || (cfg.hidden_size % cfg.num_heads) != 0)
    return invalid_argument("pixtral_vision: invalid num_layers (%d) or num_heads (%d)", cfg.num_layers, cfg.num_heads);
  const int head_dim = cfg.hidden_size / cfg.num_heads;
  if (head_dim <= 0 || head_dim > 128 || (head_dim % 4) != 0)
    return invalid_argument("pixtral_vision: head_dim (%d) must be a multiple of 4 in (0, 128]", head_dim);
  if (cfg.patch_size <= 0 || cfg.spatial_merge_size <= 0 || cfg.max_image_size <= 0)
    return invalid_argument("pixtral_vision: invalid patch/merge/max_image_size");

  auto impl = std::make_unique<Impl>();
  impl->device = &device;
  impl->cfg = cfg;
  impl->head_dim = head_dim;
  impl->patch_dim = 3 * cfg.patch_size * cfg.patch_size;
  impl->patch_dim_pad = ((impl->patch_dim + kGemmInputStep - 1) / kGemmInputStep) * kGemmInputStep;
  impl->merge_in_dim = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
  impl->layers.resize(static_cast<size_t>(cfg.num_layers));

  // Read out_dim dynamically from vision_language_adapter.w_out.weight ([out_dim, out_dim] or Q8_0 [out_dim, out_dim/32, 34]).
  const weights::StTensor* w_out_probe = tensors.find("vision_language_adapter.w_out.weight");
  if (!w_out_probe || !w_out_probe->data)
    return not_found("pixtral_vision: missing tensor 'vision_language_adapter.w_out.weight'");
  int64_t probed_out_dim = 0;
  if (w_out_probe->dtype == weights::StDType::kU8 && w_out_probe->shape.size() == 3 && w_out_probe->shape[2] == 34 &&
      w_out_probe->shape[0] > 0 && w_out_probe->shape[0] == w_out_probe->shape[1] * 32) {
    probed_out_dim = w_out_probe->shape[0];
  } else if ((w_out_probe->dtype == weights::StDType::kBF16 || w_out_probe->dtype == weights::StDType::kF32) &&
             w_out_probe->shape.size() == 2 && w_out_probe->shape[0] > 0 &&
             w_out_probe->shape[0] == w_out_probe->shape[1]) {
    probed_out_dim = w_out_probe->shape[0];
  } else {
    return invalid_argument("pixtral_vision: invalid vision_language_adapter.w_out.weight shape or dtype");
  }
  if ((probed_out_dim % kGemmInputStep) != 0) {
    return invalid_argument("pixtral_vision: invalid vision_language_adapter.w_out.weight dim (%lld)",
                            static_cast<long long>(probed_out_dim));
  }
  impl->cfg.out_dim = static_cast<int>(probed_out_dim);

  struct Entry {
    const weights::StTensor* t = nullptr;
    const uint16_t** dst_bf16 = nullptr;
    Impl::WeightMat* dst_mat = nullptr;
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
    int pad_cols = 0;  // if > 0, zero-pad each row from cols to pad_cols BF16 elements
    bool q8_0 = false;
  };
  std::vector<Entry> list;
  list.reserve(static_cast<size_t>(cfg.num_layers) * 9 + 6);
  size_t total = 0;

  auto add_bf16 = [&](const std::string& name, const uint16_t** dst, int exp_rows, int exp_cols,
                      int pad_cols = 0) -> Status {
    const weights::StTensor* t = tensors.find(name);
    if (!t || !t->data) return not_found("pixtral_vision: missing tensor '%s'", name.c_str());
    if (t->dtype != weights::StDType::kBF16 && t->dtype != weights::StDType::kF32)
      return invalid_argument("pixtral_vision: tensor '%s' must be BF16 or F32", name.c_str());
    const size_t elem_size = (t->dtype == weights::StDType::kBF16) ? 2u : 4u;
    const size_t exp_elems = static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_cols);
    if (t->nbytes != exp_elems * elem_size) {
      return invalid_argument("pixtral_vision: tensor '%s' has %llu bytes, expected %zu", name.c_str(),
                              static_cast<unsigned long long>(t->nbytes), exp_elems * elem_size);
    }
    const size_t off = (total + 255u) & ~size_t{255};
    const int stored_cols = pad_cols > 0 ? pad_cols : exp_cols;
    const size_t bytes = static_cast<size_t>(exp_rows) * static_cast<size_t>(stored_cols) * 2u;
    list.push_back(Entry{t, dst, nullptr, off, exp_rows, exp_cols, pad_cols, false});
    total = off + bytes;
    return Status::ok();
  };

  auto add_mat = [&](const std::string& name, Impl::WeightMat* dst, int exp_rows, int exp_cols) -> Status {
    const weights::StTensor* t = tensors.find(name);
    if (!t || !t->data) return not_found("pixtral_vision: missing tensor '%s'", name.c_str());
    if (t->dtype == weights::StDType::kU8) {
      if ((exp_cols % 32) != 0 || t->shape != std::vector<int64_t>{exp_rows, exp_cols / 32, 34}) {
        return invalid_argument("pixtral_vision: Q8_0 tensor '%s' has invalid shape", name.c_str());
      }
      const size_t exp_bytes = static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_cols / 32) * 34u;
      if (t->nbytes != exp_bytes) {
        return invalid_argument("pixtral_vision: Q8_0 tensor '%s' has %llu bytes, expected %zu", name.c_str(),
                                static_cast<unsigned long long>(t->nbytes), exp_bytes);
      }
      const size_t off = (total + 255u) & ~size_t{255};
      list.push_back(Entry{t, nullptr, dst, off, exp_rows, exp_cols, 0, true});
      total = off + exp_bytes;
      impl->has_q8_0 = true;
      return Status::ok();
    }
    if (t->dtype != weights::StDType::kBF16 && t->dtype != weights::StDType::kF32)
      return invalid_argument("pixtral_vision: tensor '%s' must be BF16, F32, or Q8_0", name.c_str());
    const size_t elem_size = (t->dtype == weights::StDType::kBF16) ? 2u : 4u;
    const size_t exp_elems = static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_cols);
    if (t->nbytes != exp_elems * elem_size) {
      return invalid_argument("pixtral_vision: tensor '%s' has %llu bytes, expected %zu", name.c_str(),
                              static_cast<unsigned long long>(t->nbytes), exp_elems * elem_size);
    }
    const size_t off = (total + 255u) & ~size_t{255};
    const size_t bytes = exp_elems * 2u;
    list.push_back(Entry{t, nullptr, dst, off, exp_rows, exp_cols, 0, false});
    total = off + bytes;
    return Status::ok();
  };

  const int H = impl->cfg.hidden_size;
  const int F = impl->cfg.intermediate_size;
  const int O = impl->cfg.out_dim;

  TS_RETURN_IF_ERROR(add_bf16("vision_encoder.patch_conv.weight", &impl->patch_conv_w, H, impl->patch_dim, impl->patch_dim_pad));
  TS_RETURN_IF_ERROR(add_bf16("vision_encoder.ln_pre.weight", &impl->ln_pre_w, 1, H));
  for (int l = 0; l < impl->cfg.num_layers; ++l) {
    const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
    auto& ly = impl->layers[static_cast<size_t>(l)];
    TS_RETURN_IF_ERROR(add_bf16(p + "attention_norm.weight", &ly.attn_norm, 1, H));
    TS_RETURN_IF_ERROR(add_mat(p + "attention.wq.weight", &ly.wq, H, H));
    TS_RETURN_IF_ERROR(add_mat(p + "attention.wk.weight", &ly.wk, H, H));
    TS_RETURN_IF_ERROR(add_mat(p + "attention.wv.weight", &ly.wv, H, H));
    TS_RETURN_IF_ERROR(add_mat(p + "attention.wo.weight", &ly.wo, H, H));
    TS_RETURN_IF_ERROR(add_bf16(p + "ffn_norm.weight", &ly.ffn_norm, 1, H));
    TS_RETURN_IF_ERROR(add_mat(p + "feed_forward.w1.weight", &ly.w1, F, H));
    TS_RETURN_IF_ERROR(add_mat(p + "feed_forward.w2.weight", &ly.w2, H, F));
    TS_RETURN_IF_ERROR(add_mat(p + "feed_forward.w3.weight", &ly.w3, F, H));
  }
  TS_RETURN_IF_ERROR(add_bf16("pre_mm_projector_norm.weight", &impl->pre_proj_norm_w, 1, H));
  TS_RETURN_IF_ERROR(add_mat("patch_merger.merging_layer.weight", &impl->merging_w, H, impl->merge_in_dim));
  TS_RETURN_IF_ERROR(add_mat("vision_language_adapter.w_in.weight", &impl->adapter_in_w, O, H));
  TS_RETURN_IF_ERROR(add_mat("vision_language_adapter.w_out.weight", &impl->adapter_out_w, O, O));

  // Pack into one contiguous host staging buffer (keeping Q8_0 compact, converting F32 -> BF16, zero-padding patch_conv).
  std::vector<uint8_t> staging(total, 0);
  for (const Entry& e : list) {
    if (e.q8_0) {
      std::memcpy(staging.data() + e.offset, e.t->data, static_cast<size_t>(e.t->nbytes));
      continue;
    }
    const int dst_cols = e.pad_cols > 0 ? e.pad_cols : e.cols;
    uint16_t* dst = reinterpret_cast<uint16_t*>(staging.data() + e.offset);
    if (e.t->dtype == weights::StDType::kBF16) {
      if (e.pad_cols == 0) {
        std::memcpy(dst, e.t->data, static_cast<size_t>(e.t->nbytes));
      } else {
        for (int r = 0; r < e.rows; ++r) {
          std::memcpy(dst + static_cast<size_t>(r) * dst_cols, e.t->data + static_cast<size_t>(r) * e.cols * 2u,
                      static_cast<size_t>(e.cols) * 2u);
        }
      }
    } else {
      const float* src = reinterpret_cast<const float*>(e.t->data);
      for (int r = 0; r < e.rows; ++r) {
        for (int c = 0; c < e.cols; ++c) {
          dst[static_cast<size_t>(r) * dst_cols + c] = host_f32_to_bf16(src[static_cast<size_t>(r) * e.cols + c]);
        }
      }
    }
  }

  TS_ASSIGN_OR_RETURN(impl->weights, device.alloc(total));
  TS_RETURN_IF_ERROR(device.copy_to_device_async(impl->weights, 0, staging.data(), staging.size(), stream));
  TS_RETURN_IF_ERROR(stream.synchronize());

  const uint8_t* base = impl->weights.as<uint8_t>();
  for (const Entry& e : list) {
    if (e.dst_mat) {
      e.dst_mat->ptr = base + e.offset;
      e.dst_mat->q8_0 = e.q8_0;
    } else {
      *e.dst_bf16 = reinterpret_cast<const uint16_t*>(base + e.offset);
    }
  }
  return std::unique_ptr<PixtralVisionEncoder>(new PixtralVisionEncoder(std::move(impl)));
}

Status PixtralVisionEncoder::encode(backend::Stream& stream, const uint8_t* rgb, int width, int height,
                                    std::vector<uint16_t>* out_bf16, int* out_h_tok, int* out_w_tok) {
  if (!rgb || width <= 0 || height <= 0 || !out_bf16)
    return invalid_argument("pixtral_vision: invalid input image or output pointer");

  const auto& d = *impl_;
  const auto& cfg = d.cfg;
  const int H = cfg.hidden_size;
  const int F = cfg.intermediate_size;
  const int O = cfg.out_dim;
  const int P = cfg.patch_size;
  const int merge = cfg.spatial_merge_size;

  const PixtralVisionGrid grid = pixtral_vision_grid(width, height, P, cfg.max_image_size, merge);
  const int n_p = grid.h_patches * grid.w_patches;
  const int n_tok = grid.num_tokens();

  // 1. Host INTER_AREA resize + CLIP normalize + CHW patch extraction (zero-padded to patch_dim_pad).
  std::vector<float> norm_rgb;
  resize_area_clip_normalize(rgb, width, height, grid.new_w, grid.new_h, &norm_rgb);

  std::vector<uint16_t> h_patches(static_cast<size_t>(n_p) * d.patch_dim_pad, 0);
  for (int pr = 0; pr < grid.h_patches; ++pr) {
    for (int pc = 0; pc < grid.w_patches; ++pc) {
      const int p_idx = pr * grid.w_patches + pc;
      uint16_t* dst = h_patches.data() + static_cast<size_t>(p_idx) * d.patch_dim_pad;
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < P; ++dy) {
          const int y = pr * P + dy;
          for (int dx = 0; dx < P; ++dx) {
            const int x = pc * P + dx;
            const float v = norm_rgb[(static_cast<size_t>(y) * grid.new_w + x) * 3 + c];
            dst[(c * P + dy) * P + dx] = host_f32_to_bf16(v);
          }
        }
      }
    }
  }

  // Precompute 2D RoPE cos/sin table on host in double precision:
  // Base frequencies f_m = theta^(-2m / head_dim) for m = 0..half-1.
  // First quarter pairs (dims 0..half-1): row * f_{2k}; second quarter pairs (dims half..head_dim-1): col * f_{2k+1}.
  const int half = d.head_dim / 2;
  const int quarter = half / 2;
  std::vector<double> inv_freq_h(static_cast<size_t>(quarter));
  std::vector<double> inv_freq_w(static_cast<size_t>(quarter));
  for (int k = 0; k < quarter; ++k) {
    inv_freq_h[static_cast<size_t>(k)] = std::pow(static_cast<double>(cfg.rope_theta),
                                                  -2.0 * static_cast<double>(2 * k) / static_cast<double>(d.head_dim));
    inv_freq_w[static_cast<size_t>(k)] = std::pow(static_cast<double>(cfg.rope_theta),
                                                  -2.0 * static_cast<double>(2 * k + 1) / static_cast<double>(d.head_dim));
  }
  std::vector<float> h_cos(static_cast<size_t>(n_p) * half);
  std::vector<float> h_sin(static_cast<size_t>(n_p) * half);
  for (int pr = 0; pr < grid.h_patches; ++pr) {
    for (int pc = 0; pc < grid.w_patches; ++pc) {
      const size_t base = static_cast<size_t>(pr * grid.w_patches + pc) * half;
      for (int k = 0; k < quarter; ++k) {
        const double ah = static_cast<double>(pr) * inv_freq_h[static_cast<size_t>(k)];
        const double aw = static_cast<double>(pc) * inv_freq_w[static_cast<size_t>(k)];
        h_cos[base + k] = static_cast<float>(std::cos(ah));
        h_sin[base + k] = static_cast<float>(std::sin(ah));
        h_cos[base + quarter + k] = static_cast<float>(std::cos(aw));
        h_sin[base + quarter + k] = static_cast<float>(std::sin(aw));
      }
    }
  }

  // Allocate temporary device activation buffers for this image.
  TS_ASSIGN_OR_RETURN(backend::Buffer b_patches, d.device->alloc(h_patches.size() * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_cos, d.device->alloc(h_cos.size() * 4));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_sin, d.device->alloc(h_sin.size() * 4));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_x, d.device->alloc(static_cast<size_t>(n_p) * H * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_h, d.device->alloc(static_cast<size_t>(n_p) * H * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_q, d.device->alloc(static_cast<size_t>(n_p) * H * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_k, d.device->alloc(static_cast<size_t>(n_p) * H * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_v, d.device->alloc(static_cast<size_t>(n_p) * H * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_att, d.device->alloc(static_cast<size_t>(n_p) * H * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_gate, d.device->alloc(static_cast<size_t>(n_p) * F * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_up, d.device->alloc(static_cast<size_t>(n_p) * F * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_unfold, d.device->alloc(static_cast<size_t>(n_tok) * d.merge_in_dim * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_merged, d.device->alloc(static_cast<size_t>(n_tok) * H * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_adapter, d.device->alloc(static_cast<size_t>(n_tok) * O * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_out, d.device->alloc(static_cast<size_t>(n_tok) * O * 2));
  backend::Buffer b_wtmp;
  if (d.has_q8_0) {
    const size_t max_w_elems = std::max({
        static_cast<size_t>(H) * static_cast<size_t>(H),
        static_cast<size_t>(F) * static_cast<size_t>(H),
        static_cast<size_t>(H) * static_cast<size_t>(d.merge_in_dim),
        static_cast<size_t>(O) * static_cast<size_t>(H),
        static_cast<size_t>(O) * static_cast<size_t>(O),
    });
    TS_ASSIGN_OR_RETURN(b_wtmp, d.device->alloc(max_w_elems * 2u));
  }

  TS_RETURN_IF_ERROR(d.device->copy_to_device_async(b_patches, 0, h_patches.data(), h_patches.size() * 2, stream));
  TS_RETURN_IF_ERROR(d.device->copy_to_device_async(b_cos, 0, h_cos.data(), h_cos.size() * 4, stream));
  TS_RETURN_IF_ERROR(d.device->copy_to_device_async(b_sin, 0, h_sin.data(), h_sin.size() * 4, stream));
  TS_RETURN_IF_ERROR(stream.synchronize());

  auto run_gemm_bf16 = [&](const uint16_t* w, const uint16_t* x, uint16_t* y, int rows_m, int out_n, int in_k,
                           const uint16_t* residual = nullptr) {
    GemmBf16Args ga;
    ga.w = w;
    ga.x = x;
    ga.y = y;
    ga.y_type = kernels::dense::DType::kBF16;
    ga.m = rows_m;
    ga.n = out_n;
    ga.k = in_k;
    ga.ldx = in_k;
    ga.ldy = out_n;
    ga.residual = residual;
    ga.ld_residual = residual ? out_n : 0;
    return gemm_bf16(stream, ga);
  };

  auto run_gemm = [&](const Impl::WeightMat& w, const uint16_t* x, uint16_t* y, int rows_m, int out_n, int in_k,
                      const uint16_t* residual = nullptr) -> Status {
    const uint16_t* w_bf16 = nullptr;
    if (w.q8_0) {
      const uint64_t num_blocks = static_cast<uint64_t>(out_n) * static_cast<uint64_t>(in_k / 32);
      const uint32_t dq_blocks = static_cast<uint32_t>(std::min<uint64_t>((num_blocks * 32u + 255u) / 256u, 65535u));
      struct {
        uint64_t num_blocks;
      } p{num_blocks};
      mtl::BufferArg bufs[2] = {{0, w.ptr}, {1, b_wtmp.data()}};
      mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
      mtl::Dispatch disp;
      disp.library_name = kPixtralVisionLib;
      disp.msl_source = kPixtralVisionMsl;
      disp.kernel_name = "pixtral_dequant_q8_0_to_bf16_k";
      disp.grid[0] = dq_blocks;
      disp.tg[0] = 256;
      disp.bufs = bufs;
      disp.num_bufs = 2;
      disp.bytes = bytes;
      disp.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, disp));
      w_bf16 = b_wtmp.as<uint16_t>();
    } else {
      w_bf16 = static_cast<const uint16_t*>(w.ptr);
    }
    return run_gemm_bf16(w_bf16, x, y, rows_m, out_n, in_k, residual);
  };

  auto run_rmsnorm = [&](const uint16_t* x, const uint16_t* w, uint16_t* y, int rows) {
    struct {
      int32_t rows;
      int32_t width;
      float eps;
    } p{rows, H, cfg.norm_eps};
    mtl::BufferArg bufs[3] = {{0, x}, {1, w}, {2, y}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch disp;
    disp.library_name = kPixtralVisionLib;
    disp.msl_source = kPixtralVisionMsl;
    disp.kernel_name = "pixtral_rmsnorm_bf16_k";
    disp.grid[0] = static_cast<uint32_t>(rows);
    disp.tg[0] = 256;
    disp.bufs = bufs;
    disp.num_bufs = 3;
    disp.bytes = bytes;
    disp.num_bytes = 1;
    return mtl::dispatch(stream, disp);
  };

  // 2. patch_conv BF16 GEMM: [N_p, 640] @ [2048, 640]^T -> [N_p, 2048].
  TS_RETURN_IF_ERROR(run_gemm_bf16(d.patch_conv_w, b_patches.as<uint16_t>(), b_x.as<uint16_t>(), n_p, H, d.patch_dim_pad));

  // 3. ln_pre RMSNorm (in-place on b_x).
  TS_RETURN_IF_ERROR(run_rmsnorm(b_x.as<uint16_t>(), d.ln_pre_w, b_x.as<uint16_t>(), n_p));

  // 4. 30 Transformer layers.
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d.head_dim));
  const uint32_t rope_bx = backend::div_up<uint32_t>(static_cast<uint32_t>(2 * cfg.num_heads * half), 256u);
  const uint64_t ffn_elems = static_cast<uint64_t>(n_p) * static_cast<uint64_t>(F);
  const uint32_t swiglu_blocks = static_cast<uint32_t>(std::min<uint64_t>((ffn_elems + 255u) / 256u, 65535u));

  for (int l = 0; l < cfg.num_layers; ++l) {
    const auto& ly = d.layers[static_cast<size_t>(l)];

    // Attention block
    TS_RETURN_IF_ERROR(run_rmsnorm(b_x.as<uint16_t>(), ly.attn_norm, b_h.as<uint16_t>(), n_p));
    TS_RETURN_IF_ERROR(run_gemm(ly.wq, b_h.as<uint16_t>(), b_q.as<uint16_t>(), n_p, H, H));
    TS_RETURN_IF_ERROR(run_gemm(ly.wk, b_h.as<uint16_t>(), b_k.as<uint16_t>(), n_p, H, H));
    TS_RETURN_IF_ERROR(run_gemm(ly.wv, b_h.as<uint16_t>(), b_v.as<uint16_t>(), n_p, H, H));
    {
      struct {
        int32_t n_patches;
        int32_t heads;
        int32_t head_dim;
      } p{n_p, cfg.num_heads, d.head_dim};
      mtl::BufferArg bufs[4] = {{0, b_q.data()}, {1, b_k.data()}, {2, b_cos.data()}, {3, b_sin.data()}};
      mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
      mtl::Dispatch disp;
      disp.library_name = kPixtralVisionLib;
      disp.msl_source = kPixtralVisionMsl;
      disp.kernel_name = "pixtral_rope2d_interleaved_k";
      disp.grid[0] = rope_bx;
      disp.grid[1] = static_cast<uint32_t>(n_p);
      disp.tg[0] = 256;
      disp.bufs = bufs;
      disp.num_bufs = 4;
      disp.bytes = bytes;
      disp.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, disp));
    }
    {
      struct {
        int32_t n_patches;
        int32_t heads;
        int32_t head_dim;
        float scale;
      } p{n_p, cfg.num_heads, d.head_dim, attn_scale};
      mtl::BufferArg bufs[4] = {{0, b_q.data()}, {1, b_k.data()}, {2, b_v.data()}, {3, b_att.data()}};
      mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
      mtl::Dispatch disp;
      disp.library_name = kPixtralVisionLib;
      disp.msl_source = kPixtralVisionMsl;
      disp.kernel_name = "pixtral_bidir_attn_k";
      disp.grid[0] = static_cast<uint32_t>(n_p);
      disp.grid[1] = static_cast<uint32_t>(cfg.num_heads);
      disp.tg[0] = 128;
      disp.bufs = bufs;
      disp.num_bufs = 4;
      disp.bytes = bytes;
      disp.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, disp));
    }
    TS_RETURN_IF_ERROR(run_gemm(ly.wo, b_att.as<uint16_t>(), b_x.as<uint16_t>(), n_p, H, H, b_x.as<uint16_t>()));

    // SwiGLU FFN block
    TS_RETURN_IF_ERROR(run_rmsnorm(b_x.as<uint16_t>(), ly.ffn_norm, b_h.as<uint16_t>(), n_p));
    TS_RETURN_IF_ERROR(run_gemm(ly.w1, b_h.as<uint16_t>(), b_gate.as<uint16_t>(), n_p, F, H));
    TS_RETURN_IF_ERROR(run_gemm(ly.w3, b_h.as<uint16_t>(), b_up.as<uint16_t>(), n_p, F, H));
    {
      struct {
        uint64_t count;
      } p{ffn_elems};
      mtl::BufferArg bufs[2] = {{0, b_gate.data()}, {1, b_up.data()}};
      mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
      mtl::Dispatch disp;
      disp.library_name = kPixtralVisionLib;
      disp.msl_source = kPixtralVisionMsl;
      disp.kernel_name = "pixtral_swiglu_bf16_k";
      disp.grid[0] = swiglu_blocks;
      disp.tg[0] = 256;
      disp.bufs = bufs;
      disp.num_bufs = 2;
      disp.bytes = bytes;
      disp.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, disp));
    }
    TS_RETURN_IF_ERROR(run_gemm(ly.w2, b_gate.as<uint16_t>(), b_x.as<uint16_t>(), n_p, H, F, b_x.as<uint16_t>()));
  }

  // 5. pre_mm_projector_norm RMSNorm.
  TS_RETURN_IF_ERROR(run_rmsnorm(b_x.as<uint16_t>(), d.pre_proj_norm_w, b_h.as<uint16_t>(), n_p));

  // 6. Channel-major 2x2 spatial unfold + patch_merger.merging_layer.
  {
    const uint32_t unfold_bx = backend::div_up<uint32_t>(static_cast<uint32_t>(H), 256u);
    struct {
      int32_t h_tok;
      int32_t w_tok;
      int32_t hidden;
      int32_t merge;
    } p{grid.h_tok, grid.w_tok, H, merge};
    mtl::BufferArg bufs[2] = {{0, b_h.data()}, {1, b_unfold.data()}};
    mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
    mtl::Dispatch disp;
    disp.library_name = kPixtralVisionLib;
    disp.msl_source = kPixtralVisionMsl;
    disp.kernel_name = "pixtral_unfold_channel_major_k";
    disp.grid[0] = unfold_bx;
    disp.grid[1] = static_cast<uint32_t>(n_tok);
    disp.tg[0] = 256;
    disp.bufs = bufs;
    disp.num_bufs = 2;
    disp.bytes = bytes;
    disp.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(stream, disp));
  }
  TS_RETURN_IF_ERROR(run_gemm(d.merging_w, b_unfold.as<uint16_t>(), b_merged.as<uint16_t>(), n_tok, H, d.merge_in_dim));

  // 7. vision_language_adapter: w_in -> GELU_tanh -> w_out.
  TS_RETURN_IF_ERROR(run_gemm(d.adapter_in_w, b_merged.as<uint16_t>(), b_adapter.as<uint16_t>(), n_tok, O, H));
  {
    const uint64_t adapter_elems = static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(O);
    const uint32_t gelu_blocks = static_cast<uint32_t>(std::min<uint64_t>((adapter_elems + 255u) / 256u, 65535u));
    struct {
      uint64_t count;
    } p{adapter_elems};
    mtl::BufferArg bufs[1] = {{0, b_adapter.data()}};
    mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
    mtl::Dispatch disp;
    disp.library_name = kPixtralVisionLib;
    disp.msl_source = kPixtralVisionMsl;
    disp.kernel_name = "pixtral_gelu_tanh_bf16_k";
    disp.grid[0] = gelu_blocks;
    disp.tg[0] = 256;
    disp.bufs = bufs;
    disp.num_bufs = 1;
    disp.bytes = bytes;
    disp.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(stream, disp));
  }
  TS_RETURN_IF_ERROR(run_gemm(d.adapter_out_w, b_adapter.as<uint16_t>(), b_out.as<uint16_t>(), n_tok, O, O));

  // Download [N_tok, out_dim] BF16 embeddings to host.
  const size_t out_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(O);
  out_bf16->resize(out_elems);
  TS_RETURN_IF_ERROR(d.device->copy_to_host_async(out_bf16->data(), b_out, 0, out_elems * 2, stream));
  TS_RETURN_IF_ERROR(stream.synchronize());

  if (out_h_tok) *out_h_tok = grid.h_tok;
  if (out_w_tok) *out_w_tok = grid.w_tok;
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
