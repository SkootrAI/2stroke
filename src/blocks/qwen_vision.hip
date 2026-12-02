// Clean-room HIP implementation of the Qwen3.5 / Qwen3.8 Vision Transformer encoder.
#include "blocks/qwen_vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "blocks/block_device.h"
#include "blocks/gemm_bf16.h"

namespace ts {
namespace blocks {

std::pair<int, int> qwen_vision_grid(uint32_t width, uint32_t height, int max_image_tokens) {
  constexpr int kFactor = 32;  // patch_size (16) * spatial_merge_size (2)
  const double min_px = 65536.0;
  const double max_px = static_cast<double>(std::max(64, max_image_tokens)) * kFactor * kFactor;
  double w = std::max(1.0, static_cast<double>(width));
  double h = std::max(1.0, static_cast<double>(height));
  int h_bar = std::max(kFactor, static_cast<int>(std::llround(h / kFactor)) * kFactor);
  int w_bar = std::max(kFactor, static_cast<int>(std::llround(w / kFactor)) * kFactor);
  if (static_cast<double>(h_bar) * w_bar > max_px) {
    const double beta = std::sqrt((h * w) / max_px);
    h_bar = std::max(kFactor, static_cast<int>(std::floor(h / beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::floor(w / beta / kFactor)) * kFactor);
  } else if (static_cast<double>(h_bar) * w_bar < min_px) {
    const double beta = std::sqrt(min_px / (h * w));
    h_bar = std::max(kFactor, static_cast<int>(std::ceil(h * beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::ceil(w * beta / kFactor)) * kFactor);
  }
  return {h_bar / 16, w_bar / 16};
}

namespace vision_detail {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

// Standard LayerNorm with weight and bias: y[r, c] = ((x - mean) * rsqrt(var + eps)) * w[c] + b[c].
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) layernorm_bf16_kernel(const uint16_t* x, int ldx, const uint16_t* w, const uint16_t* b,
                                                           uint16_t* y, int ldy, int rows, int width, float eps) {
  TS_SHARED float s_sum[8], s_sq[8];
  const int r = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31, warp = tid >> 5;
  if (r >= rows) return;
  const uint16_t* xr = x + static_cast<size_t>(r) * ldx;
  float sum = 0.0f, sq = 0.0f;
  for (int c = tid; c < width; c += 256) {
    const float v = load_bf16(xr[c]);
    sum += v;
    sq = fmaf(v, v, sq);
  }
  sum = ts_warp_sum(sum);
  sq = ts_warp_sum(sq);
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sq;
  }
  ts_barrier();
  float tot_sum = 0.0f, tot_sq = 0.0f;
  for (int i = 0; i < 8; ++i) {
    tot_sum += s_sum[i];
    tot_sq += s_sq[i];
  }
  const float mean = tot_sum / static_cast<float>(width);
  const float var = fmaxf(0.0f, tot_sq / static_cast<float>(width) - mean * mean);
  const float inv = rsqrtf(var + eps);
  uint16_t* yr = y + static_cast<size_t>(r) * ldy;
  for (int c = tid; c < width; c += 256) {
    const float v = (load_bf16(xr[c]) - mean) * inv * load_bf16(w[c]) + load_bf16(b[c]);
    yr[c] = static_cast<uint16_t>(dev::to_bf16(v));
  }
}

// Elementwise bias add (+ optional pos_embed or residual, optional gelu_tanh).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) bias_act_kernel(uint16_t* y, int ldy, const uint16_t* bias, const uint16_t* add, int ld_add,
                                                     int rows, int width, int act_mode) {
  // act_mode: 0 = none, 1 = gelu_pytorch_tanh, 2 = exact gelu (erff)
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int r = static_cast<int>(ts_block_y());
  if (c >= width || r >= rows) return;
  uint16_t* yp = y + static_cast<size_t>(r) * ldy + c;
  float v = load_bf16(*yp) + load_bf16(bias[c]);
  if (act_mode == 1) {
    const float k = 0.7978845608028654f;  // sqrt(2 / pi)
    const float inner = k * (v + 0.044715f * v * v * v);
    v = 0.5f * v * (1.0f + tanhf(inner));
  } else if (act_mode == 2) {
    v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  }
  if (add) v += load_bf16(add[static_cast<size_t>(r) * ld_add + c]);
  *yp = static_cast<uint16_t>(dev::to_bf16(v));
}

// Apply 2D Vision RoPE in-place to Q and K in qkv [N, 3 * H * D] (H=16, D=72, half=36).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) vit_rope_2d_kernel(uint16_t* qkv, int ld_qkv, const float* cos_tab, const float* sin_tab,
                                                        int n_patches, int heads, int head_dim) {
  const int half = head_dim / 2;
  const int idx = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int p = static_cast<int>(ts_block_y());
  const int total = 2 * heads * half;  // Q and K
  if (idx >= total || p >= n_patches) return;
  const int is_k = idx / (heads * half);
  const int rem = idx % (heads * half);
  const int h = rem / half;
  const int d = rem % half;
  const float c = cos_tab[p * half + d];
  const float s = sin_tab[p * half + d];
  uint16_t* base = qkv + static_cast<size_t>(p) * ld_qkv + static_cast<size_t>(is_k * heads + h) * head_dim;
  const float x0 = load_bf16(base[d]);
  const float x1 = load_bf16(base[d + half]);
  base[d] = static_cast<uint16_t>(dev::to_bf16(x0 * c - x1 * s));
  base[d + half] = static_cast<uint16_t>(dev::to_bf16(x1 * c + x0 * s));
}

// Clean-room bidirectional full self-attention for ViT (head_dim <= 128, e.g. 72).
// Grid: (n_patches, heads), Block: 128 (4 warps; lanes reduce over keys in tiles).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) vit_attn_kernel(const uint16_t* qkv, int ld_qkv, uint16_t* out, int ld_out,
                                                     int n_patches, int heads, int head_dim, float scale) {
  constexpr int kMaxD = 96;
  TS_SHARED float q_s[kMaxD];
  TS_SHARED float scores[128];
  TS_SHARED float red[4];

  const int q_pos = static_cast<int>(ts_block_x());
  const int h = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31, warp = tid >> 5;
  if (q_pos >= n_patches || h >= heads) return;

  const int dim = heads * head_dim;
  const uint16_t* q_ptr = qkv + static_cast<size_t>(q_pos) * ld_qkv + h * head_dim;
  if (tid < head_dim) q_s[tid] = load_bf16(q_ptr[tid]) * scale;
  ts_barrier();

  // Online softmax over all keys in chunks of 128.
  float m_cur = -INFINITY;
  float l_cur = 0.0f;
  float o_val = 0.0f;  // thread tid owns output channel tid (if tid < head_dim)

  for (int k0 = 0; k0 < n_patches; k0 += 128) {
    const int k = k0 + tid;
    float sc = -INFINITY;
    if (k < n_patches) {
      const uint16_t* k_ptr = qkv + static_cast<size_t>(k) * ld_qkv + dim + h * head_dim;
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) dot = fmaf(q_s[d], load_bf16(k_ptr[d]), dot);
      sc = dot;
    }
    scores[tid] = sc;
    // Block-wide max of sc.
    float wm = sc;
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, ts_shfl_xor(wm, off));
    if (lane == 0) red[warp] = wm;
    ts_barrier();
    const float blk_max = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float m_new = fmaxf(m_cur, blk_max);
    const float alpha = m_cur == -INFINITY ? 0.0f : expf(m_cur - m_new);
    const float p = k < n_patches ? expf(scores[tid] - m_new) : 0.0f;
    scores[tid] = p;
    float ws = ts_warp_sum(p);
    if (lane == 0) red[warp] = ws;
    ts_barrier();
    const float blk_sum = red[0] + red[1] + red[2] + red[3];

    if (tid < head_dim) {
      o_val *= alpha;
      const int kend = min(128, n_patches - k0);
      for (int j = 0; j < kend; ++j) {
        const uint16_t* v_ptr = qkv + static_cast<size_t>(k0 + j) * ld_qkv + 2 * dim + h * head_dim;
        o_val = fmaf(scores[j], load_bf16(v_ptr[tid]), o_val);
      }
    }
    l_cur = l_cur * alpha + blk_sum;
    m_cur = m_new;
    ts_barrier();
  }

  if (tid < head_dim) {
    out[static_cast<size_t>(q_pos) * ld_out + h * head_dim + tid] = static_cast<uint16_t>(dev::to_bf16(o_val / l_cur));
  }
}

}  // namespace vision_detail

struct QwenVisionEncoder::Impl {
  static constexpr int kDepth = 27;
  static constexpr int kHidden = 1152;
  static constexpr int kHeads = 16;
  static constexpr int kHeadDim = 72;
  static constexpr int kMlp = 4304;
  static constexpr int kMlpPad = 4352;  // padded to multiple of 64 for gemm_bf16
  static constexpr int kPatchDim = 1536;
  static constexpr int kMergeIn = 4608;
  int out_dim = 5120;
  static constexpr int kPosGrid = 48;   // 48 * 48 = 2304

  backend::Device* dev = nullptr;
  std::unique_ptr<backend::Stream> stream;
  int max_tokens = 1024;
  int max_patches = 4096;

  // Device weight image + pointers
  backend::Buffer weights;
  const uint16_t* patch_w = nullptr;
  const uint16_t* patch_b = nullptr;
  const uint16_t* merger_norm_w = nullptr;
  const uint16_t* merger_norm_b = nullptr;
  const uint16_t* merger_fc1_w = nullptr;
  const uint16_t* merger_fc1_b = nullptr;
  const uint16_t* merger_fc2_w = nullptr;
  const uint16_t* merger_fc2_b = nullptr;

  struct BlockW {
    const uint16_t *norm1_w, *norm1_b, *qkv_w, *qkv_b, *proj_w, *proj_b;
    const uint16_t *norm2_w, *norm2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
  };
  BlockW blocks[kDepth];
  std::vector<float> pos_embed_host;  // [2304 * 1152] FP32 for fast bilinear interpolation

  // Reusable device activation buffers
  backend::Buffer d_patches, d_pos, d_cos, d_sin;
  backend::Buffer d_x, d_h, d_qkv, d_att, d_mlp, d_merge_mid, d_out;
};

QwenVisionEncoder::QwenVisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QwenVisionEncoder::~QwenVisionEncoder() = default;
int QwenVisionEncoder::out_dim() const { return impl_->out_dim; }
int QwenVisionEncoder::max_image_tokens() const { return impl_->max_tokens; }

Result<std::unique_ptr<QwenVisionEncoder>> QwenVisionEncoder::create(backend::Device& device,
                                                                     const weights::TensorList& tensors,
                                                                     int max_image_tokens) {
  auto impl = std::make_unique<Impl>();
  impl->dev = &device;
  impl->max_tokens = std::max(64, max_image_tokens);
  impl->max_patches = impl->max_tokens * 4;
  TS_ASSIGN_OR_RETURN(impl->stream, device.create_stream());

  // Collect and pack all visual BF16 weights into one contiguous host staging buffer, padding fc2 rows from 4304 -> 4352.
  auto find = [&](const std::string& name) -> Result<const weights::StTensor*> {
    const weights::StTensor* t = tensors.find(name);
    if (!t || !t->data) return not_found("vision: missing tensor '%s'", name.c_str());
    return t;
  };

  TS_ASSIGN_OR_RETURN(const weights::StTensor* pe, find("model.visual.pos_embed.weight"));
  const size_t want_pe = static_cast<size_t>(Impl::kPosGrid) * Impl::kPosGrid * Impl::kHidden;
  if (pe->nbytes != want_pe * 2)
    return unimplemented("vision: pos_embed has %llu bytes, expected %zu",
                         static_cast<unsigned long long>(pe->nbytes), want_pe * 2);
  impl->pos_embed_host.resize(want_pe);
  for (size_t i = 0; i < impl->pos_embed_host.size(); ++i) {
    uint16_t u = 0;
    std::memcpy(&u, pe->data + 2 * i, 2);
    const uint32_t w = static_cast<uint32_t>(u) << 16;
    std::memcpy(&impl->pos_embed_host[i], &w, 4);
  }

  std::vector<uint8_t> staging;
  auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
  auto append_raw = [&](const weights::StTensor* t) -> size_t {
    const size_t off = align256(staging.size());
    staging.resize(off + static_cast<size_t>(t->nbytes), 0);
    std::memcpy(staging.data() + off, t->data, static_cast<size_t>(t->nbytes));
    return off;
  };
  auto append_padded_fc2 = [&](const weights::StTensor* t) -> size_t {
    const size_t off = align256(staging.size());
    const size_t rows = Impl::kHidden;
    const size_t src_rb = Impl::kMlp * 2;
    const size_t dst_rb = Impl::kMlpPad * 2;
    staging.resize(off + rows * dst_rb, 0);
    for (size_t r = 0; r < rows; ++r) {
      std::memcpy(staging.data() + off + r * dst_rb, t->data + r * src_rb, src_rb);
    }
    return off;
  };

  struct Offsets {
    size_t patch_w, patch_b, merger_norm_w, merger_norm_b, merger_fc1_w, merger_fc1_b, merger_fc2_w, merger_fc2_b;
    struct B {
      size_t norm1_w, norm1_b, qkv_w, qkv_b, proj_w, proj_b, norm2_w, norm2_b, fc1_w, fc1_b, fc2_w, fc2_b;
    } b[Impl::kDepth];
  } off{};

  TS_ASSIGN_OR_RETURN(const weights::StTensor* pw, find("model.visual.patch_embed.proj.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* pb, find("model.visual.patch_embed.proj.bias"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* mnw, find("model.visual.merger.norm.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* mnb, find("model.visual.merger.norm.bias"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m1w, find("model.visual.merger.linear_fc1.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m1b, find("model.visual.merger.linear_fc1.bias"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m2w, find("model.visual.merger.linear_fc2.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m2b, find("model.visual.merger.linear_fc2.bias"));
  if (m2w->shape.size() != 2 || m2w->shape[0] < 64 || (m2w->shape[0] % 64) != 0)
    return unimplemented("vision: merger output width %llu must be a positive multiple of 64",
                         m2w->shape.empty() ? 0ull : static_cast<unsigned long long>(m2w->shape[0]));
  impl->out_dim = static_cast<int>(m2w->shape[0]);
  off.patch_w = append_raw(pw);
  off.patch_b = append_raw(pb);
  off.merger_norm_w = append_raw(mnw);
  off.merger_norm_b = append_raw(mnb);
  off.merger_fc1_w = append_raw(m1w);
  off.merger_fc1_b = append_raw(m1b);
  off.merger_fc2_w = append_raw(m2w);
  off.merger_fc2_b = append_raw(m2b);

  for (int l = 0; l < Impl::kDepth; ++l) {
    const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
    auto get = [&](const char* suf) { return find(p + suf); };
    TS_ASSIGN_OR_RETURN(auto n1w, get("norm1.weight"));
    TS_ASSIGN_OR_RETURN(auto n1b, get("norm1.bias"));
    TS_ASSIGN_OR_RETURN(auto qw, get("attn.qkv.weight"));
    TS_ASSIGN_OR_RETURN(auto qb, get("attn.qkv.bias"));
    TS_ASSIGN_OR_RETURN(auto prw, get("attn.proj.weight"));
    TS_ASSIGN_OR_RETURN(auto prb, get("attn.proj.bias"));
    TS_ASSIGN_OR_RETURN(auto n2w, get("norm2.weight"));
    TS_ASSIGN_OR_RETURN(auto n2b, get("norm2.bias"));
    TS_ASSIGN_OR_RETURN(auto f1w, get("mlp.linear_fc1.weight"));
    TS_ASSIGN_OR_RETURN(auto f1b, get("mlp.linear_fc1.bias"));
    TS_ASSIGN_OR_RETURN(auto f2w, get("mlp.linear_fc2.weight"));
    TS_ASSIGN_OR_RETURN(auto f2b, get("mlp.linear_fc2.bias"));
    off.b[l].norm1_w = append_raw(n1w);
    off.b[l].norm1_b = append_raw(n1b);
    off.b[l].qkv_w = append_raw(qw);
    off.b[l].qkv_b = append_raw(qb);
    off.b[l].proj_w = append_raw(prw);
    off.b[l].proj_b = append_raw(prb);
    off.b[l].norm2_w = append_raw(n2w);
    off.b[l].norm2_b = append_raw(n2b);
    off.b[l].fc1_w = append_raw(f1w);
    off.b[l].fc1_b = append_raw(f1b);
    off.b[l].fc2_w = append_padded_fc2(f2w);
    off.b[l].fc2_b = append_raw(f2b);
  }

  TS_ASSIGN_OR_RETURN(impl->weights, device.alloc(staging.size()));
  TS_RETURN_IF_ERROR(device.copy_to_device(impl->weights, 0, staging.data(), staging.size()));
  const uint8_t* base = impl->weights.as<uint8_t>();
  auto ptr = [&](size_t o) { return reinterpret_cast<const uint16_t*>(base + o); };
  impl->patch_w = ptr(off.patch_w);
  impl->patch_b = ptr(off.patch_b);
  impl->merger_norm_w = ptr(off.merger_norm_w);
  impl->merger_norm_b = ptr(off.merger_norm_b);
  impl->merger_fc1_w = ptr(off.merger_fc1_w);
  impl->merger_fc1_b = ptr(off.merger_fc1_b);
  impl->merger_fc2_w = ptr(off.merger_fc2_w);
  impl->merger_fc2_b = ptr(off.merger_fc2_b);
  for (int l = 0; l < Impl::kDepth; ++l) {
    impl->blocks[l] = {ptr(off.b[l].norm1_w), ptr(off.b[l].norm1_b), ptr(off.b[l].qkv_w),  ptr(off.b[l].qkv_b),
                       ptr(off.b[l].proj_w),  ptr(off.b[l].proj_b),  ptr(off.b[l].norm2_w), ptr(off.b[l].norm2_b),
                       ptr(off.b[l].fc1_w),   ptr(off.b[l].fc1_b),   ptr(off.b[l].fc2_w),   ptr(off.b[l].fc2_b)};
  }

  const size_t P = static_cast<size_t>(impl->max_patches);
  const size_t M = static_cast<size_t>(impl->max_tokens);
  TS_ASSIGN_OR_RETURN(impl->d_patches, device.alloc(P * Impl::kPatchDim * 2));
  TS_ASSIGN_OR_RETURN(impl->d_pos, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_cos, device.alloc(P * (Impl::kHeadDim / 2) * 4));
  TS_ASSIGN_OR_RETURN(impl->d_sin, device.alloc(P * (Impl::kHeadDim / 2) * 4));
  TS_ASSIGN_OR_RETURN(impl->d_x, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_h, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_qkv, device.alloc(P * 3 * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_att, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_mlp, device.alloc(P * Impl::kMlpPad * 2));
  TS_RETURN_IF_ERROR(device.fill_bytes_async(impl->d_mlp, 0, 0, P * Impl::kMlpPad * 2, *impl->stream));
  TS_ASSIGN_OR_RETURN(impl->d_merge_mid, device.alloc(M * Impl::kMergeIn * 2));
  TS_ASSIGN_OR_RETURN(impl->d_out, device.alloc(M * static_cast<size_t>(impl->out_dim) * 2));
  TS_RETURN_IF_ERROR(impl->stream->synchronize());
  return std::unique_ptr<QwenVisionEncoder>(new QwenVisionEncoder(std::move(impl)));
}

Status QwenVisionEncoder::encode(const vision::Image& img, std::vector<uint16_t>* rows, int* merged_h, int* merged_w) {
  if (img.width == 0 || img.height == 0 || img.rgb.size() < static_cast<size_t>(img.width) * img.height * 3)
    return invalid_argument("vision: empty or invalid image");
  const auto [gh, gw] = qwen_vision_grid(img.width, img.height, impl_->max_tokens);
  const int mh = gh / 2, mw = gw / 2;
  const int n_lm = mh * mw;
  const int n_p = gh * gw;
  if (n_lm > impl_->max_tokens) return resource_exhausted("vision: image needs %d tokens (max %d)", n_lm, impl_->max_tokens);

  const int H = gh * 16, W = gw * 16;
  // 1. Bilinear resize RGB image to (H, W) and normalize to [-1, 1].
  std::vector<float> resized(static_cast<size_t>(H) * W * 3);
  const double sy = static_cast<double>(img.height) / static_cast<double>(H);
  const double sx = static_cast<double>(img.width) / static_cast<double>(W);
  for (int y = 0; y < H; ++y) {
    const double fy = std::clamp((y + 0.5) * sy - 0.5, 0.0, static_cast<double>(img.height - 1));
    const int y0 = static_cast<int>(std::floor(fy)), y1 = std::min(y0 + 1, static_cast<int>(img.height - 1));
    const float wy = static_cast<float>(fy - y0);
    for (int x = 0; x < W; ++x) {
      const double fx = std::clamp((x + 0.5) * sx - 0.5, 0.0, static_cast<double>(img.width - 1));
      const int x0 = static_cast<int>(std::floor(fx)), x1 = std::min(x0 + 1, static_cast<int>(img.width - 1));
      const float wx = static_cast<float>(fx - x0);
      for (int c = 0; c < 3; ++c) {
        const float v00 = img.rgb[(static_cast<size_t>(y0) * img.width + x0) * 3 + c];
        const float v01 = img.rgb[(static_cast<size_t>(y0) * img.width + x1) * 3 + c];
        const float v10 = img.rgb[(static_cast<size_t>(y1) * img.width + x0) * 3 + c];
        const float v11 = img.rgb[(static_cast<size_t>(y1) * img.width + x1) * 3 + c];
        const float v = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
        resized[(static_cast<size_t>(y) * W + x) * 3 + c] = (v / 255.0f - 0.5f) / 0.5f;
      }
    }
  }

  auto f32_to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  };

  // 2. Pack patches in 2x2 merge-block order [n_p, 3, 2, 16, 16] + 2D bilinear pos_embed + 2D RoPE cos/sin.
  std::vector<uint16_t> h_patches(static_cast<size_t>(n_p) * Impl::kPatchDim);
  std::vector<uint16_t> h_pos(static_cast<size_t>(n_p) * Impl::kHidden);
  constexpr int kHalf = Impl::kHeadDim / 2;  // 36
  constexpr int kAxisPairs = kHalf / 2;      // 18
  std::vector<float> inv_freq(kAxisPairs);
  for (int i = 0; i < kAxisPairs; ++i)
    inv_freq[static_cast<size_t>(i)] = static_cast<float>(std::pow(10000.0, -2.0 * i / static_cast<double>(kHalf)));
  std::vector<float> h_cos(static_cast<size_t>(n_p) * kHalf), h_sin(static_cast<size_t>(n_p) * kHalf);

  int pidx = 0;
  for (int bh = 0; bh < mh; ++bh) {
    for (int bw = 0; bw < mw; ++bw) {
      for (int sh = 0; sh < 2; ++sh) {
        for (int sw = 0; sw < 2; ++sw) {
          const int pr = bh * 2 + sh;
          const int pc = bw * 2 + sw;
          // Patch [3, 2, 16, 16] (single frame repeated twice along temporal axis)
          uint16_t* dst_p = h_patches.data() + static_cast<size_t>(pidx) * Impl::kPatchDim;
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < 2; ++t) {
              for (int dy = 0; dy < 16; ++dy) {
                for (int dx = 0; dx < 16; ++dx) {
                  const float val = resized[(static_cast<size_t>(pr * 16 + dy) * W + (pc * 16 + dx)) * 3 + c];
                  dst_p[((c * 2 + t) * 16 + dy) * 16 + dx] = f32_to_bf16(val);
                }
              }
            }
          }
          // 2D bilinear pos_embed from 48x48 grid
          const double gy = gh > 1 ? static_cast<double>(pr) * (Impl::kPosGrid - 1) / (gh - 1) : 0.0;
          const double gx = gw > 1 ? static_cast<double>(pc) * (Impl::kPosGrid - 1) / (gw - 1) : 0.0;
          const int gy0 = static_cast<int>(std::floor(gy)), gy1 = std::min(gy0 + 1, Impl::kPosGrid - 1);
          const int gx0 = static_cast<int>(std::floor(gx)), gx1 = std::min(gx0 + 1, Impl::kPosGrid - 1);
          const float wy = static_cast<float>(gy - gy0), wx = static_cast<float>(gx - gx0);
          const float* p00 = impl_->pos_embed_host.data() + (gy0 * Impl::kPosGrid + gx0) * Impl::kHidden;
          const float* p01 = impl_->pos_embed_host.data() + (gy0 * Impl::kPosGrid + gx1) * Impl::kHidden;
          const float* p10 = impl_->pos_embed_host.data() + (gy1 * Impl::kPosGrid + gx0) * Impl::kHidden;
          const float* p11 = impl_->pos_embed_host.data() + (gy1 * Impl::kPosGrid + gx1) * Impl::kHidden;
          uint16_t* dst_pos = h_pos.data() + static_cast<size_t>(pidx) * Impl::kHidden;
          for (int d = 0; d < Impl::kHidden; ++d) {
            const float v = (1.0f - wy) * ((1.0f - wx) * p00[d] + wx * p01[d]) + wy * ((1.0f - wx) * p10[d] + wx * p11[d]);
            dst_pos[d] = f32_to_bf16(v);
          }
          // 2D RoPE cos/sin
          for (int i = 0; i < kAxisPairs; ++i) {
            const float ah = static_cast<float>(pr) * inv_freq[static_cast<size_t>(i)];
            const float aw = static_cast<float>(pc) * inv_freq[static_cast<size_t>(i)];
            h_cos[static_cast<size_t>(pidx) * kHalf + i] = std::cos(ah);
            h_sin[static_cast<size_t>(pidx) * kHalf + i] = std::sin(ah);
            h_cos[static_cast<size_t>(pidx) * kHalf + kAxisPairs + i] = std::cos(aw);
            h_sin[static_cast<size_t>(pidx) * kHalf + kAxisPairs + i] = std::sin(aw);
          }
          ++pidx;
        }
      }
    }
  }

  backend::Stream& s = *impl_->stream;
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_patches, 0, h_patches.data(), h_patches.size() * 2, s));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_pos, 0, h_pos.data(), h_pos.size() * 2, s));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_cos, 0, h_cos.data(), h_cos.size() * 4, s));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_sin, 0, h_sin.data(), h_sin.size() * 4, s));

  auto run_gemm = [&](const uint16_t* w, int n, int k, const uint16_t* x, int ldx, uint16_t* y, int ldy, int m) {
    GemmBf16Args g;
    g.w = w;
    g.n = n;
    g.k = k;
    g.x = x;
    g.ldx = ldx;
    g.m = m;
    g.y = y;
    g.y_type = kernels::dense::DType::kBF16;
    g.ldy = ldy;
    return gemm_bf16(s, g);
  };
  auto run_bias = [&](uint16_t* y, int ldy, const uint16_t* bias, const uint16_t* add, int ld_add, int m, int w, int act) {
    const unsigned bx = static_cast<unsigned>(backend::div_up(w, 256));
    return TS_LAUNCH(vision_detail::bias_act_kernel, dim3(bx, static_cast<unsigned>(m)), dim3(256), 0, s, y, ldy, bias, add,
                     ld_add, m, w, act);
  };
  auto run_ln = [&](const uint16_t* x, int ldx, const uint16_t* w, const uint16_t* b, uint16_t* y, int ldy, int m, int width) {
    return TS_LAUNCH(vision_detail::layernorm_bf16_kernel, dim3(static_cast<unsigned>(m)), dim3(256), 0, s, x, ldx, w, b, y,
                     ldy, m, width, 1e-6f);
  };

  // 3. Patch embed + pos_embed
  TS_RETURN_IF_ERROR(run_gemm(impl_->patch_w, Impl::kHidden, Impl::kPatchDim, impl_->d_patches.as<uint16_t>(), Impl::kPatchDim,
                              impl_->d_x.as<uint16_t>(), Impl::kHidden, n_p));
  TS_RETURN_IF_ERROR(run_bias(impl_->d_x.as<uint16_t>(), Impl::kHidden, impl_->patch_b, impl_->d_pos.as<uint16_t>(),
                              Impl::kHidden, n_p, Impl::kHidden, 0));

  // 4. 27 ViT blocks
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Impl::kHeadDim));
  const unsigned rope_bx = static_cast<unsigned>(backend::div_up(2 * Impl::kHeads * (Impl::kHeadDim / 2), 256));
  for (int l = 0; l < Impl::kDepth; ++l) {
    const auto& b = impl_->blocks[l];
    TS_RETURN_IF_ERROR(run_ln(impl_->d_x.as<uint16_t>(), Impl::kHidden, b.norm1_w, b.norm1_b, impl_->d_h.as<uint16_t>(),
                              Impl::kHidden, n_p, Impl::kHidden));
    TS_RETURN_IF_ERROR(run_gemm(b.qkv_w, 3 * Impl::kHidden, Impl::kHidden, impl_->d_h.as<uint16_t>(), Impl::kHidden,
                                impl_->d_qkv.as<uint16_t>(), 3 * Impl::kHidden, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_qkv.as<uint16_t>(), 3 * Impl::kHidden, b.qkv_b, nullptr, 0, n_p, 3 * Impl::kHidden, 0));
    TS_RETURN_IF_ERROR(TS_LAUNCH(vision_detail::vit_rope_2d_kernel, dim3(rope_bx, static_cast<unsigned>(n_p)), dim3(256), 0, s,
                                 impl_->d_qkv.as<uint16_t>(), 3 * Impl::kHidden, impl_->d_cos.as<float>(),
                                 impl_->d_sin.as<float>(), n_p, Impl::kHeads, Impl::kHeadDim));
    TS_RETURN_IF_ERROR(TS_LAUNCH(vision_detail::vit_attn_kernel,
                                 dim3(static_cast<unsigned>(n_p), static_cast<unsigned>(Impl::kHeads)), dim3(128), 0, s,
                                 impl_->d_qkv.as<uint16_t>(), 3 * Impl::kHidden, impl_->d_att.as<uint16_t>(), Impl::kHidden, n_p,
                                 Impl::kHeads, Impl::kHeadDim, attn_scale));
    TS_RETURN_IF_ERROR(run_gemm(b.proj_w, Impl::kHidden, Impl::kHidden, impl_->d_att.as<uint16_t>(), Impl::kHidden,
                                impl_->d_h.as<uint16_t>(), Impl::kHidden, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_h.as<uint16_t>(), Impl::kHidden, b.proj_b, impl_->d_x.as<uint16_t>(), Impl::kHidden,
                                n_p, Impl::kHidden, 0));
    // d_x <- d_h
    TS_RETURN_IF_ERROR(impl_->dev->copy_device_async(impl_->d_x, 0, impl_->d_h, 0, static_cast<size_t>(n_p) * Impl::kHidden * 2, s));

    TS_RETURN_IF_ERROR(run_ln(impl_->d_x.as<uint16_t>(), Impl::kHidden, b.norm2_w, b.norm2_b, impl_->d_h.as<uint16_t>(),
                              Impl::kHidden, n_p, Impl::kHidden));
    TS_RETURN_IF_ERROR(run_gemm(b.fc1_w, Impl::kMlp, Impl::kHidden, impl_->d_h.as<uint16_t>(), Impl::kHidden,
                                impl_->d_mlp.as<uint16_t>(), Impl::kMlpPad, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_mlp.as<uint16_t>(), Impl::kMlpPad, b.fc1_b, nullptr, 0, n_p, Impl::kMlp, 1));
    TS_RETURN_IF_ERROR(run_gemm(b.fc2_w, Impl::kHidden, Impl::kMlpPad, impl_->d_mlp.as<uint16_t>(), Impl::kMlpPad,
                                impl_->d_h.as<uint16_t>(), Impl::kHidden, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_h.as<uint16_t>(), Impl::kHidden, b.fc2_b, impl_->d_x.as<uint16_t>(), Impl::kHidden,
                                n_p, Impl::kHidden, 0));
    TS_RETURN_IF_ERROR(impl_->dev->copy_device_async(impl_->d_x, 0, impl_->d_h, 0, static_cast<size_t>(n_p) * Impl::kHidden * 2, s));
  }

  // 5. Spatial merger: LayerNorm(1152) per patch, reinterpret [n_p, 1152] as [n_lm, 4608], FC1 + GELU + FC2 -> [n_lm, 5120]
  TS_RETURN_IF_ERROR(run_ln(impl_->d_x.as<uint16_t>(), Impl::kHidden, impl_->merger_norm_w, impl_->merger_norm_b,
                            impl_->d_h.as<uint16_t>(), Impl::kHidden, n_p, Impl::kHidden));
  TS_RETURN_IF_ERROR(run_gemm(impl_->merger_fc1_w, Impl::kMergeIn, Impl::kMergeIn, impl_->d_h.as<uint16_t>(), Impl::kMergeIn,
                              impl_->d_merge_mid.as<uint16_t>(), Impl::kMergeIn, n_lm));
  TS_RETURN_IF_ERROR(run_bias(impl_->d_merge_mid.as<uint16_t>(), Impl::kMergeIn, impl_->merger_fc1_b, nullptr, 0, n_lm,
                              Impl::kMergeIn, 2));
  const int out_dim = impl_->out_dim;
  TS_RETURN_IF_ERROR(run_gemm(impl_->merger_fc2_w, out_dim, Impl::kMergeIn, impl_->d_merge_mid.as<uint16_t>(),
                              Impl::kMergeIn, impl_->d_out.as<uint16_t>(), out_dim, n_lm));
  TS_RETURN_IF_ERROR(run_bias(impl_->d_out.as<uint16_t>(), out_dim, impl_->merger_fc2_b, nullptr, 0, n_lm, out_dim, 0));

  const size_t base_out = rows->size();
  rows->resize(base_out + static_cast<size_t>(n_lm) * out_dim);
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_host_async(rows->data() + base_out, impl_->d_out, 0,
                                                    static_cast<size_t>(n_lm) * out_dim * 2, s));
  TS_RETURN_IF_ERROR(s.synchronize());
  if (merged_h) *merged_h = mh;
  if (merged_w) *merged_w = mw;
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
