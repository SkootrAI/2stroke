// Clean-room HIP implementation of the Gemma 4 Vision Transformer encoder.
#include "blocks/gemma4_vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "blocks/block_device.h"
#include "blocks/gemma4_ops.h"
#include "blocks/gemm_bf16.h"

namespace ts {
namespace blocks {
namespace g4v {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

// RMSNorm: y[r, c] = x[r, c] * rsqrt(mean(x^2) + eps) * (w ? w[c] : 1.0f).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) rmsnorm_bf16_kernel(const uint16_t* x, int ldx, const uint16_t* w,
                                                         uint16_t* y, int ldy, int rows, int width, float eps) {
  TS_SHARED float s_sq[8];
  const int r = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31, warp = tid >> 5;
  if (r >= rows) return;
  const uint16_t* xr = x + static_cast<size_t>(r) * ldx;
  float sq = 0.0f;
  for (int c = tid; c < width; c += 256) {
    const float v = load_bf16(xr[c]);
    sq = fmaf(v, v, sq);
  }
  sq = ts_warp_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  ts_barrier();
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += s_sq[i];
  const float inv = rsqrtf(tot / static_cast<float>(width) + eps);
  uint16_t* yr = y + static_cast<size_t>(r) * ldy;
  for (int c = tid; c < width; c += 256) {
    const float g = w ? load_bf16(w[c]) : 1.0f;
    yr[c] = static_cast<uint16_t>(dev::to_bf16(load_bf16(xr[c]) * inv * g));
  }
}

// Add 2D factorized position embedding: x[r*W + c, d] += pos[0][c][d] + pos[1][r][d].
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) add_pos2d_kernel(uint16_t* x, const uint16_t* pos_table, int pos_size,
                                                      int grid_h, int grid_w, int hidden) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int p = static_cast<int>(ts_block_y());
  if (d >= hidden || p >= grid_h * grid_w) return;
  const int row = p / grid_w;
  const int col = p % grid_w;
  const size_t axis1 = static_cast<size_t>(pos_size) * hidden;
  const float px = load_bf16(pos_table[static_cast<size_t>(col) * hidden + d]);
  const float py = load_bf16(pos_table[axis1 + static_cast<size_t>(row) * hidden + d]);
  const size_t idx = static_cast<size_t>(p) * hidden + d;
  x[idx] = static_cast<uint16_t>(dev::to_bf16(load_bf16(x[idx]) + px + py));
}

// Per-head Q/K/V RMSNorm + 2D RoPE on Q and K (head_dim = 72, heads = 16).
// First half of head_dim (36 dims = 18 pairs) uses x-coord; second half (36 dims = 18 pairs) uses y-coord.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) qkv_norm_rope2d_kernel(uint16_t* q, uint16_t* k, uint16_t* v,
                                                            const uint16_t* q_norm, const uint16_t* k_norm,
                                                            int grid_h, int grid_w, int heads, int head_dim,
                                                            float rope_theta, float eps) {
  const int p = static_cast<int>(ts_block_x());
  const int h = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int n = grid_h * grid_w;
  if (p >= n || h >= heads) return;
  const size_t off = (static_cast<size_t>(p) * heads + h) * head_dim;

  TS_SHARED float s_q[72], s_k[72], s_v[72];
  TS_SHARED float s_sq_q[4], s_sq_k[4], s_sq_v[4];
  const float qv = tid < head_dim ? load_bf16(q[off + tid]) : 0.0f;
  const float kv = tid < head_dim ? load_bf16(k[off + tid]) : 0.0f;
  const float vv = tid < head_dim ? load_bf16(v[off + tid]) : 0.0f;
  if (tid < head_dim) {
    s_q[tid] = qv;
    s_k[tid] = kv;
    s_v[tid] = vv;
  }
  const int lane = tid & 31, warp = tid >> 5;
  float sqq = ts_warp_sum(qv * qv);
  float sqk = ts_warp_sum(kv * kv);
  float sqv = ts_warp_sum(vv * vv);
  if (lane == 0) {
    s_sq_q[warp] = sqq;
    s_sq_k[warp] = sqk;
    s_sq_v[warp] = sqv;
  }
  ts_barrier();
  const float inv_q = rsqrtf((s_sq_q[0] + s_sq_q[1] + s_sq_q[2] + s_sq_q[3]) / static_cast<float>(head_dim) + eps);
  const float inv_k = rsqrtf((s_sq_k[0] + s_sq_k[1] + s_sq_k[2] + s_sq_k[3]) / static_cast<float>(head_dim) + eps);
  const float inv_v = rsqrtf((s_sq_v[0] + s_sq_v[1] + s_sq_v[2] + s_sq_v[3]) / static_cast<float>(head_dim) + eps);
  if (tid < head_dim) {
    s_q[tid] = s_q[tid] * inv_q * load_bf16(q_norm[tid]);
    s_k[tid] = s_k[tid] * inv_k * load_bf16(k_norm[tid]);
    v[off + tid] = static_cast<uint16_t>(dev::to_bf16(s_v[tid] * inv_v));
  }
  ts_barrier();

  // 2D RoPE: 18 pairs for x (dims 0..35, half=18), 18 pairs for y (dims 36..71, half=18).
  const int dim_per_axis = head_dim / 2;  // 36
  const int pairs_per_axis = dim_per_axis / 2;  // 18
  if (tid < head_dim / 2) {
    const int axis = tid / pairs_per_axis;  // 0 = x (col), 1 = y (row)
    const int pair = tid % pairs_per_axis;
    const float coord = static_cast<float>(axis == 0 ? (p % grid_w) : (p / grid_w));
    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * pair) / static_cast<float>(dim_per_axis));
    const float angle = coord * inv_freq;
    float s_ang, c_ang;
    sincosf(angle, &s_ang, &c_ang);
    const int i0 = axis * dim_per_axis + pair;
    const int i1 = i0 + pairs_per_axis;
    const float q0 = s_q[i0], q1 = s_q[i1];
    const float k0 = s_k[i0], k1 = s_k[i1];
    q[off + i0] = static_cast<uint16_t>(dev::to_bf16(q0 * c_ang - q1 * s_ang));
    q[off + i1] = static_cast<uint16_t>(dev::to_bf16(q1 * c_ang + q0 * s_ang));
    k[off + i0] = static_cast<uint16_t>(dev::to_bf16(k0 * c_ang - k1 * s_ang));
    k[off + i1] = static_cast<uint16_t>(dev::to_bf16(k1 * c_ang + k0 * s_ang));
  }
}

// Bidirectional multi-head attention (score_scale = 1.0f, head_dim = 72). One block per (query_pos, head).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) bidir_attn_kernel(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                                       uint16_t* out, int n, int heads, int head_dim) {
  const int qi = static_cast<int>(ts_block_x());
  const int h = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (qi >= n || h >= heads) return;

  TS_SHARED float s_q[72];
  TS_SHARED float s_max[4], s_sum[4];
  const size_t q_off = (static_cast<size_t>(qi) * heads + h) * head_dim;
  if (tid < head_dim) s_q[tid] = load_bf16(q[q_off + tid]);
  ts_barrier();

  const int lane = tid & 31, warp = tid >> 5;
  // Pass 1: find max score across all keys [0..n).
  float local_max = -1e30f;
  for (int ki = tid; ki < n; ki += 128) {
    const uint16_t* kp = k + (static_cast<size_t>(ki) * heads + h) * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot = fmaf(s_q[d], load_bf16(kp[d]), dot);
    local_max = fmaxf(local_max, dot);
  }
  local_max = ts_warp_max(local_max);
  if (lane == 0) s_max[warp] = local_max;
  ts_barrier();
  const float max_score = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));

  // Pass 2: sum exp(score - max_score) and accumulate weighted V.
  // Each thread tid < 72 accumulates output dimension tid across all keys!
  // First compute normalization denominator across all 128 threads.
  float local_sum = 0.0f;
  for (int ki = tid; ki < n; ki += 128) {
    const uint16_t* kp = k + (static_cast<size_t>(ki) * heads + h) * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot = fmaf(s_q[d], load_bf16(kp[d]), dot);
    local_sum += expf(dot - max_score);
  }
  local_sum = ts_warp_sum(local_sum);
  if (lane == 0) s_sum[warp] = local_sum;
  ts_barrier();
  const float inv_sum = 1.0f / (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + 1e-12f);

  // Pass 3: chunked softmax weights in shared memory (128 keys per tile) -> accumulate into acc[d] for tid < head_dim.
  TS_SHARED float s_w[128];
  float acc = 0.0f;
  for (int k0 = 0; k0 < n; k0 += 128) {
    const int ki = k0 + tid;
    float w = 0.0f;
    if (ki < n) {
      const uint16_t* kp = k + (static_cast<size_t>(ki) * heads + h) * head_dim;
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) dot = fmaf(s_q[d], load_bf16(kp[d]), dot);
      w = expf(dot - max_score) * inv_sum;
    }
    s_w[tid] = w;
    ts_barrier();
    if (tid < head_dim) {
      const int lim = (k0 + 128 < n) ? 128 : (n - k0);
      for (int j = 0; j < lim; ++j) {
        const uint16_t* vp = v + (static_cast<size_t>(k0 + j) * heads + h) * head_dim;
        acc = fmaf(s_w[j], load_bf16(vp[tid]), acc);
      }
    }
    ts_barrier();
  }
  if (tid < head_dim) {
    out[q_off + tid] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

// 3x3 average pool + sqrt(hidden) + standardize ((v - std_bias) * std_scale) + scaleless RMSNorm.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) pool3x3_std_norm_kernel(const uint16_t* x, const uint16_t* std_bias,
                                                             const uint16_t* std_scale, uint16_t* y,
                                                             int grid_h, int grid_w, int hidden, float eps) {
  const int m = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int mh = grid_h / 3, mw = grid_w / 3;
  if (m >= mh * mw) return;
  const int mr = m / mw, mc = m % mw;
  const float root_d = sqrtf(static_cast<float>(hidden));

  TS_SHARED float s_sq[8];
  const int lane = tid & 31, warp = tid >> 5;
  float sq = 0.0f;
  for (int d = tid; d < hidden; d += 256) {
    float sum = 0.0f;
    for (int dr = 0; dr < 3; ++dr) {
      for (int dc = 0; dc < 3; ++dc) {
        const int p = (mr * 3 + dr) * grid_w + (mc * 3 + dc);
        sum += load_bf16(x[static_cast<size_t>(p) * hidden + d]);
      }
    }
    float v = (sum * (1.0f / 9.0f)) * root_d;
    v = (v - load_bf16(std_bias[d])) * load_bf16(std_scale[d]);
    y[static_cast<size_t>(m) * hidden + d] = static_cast<uint16_t>(dev::to_bf16(v));
    sq = fmaf(v, v, sq);
  }
  sq = ts_warp_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  ts_barrier();
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += s_sq[i];
  const float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
  for (int d = tid; d < hidden; d += 256) {
    const size_t idx = static_cast<size_t>(m) * hidden + d;
    y[idx] = static_cast<uint16_t>(dev::to_bf16(load_bf16(y[idx]) * inv));
  }
}

void resize_bilinear_rgb(const vision::Image& src, int dst_h, int dst_w, std::vector<float>* out_rgb) {
  out_rgb->resize(static_cast<size_t>(dst_h) * dst_w * 3);
  const int sh = static_cast<int>(src.height), sw = static_cast<int>(src.width);
  const float scale_y = static_cast<float>(sh) / static_cast<float>(dst_h);
  const float scale_x = static_cast<float>(sw) / static_cast<float>(dst_w);
  for (int y = 0; y < dst_h; ++y) {
    const float sy = std::clamp((y + 0.5f) * scale_y - 0.5f, 0.0f, static_cast<float>(sh - 1));
    const int y0 = static_cast<int>(std::floor(sy));
    const int y1 = std::min(y0 + 1, sh - 1);
    const float wy = sy - y0;
    for (int x = 0; x < dst_w; ++x) {
      const float sx = std::clamp((x + 0.5f) * scale_x - 0.5f, 0.0f, static_cast<float>(sw - 1));
      const int x0 = static_cast<int>(std::floor(sx));
      const int x1 = std::min(x0 + 1, sw - 1);
      const float wx = sx - x0;
      const uint8_t* p00 = src.rgb.data() + (static_cast<size_t>(y0) * sw + x0) * 3;
      const uint8_t* p01 = src.rgb.data() + (static_cast<size_t>(y0) * sw + x1) * 3;
      const uint8_t* p10 = src.rgb.data() + (static_cast<size_t>(y1) * sw + x0) * 3;
      const uint8_t* p11 = src.rgb.data() + (static_cast<size_t>(y1) * sw + x1) * 3;
      float* dst = out_rgb->data() + (static_cast<size_t>(y) * dst_w + x) * 3;
      for (int c = 0; c < 3; ++c) {
        const float top = p00[c] * (1.0f - wx) + p01[c] * wx;
        const float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
        const float val = (top * (1.0f - wy) + bot * wy) * (1.0f / 255.0f);
        dst[c] = 2.0f * (val - 0.5f);
      }
    }
  }
}

uint16_t host_f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

}  // namespace g4v

struct Gemma4VisionEncoder::Impl {
  static constexpr int kDepth = 27;
  static constexpr int kHidden = 1152;
  static constexpr int kFfn = 4304;
  static constexpr int kFfnPad = 4352;  // next multiple of 64 for gemm_bf16 k
  static constexpr int kHeads = 16;
  static constexpr int kHeadDim = 72;
  static constexpr int kPatchDim = 768;  // 16 * 16 * 3
  static constexpr int kPosSize = 10240;
  static constexpr float kEps = 1e-6f;
  static constexpr float kRopeTheta = 100.0f;

  backend::Device* device = nullptr;
  std::unique_ptr<backend::Stream> stream;
  int out_dim = 5376;
  int max_soft_tokens = 280;

  backend::Buffer weights;
  const uint16_t* input_proj = nullptr;
  const uint16_t* pos_table = nullptr;
  const uint16_t* std_bias = nullptr;
  const uint16_t* std_scale = nullptr;
  const uint16_t* embed_proj = nullptr;

  struct Layer {
    const uint16_t* input_norm = nullptr;
    const uint16_t* post_attn_norm = nullptr;
    const uint16_t* pre_ffn_norm = nullptr;
    const uint16_t* post_ffn_norm = nullptr;
    const uint16_t* q_norm = nullptr;
    const uint16_t* k_norm = nullptr;
    const uint16_t* q_proj = nullptr;
    const uint16_t* k_proj = nullptr;
    const uint16_t* v_proj = nullptr;
    const uint16_t* o_proj = nullptr;
    const uint16_t* gate_proj = nullptr;
    const uint16_t* up_proj = nullptr;
    const uint16_t* down_proj = nullptr;
  } layers[kDepth];
};

Gemma4VisionEncoder::Gemma4VisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Gemma4VisionEncoder::~Gemma4VisionEncoder() = default;
int Gemma4VisionEncoder::out_dim() const { return impl_->out_dim; }
int Gemma4VisionEncoder::max_soft_tokens() const { return impl_->max_soft_tokens; }

Result<std::unique_ptr<Gemma4VisionEncoder>> Gemma4VisionEncoder::create(backend::Device& device,
                                                                         const weights::TensorList& tensors,
                                                                         int max_soft_tokens) {
  auto impl = std::make_unique<Impl>();
  impl->device = &device;
  impl->max_soft_tokens = max_soft_tokens;
  TS_ASSIGN_OR_RETURN(impl->stream, device.create_stream());

  struct Entry {
    const weights::StTensor* t = nullptr;
    const uint16_t** dst = nullptr;
    size_t offset = 0;
    int pad_cols = 0;  // if > 0, zero-pad each row from shape[1] to pad_cols BF16 elements
  };
  std::vector<Entry> list;
  size_t total = 0;
  auto add = [&](const std::string& name, const uint16_t** dst, int pad_cols = 0) -> Status {
    const weights::StTensor* t = tensors.find(name);
    if (!t || !t->data || t->dtype != weights::StDType::kBF16)
      return not_found("gemma4 vision: missing BF16 tensor '%s'", name.c_str());
    const size_t off = (total + 255u) & ~size_t{255};
    const size_t bytes = pad_cols > 0 ? static_cast<size_t>(t->shape[0]) * pad_cols * 2 : static_cast<size_t>(t->nbytes);
    list.push_back(Entry{t, dst, off, pad_cols});
    total = off + bytes;
    return Status::ok();
  };

  TS_RETURN_IF_ERROR(add("model.vision_tower.patch_embedder.input_proj.weight", &impl->input_proj));
  TS_RETURN_IF_ERROR(add("model.vision_tower.patch_embedder.position_embedding_table", &impl->pos_table));
  TS_RETURN_IF_ERROR(add("model.vision_tower.std_bias", &impl->std_bias));
  TS_RETURN_IF_ERROR(add("model.vision_tower.std_scale", &impl->std_scale));
  TS_RETURN_IF_ERROR(add("model.embed_vision.embedding_projection.weight", &impl->embed_proj));
  impl->out_dim = static_cast<int>(list.back().t->shape[0]);

  for (int l = 0; l < Impl::kDepth; ++l) {
    const std::string p = "model.vision_tower.encoder.layers." + std::to_string(l) + ".";
    auto& ly = impl->layers[l];
    TS_RETURN_IF_ERROR(add(p + "input_layernorm.weight", &ly.input_norm));
    TS_RETURN_IF_ERROR(add(p + "post_attention_layernorm.weight", &ly.post_attn_norm));
    TS_RETURN_IF_ERROR(add(p + "pre_feedforward_layernorm.weight", &ly.pre_ffn_norm));
    TS_RETURN_IF_ERROR(add(p + "post_feedforward_layernorm.weight", &ly.post_ffn_norm));
    TS_RETURN_IF_ERROR(add(p + "self_attn.q_norm.weight", &ly.q_norm));
    TS_RETURN_IF_ERROR(add(p + "self_attn.k_norm.weight", &ly.k_norm));
    TS_RETURN_IF_ERROR(add(p + "self_attn.q_proj.linear.weight", &ly.q_proj));
    TS_RETURN_IF_ERROR(add(p + "self_attn.k_proj.linear.weight", &ly.k_proj));
    TS_RETURN_IF_ERROR(add(p + "self_attn.v_proj.linear.weight", &ly.v_proj));
    TS_RETURN_IF_ERROR(add(p + "self_attn.o_proj.linear.weight", &ly.o_proj));
    TS_RETURN_IF_ERROR(add(p + "mlp.gate_proj.linear.weight", &ly.gate_proj));
    TS_RETURN_IF_ERROR(add(p + "mlp.up_proj.linear.weight", &ly.up_proj));
    TS_RETURN_IF_ERROR(add(p + "mlp.down_proj.linear.weight", &ly.down_proj, Impl::kFfnPad));
  }

  TS_ASSIGN_OR_RETURN(impl->weights, device.alloc(total));
  uint8_t* base = impl->weights.as<uint8_t>();
  for (const Entry& e : list) {
    if (e.pad_cols > 0) {
      const int rows_r = static_cast<int>(e.t->shape[0]);
      const int cols_c = static_cast<int>(e.t->shape[1]);
      std::vector<uint16_t> padded(static_cast<size_t>(rows_r) * e.pad_cols, 0);
      for (int r = 0; r < rows_r; ++r) {
        std::memcpy(padded.data() + static_cast<size_t>(r) * e.pad_cols,
                    e.t->data + static_cast<size_t>(r) * cols_c * 2, static_cast<size_t>(cols_c) * 2);
      }
      TS_RETURN_IF_ERROR(device.copy_to_device(impl->weights, e.offset, padded.data(), padded.size() * 2));
    } else {
      TS_RETURN_IF_ERROR(device.copy_to_device(impl->weights, e.offset, e.t->data, static_cast<size_t>(e.t->nbytes)));
    }
    *e.dst = reinterpret_cast<const uint16_t*>(base + e.offset);
  }
  return std::unique_ptr<Gemma4VisionEncoder>(new Gemma4VisionEncoder(std::move(impl)));
}

Status Gemma4VisionEncoder::encode(const vision::Image& image, std::vector<uint16_t>* rows, int* merged_h,
                                   int* merged_w) {
  auto& d = *impl_;
  const auto [gh, gw] = gemma4_vision_grid(image.width, image.height, d.max_soft_tokens);
  const int n = gh * gw;
  const int mh = gh / 3, mw = gw / 3;
  const int m = mh * mw;
  if (merged_h) *merged_h = mh;
  if (merged_w) *merged_w = mw;

  // 1. Resize + patchify on host -> [n, 768] BF16.
  std::vector<float> rgb;
  g4v::resize_bilinear_rgb(image, gh * 16, gw * 16, &rgb);
  std::vector<uint16_t> h_patches(static_cast<size_t>(n) * Impl::kPatchDim);
  for (int pr = 0; pr < gh; ++pr) {
    for (int pc = 0; pc < gw; ++pc) {
      uint16_t* dst = h_patches.data() + static_cast<size_t>(pr * gw + pc) * Impl::kPatchDim;
      int idx = 0;
      for (int y = 0; y < 16; ++y) {
        const float* row_p = rgb.data() + (static_cast<size_t>(pr * 16 + y) * (gw * 16) + pc * 16) * 3;
        for (int x = 0; x < 16 * 3; ++x) dst[idx++] = g4v::host_f32_to_bf16(row_p[x]);
      }
    }
  }

  // 2. Allocate temporary activation buffers for this image.
  TS_ASSIGN_OR_RETURN(backend::Buffer b_patches, d.device->alloc(h_patches.size() * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_x, d.device->alloc(static_cast<size_t>(n) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_h, d.device->alloc(static_cast<size_t>(n) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_tmp, d.device->alloc(static_cast<size_t>(n) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_q, d.device->alloc(static_cast<size_t>(n) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_k, d.device->alloc(static_cast<size_t>(n) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_v, d.device->alloc(static_cast<size_t>(n) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_att, d.device->alloc(static_cast<size_t>(n) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_gate, d.device->alloc(static_cast<size_t>(n) * Impl::kFfn * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_up, d.device->alloc(static_cast<size_t>(n) * Impl::kFfn * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_mlp, d.device->alloc(static_cast<size_t>(n) * Impl::kFfnPad * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_pool, d.device->alloc(static_cast<size_t>(m) * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(backend::Buffer b_out, d.device->alloc(static_cast<size_t>(m) * d.out_dim * 2));

  TS_RETURN_IF_ERROR(d.device->copy_to_device(b_patches, 0, h_patches.data(), h_patches.size() * 2));
  TS_RETURN_IF_ERROR(d.device->fill_bytes_async(b_mlp, 0, 0, static_cast<size_t>(n) * Impl::kFfnPad * 2, *d.stream));

  auto gemm = [&](const uint16_t* w, const uint16_t* x, uint16_t* y, int rows_m, int out_n, int in_k) {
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
    return gemm_bf16(*d.stream, ga);
  };

  // 3. Patch embed + 2D pos embed.
  TS_RETURN_IF_ERROR(gemm(d.input_proj, b_patches.as<uint16_t>(), b_x.as<uint16_t>(), n, Impl::kHidden, Impl::kPatchDim));
  TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::add_pos2d_kernel, dim3((Impl::kHidden + 255) / 256, n), dim3(256), 0, *d.stream,
                               b_x.as<uint16_t>(), d.pos_table, Impl::kPosSize, gh, gw, Impl::kHidden));

  // 4. 27 bidirectional ViT layers.
  for (int l = 0; l < Impl::kDepth; ++l) {
    const auto& ly = d.layers[l];
    TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::rmsnorm_bf16_kernel, dim3(n), dim3(256), 0, *d.stream, b_x.as<uint16_t>(),
                                 Impl::kHidden, ly.input_norm, b_h.as<uint16_t>(), Impl::kHidden, n, Impl::kHidden,
                                 Impl::kEps));
    TS_RETURN_IF_ERROR(gemm(ly.q_proj, b_h.as<uint16_t>(), b_q.as<uint16_t>(), n, Impl::kHidden, Impl::kHidden));
    TS_RETURN_IF_ERROR(gemm(ly.k_proj, b_h.as<uint16_t>(), b_k.as<uint16_t>(), n, Impl::kHidden, Impl::kHidden));
    TS_RETURN_IF_ERROR(gemm(ly.v_proj, b_h.as<uint16_t>(), b_v.as<uint16_t>(), n, Impl::kHidden, Impl::kHidden));
    TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::qkv_norm_rope2d_kernel, dim3(n, Impl::kHeads), dim3(128), 0, *d.stream,
                                 b_q.as<uint16_t>(), b_k.as<uint16_t>(), b_v.as<uint16_t>(), ly.q_norm, ly.k_norm,
                                 gh, gw, Impl::kHeads, Impl::kHeadDim, Impl::kRopeTheta, Impl::kEps));
    TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::bidir_attn_kernel, dim3(n, Impl::kHeads), dim3(128), 0, *d.stream,
                                 b_q.as<uint16_t>(), b_k.as<uint16_t>(), b_v.as<uint16_t>(), b_att.as<uint16_t>(),
                                 n, Impl::kHeads, Impl::kHeadDim));
    TS_RETURN_IF_ERROR(gemm(ly.o_proj, b_att.as<uint16_t>(), b_tmp.as<uint16_t>(), n, Impl::kHidden, Impl::kHidden));
    TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::rmsnorm_bf16_kernel, dim3(n), dim3(256), 0, *d.stream, b_tmp.as<uint16_t>(),
                                 Impl::kHidden, ly.post_attn_norm, b_h.as<uint16_t>(), Impl::kHidden, n, Impl::kHidden,
                                 Impl::kEps));
    TS_RETURN_IF_ERROR(bf16_add_scale(*d.stream, b_x.as<uint16_t>(), b_h.as<uint16_t>(), nullptr, n, Impl::kHidden, Impl::kHidden));

    TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::rmsnorm_bf16_kernel, dim3(n), dim3(256), 0, *d.stream, b_x.as<uint16_t>(),
                                 Impl::kHidden, ly.pre_ffn_norm, b_h.as<uint16_t>(), Impl::kHidden, n, Impl::kHidden,
                                 Impl::kEps));
    TS_RETURN_IF_ERROR(gemm(ly.gate_proj, b_h.as<uint16_t>(), b_gate.as<uint16_t>(), n, Impl::kFfn, Impl::kHidden));
    TS_RETURN_IF_ERROR(gemm(ly.up_proj, b_h.as<uint16_t>(), b_up.as<uint16_t>(), n, Impl::kFfn, Impl::kHidden));
    TS_RETURN_IF_ERROR(geglu_mul(*d.stream, b_gate.as<uint16_t>(), b_up.as<uint16_t>(), b_mlp.as<uint16_t>(), n, Impl::kFfn,
                                 Impl::kFfn, Impl::kFfnPad));
    TS_RETURN_IF_ERROR(gemm(ly.down_proj, b_mlp.as<uint16_t>(), b_tmp.as<uint16_t>(), n, Impl::kHidden, Impl::kFfnPad));
    TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::rmsnorm_bf16_kernel, dim3(n), dim3(256), 0, *d.stream, b_tmp.as<uint16_t>(),
                                 Impl::kHidden, ly.post_ffn_norm, b_h.as<uint16_t>(), Impl::kHidden, n, Impl::kHidden,
                                 Impl::kEps));
    TS_RETURN_IF_ERROR(bf16_add_scale(*d.stream, b_x.as<uint16_t>(), b_h.as<uint16_t>(), nullptr, n, Impl::kHidden, Impl::kHidden));
  }

  // 5. 3x3 average pool + sqrt(hidden) + standardize + scaleless RMSNorm + projection to LM width.
  TS_RETURN_IF_ERROR(TS_LAUNCH(g4v::pool3x3_std_norm_kernel, dim3(m), dim3(256), 0, *d.stream,
                               b_x.as<uint16_t>(), d.std_bias, d.std_scale, b_pool.as<uint16_t>(), gh, gw,
                               Impl::kHidden, Impl::kEps));
  TS_RETURN_IF_ERROR(gemm(d.embed_proj, b_pool.as<uint16_t>(), b_out.as<uint16_t>(), m, d.out_dim, Impl::kHidden));
  TS_RETURN_IF_ERROR(d.stream->synchronize());

  const size_t prev = rows->size();
  const size_t add_elems = static_cast<size_t>(m) * d.out_dim;
  rows->resize(prev + add_elems);
  return d.device->copy_to_host(rows->data() + prev, b_out, 0, add_elems * 2);
}

}  // namespace blocks
}  // namespace ts
