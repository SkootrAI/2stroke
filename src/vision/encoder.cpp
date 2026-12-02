// The vision encoder (encoder.h): weight upload, device layout, and the per-image launch sequence.
#include "vision/encoder.h"

#include <algorithm>
#include <cstring>

#include "core/timer.h"
#include "vision/bf16.h"
#include "vision/vision_kernels.h"
#include "weights/vision_weights.h"

namespace ts {
namespace vision {

namespace {
constexpr int kPatchLd = 1216;  // 1200 patch inputs padded to a multiple of the GEMM's K step (32)
constexpr int kQkv = 3 * kVisHidden;
}  // namespace

struct Encoder::Impl {
  backend::Device* dev = nullptr;
  std::unique_ptr<backend::Stream> stream;
  std::unique_ptr<backend::Event> ev[4];
  weights::VisionTensors vt;
  backend::Buffer wbuf;   // the vision range of the file, as stored
  backend::Buffer extra;  // packed QKV weights / biases, padded patch weight, CLS row, tables
  backend::Buffer act;    // activations
  backend::Buffer in_dev; // per-image input: taps_y, taps_x, rgb
  backend::Buffer pin_in, pin_out;
  int max_tokens = 0;
  size_t qkv_off = 0;  // byte offset of qkv (and of the projector rows) in act
  int max_pos = 0;

  // device pointers
  const uint16_t* t(const weights::TensorInfo* ti) const {
    return reinterpret_cast<const uint16_t*>(wbuf.as<uint8_t>() + (ti->offset - vt.begin));
  }
  std::vector<uint16_t*> qkv_w, qkv_b;
  uint16_t* patch_w = nullptr;
  uint16_t* cls_row = nullptr;
  uint16_t* norm_table = nullptr;
  float* rope_cos = nullptr;
  float* rope_sin = nullptr;
  uint16_t *x = nullptr, *a = nullptr, *qkv = nullptr, *h = nullptr;
};

Encoder::Encoder(std::unique_ptr<Impl> impl, const EncoderOptions& options) : impl_(std::move(impl)), opt_(options) {}
Encoder::~Encoder() = default;

size_t Encoder::device_bytes() const { return impl_->wbuf.size() + impl_->extra.size() + impl_->act.size() + impl_->in_dev.size(); }

Result<std::unique_ptr<Encoder>> Encoder::create(backend::Device& device, const weights::WeightFile& file,
                                                 const EncoderOptions& options) {
  if (options.max_image_tokens < 1 || options.max_image_tokens > 16384)
    return invalid_argument("vision encoder: max_image_tokens must be 1..16384");
  auto im = std::make_unique<Impl>();
  im->dev = &device;
  TS_ASSIGN_OR_RETURN(im->vt, weights::bind_vision_tensors(file));
  TS_ASSIGN_OR_RETURN(im->stream, device.create_stream());
  for (auto& e : im->ev) {
    TS_ASSIGN_OR_RETURN(e, device.create_event(true));
  }
  TS_ASSIGN_OR_RETURN(im->wbuf, weights::upload_vision(device, file, im->vt, options.upload_piece_bytes));
  const int T = options.max_image_tokens;
  im->max_tokens = T;
  im->max_pos = 2 * T + 1;  // a patch side is at most 2 * max(R, C) <= 2 T; positions are 1-based

  // extra: packed QKV (23 x [3072][1024] + [3072]), padded patch weight, CLS row, normalisation table, RoPE.
  const size_t qkv_w_bytes = static_cast<size_t>(kQkv) * kVisHidden * 2, qkv_b_bytes = kQkv * 2;
  const size_t patch_bytes = static_cast<size_t>(kVisHidden) * kPatchLd * 2;
  const size_t rope_bytes = static_cast<size_t>(im->max_pos + 1) * 16 * 4;
  auto al = [](size_t v) { return (v + 255) & ~size_t(255); };
  const size_t host_part = al(patch_bytes) + al(kVisHidden * 2) + al(257 * 2) + 2 * al(rope_bytes);
  const size_t extra_bytes = kVisLayers * (al(qkv_w_bytes) + al(qkv_b_bytes)) + host_part;
  TS_ASSIGN_OR_RETURN(im->extra, device.alloc(extra_bytes, backend::MemoryKind::kDevice));
  uint8_t* base = im->extra.as<uint8_t>();
  size_t off = 0;
  backend::Stream& s = *im->stream;
  for (int l = 0; l < kVisLayers; ++l) {
    const weights::VisionLayerTensors& L = im->vt.layers[l];
    im->qkv_w.push_back(reinterpret_cast<uint16_t*>(base + off));
    const size_t wsz = static_cast<size_t>(kVisHidden) * kVisHidden * 2;
    const weights::TensorInfo* ws[3] = {L.q_w, L.k_w, L.v_w};
    const weights::TensorInfo* bs[3] = {L.q_b, L.k_b, L.v_b};
    for (int i = 0; i < 3; ++i)
      TS_RETURN_IF_ERROR(device.copy_device_async(im->extra, off + i * wsz, im->wbuf, ws[i]->offset - im->vt.begin, wsz, s));
    off += al(qkv_w_bytes);
    im->qkv_b.push_back(reinterpret_cast<uint16_t*>(base + off));
    for (int i = 0; i < 3; ++i)
      TS_RETURN_IF_ERROR(device.copy_device_async(im->extra, off + i * kVisHidden * 2, im->wbuf, bs[i]->offset - im->vt.begin,
                                                  kVisHidden * 2, s));
    off += al(qkv_b_bytes);
  }
  // Host-built part, staged through one temporary pinned buffer.
  {
    TS_ASSIGN_OR_RETURN(backend::Buffer stage, device.alloc(host_part, backend::MemoryKind::kHostPinned));
    uint8_t* hp = stage.as<uint8_t>();
    std::memset(hp, 0, host_part);
    size_t ho = 0;
    const uint16_t* pw = weights::host_bf16(file, im->vt.patch_w);
    uint16_t* dpw = reinterpret_cast<uint16_t*>(hp + ho);
    for (int r = 0; r < kVisHidden; ++r) std::memcpy(dpw + static_cast<size_t>(r) * kPatchLd, pw + static_cast<size_t>(r) * kPatchDim, kPatchDim * 2);
    im->patch_w = reinterpret_cast<uint16_t*>(base + off + ho);
    ho += al(patch_bytes);
    const uint16_t* c0 = weights::host_bf16(file, im->vt.cls);
    const uint16_t* c1 = weights::host_bf16(file, im->vt.cls_pos);
    uint16_t* cr = reinterpret_cast<uint16_t*>(hp + ho);
    for (int d = 0; d < kVisHidden; ++d) cr[d] = f32_to_bf16(bf16_to_f32(c0[d]) + bf16_to_f32(c1[d]));
    im->cls_row = reinterpret_cast<uint16_t*>(base + off + ho);
    ho += al(kVisHidden * 2);
    std::memcpy(hp + ho, normalized_bf16_table(), 257 * 2);
    im->norm_table = reinterpret_cast<uint16_t*>(base + off + ho);
    ho += al(257 * 2);
    std::vector<float> cs, sn;
    rope_tables(im->max_pos, &cs, &sn);
    std::memcpy(hp + ho, cs.data(), rope_bytes);
    im->rope_cos = reinterpret_cast<float*>(base + off + ho);
    ho += al(rope_bytes);
    std::memcpy(hp + ho, sn.data(), rope_bytes);
    im->rope_sin = reinterpret_cast<float*>(base + off + ho);
    ho += al(rope_bytes);
    TS_RETURN_IF_ERROR(device.copy_to_device_async(im->extra, off, hp, host_part, s));
    TS_RETURN_IF_ERROR(s.synchronize());
  }

  // Activations: x, a [L][1024]; qkv [L][3072] (also the projector output); h [L][4096] (also the patch
  // matrix and the projector hidden).
  const size_t Lm = 1 + 4 * static_cast<size_t>(T);
  const size_t xb = al(Lm * kVisHidden * 2), qb = al(Lm * kQkv * 2), hb = al(Lm * kVisMlp * 2);
  TS_ASSIGN_OR_RETURN(im->act, device.alloc(2 * xb + qb + hb, backend::MemoryKind::kDevice));
  uint8_t* ab = im->act.as<uint8_t>();
  im->x = reinterpret_cast<uint16_t*>(ab);
  im->a = reinterpret_cast<uint16_t*>(ab + xb);
  im->qkv = reinterpret_cast<uint16_t*>(ab + 2 * xb);
  im->qkv_off = 2 * xb;
  im->h = reinterpret_cast<uint16_t*>(ab + 2 * xb + qb);

  // Per-image input (taps + rgb) and the two long-lived pinned staging buffers.
  const size_t taps = al(static_cast<size_t>(2 * (im->max_pos + 1)) * sizeof(kern::DevTaps));
  const size_t rgb_max = static_cast<size_t>(T) * kCell * kCell * 3;
  TS_ASSIGN_OR_RETURN(im->in_dev, device.alloc(taps + rgb_max, backend::MemoryKind::kDevice));
  TS_ASSIGN_OR_RETURN(im->pin_in, device.alloc(taps + rgb_max, backend::MemoryKind::kHostPinned));
  TS_ASSIGN_OR_RETURN(im->pin_out, device.alloc(static_cast<size_t>(T) * kTextHidden * 2, backend::MemoryKind::kHostPinned));
  return std::unique_ptr<Encoder>(new Encoder(std::move(im), options));
}

Status Encoder::check(const Image& image) const {
  if (!image.valid()) return invalid_argument("vision: empty or inconsistent image (%ux%u, %zu bytes)", image.width, image.height, image.rgb.size());
  const int tokens = image_tokens(image);
  if (tokens > opt_.max_image_tokens)
    return resource_exhausted("vision: a %ux%u image is %d image tokens, above the limit of %d", image.width, image.height, tokens,
                              opt_.max_image_tokens);
  return Status::ok();
}

Status Encoder::run(const Image& image, int layers, bool project, EncodeTiming* timing) {
  TS_RETURN_IF_ERROR(check(image));
  Impl& m = *impl_;
  backend::Stream& s = *m.stream;
  Timer wall;
  const Grid g = image_grid(image.width, image.height);
  const int L = g.seq(), P = g.patches(), T = g.tokens();
  const int Hp = g.patch_rows(), Wp = g.patch_cols();

  // Input: taps_y [Hp], taps_x [Wp], then rgb.
  const std::vector<AxisTaps> ay = position_axis(Hp), ax = position_axis(Wp);
  const size_t taps_bytes = ((static_cast<size_t>(Hp + Wp) * sizeof(kern::DevTaps)) + 255) & ~size_t(255);
  uint8_t* pin = m.pin_in.as<uint8_t>();
  kern::DevTaps* dt = reinterpret_cast<kern::DevTaps*>(pin);
  for (int i = 0; i < Hp; ++i) dt[i] = kern::DevTaps{ay[i].t0, ay[i].t1, ay[i].w0, ay[i].w1};
  for (int i = 0; i < Wp; ++i) dt[Hp + i] = kern::DevTaps{ax[i].t0, ax[i].t1, ax[i].w0, ax[i].w1};
  std::memcpy(pin + taps_bytes, image.rgb.data(), image.rgb.size());
  TS_RETURN_IF_ERROR(m.ev[0]->record(s));
  TS_RETURN_IF_ERROR(m.dev->copy_to_device_async(m.in_dev, 0, pin, taps_bytes + image.rgb.size(), s));
  TS_RETURN_IF_ERROR(m.ev[1]->record(s));
  const kern::DevTaps* d_ty = m.in_dev.as<kern::DevTaps>();
  const kern::DevTaps* d_tx = d_ty + Hp;
  const uint8_t* d_rgb = m.in_dev.as<uint8_t>() + taps_bytes;

  // Embeddings.
  TS_RETURN_IF_ERROR(kern::build_patches(s, d_rgb, static_cast<int>(image.width), static_cast<int>(image.height), g.rows, g.cols,
                                         m.norm_table, m.h, kPatchLd));
  kern::GemmArgs ga;
  ga.x = m.h;
  ga.ldx = kPatchLd;
  ga.m = P;
  ga.w = m.patch_w;
  ga.n = kVisHidden;
  ga.k = kPatchLd;
  ga.y = m.x + kVisHidden;
  ga.ldy = kVisHidden;
  ga.epi = kern::Epi::kNone;
  TS_RETURN_IF_ERROR(kern::gemm_bf16(s, ga));
  TS_RETURN_IF_ERROR(kern::add_position(s, m.x, g.rows, g.cols, d_ty, d_tx, m.t(m.vt.pos_table), m.cls_row));
  TS_RETURN_IF_ERROR(kern::layer_norm(s, m.x, L, m.t(m.vt.ln_pre_w), m.t(m.vt.ln_pre_b), m.x));

  auto gemm = [&](const uint16_t* x, int ldx, int rows, const uint16_t* w, int n, int k, const uint16_t* bias,
                  const uint16_t* gamma, uint16_t* y, int ldy, kern::Epi epi) {
    kern::GemmArgs a;
    a.x = x;
    a.ldx = ldx;
    a.m = rows;
    a.w = w;
    a.n = n;
    a.k = k;
    a.bias = bias;
    a.gamma = gamma;
    a.y = y;
    a.ldy = ldy;
    a.epi = epi;
    return kern::gemm_bf16(s, a);
  };
  for (int l = 0; l < layers; ++l) {
    const weights::VisionLayerTensors& T_ = m.vt.layers[l];
    TS_RETURN_IF_ERROR(kern::layer_norm(s, m.x, L, m.t(T_.ln1_w), m.t(T_.ln1_b), m.a));
    TS_RETURN_IF_ERROR(gemm(m.a, kVisHidden, L, m.qkv_w[l], kQkv, kVisHidden, m.qkv_b[l], nullptr, m.qkv, kQkv, kern::Epi::kBias));
    TS_RETURN_IF_ERROR(kern::rope(s, m.qkv, L, g.cols, m.rope_cos, m.rope_sin));
    TS_RETURN_IF_ERROR(kern::attention(s, m.qkv, L, m.a));
    TS_RETURN_IF_ERROR(gemm(m.a, kVisHidden, L, m.t(T_.o_w), kVisHidden, kVisHidden, m.t(T_.o_b), m.t(T_.ls1), m.x, kVisHidden,
                            kern::Epi::kBiasScaleResidual));
    TS_RETURN_IF_ERROR(kern::layer_norm(s, m.x, L, m.t(T_.ln2_w), m.t(T_.ln2_b), m.a));
    TS_RETURN_IF_ERROR(gemm(m.a, kVisHidden, L, m.t(T_.fc1_w), kVisMlp, kVisHidden, m.t(T_.fc1_b), nullptr, m.h, kVisMlp,
                            kern::Epi::kBiasGelu));
    TS_RETURN_IF_ERROR(gemm(m.h, kVisMlp, L, m.t(T_.fc2_w), kVisHidden, kVisMlp, m.t(T_.fc2_b), m.t(T_.ls2), m.x, kVisHidden,
                            kern::Epi::kBiasScaleResidual));
  }
  TS_RETURN_IF_ERROR(m.ev[2]->record(s));
  if (project) {
    // Drop CLS; 4 consecutive rows = one 4096-vector.
    TS_RETURN_IF_ERROR(gemm(m.x + kVisHidden, kProjIn, T, m.t(m.vt.proj_in), kProjIn, kProjIn, nullptr, nullptr, m.h, kProjIn,
                            kern::Epi::kGelu));
    TS_RETURN_IF_ERROR(gemm(m.h, kProjIn, T, m.t(m.vt.proj_out), kTextHidden, kProjIn, nullptr, nullptr, m.qkv, kTextHidden,
                            kern::Epi::kNone));
  }
  TS_RETURN_IF_ERROR(m.ev[3]->record(s));
  TS_RETURN_IF_ERROR(s.synchronize());
  if (timing) {
    *timing = EncodeTiming();
    TS_ASSIGN_OR_RETURN(float up, m.ev[1]->elapsed_ms_since(*m.ev[0]));
    TS_ASSIGN_OR_RETURN(float tw, m.ev[2]->elapsed_ms_since(*m.ev[1]));
    TS_ASSIGN_OR_RETURN(float pj, m.ev[3]->elapsed_ms_since(*m.ev[2]));
    timing->upload_ms = up;
    timing->tower_ms = tw;
    timing->projector_ms = pj;
    timing->total_ms = wall.elapsed_s() * 1e3;
  }
  return Status::ok();
}

Status Encoder::encode(const Image& image, std::vector<uint16_t>* rows, EncodeTiming* timing) {
  Timer wall;
  EncodeTiming tm;
  TS_RETURN_IF_ERROR(run(image, kVisLayers, true, &tm));
  const size_t n = static_cast<size_t>(image_tokens(image)) * kTextHidden;
  Timer dl;
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_host_async(impl_->pin_out.data(), impl_->act, impl_->qkv_off, n * 2, *impl_->stream));
  TS_RETURN_IF_ERROR(impl_->stream->synchronize());
  const uint16_t* src = impl_->pin_out.as<uint16_t>();
  rows->insert(rows->end(), src, src + n);
  tm.download_ms = dl.elapsed_s() * 1e3;
  tm.total_ms = wall.elapsed_s() * 1e3;
  if (timing) *timing = tm;
  return Status::ok();
}

Status Encoder::encode_debug(const Image& image, int layers, std::vector<uint16_t>* vision_out, std::vector<uint16_t>* rows) {
  if (layers < 0 || layers > kVisLayers) return invalid_argument("encode_debug: layers must be 0..23");
  TS_RETURN_IF_ERROR(run(image, layers, rows != nullptr && layers == kVisLayers, nullptr));
  const Grid g = image_grid(image.width, image.height);
  if (vision_out) {
    vision_out->resize(static_cast<size_t>(g.seq()) * kVisHidden);
    TS_RETURN_IF_ERROR(impl_->dev->copy_to_host(vision_out->data(), impl_->act, 0, vision_out->size() * 2));
  }
  if (rows && layers == kVisLayers) {
    rows->resize(static_cast<size_t>(g.tokens()) * kTextHidden);
    TS_RETURN_IF_ERROR(impl_->dev->copy_to_host(rows->data(), impl_->act, impl_->qkv_off, rows->size() * 2));
  }
  return Status::ok();
}

Status check_placeholder_runs(const std::vector<int32_t>& prompt, const std::vector<int>& image_tokens) {
  std::vector<int> runs;
  int64_t total = 0;
  for (size_t i = 0; i < prompt.size(); ++i) {
    if (prompt[i] != kImageTokenId) continue;
    if (i == 0 || prompt[i - 1] != kImageTokenId) runs.push_back(0);
    ++runs.back();
    ++total;
  }
  int64_t want = 0;
  for (int t : image_tokens) want += t;
  if (total != want)
    return invalid_argument("vision: the prompt has %lld image placeholders, the %zu images need %lld", static_cast<long long>(total),
                            image_tokens.size(), static_cast<long long>(want));
  if (runs.size() == image_tokens.size()) {
    for (size_t k = 0; k < runs.size(); ++k)
      if (runs[k] != image_tokens[k])
        return invalid_argument("vision: placeholder run %zu has %d ids, image %zu needs %d", k, runs[k], k, image_tokens[k]);
  }
  return Status::ok();
}

Status image_features_for_prompt(Encoder& encoder, const std::vector<int32_t>& prompt, const std::vector<Image>& images,
                                 std::vector<uint16_t>* rows, std::vector<EncodeTiming>* timings) {
  std::vector<int> tokens;
  for (const Image& im : images) {
    TS_RETURN_IF_ERROR(encoder.check(im));
    tokens.push_back(Encoder::image_tokens(im));
  }
  TS_RETURN_IF_ERROR(check_placeholder_runs(prompt, tokens));
  rows->clear();
  if (timings) timings->clear();
  for (const Image& im : images) {
    EncodeTiming t;
    TS_RETURN_IF_ERROR(encoder.encode(im, rows, &t));
    if (timings) timings->push_back(t);
  }
  return Status::ok();
}

}  // namespace vision
}  // namespace ts
