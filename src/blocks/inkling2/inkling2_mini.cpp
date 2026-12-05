// The Inkling 2 Mini forward pass (model/model.h).
#include "blocks/inkling2/inkling2_mini.h"

#include <algorithm>
#include <cstring>

#include "core/env.h"
#include "core/timer.h"
#include "kernels/attn/attn.h"
#include "kernels/misc/misc.h"
#include "kernels/moe/moe.h"
#include "kernels/sampling/sampling.h"
#include "blocks/inkling2/proj.h"

namespace ts {
namespace model {

namespace misc = kernels::misc;
namespace attn = kernels::attn;
namespace moe = kernels::moe;
namespace sampling = kernels::sampling;

namespace {

size_t align256(size_t n) { return (n + 255) & ~size_t{255}; }
int pow2_at_least(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}
int div_up_i(int a, int b) { return (a + b - 1) / b; }
constexpr size_t kTraceMax = 2048;  // stamps per traced step

}  // namespace

Inkling2MiniModel::~Inkling2MiniModel() {
  if (stream_) (void)stream_->synchronize();
  graphs_.clear();
  clear_packed_qkv();
}

Status Inkling2MiniModel::pack_qkv() {
  using kernels::dense::WeightType;
  const uint8_t* base = static_cast<const uint8_t*>(dm_.buffer.data());
  for (int l = 0; l < kLayers; ++l) {
    const bool global = layer_is_global(l);
    const AttnWeights& a = dm_.weights.layers[l].attn;
    const DenseWeights* parts[3] = {&a.wq_side, &a.wk_side, &a.wv_side};
    const WeightType t = a.wq_side.type;
    const int kv_rows = global ? kWkSideRowsGlobal : kKvDim;
    const int rows = global ? kPackedQkvRowsGlobal : kPackedQkvRows;
    bool ok = a.wq_side.n == kWqSideRows && a.wk_side.n == kv_rows && a.wv_side.n == kv_rows;
    for (const DenseWeights* p : parts) ok = ok && p->type == t && p->k == kHidden && p->group == a.wq_side.group;
    if (!ok || t == WeightType::kF32) continue;  // unexpected shapes: keep the three launches
    if (t == WeightType::kNvfp4) {
      const size_t code_row = kHidden / 2;
      const size_t scale_row = kHidden / 16;
      const size_t data_bytes = align256(static_cast<size_t>(rows) * code_row);
      const size_t scale_bytes = static_cast<size_t>(rows) * scale_row;
      TS_ASSIGN_OR_RETURN(void* p, alloc(data_bytes + align256(scale_bytes), true));
      backend::Buffer& dst = allocs_.back();
      const int row0[3] = {kProjQ, kProjK, kProjV};
      for (int i = 0; i < 3; ++i) {
        const DenseWeights& w = *parts[i];
        TS_RETURN_IF_ERROR(dev_.copy_device_async(dst, static_cast<size_t>(row0[i]) * code_row, dm_.buffer,
                                                  static_cast<const uint8_t*>(w.data) - base,
                                                  static_cast<size_t>(w.n) * code_row, *stream_));
        TS_RETURN_IF_ERROR(dev_.copy_device_async(dst, data_bytes + static_cast<size_t>(row0[i]) * scale_row,
                                                  dm_.buffer, w.nvfp4_scales - base,
                                                  static_cast<size_t>(w.n) * scale_row, *stream_));
      }
      DenseWeights packed = a.wq_side;
      packed.n = rows;
      packed.data = p;
      packed.nvfp4_scales = static_cast<const uint8_t*>(p) + data_bytes;
      packed.nvfp4_num_segments = 3;
      packed.nvfp4_seg_end[0] = kProjK;
      packed.nvfp4_seg_end[1] = kProjV;
      packed.nvfp4_seg_end[2] = rows;
      packed.nvfp4_seg_scale[0] = a.wq_side.nvfp4_gscale;
      packed.nvfp4_seg_scale[1] = a.wk_side.nvfp4_gscale;
      packed.nvfp4_seg_scale[2] = a.wv_side.nvfp4_gscale;
      register_packed_qkv(&a, packed);
      continue;
    }
    const size_t esize = t == WeightType::kQ8 ? 1 : 2;
    const size_t row_bytes = kHidden * esize;
    const int groups = kernels::dense::groups_per_row(kHidden, a.wq_side.group);
    const size_t data_bytes = align256(static_cast<size_t>(rows) * row_bytes);
    const size_t scale_bytes = t == WeightType::kQ8 ? static_cast<size_t>(rows) * groups * 4 : 0;
    TS_ASSIGN_OR_RETURN(void* p, alloc(data_bytes + align256(scale_bytes), true));
    backend::Buffer& dst = allocs_.back();
    const int row0[3] = {kProjQ, kProjK, kProjV};
    for (int i = 0; i < 3; ++i) {
      const DenseWeights& w = *parts[i];
      TS_RETURN_IF_ERROR(dev_.copy_device_async(dst, static_cast<size_t>(row0[i]) * row_bytes, dm_.buffer,
                                                static_cast<const uint8_t*>(w.data) - base, static_cast<size_t>(w.n) * row_bytes,
                                                *stream_));
      if (scale_bytes)
        TS_RETURN_IF_ERROR(dev_.copy_device_async(dst, data_bytes + static_cast<size_t>(row0[i]) * groups * 4, dm_.buffer,
                                                  reinterpret_cast<const uint8_t*>(w.scales) - base,
                                                  static_cast<size_t>(w.n) * groups * 4, *stream_));
    }
    DenseWeights packed = a.wq_side;
    packed.n = rows;
    packed.data = p;
    packed.scales = scale_bytes ? reinterpret_cast<const float*>(static_cast<uint8_t*>(p) + data_bytes) : nullptr;
    register_packed_qkv(&a, packed);
  }
  return stream_->synchronize();
}

Status Inkling2MiniModel::set_decode_fusion(unsigned bits) {
  TS_RETURN_IF_ERROR(stream_->synchronize());
  graphs_.clear();
  opt_.decode_fusion = bits;
  return Status::ok();
}

Result<void*> Inkling2MiniModel::alloc(size_t bytes, bool zero) {
  bytes = align256(bytes == 0 ? 256 : bytes);
  TS_ASSIGN_OR_RETURN(backend::Buffer b, dev_.alloc(bytes));
  if (zero) TS_RETURN_IF_ERROR(dev_.fill_bytes_async(b, 0, 0, bytes, *stream_));
  void* p = b.data();
  allocs_.push_back(std::move(b));
  return p;
}

Result<std::unique_ptr<Inkling2MiniModel>> Inkling2MiniModel::create(backend::Device& device, const weights::WeightFile& file,
                                             const Inkling2MiniOptions& options) {
  if (options.max_seqs < 1 || options.max_batch < 1 || options.max_batch > 16 || options.max_context < 16 ||
      options.prefill_chunk < 1)
    return invalid_argument("model: bad options (max_seqs %d, max_batch %d (<= 16), max_context %d, chunk %d)",
                            options.max_seqs, options.max_batch, options.max_context, options.prefill_chunk);
  std::unique_ptr<Inkling2MiniModel> m(new Inkling2MiniModel(device, options));
  TS_RETURN_IF_ERROR(m->init(file));
  return m;
}

Result<std::unique_ptr<Inkling2MiniModel>> Inkling2MiniModel::create(backend::Device& device, weights::DeviceModel&& dm,
                                             const Inkling2MiniOptions& options) {
  if (options.max_seqs < 1 || options.max_batch < 1 || options.max_batch > 16 || options.max_context < 16 ||
      options.prefill_chunk < 1)
    return invalid_argument("model: bad options (max_seqs %d, max_batch %d (<= 16), max_context %d, chunk %d)",
                            options.max_seqs, options.max_batch, options.max_context, options.prefill_chunk);
  std::unique_ptr<Inkling2MiniModel> m(new Inkling2MiniModel(device, options));
  TS_RETURN_IF_ERROR(m->init_loaded(std::move(dm)));
  return m;
}

Status Inkling2MiniModel::init_batch_arrays(BatchArrays* a, int rows, int tokens) {
  a->rows_cap = rows;
  a->tokens_cap = tokens;
  // layout (int32 units): row_seq, row_npast, row_ntok, row_logit [rows]; row_tok0 [rows + 1];
  // tok_row, tok_pos, input_ids, image_row [tokens]
  const size_t r = align256((rows + 1) * 4), t = align256(static_cast<size_t>(tokens) * 4);
  const size_t bytes = 5 * r + 4 * t;
  TS_ASSIGN_OR_RETURN(a->dev, dev_.alloc(bytes));
  TS_ASSIGN_OR_RETURN(a->host, dev_.alloc(bytes, backend::MemoryKind::kHostPinned));
  std::memset(a->host.data(), 0, bytes);
  TS_RETURN_IF_ERROR(dev_.copy_to_device(a->dev, 0, a->host.data(), bytes));
  auto at = [](void* base, size_t off) { return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(base) + off); };
  size_t off[9];
  for (int i = 0; i < 5; ++i) off[i] = i * r;
  for (int i = 0; i < 4; ++i) off[5 + i] = 5 * r + i * t;
  uint8_t* d = static_cast<uint8_t*>(a->dev.data());
  a->batch.row_seq = at(d, off[0]);
  a->batch.row_npast = at(d, off[1]);
  a->batch.row_ntok = at(d, off[2]);
  a->batch.row_logit = at(d, off[3]);
  a->batch.row_tok0 = at(d, off[4]);
  a->batch.tok_row = at(d, off[5]);
  a->batch.tok_pos = at(d, off[6]);
  a->batch.input_ids = at(d, off[7]);
  a->batch.image_row = nullptr;  // set per step when images are present
  a->d_image_row = at(d, off[8]);
  void* h = a->host.data();
  a->h_row_seq = at(h, off[0]);
  a->h_row_npast = at(h, off[1]);
  a->h_row_ntok = at(h, off[2]);
  a->h_row_logit = at(h, off[3]);
  a->h_row_tok0 = at(h, off[4]);
  a->h_tok_row = at(h, off[5]);
  a->h_tok_pos = at(h, off[6]);
  a->h_input_ids = at(h, off[7]);
  a->h_image_row = at(h, off[8]);
  return Status::ok();
}

Status Inkling2MiniModel::upload_batch(BatchArrays* a, int rows, int tokens) {
  (void)rows;
  (void)tokens;
  // The whole staging block (a few KB to 64 KB): simplest and the caller has synchronized.
  return dev_.copy_to_device_async(a->dev, 0, a->host.data(), a->host.size(), *stream_);
}

Status Inkling2MiniModel::init(const weights::WeightFile& file) {
  TS_ASSIGN_OR_RETURN(weights::DeviceModel dm, weights::upload_model(dev_, file));
  return init_loaded(std::move(dm));
}

Status Inkling2MiniModel::init_loaded(weights::DeviceModel&& dm) {
  TS_ASSIGN_OR_RETURN(stream_, dev_.create_stream());
  recycle_every_ = static_cast<uint64_t>(std::max<int64_t>(0, env_int("TWOSTROKE_STREAM_RECYCLE", 32768)));
  dm_ = std::move(dm);
  const int S = opt_.max_seqs, B = opt_.max_batch;
  const int cap = std::max(opt_.prefill_chunk, B);

  // ---- step buffers ----
  StepBuffers& b = buf_;
  b.capacity_tokens = cap;
  b.capacity_rows = B;
  const size_t tc = static_cast<size_t>(cap);
  for (int r = 1; r < kNumRoles; ++r) {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kHidden * 2));
    b.role[r] = static_cast<uint16_t*>(p);
  }
  for (int r = 0; r < 3; ++r) {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kHidden * 2));
    b.u[r] = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(3 * tc * kHidden * 4));
    b.depth = static_cast<float*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(4 * tc * kHidden * 4));
    b.msg = static_cast<float*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * 4 * kGateRank * 4));
    b.gate_z = static_cast<float*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(3 * tc * kHidden * 4));
    b.gated = static_cast<float*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kProjLd * 2));
    b.proj = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kv_token_bytes(opt_.kv_dtype)));
    b.kv_new = p;
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kQDim * 2));
    b.attn_out = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kHidden * 2));
    b.attn_conv_in = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kHidden * 4));
    b.h = static_cast<float*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kHidden * 2));
    b.moe_x = static_cast<uint16_t*>(p);
  }
  {
    MoeDispatch& d = b.dispatch;
    moe_tiles16_ = moe_max_tiles(cap, kMoeDecodeTile);
    moe_tiles64_ = moe_max_tiles(cap, kMoePrefillTile);
    const int tiles = std::max(moe_tiles16_, moe_tiles64_);
    TS_ASSIGN_OR_RETURN(void* p0, alloc(tc * kTopK * 4));
    d.topk_expert = static_cast<int32_t*>(p0);
    TS_ASSIGN_OR_RETURN(void* p1, alloc(tc * kTopK * 4));
    d.topk_weight = static_cast<float*>(p1);
    TS_ASSIGN_OR_RETURN(void* p2, alloc(kExperts * 4));
    d.expert_count = static_cast<int32_t*>(p2);
    TS_ASSIGN_OR_RETURN(void* p3, alloc((kExperts + 1) * 4));
    d.expert_offset = static_cast<int32_t*>(p3);
    TS_ASSIGN_OR_RETURN(void* p4, alloc(tc * kTopK * 4));
    d.sorted_pair = static_cast<int32_t*>(p4);
    TS_ASSIGN_OR_RETURN(void* p5, alloc(4));
    d.num_tiles = static_cast<int32_t*>(p5);
    TS_ASSIGN_OR_RETURN(void* p6, alloc(static_cast<size_t>(tiles) * 4));
    d.tile_expert = static_cast<int32_t*>(p6);
    TS_ASSIGN_OR_RETURN(void* p7, alloc(static_cast<size_t>(tiles) * 4));
    d.tile_begin = static_cast<int32_t*>(p7);
    TS_ASSIGN_OR_RETURN(void* p8, alloc(static_cast<size_t>(tiles) * 4));
    d.tile_len = static_cast<int32_t*>(p8);
    TS_ASSIGN_OR_RETURN(void* p9, alloc(4));
    d.ticket = static_cast<int32_t*>(p9);
    d.tile_tokens = kMoeDecodeTile;
    d.max_tiles = moe_tiles16_;
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kTopK * kInter * 2));
    b.act = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(tc * kTopK * kHidden * 2));
    b.expert_out = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(B) * kHidden * 2));
    b.final_y = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(B) * kLogitsLd * 4));
    b.logits = static_cast<float*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(B) * kLogitsLd * 2));
    b.head_raw = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(step_sync_words(cap) * 4));
    b.sync = static_cast<uint32_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(kFuseSyncWords * 4, true));
    fuse_sync_ = static_cast<uint32_t*>(p);
  }
  {
    const int attn_rows = std::max(B, std::min(cap, 32));
    size_t ws = attn::attention_workspace_bytes(attn_rows, attn_rows, opt_.max_context);
    ws = std::max(ws, moe::visit_workspace_bytes(cap));
    ws = std::max(ws, misc::attn_input_workspace_bytes(cap));
    ws = std::max(ws, misc::mlp_input_workspace_bytes(cap));
    ws = std::max(ws, sampling::sample_workspace_bytes(B));
    ws = std::max(ws, project_workspace_bytes(cap));
    TS_ASSIGN_OR_RETURN(void* p, alloc(ws));
    b.ws.ptr = p;
    b.ws.bytes = align256(ws);
  }

  // ---- per-sequence state ----
  seqs_.assign(S, SeqState{});
  const int gblocks = div_up_i(opt_.max_context, kKvBlockTokens);
  {
    const size_t lt = static_cast<size_t>(S) * kNumLocalSlots * kLocalRingBlocks * 4;
    const size_t gt = static_cast<size_t>(S) * kNumGlobalSlots * gblocks * 4;
    TS_ASSIGN_OR_RETURN(void* pl, alloc(lt, false));
    TS_ASSIGN_OR_RETURN(void* pg, alloc(gt, false));
    TS_RETURN_IF_ERROR(dev_.fill_bytes_async(allocs_[allocs_.size() - 2], 0, 0xff, allocs_[allocs_.size() - 2].size(), *stream_));
    TS_RETURN_IF_ERROR(dev_.fill_bytes_async(allocs_.back(), 0, 0xff, allocs_.back().size(), *stream_));
    local_table_ = static_cast<int32_t*>(pl);
    global_table_ = static_cast<int32_t*>(pg);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(S) * kSlots * kConvFrames * kConvWidth * 2));
    conv_.data = static_cast<uint16_t*>(p);
    conv_.max_seqs = S;
  }
  {
    TS_ASSIGN_OR_RETURN(void* pc, alloc(static_cast<size_t>(S) * 4));
    // One buffer: the last sampled ids, then the error words (last_tokens reads both with one copy).
    TS_ASSIGN_OR_RETURN(void* pe, alloc(static_cast<size_t>(S) * 8));
    d_cap_ = static_cast<int32_t*>(pc);
    last_tok_ = static_cast<int32_t*>(pe);
    d_error_ = static_cast<uint32_t*>(pe) + S;
    TS_ASSIGN_OR_RETURN(h_last_, dev_.alloc(align256(static_cast<size_t>(S) * 8), backend::MemoryKind::kHostPinned));
    seqtab_.cap = d_cap_;
    seqtab_.error = d_error_;
    seqtab_.max_seqs = S;
  }
  // sampler state
  {
    TS_ASSIGN_OR_RETURN(void* p0, alloc(static_cast<size_t>(S) * kLogitsLd * 2));
    counts_ = static_cast<uint16_t*>(p0);
    TS_ASSIGN_OR_RETURN(void* p1, alloc(static_cast<size_t>(S) * sampling::kMaskWords * 4));
    seen_ = static_cast<uint32_t*>(p1);
    TS_ASSIGN_OR_RETURN(void* p2, alloc(static_cast<size_t>(S) * 8));
    rng_step_ = static_cast<uint64_t*>(p2);
    TS_ASSIGN_OR_RETURN(void* p3, alloc(static_cast<size_t>(B) * sampling::kMaxLogitBias * 4));
    bias_ids_ = static_cast<int32_t*>(p3);
    TS_ASSIGN_OR_RETURN(void* p4, alloc(static_cast<size_t>(B) * sampling::kMaxLogitBias * 4));
    bias_values_ = static_cast<float*>(p4);
    TS_ASSIGN_OR_RETURN(void* p5, alloc(static_cast<size_t>(B) * sizeof(SampleParams)));
    d_params_ = static_cast<SampleParams*>(p5);
    TS_ASSIGN_OR_RETURN(void* p6, alloc(sizeof(SampleParams)));
    d_params_pf_ = static_cast<SampleParams*>(p6);
    const size_t mask_bytes = static_cast<size_t>(B) * sampling::kMaskWords * 4;
    TS_ASSIGN_OR_RETURN(void* pm, alloc(mask_bytes));
    allow_mask_ = static_cast<uint32_t*>(pm);
    TS_ASSIGN_OR_RETURN(h_mask_, dev_.alloc(align256(mask_bytes), backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(h_params_, dev_.alloc(align256(static_cast<size_t>(B) * sizeof(SampleParams)),
                                              backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(void* p7, alloc(static_cast<size_t>(B) * 4));
    out_token_ = static_cast<int32_t*>(p7);
    TS_ASSIGN_OR_RETURN(void* p9, alloc(static_cast<size_t>(S) * opt_.max_context * 4));
    tok_log_ = static_cast<int32_t*>(p9);
    TS_ASSIGN_OR_RETURN(void* p10, alloc(static_cast<size_t>(S) * 4));
    tok_count_ = static_cast<int32_t*>(p10);
    TS_ASSIGN_OR_RETURN(void* p11, alloc(static_cast<size_t>(opt_.max_context) * 4));
    prompt_dev_ = static_cast<int32_t*>(p11);
  }
  TS_RETURN_IF_ERROR(init_batch_arrays(&pf_, 1, cap));
  TS_RETURN_IF_ERROR(init_batch_arrays(&dec_, B, B));
  TS_RETURN_IF_ERROR(init_batch_arrays(&head_, B, B));
  TS_RETURN_IF_ERROR(stream_->synchronize());

  // ---- KV pool: what is left, minus a margin ----
  size_t free_b = 0, total_b = 0;
  TS_RETURN_IF_ERROR(dev_.memory_usage(&free_b, &total_b));
  const size_t block = kv_block_bytes(opt_.kv_dtype);
  size_t want = 0;
  if (opt_.kv_gb > 0) {
    want = static_cast<size_t>(opt_.kv_gb * 1e9);
  } else {
    const size_t margin = static_cast<size_t>(2) << 30;
    want = free_b > margin ? free_b - margin : 0;
    want = std::min(want, static_cast<size_t>(8) << 30);
  }
  num_blocks_ = static_cast<int>(want / block);
  if (num_blocks_ < kNumLocalSlots + kNumGlobalSlots)
    return resource_exhausted("model: no room for a KV pool (%.2f GB free)", static_cast<double>(free_b) / 1e9);
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(num_blocks_) * block, false));
    kv_.pool = p;
  }
  kv_.dtype = opt_.kv_dtype;
  kv_.num_blocks = num_blocks_;
  kv_.max_seqs = S;
  kv_.global_blocks = gblocks;
  kv_.local_table = local_table_;
  kv_.global_table = global_table_;
  free_blocks_.clear();
  for (int i = num_blocks_ - 1; i >= 0; --i) free_blocks_.push_back(i);
  set_prefill_gemm(opt_.gemm_prefill);
  if (opt_.packed_qkv) TS_RETURN_IF_ERROR(pack_qkv());
  return stream_->synchronize();
}

Status Inkling2MiniModel::read_device(const void* src, void* dst, size_t bytes) {
  TS_RETURN_IF_ERROR(stream_->synchronize());
  for (backend::Buffer& b : allocs_) {
    const uint8_t* base = static_cast<const uint8_t*>(b.data());
    if (src >= base && static_cast<const uint8_t*>(src) + bytes <= base + b.size())
      return dev_.copy_to_host(dst, b, static_cast<const uint8_t*>(src) - base, bytes);
  }
  return invalid_argument("model::read_device: pointer is not inside a model allocation");
}

// ---- sequences ----------------------------------------------------------------------------------------

Result<int> Inkling2MiniModel::add_sequence(int cap) {
  if (cap < 1 || cap > opt_.max_context) return invalid_argument("model: cap %d not in 1..%d", cap, opt_.max_context);
  int seq = -1;
  for (int s = 0; s < opt_.max_seqs; ++s)
    if (!seqs_[s].used) {
      seq = s;
      break;
    }
  if (seq < 0) return resource_exhausted("model: all %d sequence slots are in use", opt_.max_seqs);
  const int nb = div_up_i(cap, kKvBlockTokens);
  const int nloc = std::min(nb, kLocalRingBlocks);
  const size_t need = static_cast<size_t>(nloc) * kNumLocalSlots + static_cast<size_t>(nb) * kNumGlobalSlots;
  if (need > free_blocks_.size())
    return resource_exhausted("model: cap %d needs %zu KV blocks, %zu free", cap, need, free_blocks_.size());
  SeqState& st = seqs_[seq];
  st = SeqState{};
  st.used = true;
  st.cap = cap;
  st.params.temperature = 0.0f;
  st.params.top_p = 1.0f;
  st.params.repetition_penalty = 1.0f;
  std::vector<int32_t> lt(static_cast<size_t>(kNumLocalSlots) * kLocalRingBlocks, -1);
  std::vector<int32_t> gt(static_cast<size_t>(kNumGlobalSlots) * kv_.global_blocks, -1);
  auto take = [&]() {
    const int32_t b = free_blocks_.back();
    free_blocks_.pop_back();
    st.blocks.push_back(b);
    return b;
  };
  for (int li = 0; li < kNumLocalSlots; ++li)
    for (int j = 0; j < nloc; ++j) lt[static_cast<size_t>(li) * kLocalRingBlocks + j] = take();
  for (int gi = 0; gi < kNumGlobalSlots; ++gi)
    for (int j = 0; j < nb; ++j) gt[static_cast<size_t>(gi) * kv_.global_blocks + j] = take();
  TS_RETURN_IF_ERROR(stream_->synchronize());
  // tables (the buffers are the allocations made in init; find them by pointer)
  auto find = [&](const void* p, size_t* off) -> backend::Buffer* {
    for (backend::Buffer& b : allocs_) {
      const uint8_t* base = static_cast<const uint8_t*>(b.data());
      if (p >= base && p < base + b.size()) {
        *off = static_cast<const uint8_t*>(p) - base;
        return &b;
      }
    }
    return nullptr;
  };
  size_t off = 0;
  backend::Buffer* bl = find(local_table_ + static_cast<size_t>(seq) * kNumLocalSlots * kLocalRingBlocks, &off);
  TS_RETURN_IF_ERROR(dev_.copy_to_device(*bl, off, lt.data(), lt.size() * 4));
  backend::Buffer* bg = find(global_table_ + static_cast<size_t>(seq) * kNumGlobalSlots * kv_.global_blocks, &off);
  TS_RETURN_IF_ERROR(dev_.copy_to_device(*bg, off, gt.data(), gt.size() * 4));
  backend::Buffer* bc = find(d_cap_ + seq, &off);
  const int32_t c32 = cap;
  TS_RETURN_IF_ERROR(dev_.copy_to_device(*bc, off, &c32, 4));
  backend::Buffer* bt = find(tok_count_ + seq, &off);
  const int32_t zero = 0;
  TS_RETURN_IF_ERROR(dev_.copy_to_device(*bt, off, &zero, 4));
  TS_RETURN_IF_ERROR(misc::reset_sequence(*stream_, conv_, seqtab_, seq));
  TS_RETURN_IF_ERROR(sampling::seed_history(*stream_, prompt_dev_, 0, seq, counts_, seen_, rng_step_));
  TS_RETURN_IF_ERROR(stream_->synchronize());
  return seq;
}

Status Inkling2MiniModel::remove_sequence(int seq) {
  if (seq < 0 || seq >= opt_.max_seqs || !seqs_[seq].used) return invalid_argument("model: sequence %d is not in use", seq);
  TS_RETURN_IF_ERROR(stream_->synchronize());
  SeqState& st = seqs_[seq];
  for (int32_t b : st.blocks) free_blocks_.push_back(b);
  st = SeqState{};
  if (std::find(dec_seqs_.begin(), dec_seqs_.end(), seq) != dec_seqs_.end())
    dec_seqs_.clear();  // the decode batch must be set again
  return Status::ok();
}

Status Inkling2MiniModel::set_sample_params(int seq, const SampleParams& p) {
  if (seq < 0 || seq >= opt_.max_seqs || !seqs_[seq].used) return invalid_argument("model: sequence %d is not in use", seq);
  seqs_[seq].params = p;
  return Status::ok();
}

Status Inkling2MiniModel::set_allow_masks(const std::vector<const uint32_t*>& masks) {
  if (static_cast<int>(masks.size()) > opt_.max_batch)
    return invalid_argument("model: %zu mask rows (max %d)", masks.size(), opt_.max_batch);
  bool any = false;
  for (const uint32_t* m : masks) any = any || m != nullptr;
  if (!any) return Status::ok();
  TS_RETURN_IF_ERROR(stream_->synchronize());  // the pinned rows may still be in flight
  const size_t row_bytes = static_cast<size_t>(sampling::kMaskWords) * 4;
  backend::Buffer* dst = nullptr;
  for (backend::Buffer& b : allocs_)
    if (b.data() == allow_mask_) dst = &b;
  if (!dst) return internal_error("model: mask buffer not found");
  uint8_t* h = static_cast<uint8_t*>(h_mask_.data());
  for (size_t r = 0; r < masks.size(); ++r) {
    if (!masks[r]) continue;
    std::memcpy(h + r * row_bytes, masks[r], row_bytes);
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(*dst, r * row_bytes, h + r * row_bytes, row_bytes, *stream_));
  }
  return Status::ok();
}

Result<uint32_t> Inkling2MiniModel::error_bits(int seq) {
  if (seq < 0 || seq >= opt_.max_seqs) return invalid_argument("model: error_bits of sequence %d", seq);
  uint32_t e = 0;
  TS_RETURN_IF_ERROR(read_device(d_error_ + seq, &e, 4));
  return e;
}

Result<std::vector<int32_t>> Inkling2MiniModel::generated(int seq) {
  TS_RETURN_IF_ERROR(stream_->synchronize());
  backend::Buffer* lb = nullptr;
  backend::Buffer* cb = nullptr;
  for (backend::Buffer& b : allocs_) {
    if (b.data() == tok_log_) lb = &b;
    if (b.data() == tok_count_) cb = &b;
  }
  if (!lb || !cb) return internal_error("model: token log not found");
  int32_t n = 0;
  TS_RETURN_IF_ERROR(dev_.copy_to_host(&n, *cb, static_cast<size_t>(seq) * 4, 4));
  n = std::min(n, opt_.max_context);
  std::vector<int32_t> out(n);
  if (n > 0) TS_RETURN_IF_ERROR(dev_.copy_to_host(out.data(), *lb, static_cast<size_t>(seq) * opt_.max_context * 4, n * 4));
  return out;
}

Result<std::vector<int32_t>> Inkling2MiniModel::last_tokens(const std::vector<int>& seqs, std::vector<uint32_t>* errors) {
  for (int s : seqs)
    if (s < 0 || s >= opt_.max_seqs || !seqs_[s].used) return invalid_argument("model: last_tokens of sequence %d", s);
  backend::Buffer* lb = nullptr;
  for (backend::Buffer& b : allocs_)
    if (b.data() == last_tok_) lb = &b;
  if (!lb) return internal_error("model: last-token array not found");
  // [max_seqs] ids and [max_seqs] error words are adjacent: one copy.
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_last_.data(), *lb, 0, static_cast<size_t>(opt_.max_seqs) * 8, *stream_));
  TS_RETURN_IF_ERROR(stream_->synchronize());
  // ROCm 7.1 keeps about 2 KB of command records for every step that the GPU waits for (every step here) until the stream
  // is destroyed. Replacing the stream costs queue work in the driver, so do it rarely.
  if (recycle_every_ > 0 && ++token_reads_ % recycle_every_ == 0) TS_RETURN_IF_ERROR(stream_->recycle());
  std::vector<int32_t> out;
  for (int s : seqs) out.push_back(static_cast<const int32_t*>(h_last_.data())[s]);
  if (errors) {
    errors->clear();
    const uint32_t* he = static_cast<const uint32_t*>(h_last_.data()) + opt_.max_seqs;
    for (int s : seqs) errors->push_back(he[s]);
  }
  return out;
}

// ---- step building ------------------------------------------------------------------------------------

VisitCtx Inkling2MiniModel::ctx(int visit, const StepBatch* batch) {
  VisitCtx c;
  c.visit = visit;
  c.layer = &dm_.weights.layers[visit_layer(visit)];
  c.msg_queries = dm_.weights.msg_queries;
  c.batch = batch;
  c.buf = &buf_;
  c.kv = kv_;
  c.conv = conv_;
  c.seqs = seqtab_;
  return c;
}

Status Inkling2MiniModel::mark(const char* name, int visit) {
  if (!trace_labels_) return Status::ok();
  if (trace_labels_->size() >= kTraceMax) return resource_exhausted("model: trace buffer full");
  TS_RETURN_IF_ERROR(kern::stamp(*stream_, trace_buf_ + trace_labels_->size() + 1));
  trace_labels_->emplace_back(name, visit);
  return Status::ok();
}

Status Inkling2MiniModel::enqueue_visits(const StepBatch& batch, const VisitHook* hook, unsigned parts) {
  backend::Stream& s = *stream_;
  if (parts & kPartEmbed) {
    misc::EmbedArgs e;
    e.w = &dm_.weights;
    e.batch = &batch;
    e.image_features = image_features_;
    e.out = buf_.role[static_cast<int>(Role::kE)];
    e.seqs = seqtab_;
    TS_RETURN_IF_ERROR(misc::embed(s, e));
    TS_RETURN_IF_ERROR(mark("embed", -1));
  }
  for (int v = 0; v < kVisits; ++v) {
    const VisitCtx c = ctx(v, &batch);
    const VisitInfo vi = visit_info(v);
    if (parts & kPartAttnInput) {
      TS_RETURN_IF_ERROR(misc::attn_input(s, c).with_context("visit " + std::to_string(v)));
      TS_RETURN_IF_ERROR(mark("attn_input", v));
    }
    const bool fuse = batch.decode && !(hook && *hook);
    bool mlp_done = false;  // the plain MLP-side read ran in out_proj_fused's tail
    bool routed = false;    // gate_up ran with the router (moe::route_gate_up)
    auto route_x_or_fused = [&]() -> Status {
      if (fuse && (opt_.decode_fusion & kFuseRouteGateUp) && (parts & kPartExperts)) {
        const Status st = moe::route_gate_up(s, c, fuse_sync_ + kFuseSyncRouteGateUp);
        if (st.is_ok()) {
          routed = true;
          return st;
        }
        if (st.code() != StatusCode::kUnavailable) return st;
      }
      return moe::route_x(s, c);
    };
    if (parts & kPartProject) {
      TS_RETURN_IF_ERROR(fuse && (opt_.decode_fusion & kFuseQkv) ? project_fused(s, c) : attn::project(s, c));
      TS_RETURN_IF_ERROR(mark("project", v));
    }
    if (parts & kPartAttention) {
      TS_RETURN_IF_ERROR(attn::attention(s, c));
      TS_RETURN_IF_ERROR(mark("attention", v));
    }
    if (parts & kPartOutProj) {
      uint32_t* mr = fuse && (opt_.decode_fusion & kFuseMlpRead) && !opt_.fused_mlp_read && (parts & kPartMlpInput)
                         ? fuse_sync_ + kFuseSyncMlpRead
                         : nullptr;
      TS_RETURN_IF_ERROR(fuse && (opt_.decode_fusion & kFuseOutConv) ? out_proj_fused(s, c, mr, &mlp_done)
                                                                      : attn::out_proj(s, c));
      TS_RETURN_IF_ERROR(mark("out_proj", v));
    }
    if (vi.gated) {
      if (parts & kPartMlpInput) {
        TS_RETURN_IF_ERROR(misc::mlp_input(s, c));
        TS_RETURN_IF_ERROR(mark("mlp_input", v));
      }
      if (parts & kPartRoute) {
        TS_RETURN_IF_ERROR(route_x_or_fused());
        TS_RETURN_IF_ERROR(mark("route_x", v));
      }
    } else if (opt_.fused_mlp_read) {
      if (parts & kPartRoute) {
        TS_RETURN_IF_ERROR(moe::route(s, c));
        TS_RETURN_IF_ERROR(mark("route", v));
      }
    } else {
      if ((parts & kPartMlpInput) && !mlp_done) {
        TS_RETURN_IF_ERROR(misc::mlp_read(s, c));
        TS_RETURN_IF_ERROR(mark("mlp_read", v));
      }
      if (parts & kPartRoute) {
        TS_RETURN_IF_ERROR(route_x_or_fused());
        TS_RETURN_IF_ERROR(mark("route_x", v));
      }
    }
    if (parts & kPartExperts) {
      if (!routed) TS_RETURN_IF_ERROR(moe::gate_up(s, c));
      TS_RETURN_IF_ERROR(mark("gate_up", v));
      TS_RETURN_IF_ERROR(moe::down(s, c));
      TS_RETURN_IF_ERROR(moe::combine(s, c));
      TS_RETURN_IF_ERROR(mark("down_combine", v));
    }
    if (capture_on_) TS_RETURN_IF_ERROR(capture_visit(v, batch));  // drafter captures (verify.cpp)
    if (hook && *hook) {
      TS_RETURN_IF_ERROR(s.synchronize());
      TS_RETURN_IF_ERROR((*hook)(v, buf_, batch.tokens));
    }
  }
  return Status::ok();
}

Status Inkling2MiniModel::enqueue_head(const StepBatch& batch, int rows, const SampleParams* params, bool sample, unsigned parts) {
  backend::Stream& s = *stream_;
  if (parts & kPartHead) {
    misc::FinalArgs f;
    f.w = &dm_.weights;
    f.batch = &batch;
    f.buf = &buf_;
    f.out = buf_.final_y;
    TS_RETURN_IF_ERROR(misc::final_output(s, f));
    TS_RETURN_IF_ERROR(mark("final_output", -1));
    misc::HeadArgs h;
    h.w = &dm_.weights;
    h.y = buf_.final_y;
    h.rows = rows;
    h.raw = buf_.head_raw;
    h.logits = buf_.logits;
    TS_RETURN_IF_ERROR(misc::lm_head(s, h));
    TS_RETURN_IF_ERROR(mark("lm_head", -1));
  }
  if (sample && (parts & kPartSample)) {
    sampling::SampleArgs a;
    a.logits = buf_.logits;
    a.rows = rows;
    a.batch = &batch;
    a.params = params;
    a.counts = counts_;
    a.seen = seen_;
    a.rng_step = rng_step_;
    a.bias_ids = bias_ids_;
    a.bias_values = bias_values_;
    a.allow_mask = allow_mask_;  // read only by rows with kSampleUseMask
    a.out_token = out_token_;
    a.next_ids = const_cast<int32_t*>(batch.decode ? batch.input_ids : out_token_);
    a.seqs = seqtab_;
    a.ws = buf_.ws;
    TS_RETURN_IF_ERROR(sampling::sample(s, a));
    TS_RETURN_IF_ERROR(mark("sample", -1));
  }
  return Status::ok();
}

Status Inkling2MiniModel::gather_logits(int seq, const std::vector<int>& token_rows, std::vector<float>* dst,
                            const std::vector<int>& dst_index) {
  const int B = opt_.max_batch;
  std::vector<float> tmp;
  for (size_t g = 0; g < token_rows.size(); g += B) {
    const int n = static_cast<int>(std::min<size_t>(B, token_rows.size() - g));
    TS_RETURN_IF_ERROR(stream_->synchronize());
    for (int i = 0; i < head_.rows_cap; ++i) {
      head_.h_row_seq[i] = i < n ? seq : -1;
      head_.h_row_logit[i] = i < n ? token_rows[g + i] : -1;
      head_.h_row_npast[i] = 0;
      head_.h_row_ntok[i] = 0;
      head_.h_row_tok0[i] = 0;
      head_.h_tok_row[i] = -1;
    }
    TS_RETURN_IF_ERROR(upload_batch(&head_, n, n));
    StepBatch hb = head_.batch;
    hb.rows = n;
    hb.tokens = n;
    hb.decode = false;
    hb.max_kv_len = 1;
    TS_RETURN_IF_ERROR(enqueue_head(hb, n, nullptr, false, kPartAll));
    tmp.resize(static_cast<size_t>(n) * kLogitsLd);
    TS_RETURN_IF_ERROR(stream_->synchronize());
    for (backend::Buffer& b : allocs_)
      if (b.data() == buf_.logits) TS_RETURN_IF_ERROR(dev_.copy_to_host(tmp.data(), b, 0, tmp.size() * 4));
    for (int i = 0; i < n; ++i)
      std::memcpy(dst->data() + static_cast<size_t>(dst_index[g + i]) * kVocab, tmp.data() + static_cast<size_t>(i) * kLogitsLd,
                  static_cast<size_t>(kVocab) * 4);
  }
  return Status::ok();
}

// ---- prefill ------------------------------------------------------------------------------------------

Status Inkling2MiniModel::run_prefill_chunk(int seq, const int32_t* ids, int t0, int T, const PrefillOptions& o,
                                const std::vector<std::pair<int, int>>& want, PrefillResult* r, bool last) {
  SeqState& st = seqs_[seq];
  const int npast = st.npast;
  TS_RETURN_IF_ERROR(stream_->synchronize());  // the staging block is reused
  pf_.h_row_seq[0] = seq;
  pf_.h_row_npast[0] = npast;
  pf_.h_row_ntok[0] = T;
  pf_.h_row_logit[0] = T - 1;
  pf_.h_row_tok0[0] = 0;
  pf_.h_row_tok0[1] = T;
  int32_t* h_image_row = pf_.h_image_row;
  bool any_image = false;
  for (int i = 0; i < T; ++i) {
    pf_.h_tok_row[i] = 0;
    pf_.h_tok_pos[i] = npast + i;
    pf_.h_input_ids[i] = ids[t0 + i];
    int img = -1;
    if (!o_image_rows_.empty()) img = o_image_rows_[t0 + i];
    h_image_row[i] = img;
    any_image = any_image || img >= 0;
  }
  TS_RETURN_IF_ERROR(upload_batch(&pf_, 1, T));
  StepBatch b = pf_.batch;
  b.rows = 1;
  b.tokens = T;
  b.decode = false;
  b.max_kv_len = npast + T;
  if (any_image) b.image_row = pf_.d_image_row;
  const int moe_tile = (T <= 16) ? kMoeDecodeTile : kMoePrefillTile;
  buf_.dispatch.tile_tokens = moe_tile;
  buf_.dispatch.max_tiles = moe_max_tiles(T, moe_tile);
  capture_on_ = static_cast<bool>(capture_fn_);
  const Status vs = enqueue_visits(b, o.hook ? &o.hook : nullptr, kPartAll);
  capture_on_ = false;
  TS_RETURN_IF_ERROR(vs);
  if (capture_fn_) TS_RETURN_IF_ERROR(capture_prefill_chunk(seq, npast, T));
  // logits of requested positions inside this chunk
  std::vector<int> rows, idx;
  for (const auto& w : want)
    if (w.first >= npast && w.first < npast + T) {
      rows.push_back(w.first - npast);
      idx.push_back(w.second);
    }
  if (!rows.empty()) TS_RETURN_IF_ERROR(gather_logits(seq, rows, &r->logits, idx));
  if (last && o.sample) {
    // params of this sequence into the prefill params slot
    TS_RETURN_IF_ERROR(stream_->synchronize());
    std::memcpy(h_params_.data(), &st.params, sizeof(SampleParams));
    for (backend::Buffer& bb : allocs_)
      if (bb.data() == d_params_pf_) TS_RETURN_IF_ERROR(dev_.copy_to_device(bb, 0, h_params_.data(), sizeof(SampleParams)));
    TS_RETURN_IF_ERROR(enqueue_head(b, 1, d_params_pf_, true, kPartAll));
    TS_RETURN_IF_ERROR(kern::step_end(*stream_, 1, b.row_seq, nullptr, nullptr, out_token_, last_tok_, tok_log_,
                                      tok_count_, opt_.max_context, false));
  }
  st.npast += T;
  return Status::ok();
}

Status Inkling2MiniModel::prefill(int seq, const int32_t* ids, int n, const PrefillOptions& o, PrefillResult* r) {
  if (seq < 0 || seq >= opt_.max_seqs || !seqs_[seq].used) return invalid_argument("model: sequence %d is not in use", seq);
  SeqState& st = seqs_[seq];
  if (n <= 0) return invalid_argument("model: prefill of %d tokens", n);
  if (st.npast + n > st.cap) return out_of_range("model: %d + %d tokens exceed the cap %d", st.npast, n, st.cap);
  Timer timer;
  // image rows: placeholder tokens take consecutive rows of the given features
  o_image_rows_.clear();
  image_features_ = nullptr;
  if (!o.image_features.empty()) {
    const size_t nimg = o.image_features.size() / kHidden;
    o_image_rows_.assign(n, -1);
    int k = 0;
    for (int i = 0; i < n; ++i)
      if (ids[i] == kImageTokenId && static_cast<size_t>(k) < nimg) o_image_rows_[i] = k++;
    TS_RETURN_IF_ERROR(stream_->synchronize());
    TS_ASSIGN_OR_RETURN(image_buf_, dev_.alloc(align256(o.image_features.size() * 2)));
    TS_RETURN_IF_ERROR(dev_.copy_to_device(image_buf_, 0, o.image_features.data(), o.image_features.size() * 2));
    image_features_ = image_buf_.as<uint16_t>();
  }
  if (st.npast == 0) {
    TS_RETURN_IF_ERROR(stream_->synchronize());
    for (backend::Buffer& b : allocs_)
      if (b.data() == prompt_dev_) TS_RETURN_IF_ERROR(dev_.copy_to_device(b, 0, ids, static_cast<size_t>(n) * 4));
    TS_RETURN_IF_ERROR(sampling::seed_history(*stream_, prompt_dev_, n, seq, counts_, seen_, rng_step_));
  }
  std::vector<std::pair<int, int>> want;
  for (size_t i = 0; i < o.logit_positions.size(); ++i) {
    const int p = o.logit_positions[i];
    if (p < st.npast || p >= st.npast + n) return out_of_range("model: logit position %d outside the prefill", p);
    want.emplace_back(p, static_cast<int>(i));
  }
  if (r) r->logits.assign(o.logit_positions.size() * static_cast<size_t>(kVocab), 0.0f);
  PrefillResult dummy;
  PrefillResult* rr = r ? r : &dummy;
  int t0 = 0, ci = 0;
  while (t0 < n) {
    int T = o.chunks.empty() ? opt_.prefill_chunk : (ci < static_cast<int>(o.chunks.size()) ? o.chunks[ci] : o.chunks.back());
    T = std::min(T, n - t0);
    if (T <= 0 || T > buf_.capacity_tokens) return invalid_argument("model: chunk of %d tokens (capacity %d)", T, buf_.capacity_tokens);
    TS_RETURN_IF_ERROR(run_prefill_chunk(seq, ids, t0, T, o, want, rr, t0 + T == n));
    t0 += T;
    ++ci;
  }
  TS_RETURN_IF_ERROR(stream_->synchronize());
  o_image_rows_.clear();
  image_features_ = nullptr;
  rr->seconds = timer.elapsed_s();
  return Status::ok();
}

// ---- decode -------------------------------------------------------------------------------------------

Status Inkling2MiniModel::decode_set_batch(const std::vector<int>& seqs) {
  const int n = static_cast<int>(seqs.size());
  if (n < 1 || n > opt_.max_batch) return invalid_argument("model: decode batch of %d rows (max %d)", n, opt_.max_batch);
  for (int i = 0; i < n; ++i) {
    const int s = seqs[i];
    if (s < 0 || s >= opt_.max_seqs || !seqs_[s].used || seqs_[s].npast < 1)
      return invalid_argument("model: decode row %d: sequence %d is not admitted and prefilled", i, s);
    for (int j = 0; j < i; ++j)
      if (seqs[j] == s) return invalid_argument("model: sequence %d appears twice in the batch", s);
  }
  const int B = std::min(pow2_at_least(n), opt_.max_batch);
  TS_RETURN_IF_ERROR(stream_->synchronize());
  for (int b = 0; b < dec_.rows_cap; ++b) {
    const bool live = b < n;
    dec_.h_row_seq[b] = live ? seqs[b] : -1;
    dec_.h_row_npast[b] = live ? seqs_[seqs[b]].npast : 0;
    dec_.h_row_ntok[b] = live ? 1 : 0;
    dec_.h_row_tok0[b] = live ? b : n;
    dec_.h_row_logit[b] = live ? b : -1;
    dec_.h_tok_row[b] = live ? b : -1;
    dec_.h_tok_pos[b] = live ? seqs_[seqs[b]].npast : 0;
    dec_.h_input_ids[b] = 0;
  }
  dec_.h_row_tok0[dec_.rows_cap] = n;
  dec_.h_row_tok0[B] = n;
  TS_RETURN_IF_ERROR(upload_batch(&dec_, B, B));
  SampleParams* hp = static_cast<SampleParams*>(h_params_.data());
  for (int b = 0; b < opt_.max_batch; ++b) hp[b] = b < n ? seqs_[seqs[b]].params : SampleParams{};
  for (backend::Buffer& bb : allocs_)
    if (bb.data() == d_params_)
      TS_RETURN_IF_ERROR(dev_.copy_to_device_async(bb, 0, h_params_.data(), opt_.max_batch * sizeof(SampleParams), *stream_));
  TS_RETURN_IF_ERROR(kern::gather_inputs(*stream_, B, dec_.batch.row_seq, last_tok_, const_cast<int32_t*>(dec_.batch.input_ids)));
  TS_RETURN_IF_ERROR(stream_->synchronize());
  dec_seqs_ = seqs;
  dec_rows_bucket_ = B;
  return Status::ok();
}

Status Inkling2MiniModel::enqueue_decode_step(int B, int kvb, unsigned parts) {
  StepBatch b = dec_.batch;
  b.rows = B;
  b.tokens = B;
  b.decode = true;
  b.max_kv_len = kvb;
  b.image_row = nullptr;
  buf_.dispatch.tile_tokens = kMoeDecodeTile;
  buf_.dispatch.max_tiles = moe_max_tiles(B, kMoeDecodeTile);
  const SampleParams* params = d_params_;
  TS_RETURN_IF_ERROR(enqueue_visits(b, nullptr, parts));
  TS_RETURN_IF_ERROR(enqueue_head(b, B, params, true, parts));
  if (parts & kPartAdvance)
    TS_RETURN_IF_ERROR(kern::step_end(*stream_, B, b.row_seq, const_cast<int32_t*>(b.row_npast), const_cast<int32_t*>(b.tok_pos),
                                      out_token_, last_tok_, tok_log_, tok_count_, opt_.max_context, true));
  return Status::ok();
}

int Inkling2MiniModel::kv_bucket() const {
  int m = 1;
  for (int s : dec_seqs_) m = std::max(m, seqs_[s].npast + 1);
  return std::max(64, pow2_at_least(m));
}

Result<backend::Graph*> Inkling2MiniModel::decode_graph(int B, int kvb, unsigned parts) {
  const auto key = std::make_tuple(B, kvb, parts);
  auto it = graphs_.find(key);
  if (it != graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(stream_->synchronize());
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  Status st = enqueue_decode_step(B, kvb, parts);
  auto g = stream_->end_capture();
  if (!st.is_ok()) return st.with_context("decode graph capture");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  graphs_[key] = std::move(g).value();
  return p;
}

Status Inkling2MiniModel::decode_step(const DecodeStepOptions& o) {
  if (dec_seqs_.empty()) return invalid_argument("model: no decode batch is set");
  const int n = static_cast<int>(dec_seqs_.size());
  for (int s : dec_seqs_)
    if (seqs_[s].npast + 1 > seqs_[s].cap)
      return out_of_range("model: sequence %d is at its cap %d", s, seqs_[s].cap);
  const int B = dec_rows_bucket_;
  const int kvb = kv_bucket();
  if (o.forced_ids) {
    TS_RETURN_IF_ERROR(stream_->synchronize());
    for (int b = 0; b < n; ++b) dec_.h_input_ids[b] = o.forced_ids[b];
    const size_t off = reinterpret_cast<const uint8_t*>(dec_.batch.input_ids) - static_cast<const uint8_t*>(dec_.dev.data());
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(dec_.dev, off, dec_.h_input_ids, static_cast<size_t>(n) * 4, *stream_));
  }
  if (opt_.graphs) {
    TS_ASSIGN_OR_RETURN(backend::Graph * g, decode_graph(B, kvb, kPartAll));
    TS_RETURN_IF_ERROR(g->launch(*stream_));
  } else {
    TS_RETURN_IF_ERROR(enqueue_decode_step(B, kvb, kPartAll));
  }
  for (int s : dec_seqs_) seqs_[s].npast += 1;
  if (o.logits) {
    TS_RETURN_IF_ERROR(stream_->synchronize());
    std::vector<float> tmp(static_cast<size_t>(n) * kLogitsLd);
    for (backend::Buffer& b : allocs_)
      if (b.data() == buf_.logits) TS_RETURN_IF_ERROR(dev_.copy_to_host(tmp.data(), b, 0, tmp.size() * 4));
    o.logits->resize(static_cast<size_t>(n) * kVocab);
    for (int i = 0; i < n; ++i)
      std::memcpy(o.logits->data() + static_cast<size_t>(i) * kVocab, tmp.data() + static_cast<size_t>(i) * kLogitsLd,
                  static_cast<size_t>(kVocab) * 4);
  }
  if (o.sync) TS_RETURN_IF_ERROR(stream_->synchronize());
  return Status::ok();
}

Result<size_t> Inkling2MiniModel::decode_graph_nodes() {
  if (dec_seqs_.empty()) return invalid_argument("model: no decode batch is set");
  TS_ASSIGN_OR_RETURN(backend::Graph * g, decode_graph(dec_rows_bucket_, kv_bucket(), kPartAll));
  return g->node_count();
}

Status Inkling2MiniModel::warm_decode_graphs(int max_len) {
  if (dec_seqs_.empty()) return invalid_argument("model: no decode batch is set");
  if (!opt_.graphs) return Status::ok();
  for (int kvb = kv_bucket(); kvb <= std::max(64, pow2_at_least(max_len)); kvb *= 2)
    TS_RETURN_IF_ERROR(decode_graph(dec_rows_bucket_, kvb, kPartAll).status());
  return Status::ok();
}

Status Inkling2MiniModel::profile_decode(int reps, DecodeProfile* out) {
  if (dec_seqs_.empty()) return invalid_argument("model: no decode batch is set");
  if (reps < 1) reps = 1;
  const int B = dec_rows_bucket_, kvb = kv_bucket();
  TS_ASSIGN_OR_RETURN(auto e0, dev_.create_event(true));
  TS_ASSIGN_OR_RETURN(auto e1, dev_.create_event(true));
  auto time_graph = [&](backend::Graph* g) -> Result<double> {
    TS_RETURN_IF_ERROR(g->launch(*stream_));  // warm
    TS_RETURN_IF_ERROR(stream_->synchronize());
    TS_RETURN_IF_ERROR(e0->record(*stream_));
    for (int i = 0; i < reps; ++i) TS_RETURN_IF_ERROR(g->launch(*stream_));
    TS_RETURN_IF_ERROR(e1->record(*stream_));
    TS_RETURN_IF_ERROR(e1->synchronize());
    TS_ASSIGN_OR_RETURN(float ms, e1->elapsed_ms_since(*e0));
    return static_cast<double>(ms) * 1e3 / reps;
  };
  *out = DecodeProfile{};
  const unsigned all = kPartAll & ~kPartAdvance;
  {
    TS_ASSIGN_OR_RETURN(backend::Graph * g, decode_graph(B, kvb, all));
    TS_ASSIGN_OR_RETURN(out->step_us, time_graph(g));
    out->step_launches = static_cast<int>(g->node_count());
  }
  const struct {
    const char* name;
    unsigned parts;
  } groups[] = {
      {"attention (attn::attention)", kPartAttention},
      {"dense GEMVs (project + wo)", kPartProject | kPartOutProj},
      {"router (moe::route_x)", kPartRoute},
      {"experts (gate_up + down_combine)", kPartExperts},
      {"depth reads, gates, norms (attn_input, mlp_read / mlp_input)", kPartAttnInput | kPartMlpInput},
      {"embed + final read + LM head", kPartEmbed | kPartHead},
      {"sampler", kPartSample},
  };
  for (const auto& gr : groups) {
    TS_ASSIGN_OR_RETURN(backend::Graph * g, decode_graph(B, kvb, gr.parts));
    DecodeProfile::Part p;
    p.name = gr.name;
    TS_ASSIGN_OR_RETURN(p.us, time_graph(g));
    p.launches = static_cast<int>(g->node_count());
    out->parts.push_back(p);
  }
  // empty kernels, as many as the step has nodes
  {
    TS_RETURN_IF_ERROR(stream_->synchronize());
    TS_RETURN_IF_ERROR(stream_->begin_capture());
    Status st;
    for (int i = 0; i < out->step_launches && st.is_ok(); ++i) st = kern::empty(*stream_);
    auto g = stream_->end_capture();
    TS_RETURN_IF_ERROR(st);
    if (!g.is_ok()) return g.status();
    TS_ASSIGN_OR_RETURN(double us, time_graph(g.value().get()));
    out->empty_node_us = us / std::max(1, out->step_launches);
  }
  return Status::ok();
}

Status Inkling2MiniModel::trace_decode(int reps, DecodeTrace* out) {
  if (dec_seqs_.empty()) return invalid_argument("model: no decode batch is set");
  if (reps < 1) reps = 1;
  const int B = dec_rows_bucket_, kvb = kv_bucket();
  if (!trace_buf_) {
    TS_ASSIGN_OR_RETURN(void* p, alloc((kTraceMax + 1) * 8));
    trace_buf_ = static_cast<uint64_t*>(p);
  }
  const double hz = kern::wall_clock_hz();
  // capture: a stamp first, then one after every launcher
  std::vector<std::pair<std::string, int>> labels;
  TS_RETURN_IF_ERROR(stream_->synchronize());
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  trace_labels_ = &labels;
  Status st = kern::stamp(*stream_, trace_buf_);
  if (st.is_ok()) st = enqueue_decode_step(B, kvb, kPartAll & ~kPartAdvance);
  trace_labels_ = nullptr;
  auto g = stream_->end_capture();
  TS_RETURN_IF_ERROR(st);
  if (!g.is_ok()) return g.status();
  // baseline: a graph of stamps alone
  constexpr int kBase = 64;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  for (int i = 0; i <= kBase && st.is_ok(); ++i) st = kern::stamp(*stream_, trace_buf_ + i);
  auto gb = stream_->end_capture();
  TS_RETURN_IF_ERROR(st);
  if (!gb.is_ok()) return gb.status();
  const size_t n = labels.size();
  std::vector<uint64_t> h(n + 1);
  auto read = [&](size_t count) -> Status {
    TS_RETURN_IF_ERROR(stream_->synchronize());
    return read_device(trace_buf_, h.data(), count * 8);
  };
  std::vector<double> base;
  h.resize(std::max(n, static_cast<size_t>(kBase)) + 1);
  for (int r = 0; r < reps + 1; ++r) {
    TS_RETURN_IF_ERROR(gb.value()->launch(*stream_));
    TS_RETURN_IF_ERROR(read(kBase + 1));
    if (r == 0) continue;
    for (int i = 0; i < kBase; ++i) base.push_back(static_cast<double>(h[i + 1] - h[i]) * 1e6 / hz);
  }
  std::sort(base.begin(), base.end());
  const double stamp_us = base[base.size() / 2];
  std::vector<std::vector<double>> d(n);
  for (int r = 0; r < reps + 1; ++r) {
    TS_RETURN_IF_ERROR(g.value()->launch(*stream_));
    TS_RETURN_IF_ERROR(read(n + 1));
    if (r == 0) continue;  // warm
    for (size_t i = 0; i < n; ++i) d[i].push_back(static_cast<double>(h[i + 1] - h[i]) * 1e6 / hz);
  }
  *out = DecodeTrace{};
  out->stamp_us = stamp_us;
  for (size_t i = 0; i < n; ++i) {
    std::sort(d[i].begin(), d[i].end());
    DecodeTrace::Entry e;
    e.name = labels[i].first;
    e.visit = labels[i].second;
    e.us = d[i][d[i].size() / 2] - stamp_us;
    out->total_us += e.us;
    out->entries.push_back(e);
  }
  return Status::ok();
}

}  // namespace model
}  // namespace ts
