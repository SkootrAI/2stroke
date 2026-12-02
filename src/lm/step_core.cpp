#include "lm/step_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "blocks/attn_decode.h"
#include "core/env.h"
#include "core/log.h"

namespace ts {
namespace lm {

namespace {

constexpr int kMinKvBucket = 64;
constexpr int kMaxBatch = 16;
constexpr int64_t kDefaultRecycle = 32768;
// Strix Halo reads fewer tokens a minute: at 32,768 the first replacement of an 8B came at minute 101 of a soak, and
// memory climbed until then. 8,192 kept a 2-hour 8B soak level there, with no fault.
constexpr int64_t kDefaultRecycleGfx1151 = 8192;

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

}  // namespace

int StepCore::kv_bucket(int len, int max_context) {
  int64_t b = kMinKvBucket;
  while (b < len) b *= 2;
  return static_cast<int>(std::min<int64_t>(b, max_context));
}

int StepCore::row_bucket(int n, int max_batch) {
  int b = 1;
  while (b < n) b *= 2;
  return std::min(b, max_batch);
}

StepCore::StepCore(backend::Device& device, LmModel model, const CoreOptions& options)
    : dev_(device), model_(std::move(model)), opt_(options) {}

StepCore::~StepCore() {
  // Queued work may still use the buffers and graphs.
  if (stream_) (void)stream_->synchronize();
  graphs_.clear();
}

Result<std::unique_ptr<StepCore>> StepCore::create(backend::Device& device, LmModel model, const CoreOptions& options) {
  if (!model.forward || !model.sampler || !model.ops) return invalid_argument("model '%s' has no device code", model.id.c_str());
  std::unique_ptr<StepCore> c(new StepCore(device, std::move(model), options));
  TS_RETURN_IF_ERROR(c->init());
  return c;
}

// Fills are queued into a member, never into a local: after a failed synchronize the buffer must live until ~StepCore.
Status StepCore::alloc(backend::Buffer* out, size_t bytes) {
  TS_ASSIGN_OR_RETURN(*out, dev_.alloc(align256(std::max<size_t>(bytes, 1))));
  TS_RETURN_IF_ERROR(dev_.fill_bytes_async(*out, 0, 0, out->size(), *stream_));
  return sync();
}

Status StepCore::init_batch(Batch* a, int rows, int tokens) {
  a->rows_cap = rows;
  a->tokens_cap = tokens;
  // int32: row_seq, row_npast, row_ntok, row_logit [rows]; row_tok0 [rows + 1]; tok_row, tok_pos, input_ids [tokens]
  const size_t r = align256((static_cast<size_t>(rows) + 1) * 4), t = align256(static_cast<size_t>(tokens) * 4);
  const size_t bytes = 5 * r + 3 * t;
  TS_ASSIGN_OR_RETURN(a->dev, dev_.alloc(bytes));
  TS_ASSIGN_OR_RETURN(a->host, dev_.alloc(bytes, backend::MemoryKind::kHostPinned));
  std::memset(a->host.data(), 0, bytes);
  TS_RETURN_IF_ERROR(dev_.copy_to_device(a->dev, 0, a->host.data(), bytes));
  auto at = [&](const backend::Buffer& b, int i) {
    const size_t off = i < 5 ? static_cast<size_t>(i) * r : 5 * r + static_cast<size_t>(i - 5) * t;
    return reinterpret_cast<int32_t*>(b.as<uint8_t>() + off);
  };
  a->view.row_seq = at(a->dev, 0);
  a->view.row_npast = a->d_npast = at(a->dev, 1);
  a->view.row_ntok = at(a->dev, 2);
  a->view.row_logit = at(a->dev, 3);
  a->view.row_tok0 = at(a->dev, 4);
  a->view.tok_row = at(a->dev, 5);
  a->view.tok_pos = a->d_pos = at(a->dev, 6);
  a->view.input_ids = a->d_ids = at(a->dev, 7);
  a->h_seq = at(a->host, 0);
  a->h_npast = at(a->host, 1);
  a->h_ntok = at(a->host, 2);
  a->h_logit = at(a->host, 3);
  a->h_tok0 = at(a->host, 4);
  a->h_row = at(a->host, 5);
  a->h_pos = at(a->host, 6);
  a->h_ids = at(a->host, 7);
  return Status::ok();
}

Status StepCore::init() {
  shape_ = model_.forward->shape();
  state_ = model_.forward->state();
  if (shape_.embed_rows < 1 || shape_.sample_rows < 1 || shape_.sample_rows > shape_.embed_rows ||
      shape_.logits_ld < shape_.sample_rows)
    return invalid_argument("model '%s': %d embedding rows, %d sampled, %d a logits row", model_.id.c_str(), shape_.embed_rows,
                            shape_.sample_rows, shape_.logits_ld);
  if (opt_.max_context == 0) opt_.max_context = model_.max_context;
  if (opt_.prefill_chunk == 0) opt_.prefill_chunk = model_.prefill_chunk;
  if (model_.max_prefill_chunk > 0 && opt_.prefill_chunk > model_.max_prefill_chunk) {
    TS_LOG_WARN("model '%s': its device code takes %d prompt tokens a step, not %d: prompts are slow", model_.id.c_str(),
                model_.max_prefill_chunk, opt_.prefill_chunk);
    opt_.prefill_chunk = model_.max_prefill_chunk;
  }
  if (opt_.max_context < 1 || opt_.max_context > model_.max_context)
    return invalid_argument("context %d is not in 1..%d, the model's own maximum", opt_.max_context, model_.max_context);
  if (opt_.max_seqs < 1 || opt_.max_batch < 1 || opt_.max_batch > kMaxBatch || opt_.prefill_chunk < 1)
    return invalid_argument("%d sequences, batch %d (1..%d), prefill chunk %d", opt_.max_seqs, opt_.max_batch, kMaxBatch,
                            opt_.prefill_chunk);
  if (!std::isfinite(opt_.kv_gb) || opt_.kv_gb < 0 || opt_.kv_gb > 1e6) return invalid_argument("KV pool of %g GB", opt_.kv_gb);
  const int64_t recycle_default = dev_.info().arch == "gfx1151" ? kDefaultRecycleGfx1151 : kDefaultRecycle;
  recycle_every_ = opt_.stream_recycle >= 0 ? opt_.stream_recycle
                                            : std::max<int64_t>(0, env_int("TWOSTROKE_STREAM_RECYCLE", recycle_default));
  limits_.max_seqs = opt_.max_seqs;
  limits_.max_rows = opt_.max_batch;
  limits_.max_tokens = std::max(opt_.prefill_chunk, opt_.max_batch);
  limits_.max_context = opt_.max_context;
  const size_t S = static_cast<size_t>(opt_.max_seqs), B = static_cast<size_t>(opt_.max_batch);
  TS_ASSIGN_OR_RETURN(stream_, dev_.create_stream());

  // Per-sequence state that does not grow, then everything else, then the KV pool with what is left.
  if (state_.fixed.bytes_per_seq > 0) {
    fixed_view_.stride = align256(state_.fixed.bytes_per_seq);
    fixed_view_.max_seqs = opt_.max_seqs;
    TS_RETURN_IF_ERROR(alloc(&fixed_, S * fixed_view_.stride));
    fixed_view_.data = fixed_.data();
  }
  TS_RETURN_IF_ERROR(alloc(&caps_, S * 4));
  TS_RETURN_IF_ERROR(alloc(&last_err_, S * 8));
  TS_ASSIGN_OR_RETURN(h_last_, dev_.alloc(align256(S * 8), backend::MemoryKind::kHostPinned));
  seq_view_.cap = caps_.as<int32_t>();
  seq_view_.error = last_err_.as<uint32_t>() + S;
  seq_view_.max_seqs = opt_.max_seqs;
  TS_RETURN_IF_ERROR(alloc(&logits_, B * static_cast<size_t>(shape_.logits_ld) * 4));
  TS_RETURN_IF_ERROR(alloc(&out_token_, B * 4));
  TS_RETURN_IF_ERROR(init_batch(&pf_, 1, limits_.max_tokens));
  TS_RETURN_IF_ERROR(init_batch(&dec_, opt_.max_batch, opt_.max_batch));
  TS_RETURN_IF_ERROR(init_batch(&head_, opt_.max_batch, opt_.max_batch));
  if (model_.forward->has_mtp()) {
    TS_RETURN_IF_ERROR(init_batch(&mtp_, kMaxMtpDraft, kMaxMtpDraft));
    if (fixed_view_.stride > 0) TS_RETURN_IF_ERROR(alloc(&spec_fixed_, static_cast<size_t>(kMaxMtpDraft) * fixed_view_.stride));
    TS_RETURN_IF_ERROR(alloc(&spec_ids_, static_cast<size_t>(2 * (kMaxMtpDraft + 1)) * 4));
  }
  if (model_.forward->supports_images()) {
    TS_RETURN_IF_ERROR(alloc(&pf_embed_row_, static_cast<size_t>(limits_.max_tokens) * 4));
    TS_RETURN_IF_ERROR(alloc(&pf_pos3_, static_cast<size_t>(limits_.max_tokens) * 3 * 4));
  }
  {
    Status s = model_.forward->allocate(dev_, *stream_, limits_);
    if (s.is_ok()) s = model_.sampler->allocate(dev_, *stream_, limits_, shape_);
    const Status y = sync();
    TS_RETURN_IF_ERROR(s.with_context("model '" + model_.id + "'"));
    TS_RETURN_IF_ERROR(y);
  }
  const size_t pb = model_.sampler->params_bytes();
  if (pb == 0) return invalid_argument("the sampler has no parameters");
  TS_RETURN_IF_ERROR(alloc(&params_dec_, B * pb));
  TS_RETURN_IF_ERROR(alloc(&params_pf_, pb));
  TS_ASSIGN_OR_RETURN(h_params_, dev_.alloc(align256((B + 1) * pb), backend::MemoryKind::kHostPinned));  // the last row: prefill
  if (model_.sampler->device_logprobs()) {
    TS_RETURN_IF_ERROR(alloc(&lp_, lp_off(3)));
    TS_ASSIGN_OR_RETURN(h_lp_, dev_.alloc(lp_off(3), backend::MemoryKind::kHostPinned));
  }
  if (model_.sampler->mask_words() > 0) {
    const size_t bytes = B * static_cast<size_t>(model_.sampler->mask_words()) * 4;
    TS_RETURN_IF_ERROR(alloc(&masks_, bytes));
    TS_ASSIGN_OR_RETURN(h_masks_, dev_.alloc(align256(bytes), backend::MemoryKind::kHostPinned));
  }
  seqs_.clear();
  seqs_.resize(S);

  KvPoolOptions ko;
  ko.max_seqs = opt_.max_seqs;
  ko.max_context = opt_.max_context;
  ko.bytes = static_cast<size_t>(opt_.kv_gb * 1e9);
  ko.auto_limit = model_.kv_auto_limit;
  ko.margin = opt_.kv_margin;
  {
    const Status s = kv_.init_tables(dev_, *stream_, state_.kv, ko);
    const Status y = sync();
    TS_RETURN_IF_ERROR(s);
    TS_RETURN_IF_ERROR(y);
  }
  return kv_.init_pool(dev_);
}

// Only a synchronize tells that queued work failed; after that nothing on this stream can be trusted.
Status StepCore::sync() {
  Status s = stream_->synchronize();
  if (!s.is_ok() && lost_.is_ok()) {
    lost_ = s.with_context("the device is lost");
    TS_LOG_ERROR("lm: %s", lost_.to_string().c_str());
  }
  return s;
}

Status StepCore::check(int seq) const {
  if (!lost_.is_ok()) return lost_;
  if (!in_use(seq)) return invalid_argument("sequence %d is not in use", seq);
  if (seqs_[static_cast<size_t>(seq)].broken) return internal_error("sequence %d is unusable: one of its steps failed", seq);
  return Status::ok();
}

// ---- sequences ----------------------------------------------------------------------------------------

Result<int> StepCore::add_sequence(int cap) {
  if (!lost_.is_ok()) return lost_;
  if (cap < 1 || cap > opt_.max_context) return invalid_argument("cap %d is not in 1..%d", cap, opt_.max_context);
  int seq = -1;
  for (int s = 0; s < opt_.max_seqs && seq < 0; ++s)
    if (!seqs_[static_cast<size_t>(s)].used) seq = s;
  if (seq < 0) return resource_exhausted("all %d sequence slots are in use", opt_.max_seqs);
  if (kv_.blocks_for_cap(cap) > kv_.blocks_free())
    return resource_exhausted("cap %d needs %d KV blocks, %d free", cap, kv_.blocks_for_cap(cap), kv_.blocks_free());
  Status s = admit(seq, cap);
  if (!s.is_ok()) {
    kv_.release(seq);
    return s.with_context("admitting a sequence");
  }
  Seq& st = seqs_[static_cast<size_t>(seq)];
  st = Seq{};
  st.used = true;
  st.cap = cap;
  return seq;
}

// Everything a slot keeps from its last user is overwritten here, so no path of removal has to do it.
Status StepCore::admit(int seq, int cap) {
  const size_t S = static_cast<size_t>(opt_.max_seqs), i = static_cast<size_t>(seq);
  TS_RETURN_IF_ERROR(sync());
  TS_RETURN_IF_ERROR(kv_.reserve(dev_, seq, cap));
  const int32_t c = cap;
  TS_RETURN_IF_ERROR(dev_.copy_to_device(caps_, i * 4, &c, 4));
  Status s = dev_.fill_bytes_async(last_err_, i * 4, 0, 4, *stream_);
  if (s.is_ok()) s = dev_.fill_bytes_async(last_err_, (S + i) * 4, 0, 4, *stream_);
  if (s.is_ok() && fixed_.valid()) s = dev_.fill_bytes_async(fixed_, i * fixed_view_.stride, 0, fixed_view_.stride, *stream_);
  if (s.is_ok()) s = model_.sampler->reset(*stream_, seq);
  const Status y = sync();  // also after an error: the slot and its blocks go back
  return s.is_ok() ? y : s;
}

Status StepCore::remove_sequence(int seq) {
  if (!in_use(seq)) return invalid_argument("sequence %d is not in use", seq);
  const Status s = lost_.is_ok() ? sync() : lost_;  // no queued work may use the blocks when they are handed out again
  kv_.release(seq);
  seqs_[static_cast<size_t>(seq)] = Seq{};
  if (std::find(dec_seqs_.begin(), dec_seqs_.end(), seq) != dec_seqs_.end()) dec_seqs_.clear();
  return s;
}

Status StepCore::truncate(int seq, int n) {
  TS_RETURN_IF_ERROR(check(seq));
  if (!can_truncate()) return unimplemented("a sequence with fixed state cannot be truncated");
  Seq& st = seqs_[static_cast<size_t>(seq)];
  if (n < 1 || n > st.npast) return out_of_range("truncating sequence %d of %d ids to %d", seq, st.npast, n);
  // The decode batch holds the old position and id; the last sampled id belongs to the part that is dropped.
  if (std::find(dec_seqs_.begin(), dec_seqs_.end(), seq) != dec_seqs_.end()) dec_seqs_.clear();
  st.npast = n;
  st.fed.resize(static_cast<size_t>(n));
  st.sampled = false;
  st.last_id = -1;
  return Status::ok();
}

Result<uint32_t> StepCore::device_error(int seq) {
  TS_RETURN_IF_ERROR(check(seq));
  const size_t i = static_cast<size_t>(opt_.max_seqs + seq) * 4;
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_last_.as<uint8_t>() + i, last_err_, i, 4, *stream_));
  TS_RETURN_IF_ERROR(sync());
  uint32_t w = 0;
  std::memcpy(&w, h_last_.as<uint8_t>() + i, 4);
  return w;
}

Status StepCore::set_params(int seq, const SampleParams& params) {
  TS_RETURN_IF_ERROR(check(seq));
  if (params.logprobs >= 0 && (!lp_.valid() || params.logprobs > kMaxTopLogprobs))
    return invalid_argument("%d log-probabilities on the device (%s)", params.logprobs,
                            lp_.valid() ? "at most 20" : "this sampler has none");
  seqs_[static_cast<size_t>(seq)].params = params;
  // The decode rows' parameters go to the device with the batch.
  if (std::find(dec_seqs_.begin(), dec_seqs_.end(), seq) != dec_seqs_.end()) dec_seqs_.clear();
  return Status::ok();
}

Status StepCore::set_masks(const std::vector<const uint32_t*>& masks) {
  if (!lost_.is_ok()) return lost_;
  if (masks.size() > static_cast<size_t>(opt_.max_batch))
    return invalid_argument("%zu mask rows (at most %d)", masks.size(), opt_.max_batch);
  bool any = false;
  for (const uint32_t* m : masks) any = any || m != nullptr;
  if (!any) return Status::ok();
  if (!masks_.valid()) return unimplemented("this sampler takes no masks");
  TS_RETURN_IF_ERROR(sync());  // the pinned rows may still be in flight
  const size_t row = static_cast<size_t>(model_.sampler->mask_words()) * 4;
  uint8_t* h = h_masks_.as<uint8_t>();
  for (size_t r = 0; r < masks.size(); ++r) {
    if (!masks[r]) continue;
    std::memcpy(h + r * row, masks[r], row);
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(masks_, r * row, h + r * row, row, *stream_));
  }
  return Status::ok();
}

Status StepCore::start_request(int seq, const SampleParams& params) {
  TS_RETURN_IF_ERROR(set_params(seq, params));
  Seq& st = seqs_[static_cast<size_t>(seq)];
  if (st.npast == 0) return Status::ok();  // add_sequence cleared the history
  const Status s = restart_history(seq, params.repetition_penalty != 1.0f);
  if (!s.is_ok()) st.broken = true;  // the history may be half made
  return s;
}

Status StepCore::restart_history(int seq, bool mark) {
  TS_RETURN_IF_ERROR(model_.sampler->reset(*stream_, seq));
  if (!mark) return Status::ok();
  const std::vector<int32_t>& fed = seqs_[static_cast<size_t>(seq)].fed;
  const uint8_t* base = pf_.dev.as<uint8_t>();
  const size_t off = static_cast<size_t>(reinterpret_cast<const uint8_t*>(pf_.d_ids) - base);
  for (size_t at = 0; at < fed.size();) {
    const size_t n = std::min(fed.size() - at, static_cast<size_t>(pf_.tokens_cap));
    TS_RETURN_IF_ERROR(sync());  // the staging block is reused
    std::memcpy(pf_.h_ids, fed.data() + at, n * 4);
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(pf_.dev, off, pf_.h_ids, n * 4, *stream_));
    TS_RETURN_IF_ERROR(model_.sampler->add_prompt(*stream_, seq, pf_.d_ids, static_cast<int>(n)));
    at += n;
  }
  return Status::ok();
}

size_t StepCore::lp_off(int part) const {
  const size_t B = static_cast<size_t>(opt_.max_batch);
  const size_t one = align256(B * 4), top = align256(B * kMaxTopLogprobs * 4);
  return part == 0 ? 0 : one + static_cast<size_t>(part - 1) * top;
}

SampleArgs StepCore::sample_args(const ForwardArgs& a, const void* params) const {
  SampleArgs sa;
  sa.step = a.step;
  sa.seqs = seq_view_;
  sa.logits = logits_.as<float>();
  sa.params = params;
  sa.allow_mask = masks_.as<uint32_t>();
  sa.out_token = out_token_.as<int32_t>();
  if (lp_.valid()) {
    sa.out_logprob = reinterpret_cast<float*>(lp_.as<uint8_t>() + lp_off(0));
    sa.top_ids = reinterpret_cast<int32_t*>(lp_.as<uint8_t>() + lp_off(1));
    sa.top_logprobs = reinterpret_cast<float*>(lp_.as<uint8_t>() + lp_off(2));
  }
  return sa;
}

// ---- steps --------------------------------------------------------------------------------------------

ForwardArgs StepCore::forward_args(const Batch& b, int rows, int tokens, bool decode, int kv_len, bool head) {
  ForwardArgs a;
  a.step = b.view;
  a.step.rows = rows;
  a.step.tokens = tokens;
  a.step.decode = decode;
  a.step.kv_len = kv_len;
  a.seqs = seq_view_;
  a.kv = kv_.view();
  a.fixed = fixed_view_;
  a.logits = head ? logits_.as<float>() : nullptr;
  return a;
}

Status StepCore::prefill(int seq, const int32_t* ids, int n, bool want_logits, StepTokens* out) {
  TS_RETURN_IF_ERROR(check(seq));
  Seq& st = seqs_[static_cast<size_t>(seq)];
  if (!ids || n < 1) return invalid_argument("prefill of %d tokens", n);
  if (n > st.cap - st.npast) return out_of_range("%d + %d tokens exceed the cap %d", st.npast, n, st.cap);
  // The decode batch holds this sequence's old position and id.
  if (std::find(dec_seqs_.begin(), dec_seqs_.end(), seq) != dec_seqs_.end()) dec_seqs_.clear();
  st.sampled = false;
  Status s = run_prefill(seq, ids, n, want_logits, out);
  if (!s.is_ok()) st.broken = true;
  return s;
}

Status StepCore::run_prefill(int seq, const int32_t* ids, int n, bool want_logits, StepTokens* out, const AfterChunk& after_chunk) {
  Seq& st = seqs_[static_cast<size_t>(seq)];
  backend::Stream& s = *stream_;
  for (int t0 = 0; t0 < n;) {
    const int T = std::min(opt_.prefill_chunk, n - t0);
    const bool sample = out && t0 + T == n;
    TS_RETURN_IF_ERROR(sync());  // the staging block is reused
    pf_.h_seq[0] = seq;
    pf_.h_npast[0] = st.npast;
    pf_.h_ntok[0] = T;
    pf_.h_tok0[0] = 0;
    pf_.h_tok0[1] = T;
    pf_.h_logit[0] = sample ? T - 1 : -1;
    for (int i = 0; i < T; ++i) {
      pf_.h_row[i] = 0;
      pf_.h_pos[i] = st.npast + i;
      pf_.h_ids[i] = ids[t0 + i];
    }
    if (rows_hook_) rows_hook_(pf_.h_seq, pf_.h_tok0, pf_.h_ntok);
    TS_RETURN_IF_ERROR(blocks::attn_check_rows(1, T, opt_.max_seqs, pf_.h_seq, pf_.h_tok0, pf_.h_ntok));
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(pf_.dev, 0, pf_.host.data(), pf_.host.size(), s));
    ForwardArgs a = forward_args(pf_, 1, T, false, st.npast + T, sample);
    if (st.img_rows > 0 && st.npast < static_cast<int>(st.prompt_embed_row.size())) {
      const int avail = std::min(T, static_cast<int>(st.prompt_embed_row.size()) - st.npast);
      std::vector<int32_t> er(static_cast<size_t>(T), -1);
      std::vector<int32_t> p3(static_cast<size_t>(T) * 3, 0);
      for (int i = 0; i < T; ++i) {
        if (i < avail) {
          er[static_cast<size_t>(i)] = st.prompt_embed_row[static_cast<size_t>(st.npast + i)];
          p3[static_cast<size_t>(i) * 3 + 0] = st.prompt_pos3[static_cast<size_t>(st.npast + i) * 3 + 0];
          p3[static_cast<size_t>(i) * 3 + 1] = st.prompt_pos3[static_cast<size_t>(st.npast + i) * 3 + 1];
          p3[static_cast<size_t>(i) * 3 + 2] = st.prompt_pos3[static_cast<size_t>(st.npast + i) * 3 + 2];
        } else {
          const int pos = st.npast + i + st.rope_delta;
          p3[static_cast<size_t>(i) * 3 + 0] = pos;
          p3[static_cast<size_t>(i) * 3 + 1] = pos;
          p3[static_cast<size_t>(i) * 3 + 2] = pos;
        }
      }
      TS_RETURN_IF_ERROR(dev_.copy_to_device_async(pf_embed_row_, 0, er.data(), er.size() * 4, s));
      TS_RETURN_IF_ERROR(dev_.copy_to_device_async(pf_pos3_, 0, p3.data(), p3.size() * 4, s));
      a.step.embed_row = pf_embed_row_.as<int32_t>();
      a.step.pos3 = pf_pos3_.as<int32_t>();
      a.embed_table = st.img_embeds.as<uint16_t>();
      a.embed_rows = st.img_rows;
      a.embed_ld = model_.forward->embed_width();
    }
    // Every prompt id counts for the repetition penalty, in whatever slices it comes.
    if (st.params.repetition_penalty != 1.0f) TS_RETURN_IF_ERROR(model_.sampler->add_prompt(s, seq, a.step.input_ids, T));
    TS_RETURN_IF_ERROR(model_.forward->forward(s, a));
    if (sample && model_.forward->has_mtp()) TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(s, seq, T - 1));
    if (sample) {
      const size_t pb = model_.sampler->params_bytes();
      uint8_t* hp = h_params_.as<uint8_t>() + static_cast<size_t>(opt_.max_batch) * pb;
      model_.sampler->encode(st.params, hp);
      TS_RETURN_IF_ERROR(dev_.copy_to_device_async(params_pf_, 0, hp, pb, s));
      const SampleArgs sa = sample_args(a, params_pf_.data());
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, sa));
      TS_RETURN_IF_ERROR(model_.ops->step_end(s, 1, a.step.row_seq, sa.out_token, last_err_.as<int32_t>(), nullptr, nullptr, nullptr));
    }
    if (after_chunk) TS_RETURN_IF_ERROR(after_chunk(st.npast, T));
    st.npast += T;
    st.fed.insert(st.fed.end(), ids + t0, ids + t0 + T);
    t0 += T;
  }
  if (!out) return sync();
  TS_RETURN_IF_ERROR(read_step({seq}, {want_logits}, out));
  st.sampled = true;
  return Status::ok();
}

// Puts the rows' arrays and parameters on the device. After it the device keeps them current by itself, step by step.
Status StepCore::set_batch(const std::vector<int>& seqs) {
  const int n = static_cast<int>(seqs.size());
  const int B = row_bucket(n, opt_.max_batch);
  TS_RETURN_IF_ERROR(sync());
  const size_t pb = model_.sampler->params_bytes();
  for (int b = 0; b < dec_.rows_cap; ++b) {
    const bool live = b < n;
    const Seq* st = live ? &seqs_[static_cast<size_t>(seqs[static_cast<size_t>(b)])] : nullptr;
    dec_.h_seq[b] = live ? seqs[static_cast<size_t>(b)] : -1;
    dec_.h_npast[b] = live ? st->npast : 0;
    dec_.h_ntok[b] = live ? 1 : 0;
    dec_.h_tok0[b] = live ? b : n;
    dec_.h_logit[b] = live ? b : -1;
    dec_.h_row[b] = live ? b : -1;
    dec_.h_pos[b] = live ? st->npast + st->rope_delta : 0;
    dec_.h_ids[b] = 0;
    model_.sampler->encode(live ? st->params : SampleParams{}, h_params_.as<uint8_t>() + static_cast<size_t>(b) * pb);
  }
  dec_.h_tok0[dec_.rows_cap] = n;
  if (rows_hook_) rows_hook_(dec_.h_seq, dec_.h_tok0, dec_.h_ntok);
  // The kernels trust these arrays; a replayed step changes only positions and ids.
  TS_RETURN_IF_ERROR(blocks::attn_check_rows(dec_.rows_cap, B, opt_.max_seqs, dec_.h_seq, dec_.h_tok0, dec_.h_ntok));
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(dec_.dev, 0, dec_.host.data(), dec_.host.size(), *stream_));
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(params_dec_, 0, h_params_.data(), static_cast<size_t>(opt_.max_batch) * pb, *stream_));
  TS_RETURN_IF_ERROR(model_.ops->gather_inputs(*stream_, B, dec_.view.row_seq, last_err_.as<int32_t>(), dec_.d_ids));
  TS_RETURN_IF_ERROR(sync());
  dec_seqs_ = seqs;
  dec_rows_ = B;
  return Status::ok();
}

Status StepCore::enqueue_decode(int rows, int kv_len) {
  backend::Stream& s = *stream_;
  const ForwardArgs a = forward_args(dec_, rows, rows, true, kv_len, true);
  TS_RETURN_IF_ERROR(model_.forward->forward(s, a));
  const SampleArgs sa = sample_args(a, params_dec_.data());
  TS_RETURN_IF_ERROR(model_.sampler->sample(s, sa));
  return model_.ops->step_end(s, rows, a.step.row_seq, sa.out_token, last_err_.as<int32_t>(), dec_.d_npast, dec_.d_pos, dec_.d_ids);
}

Result<backend::Graph*> StepCore::graph(int rows, int kv_len) {
  const auto key = std::make_pair(rows, kv_len);
  auto it = graphs_.find(key);
  if (it != graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = enqueue_decode(rows, kv_len);
  auto g = stream_->end_capture();  // always: the stream must leave the capture
  if (!s.is_ok()) return s.with_context("capturing a decode graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  graphs_[key] = std::move(g).value();
  return p;
}

Status StepCore::decode(const std::vector<int>& seqs, const std::vector<bool>& want_logits, StepTokens* out) {
  if (!lost_.is_ok()) return lost_;
  if (!out || seqs.empty() || seqs.size() > static_cast<size_t>(opt_.max_batch))
    return invalid_argument("decode of %zu rows (1..%d)", seqs.size(), opt_.max_batch);
  if (!want_logits.empty() && want_logits.size() != seqs.size())
    return invalid_argument("%zu logit flags for %zu rows", want_logits.size(), seqs.size());
  for (size_t i = 0; i < seqs.size(); ++i) {
    TS_RETURN_IF_ERROR(check(seqs[i]));
    const Seq& st = seqs_[static_cast<size_t>(seqs[i])];
    if (!st.sampled) return invalid_argument("decode row %zu: sequence %d has no sampled token", i, seqs[i]);
    if (st.npast >= st.cap) return out_of_range("sequence %d is at its cap %d", seqs[i], st.cap);
    if (std::find(seqs.begin(), seqs.begin() + static_cast<long>(i), seqs[i]) != seqs.begin() + static_cast<long>(i))
      return invalid_argument("sequence %d appears twice in the batch", seqs[i]);
  }
  Status s = run_decode(seqs, want_logits, out);
  if (!s.is_ok()) {
    dec_seqs_.clear();
    for (int q : seqs) seqs_[static_cast<size_t>(q)].broken = true;
  }
  return s;
}

Status StepCore::run_decode(const std::vector<int>& seqs, const std::vector<bool>& want_logits, StepTokens* out) {
  if (seqs != dec_seqs_) {
    dec_seqs_.clear();
    TS_RETURN_IF_ERROR(set_batch(seqs));
  }
  int len = 1;
  for (int q : seqs) len = std::max(len, seqs_[static_cast<size_t>(q)].npast + 1);
  const int kvb = kv_bucket(len, opt_.max_context);
  if (opt_.graphs) {
    TS_ASSIGN_OR_RETURN(backend::Graph * g, graph(dec_rows_, kvb));
    TS_RETURN_IF_ERROR(g->launch(*stream_));
  } else {
    TS_RETURN_IF_ERROR(enqueue_decode(dec_rows_, kvb));
  }
  for (int q : seqs) {
    Seq& st = seqs_[static_cast<size_t>(q)];
    st.npast += 1;
    st.fed.push_back(st.last_id);
  }
  TS_RETURN_IF_ERROR(read_step(seqs, want_logits, out));
  if (seqs.size() == 1 && model_.forward->has_mtp()) {
    TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(*stream_, seqs[0], 0));
  }
  return Status::ok();
}

Status StepCore::speculate(int seq, int k, const std::vector<int32_t>& stop_ids, std::vector<int32_t>* out_ids,
                           uint32_t* out_err) {
  if (!lost_.is_ok()) return lost_;
  if (!model_.forward->has_mtp()) return unimplemented("speculate: model has no MTP head");
  TS_RETURN_IF_ERROR(check(seq));
  Seq& st = seqs_[static_cast<size_t>(seq)];
  if (!st.sampled) return invalid_argument("speculate: sequence %d has not sampled yet", seq);
  if (k < 1 || k > kMaxMtpDraft || !out_ids || !out_err)
    return invalid_argument("speculate: k=%d (1..%d)", k, kMaxMtpDraft);
  if (st.npast + k + 1 > st.cap)
    return invalid_argument("speculate: position %d + %d exceeds cap %d", st.npast, k + 1, st.cap);

  dec_seqs_.clear();
  backend::Stream& s = *stream_;
  auto is_stop = [&](int32_t id) { return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end(); };

  // 1. Draft k tokens using 1-layer MTP with zero host syncs:
  //    spec_ids_[0] = st.last_id, spec_ids_[1..k] = drafted tokens written directly by mtp_draft.
  std::vector<int32_t> draft(static_cast<size_t>(k), 0);
  for (int j = 0; j < k; ++j) {
    const int mpos = std::max(0, st.npast - 1 + j);
    mtp_.h_seq[j] = seq;
    mtp_.h_npast[j] = mpos;
    mtp_.h_ntok[j] = 1;
    mtp_.h_tok0[j] = 0;
    mtp_.h_logit[j] = 0;
    mtp_.h_row[j] = 0;
    mtp_.h_pos[j] = mpos;
    mtp_.h_ids[j] = st.last_id;
  }
  mtp_.h_tok0[k] = 1;
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(mtp_.dev, 0, mtp_.host.data(), mtp_.host.size(), s));
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(spec_ids_, 0, mtp_.h_ids, 4, s));
  for (int j = 0; j < k; ++j) {
    const int mpos = std::max(0, st.npast - 1 + j);
    MtpDraftArgs ma;
    ma.step = mtp_.view;
    ma.step.row_seq = mtp_.view.row_seq + j;
    ma.step.row_npast = mtp_.view.row_npast + j;
    ma.step.row_ntok = mtp_.view.row_ntok + j;
    ma.step.row_tok0 = mtp_.view.row_tok0 + j;
    ma.step.row_logit = mtp_.view.row_logit + j;
    ma.step.tok_row = mtp_.view.tok_row + j;
    ma.step.tok_pos = mtp_.view.tok_pos + j;
    ma.step.input_ids = spec_ids_.as<int32_t>() + j;
    ma.step.rows = 1;
    ma.step.tokens = 1;
    ma.step.decode = true;
    ma.step.kv_len = mpos + 1;
    ma.seqs = seq_view_;
    ma.kv = kv_.view();
    ma.seq = seq;
    ma.use_last_hidden = (j == 0);
    ma.logits = logits_.as<float>();
    ma.out_id = spec_ids_.as<int32_t>() + j + 1;
    TS_RETURN_IF_ERROR(model_.forward->mtp_draft(s, ma));
  }

  // 2. Verify all k + 1 tokens [last_id, draft[0..k-1]] in one batched forward pass (reading spec_ids_[0..k] directly).
  const int ntok = k + 1;
  pf_.h_seq[0] = seq;
  pf_.h_npast[0] = st.npast;
  pf_.h_ntok[0] = ntok;
  pf_.h_tok0[0] = 0;
  pf_.h_tok0[1] = ntok;
  pf_.h_logit[0] = -1;
  for (int i = 0; i < ntok; ++i) {
    pf_.h_row[i] = 0;
    pf_.h_pos[i] = st.npast + i;
    pf_.h_ids[i] = 0;
  }
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(pf_.dev, 0, pf_.host.data(), pf_.host.size(), s));
  ForwardArgs fa = forward_args(pf_, 1, ntok, false, st.npast + ntok, false);
  fa.step.input_ids = spec_ids_.as<int32_t>();
  fa.save_steps = spec_fixed_.valid() ? spec_fixed_.data() : nullptr;
  fa.save_step_stride = fixed_view_.stride;
  fa.save_max_steps = k;
  TS_RETURN_IF_ERROR(model_.forward->forward(s, fa));

  // 3. Compute logits for all k + 1 positions.
  for (int r = 0; r < head_.rows_cap; ++r) {
    const bool live = r < ntok;
    head_.h_seq[r] = live ? seq : -1;
    head_.h_logit[r] = live ? r : -1;
  }
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(head_.dev, 0, head_.host.data(), head_.host.size(), s));
  ForwardArgs ha = forward_args(head_, ntok, ntok, true, st.npast + ntok, true);
  TS_RETURN_IF_ERROR(model_.forward->head(s, ha));

  // 4. Greedy / stochastic verification (one single sync per round).
  out_ids->clear();
  *out_err = 0;
  const size_t S = static_cast<size_t>(opt_.max_seqs);
  const int target_off = kMaxMtpDraft + 1;
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(draft.data(), spec_ids_, 4, static_cast<size_t>(k) * 4, s));
  if (st.params.temperature <= 0.0f) {
    std::vector<int32_t> target(static_cast<size_t>(ntok), 0);
    TS_RETURN_IF_ERROR(
        model_.forward->argmax_logits(s, logits_.as<float>(), ntok, shape_.logits_ld, spec_ids_.as<int32_t>() + target_off));
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(target.data(), spec_ids_, static_cast<size_t>(target_off) * 4,
                                               static_cast<size_t>(ntok) * 4, s));
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(out_err, last_err_, (S + static_cast<size_t>(seq)) * 4, 4, s));
    TS_RETURN_IF_ERROR(sync());
    if (*out_err != 0) {
      out_ids->push_back(target[0]);
      return Status::ok();
    }
    int a = 0;
    while (a < k && target[static_cast<size_t>(a)] == draft[static_cast<size_t>(a)]) {
      out_ids->push_back(draft[static_cast<size_t>(a)]);
      if (is_stop(draft[static_cast<size_t>(a)])) break;
      ++a;
    }
    if (out_ids->empty() || !is_stop(out_ids->back())) {
      out_ids->push_back(target[static_cast<size_t>(a)]);
    }
  } else {
    // Stochastic: download k+1 logit rows and run exact temperature/top-k/top-p rejection sampling.
    const size_t row_floats = static_cast<size_t>(shape_.logits_ld);
    std::vector<float> h_logits(static_cast<size_t>(ntok) * row_floats);
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_logits.data(), logits_, 0, h_logits.size() * 4, s));
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(out_err, last_err_, (S + static_cast<size_t>(seq)) * 4, 4, s));
    TS_RETURN_IF_ERROR(sync());
    if (*out_err != 0) {
      out_ids->push_back(0);
      return Status::ok();
    }
    const int V = shape_.sample_rows;
    auto sample_row = [&](int r, uint64_t step_seed) -> int32_t {
      const float* row = h_logits.data() + static_cast<size_t>(r) * row_floats;
      const float inv_t = 1.0f / st.params.temperature;
      float mx = -INFINITY;
      for (int i = 0; i < V; ++i) mx = std::max(mx, row[i]);
      std::vector<std::pair<float, int32_t>> cand;
      const int top_k = st.params.top_k > 0 && st.params.top_k < V ? st.params.top_k : 0;
      if (top_k > 0) {
        cand.reserve(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) cand.push_back({row[i], i});
        std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(static_cast<size_t>(top_k));
      } else {
        cand.reserve(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) cand.push_back({row[i], i});
      }
      double sum = 0.0;
      for (auto& c : cand) {
        c.first = std::exp((c.first - mx) * inv_t);
        sum += c.first;
      }
      if (st.params.top_p < 1.0f) {
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cum = 0.0;
        size_t keep = 0;
        const double thresh = static_cast<double>(st.params.top_p) * sum;
        for (; keep < cand.size(); ++keep) {
          cum += cand[keep].first;
          if (cum >= thresh) {
            ++keep;
            break;
          }
        }
        cand.resize(std::max<size_t>(1, keep));
        sum = cum;
      }
      uint64_t x = step_seed * 6364136223846793005ull + 1442695040888963407ull;
      x ^= x >> 33;
      x *= 0xff51afd7ed558ccdull;
      x ^= x >> 33;
      const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0) * sum;
      double acc = 0.0;
      for (const auto& c : cand) {
        acc += c.first;
        if (acc >= u) return c.second;
      }
      return cand.back().second;
    };
    int a = 0;
    while (a < k) {
      const int32_t tok = sample_row(a, st.params.seed ^ static_cast<uint64_t>(st.npast + a));
      out_ids->push_back(tok);
      if (tok != draft[static_cast<size_t>(a)] || is_stop(tok)) break;
      ++a;
    }
    if (a == k && (out_ids->empty() || !is_stop(out_ids->back()))) {
      out_ids->push_back(sample_row(k, st.params.seed ^ static_cast<uint64_t>(st.npast + k)));
    }
  }

  // 5. Commit GDN state, hidden state, and sequence bookkeeping for the m committed tokens.
  const int m = static_cast<int>(out_ids->size());
  if (m - 1 < k && spec_fixed_.valid() && fixed_.valid()) {
    TS_RETURN_IF_ERROR(dev_.copy_device_async(fixed_, static_cast<size_t>(seq) * fixed_view_.stride, spec_fixed_,
                                              static_cast<size_t>(m - 1) * fixed_view_.stride, fixed_view_.stride, s));
  }
  TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(s, seq, m - 1));
  st.fed.push_back(st.last_id);
  for (int i = 0; i < m - 1; ++i) st.fed.push_back((*out_ids)[static_cast<size_t>(i)]);
  st.npast += m;
  st.last_id = out_ids->back();
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(last_err_, static_cast<size_t>(seq) * 4, &st.last_id, 4, s));
  TS_RETURN_IF_ERROR(sync());
  return Status::ok();
}

Status StepCore::set_images(int seq, const std::vector<int32_t>& prompt, const std::vector<vision::Image>& images) {
  if (!lost_.is_ok()) return lost_;
  TS_RETURN_IF_ERROR(check(seq));
  if (!model_.forward->supports_images()) return unimplemented("this model does not accept images");
  Seq& st = seqs_[static_cast<size_t>(seq)];
  if (st.npast != 0) return invalid_argument("set_images: sequence %d already has %d tokens", seq, st.npast);
  std::vector<uint16_t> rows;
  std::vector<std::pair<int, int>> grids;
  TS_RETURN_IF_ERROR(model_.forward->encode_images(images, &rows, &grids));
  const int width = model_.forward->embed_width();
  const int img_tok = model_.forward->image_token_id();
  const int total_img = width > 0 ? static_cast<int>(rows.size()) / width : 0;
  st.img_rows = total_img;
  if (total_img > 0) {
    TS_ASSIGN_OR_RETURN(st.img_embeds, dev_.alloc(rows.size() * 2));
    TS_RETURN_IF_ERROR(dev_.copy_to_device(st.img_embeds, 0, rows.data(), rows.size() * 2));
  }
  st.prompt_embed_row.assign(prompt.size(), -1);
  st.prompt_pos3.assign(prompt.size() * 3, 0);
  size_t gi = 0;
  int img_row = 0;
  int p_cur = 0;
  for (size_t i = 0; i < prompt.size();) {
    if (prompt[i] == img_tok && gi < grids.size()) {
      const int mh = grids[gi].first, mw = grids[gi].second;
      const int cnt = mh * mw;
      if (i + static_cast<size_t>(cnt) > prompt.size())
        return invalid_argument("set_images: image %zu needs %d placeholder tokens", gi, cnt);
      for (int r = 0; r < mh; ++r) {
        for (int c = 0; c < mw; ++c) {
          const size_t idx = i + static_cast<size_t>(r * mw + c);
          st.prompt_embed_row[idx] = img_row++;
          st.prompt_pos3[idx * 3 + 0] = p_cur;
          st.prompt_pos3[idx * 3 + 1] = p_cur + r;
          st.prompt_pos3[idx * 3 + 2] = p_cur + c;
        }
      }
      p_cur += std::max(mh, mw);
      i += static_cast<size_t>(cnt);
      ++gi;
    } else {
      st.prompt_pos3[i * 3 + 0] = p_cur;
      st.prompt_pos3[i * 3 + 1] = p_cur;
      st.prompt_pos3[i * 3 + 2] = p_cur;
      ++p_cur;
      ++i;
    }
  }
  st.rope_delta = p_cur - static_cast<int>(prompt.size());
  return Status::ok();
}

Status StepCore::read_step(const std::vector<int>& seqs, const std::vector<bool>& want_logits, StepTokens* out) {
  const size_t S = static_cast<size_t>(opt_.max_seqs);
  // [S] ids and [S] error words are adjacent: one copy.
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_last_.data(), last_err_, 0, S * 8, *stream_));
  // Log-probabilities of the rows that asked: with the same synchronize, so no row costs a copy of its own.
  bool lp = false;
  for (int q : seqs) lp = lp || seqs_[static_cast<size_t>(q)].params.logprobs >= 0;
  if (lp) TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_lp_.data(), lp_, 0, lp_off(3), *stream_));
  TS_RETURN_IF_ERROR(sync());
  *out = StepTokens{};
  out->logprobs.resize(seqs.size());
  for (size_t b = 0; lp && b < seqs.size(); ++b) {
    const int top = seqs_[static_cast<size_t>(seqs[b])].params.logprobs;
    if (top < 0) continue;
    const uint8_t* h = h_lp_.as<uint8_t>();
    RowLogprobs& r = out->logprobs[b];
    r.set = true;
    r.logprob = reinterpret_cast<const float*>(h + lp_off(0))[b];
    const int32_t* ids = reinterpret_cast<const int32_t*>(h + lp_off(1)) + b * kMaxTopLogprobs;
    const float* val = reinterpret_cast<const float*>(h + lp_off(2)) + b * kMaxTopLogprobs;
    for (int i = 0; i < top && ids[i] >= 0; ++i) r.top.emplace_back(ids[i], val[i]);
  }
  for (int q : seqs) {
    out->ids.push_back(h_last_.as<int32_t>()[q]);
    seqs_[static_cast<size_t>(q)].last_id = out->ids.back();
    out->errors.push_back(h_last_.as<uint32_t>()[S + static_cast<size_t>(q)]);
  }
  // Logits only for the rows that asked (log-probabilities): the one other copy, after the step is done.
  out->logits.resize(seqs.size());
  for (size_t b = 0; b < want_logits.size(); ++b) {
    if (!want_logits[b]) continue;
    out->logits[b].resize(static_cast<size_t>(shape_.sample_rows));
    TS_RETURN_IF_ERROR(dev_.copy_to_host(out->logits[b].data(), logits_, b * static_cast<size_t>(shape_.logits_ld) * 4,
                                         out->logits[b].size() * 4));
  }
  // The runtime keeps records for every step the host waits for, until the stream is destroyed.
  ++token_reads_;
  if (recycle_every_ > 0 && token_reads_ % static_cast<uint64_t>(recycle_every_) == 0) {
    Status r = stream_->recycle();
    if (r.is_ok()) {
      ++recycles_;
    } else {
      // The step itself is complete and its tokens are good. A lost device shows at the next synchronize.
      TS_LOG_WARN("lm: replacing the stream failed (%s); it is tried again later", r.to_string().c_str());
    }
  }
  return Status::ok();
}

Status StepCore::score_prompt(int seq, const int32_t* ids, int n, const std::vector<int>& positions, const LogitsFn& fn) {
  TS_RETURN_IF_ERROR(check(seq));
  Seq& st = seqs_[static_cast<size_t>(seq)];
  if (!ids || n < 1 || !fn) return invalid_argument("scoring %d tokens", n);
  if (n > st.cap - st.npast) return out_of_range("%d + %d tokens exceed the cap %d", st.npast, n, st.cap);
  for (size_t i = 0; i < positions.size(); ++i)
    if (positions[i] < st.npast || positions[i] >= st.npast + n || (i > 0 && positions[i] <= positions[i - 1]))
      return invalid_argument("scored positions must ascend inside [%d, %d)", st.npast, st.npast + n);
  if (std::find(dec_seqs_.begin(), dec_seqs_.end(), seq) != dec_seqs_.end()) dec_seqs_.clear();
  st.sampled = false;
  size_t at = 0;
  auto heads = [&](int first, int tokens) -> Status {
    while (at < positions.size() && positions[at] < first + tokens) {
      std::vector<int> group;
      while (at < positions.size() && positions[at] < first + tokens && group.size() < static_cast<size_t>(opt_.max_batch)) group.push_back(positions[at++]);
      const int B = static_cast<int>(group.size());
      TS_RETURN_IF_ERROR(sync());  // the staging block is reused
      for (int b = 0; b < head_.rows_cap; ++b) {
        const bool live = b < B;
        head_.h_seq[b] = live ? seq : -1;
        head_.h_logit[b] = live ? group[static_cast<size_t>(b)] - first : -1;
        head_.h_npast[b] = head_.h_ntok[b] = head_.h_tok0[b] = 0;
        head_.h_row[b] = -1;
      }
      head_.h_tok0[head_.rows_cap] = 0;
      TS_RETURN_IF_ERROR(dev_.copy_to_device_async(head_.dev, 0, head_.host.data(), head_.host.size(), *stream_));
      TS_RETURN_IF_ERROR(model_.forward->head(*stream_, forward_args(head_, B, tokens, false, first + tokens, true)));
      TS_RETURN_IF_ERROR(fn(*stream_, logits_.as<float>(), shape_.logits_ld, group));
    }
    return Status::ok();
  };
  Status s = run_prefill(seq, ids, n, false, nullptr, heads);
  if (!s.is_ok()) st.broken = true;
  return s;
}

Status StepCore::score_decode(const std::vector<int>& seqs, const std::vector<int32_t>& ids, const LogitsFn& fn) {
  if (!lost_.is_ok()) return lost_;
  if (seqs.empty() || seqs.size() > static_cast<size_t>(opt_.max_batch) || ids.size() != seqs.size() || !fn)
    return invalid_argument("scoring %zu rows with %zu ids (1..%d)", seqs.size(), ids.size(), opt_.max_batch);
  for (size_t i = 0; i < seqs.size(); ++i) {
    TS_RETURN_IF_ERROR(check(seqs[i]));
    const Seq& st = seqs_[static_cast<size_t>(seqs[i])];
    if (st.npast < 1) return invalid_argument("scoring row %zu: sequence %d is empty", i, seqs[i]);
    if (st.npast >= st.cap) return out_of_range("sequence %d is at its cap %d", seqs[i], st.cap);
    if (std::find(seqs.begin(), seqs.begin() + static_cast<long>(i), seqs[i]) != seqs.begin() + static_cast<long>(i))
      return invalid_argument("sequence %d appears twice in the batch", seqs[i]);
  }
  Status s = [&]() -> Status {
    if (seqs != dec_seqs_) {
      dec_seqs_.clear();
      TS_RETURN_IF_ERROR(set_batch(seqs));
    }
    TS_RETURN_IF_ERROR(sync());
    for (size_t i = 0; i < ids.size(); ++i) dec_.h_ids[i] = ids[i];
    const size_t off = static_cast<size_t>(reinterpret_cast<uint8_t*>(dec_.d_ids) - dec_.dev.as<uint8_t>());
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(dec_.dev, off, dec_.h_ids, ids.size() * 4, *stream_));
    int len = 1;
    std::vector<int> positions;
    for (int q : seqs) {
      positions.push_back(seqs_[static_cast<size_t>(q)].npast);
      len = std::max(len, positions.back() + 1);
    }
    const int kvb = kv_bucket(len, opt_.max_context);
    if (opt_.graphs) {
      TS_ASSIGN_OR_RETURN(backend::Graph * g, graph(dec_rows_, kvb));
      TS_RETURN_IF_ERROR(g->launch(*stream_));
    } else {
      TS_RETURN_IF_ERROR(enqueue_decode(dec_rows_, kvb));
    }
    for (size_t i = 0; i < seqs.size(); ++i) {
      Seq& st = seqs_[static_cast<size_t>(seqs[i])];
      st.npast += 1;
      st.fed.push_back(ids[i]);
      st.sampled = false;  // what it sampled follows the forced id, not the caller's
    }
    TS_RETURN_IF_ERROR(fn(*stream_, logits_.as<float>(), shape_.logits_ld, positions));
    return sync();
  }();
  if (!s.is_ok()) {
    dec_seqs_.clear();
    for (int q : seqs) seqs_[static_cast<size_t>(q)].broken = true;
  }
  return s;
}

Status StepCore::warm_graphs(int max_len) {
  if (!lost_.is_ok()) return lost_;
  if (!opt_.graphs) return Status::ok();
  const int top = kv_bucket(std::max(1, std::min(max_len, opt_.max_context)), opt_.max_context);
  for (int rows = 1;; rows = row_bucket(rows + 1, opt_.max_batch)) {
    for (int len = 1;;) {
      const int kvb = kv_bucket(len, opt_.max_context);
      TS_RETURN_IF_ERROR(graph(rows, kvb).status());
      if (kvb >= top) break;
      len = kvb + 1;
    }
    if (rows >= std::min(opt_.max_batch, opt_.max_seqs)) return Status::ok();
  }
}

Result<size_t> StepCore::decode_graph_nodes(int rows, int kv_len) {
  if (!lost_.is_ok()) return lost_;
  TS_ASSIGN_OR_RETURN(backend::Graph * g, graph(row_bucket(rows, opt_.max_batch), kv_bucket(kv_len, opt_.max_context)));
  return g->node_count();
}

backend::Buffer* StepCore::find_buffer(const void* p, size_t* offset) {
  for (backend::Buffer* b : {&fixed_, &caps_, &last_err_, &logits_, &out_token_, &params_dec_, &params_pf_, &masks_, &lp_, &pf_.dev, &dec_.dev, &head_.dev}) {
    const uint8_t* base = b->as<uint8_t>();
    const uint8_t* q = static_cast<const uint8_t*>(p);
    if (b->valid() && q >= base && q < base + b->size()) {
      *offset = static_cast<size_t>(q - base);
      return b;
    }
  }
  return nullptr;
}

}  // namespace lm
}  // namespace ts
