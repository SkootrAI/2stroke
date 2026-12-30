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

bool can_fast_argmax(const SampleParams& p) {
  return p.temperature <= 0.0f && !p.ban && !p.use_mask &&
         p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f && p.repetition_penalty == 1.0f;
}

// Multi-window prompt-lookup suffix matcher over fed + last_id.
// Tries suffix windows W = 6, 4 in descending order (W >= 4 avoids short-prompt false positives).
// Returns the number of drafted tokens written to out_draft (0 if no high-confidence match).
int match_prompt_lookup(const std::vector<int32_t>& fed, int32_t last_id, int max_k, bool allow_w3,
                        const std::vector<int32_t>& stop_ids, int32_t* out_draft, int* out_win) {
  (void)allow_w3;
  if (max_k <= 0) return 0;
  const size_t n = fed.size();
  constexpr size_t kMaxScan = 32768;
  constexpr int kWindows[2] = {6, 4};
  auto is_stop = [&](int32_t id) { return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end(); };

  for (int w : kWindows) {
    if (w == 3 && !allow_w3) continue;
    const int min_cont = (w >= 4) ? 1 : 2;
    if (n < static_cast<size_t>(w + min_cont)) continue;
    const size_t min_end = std::max(static_cast<size_t>(w - 1), n > kMaxScan ? n - kMaxScan : size_t{0});
    const size_t max_end = n - 1 - static_cast<size_t>(min_cont);
    if (max_end < min_end) continue;
    for (size_t end_idx = max_end + 1; end_idx-- > min_end;) {
      if (fed[end_idx] != last_id) continue;
      bool match = true;
      for (int j = 1; j < w; ++j) {
        if (fed[end_idx - static_cast<size_t>(j)] != fed[n - static_cast<size_t>(j)]) {
          match = false;
          break;
        }
      }
      if (!match) continue;
      const int avail = static_cast<int>(n - (end_idx + 1));
      const int w_cap = (w >= 4) ? max_k : std::min(max_k, 4);
      int k_out = std::min(w_cap, avail);
      for (int i = 0; i < k_out; ++i) {
        const int32_t tok = fed[end_idx + 1 + static_cast<size_t>(i)];
        out_draft[i] = tok;
        if (is_stop(tok)) {
          k_out = i + 1;
          break;
        }
      }
      if (out_win) *out_win = w;
      return k_out;
    }
  }
  return 0;
}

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
  if (commit_stream_) (void)commit_stream_->synchronize();
  if (stream_) (void)stream_->synchronize();
  commit_pending_ = false;
  graphs_.clear();
  spec_graphs_.clear();
  mtp_sync_graphs_.clear();
  verify_graphs_.clear();
  spec_draft_graphs_.clear();
  spec_verify_graphs_.clear();
  batch_draft_graphs_.clear();
  batch_verify_graphs_.clear();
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
  // int32: row_seq, row_logit, row_ntok, row_npast [rows]; row_tok0 [rows + 1]; tok_row, tok_pos, input_ids [tokens]
  const size_t bytes = align256((5 * static_cast<size_t>(rows) + 1 + 3 * static_cast<size_t>(tokens)) * 4);
  TS_ASSIGN_OR_RETURN(a->dev, dev_.alloc(bytes));
  TS_ASSIGN_OR_RETURN(a->host, dev_.alloc(bytes, backend::MemoryKind::kHostPinned));
  std::memset(a->host.data(), 0, bytes);
  TS_RETURN_IF_ERROR(dev_.copy_to_device(a->dev, 0, a->host.data(), bytes));
  bind_batch(a, static_cast<size_t>(rows), static_cast<size_t>(tokens));
  return Status::ok();
}

// Spec graphs are keyed by batch and draft length, so each replay sees the same offsets.
// Speculation starts without waiting, so failed steps must drain shared staging buffers before returning.
// Keep the two head fields first and input_ids last (verify produces those on device).
void StepCore::bind_batch(Batch* a, size_t rows, size_t tokens) {
  auto at = [&](const backend::Buffer& b, size_t i) {
    return b.as<int32_t>() + (i < 5 ? i * rows : 5 * rows + 1 + (i - 5) * tokens);
  };
  a->view.row_seq = at(a->dev, 0);
  a->view.row_npast = a->d_npast = at(a->dev, 3);
  a->view.row_ntok = at(a->dev, 2);
  a->view.row_logit = at(a->dev, 1);
  a->view.row_tok0 = at(a->dev, 4);
  a->view.tok_row = at(a->dev, 5);
  a->view.tok_pos = a->d_pos = at(a->dev, 6);
  a->view.input_ids = a->d_ids = at(a->dev, 7);
  a->h_seq = at(a->host, 0);
  a->h_npast = at(a->host, 3);
  a->h_ntok = at(a->host, 2);
  a->h_logit = at(a->host, 1);
  a->h_tok0 = at(a->host, 4);
  a->h_row = at(a->host, 5);
  a->h_pos = at(a->host, 6);
  a->h_ids = at(a->host, 7);
}

Status StepCore::upload_metadata(Batch& a, const int32_t* end) {
  const size_t bytes = static_cast<size_t>(end - a.h_seq) * sizeof(int32_t);
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(a.dev, 0, a.host.data(), bytes, *stream_));
  metadata_bytes_ += bytes;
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
  spec_max_batch_ = 1;
  prompt_lookup_ = opt_.spec_prompt_lookup;
  if (const int pl_env = static_cast<int>(env_int("TS_PROMPT_LOOKUP", -1)); pl_env >= 0) {
    prompt_lookup_ = (pl_env != 0);
  }
  const bool has_mtp = model_.forward->has_mtp();
  const bool has_block = model_.forward->has_block_draft();
  const bool has_spec = has_mtp || has_block;
  const int spec_slots = std::max(1, max_draft());
  if (has_spec) {
    spec_max_batch_ = std::min(opt_.max_batch, 8);
    if (fixed_view_.stride > 0) {
      size_t free_b = 0, total_b = 0;
      if (dev_.memory_usage(&free_b, &total_b).is_ok()) {
        const backend::DeviceInfo& di = dev_.info();
        const size_t spec_reserve =
            (di.arch.rfind("apple", 0) == 0 || di.integrated) ? (size_t{2} << 30) : (size_t{8} << 30);
        while (spec_max_batch_ > 1 &&
               static_cast<size_t>(spec_max_batch_) * static_cast<size_t>(spec_slots) * fixed_view_.stride +
                       spec_reserve >
                   free_b) {
          spec_max_batch_ /= 2;
        }
      }
    }
  }
  const int verify_rows = std::max(opt_.max_batch, spec_max_batch_ * (kMaxMtpDraft + 1));
  if (has_spec) {
    limits_.max_tokens = std::max(limits_.max_tokens, verify_rows);
    // Size forward head scratch for up to 32 verify rows so speculative verify
    // runs lm_head in one call even when opt_.max_batch is small.
    limits_.max_rows = std::max(limits_.max_rows, std::min(verify_rows, 32));
  }
  TS_RETURN_IF_ERROR(alloc(&logits_, static_cast<size_t>(verify_rows) * static_cast<size_t>(shape_.logits_ld) * 4));
  TS_RETURN_IF_ERROR(alloc(&out_token_, B * 4));
  TS_RETURN_IF_ERROR(init_batch(&pf_, opt_.max_batch, limits_.max_tokens));
  TS_RETURN_IF_ERROR(init_batch(&dec_, opt_.max_batch, opt_.max_batch));
  TS_RETURN_IF_ERROR(init_batch(&head_, verify_rows, verify_rows));
  if (has_spec) {
    if (has_mtp) TS_RETURN_IF_ERROR(init_batch(&mtp_sync_, opt_.max_batch, limits_.max_tokens));
    for (int j = 0; j < kMaxMtpDraft; ++j) TS_RETURN_IF_ERROR(init_batch(&mtp_[j], spec_max_batch_, spec_max_batch_));
    if (fixed_view_.stride > 0)
      TS_RETURN_IF_ERROR(alloc(
          &spec_fixed_,
          static_cast<size_t>(spec_max_batch_) * static_cast<size_t>(spec_slots) * fixed_view_.stride));
    const size_t spec_id_bytes = static_cast<size_t>(2 * spec_max_batch_ * (kMaxMtpDraft + 1)) * 4;
    TS_RETURN_IF_ERROR(alloc(&spec_ids_, spec_id_bytes));
    TS_ASSIGN_OR_RETURN(h_spec_ids_, dev_.alloc(align256(spec_id_bytes), backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(h_spec_rng_, dev_.alloc(align256(S * sizeof(uint64_t)), backend::MemoryKind::kHostPinned));
  }
  if (model_.forward->supports_images()) {
    TS_RETURN_IF_ERROR(alloc(&pf_embed_row_, static_cast<size_t>(limits_.max_tokens) * 4));
    TS_RETURN_IF_ERROR(alloc(&pf_pos3_, static_cast<size_t>(limits_.max_tokens) * 3 * 4));
  }
  {
    Limits sampler_limits = limits_;
    sampler_limits.max_rows = opt_.max_batch;
    Status s = model_.forward->allocate(dev_, *stream_, limits_);
    if (s.is_ok()) s = model_.sampler->allocate(dev_, *stream_, sampler_limits, shape_);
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
  {
    const Status s = kv_.init_pool(dev_, stream_.get());
    const Status y = sync();
    TS_RETURN_IF_ERROR(s);
    TS_RETURN_IF_ERROR(y);
  }
  return Status::ok();
}

// Only a synchronize tells that queued work failed; after that nothing on this stream can be trusted.
Status StepCore::sync() {
  Status s = stream_->synchronize();
  if (commit_pending_ && commit_stream_) {
    Status cs = commit_stream_->synchronize();
    commit_pending_ = false;
    if (s.is_ok()) s = cs;
  }
  if (!s.is_ok() && lost_.is_ok()) {
    lost_ = s.with_context("the device is lost");
    TS_LOG_ERROR("lm: %s", lost_.to_string().c_str());
  }
  return s;
}

bool StepCore::ensure_commit_stream() {
  if (commit_async_disabled_) return false;
  if (commit_stream_ && ev_commit_done_) return true;
  auto cs = dev_.create_stream();
  if (!cs.is_ok()) {
    commit_async_disabled_ = true;
    return false;
  }
  auto ev = dev_.create_event(false);
  if (!ev.is_ok()) {
    commit_async_disabled_ = true;
    return false;
  }
  commit_stream_ = std::move(cs).value();
  ev_commit_done_ = std::move(ev).value();
  return true;
}

Status StepCore::finish_async_commit() {
  Status rs = ev_commit_done_->record(*commit_stream_);
  if (!rs.is_ok()) {
    commit_async_disabled_ = true;
    return commit_stream_->synchronize();
  }
  commit_pending_ = true;
  return Status::ok();
}

Status StepCore::wait_pending_commit() {
  if (!commit_pending_) return Status::ok();
  Status s = ev_commit_done_->wait_on(*stream_);
  if (!s.is_ok()) {
    commit_async_disabled_ = true;
    Status sy = commit_stream_->synchronize();
    commit_pending_ = false;
    return sy;
  }
  commit_pending_ = false;
  return Status::ok();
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
  // Offset-one MTP reserves the last KV layer. It never writes position zero,
  // and plain decode can skip draft rows. Reused blocks can contain another
  // sequence's target KV, so restore the fresh-pool state on admission.
  if (s.is_ok() && model_.forward->has_mtp() && !model_.forward->has_block_draft() &&
      model_.forward->mtp_pos_offset() == 1 && kv_.view().layers > 0)
    s = kv_.clear_layer(dev_, *stream_, seq, kv_.view().layers - 1);
  if (s.is_ok()) s = dev_.fill_bytes_async(last_err_, (S + i) * 4, 0, 4, *stream_);
  if (s.is_ok() && fixed_.valid()) s = dev_.fill_bytes_async(fixed_, i * fixed_view_.stride, 0, fixed_view_.stride, *stream_);
  if (s.is_ok()) s = model_.sampler->reset(*stream_, seq);
  const Status y = sync();  // also after an error: the slot and its blocks go back
  return s.is_ok() ? y : s;
}

Status StepCore::remove_sequence(int seq) {
  if (!in_use(seq)) return invalid_argument("sequence %d is not in use", seq);
  const Status s = lost_.is_ok() ? sync() : lost_;  // no queued work may use the blocks when they are handed out again
  const Seq& st = seqs_[static_cast<size_t>(seq)];
  if (st.lookup_hits > 0) {
    TS_LOG_REQUEST("lm: seq %d prompt-lookup: %llu hits, %llu accepted (of %llu drafted)", seq,
                   static_cast<unsigned long long>(st.lookup_hits),
                   static_cast<unsigned long long>(st.lookup_accepted),
                   static_cast<unsigned long long>(st.lookup_drafted));
  }
  if (st.spec_rounds > 0) {
    TS_LOG_INFO("lm: seq %d spec: %llu rounds, %llu tokens (tau=%.2f)", seq,
                static_cast<unsigned long long>(st.spec_rounds),
                static_cast<unsigned long long>(st.spec_committed),
                static_cast<double>(st.spec_committed) / static_cast<double>(st.spec_rounds));
  }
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
  TS_RETURN_IF_ERROR(model_.forward->sync_seq_history(*stream_, seq, st.fed));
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
  const bool mark = params.repetition_penalty != 1.0f;
  const Status s = restart_history(seq, mark);
  if (!s.is_ok()) st.broken = true;  // the history may be half made
  // A speculative step can rebind pf_ over the final history upload, even if add_prompt failed.
  if (mark && lost_.is_ok()) TS_RETURN_IF_ERROR(sync());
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
  a.host_row_seq = b.h_seq;
  a.host_row_npast = b.h_npast;
  a.host_row_ntok = b.h_ntok;
  a.host_row_tok0 = b.h_tok0;
  a.host_row_logit = b.h_logit;
  a.host_input_ids = b.h_ids;
  a.logits = head ? logits_.as<float>() : nullptr;
  a.capture_drafter = model_.forward && model_.forward->has_block_draft();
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
  if (!s.is_ok()) {
    st.broken = true;
    if (lost_.is_ok()) TS_RETURN_IF_ERROR(sync());
  }
  return s;
}

Status StepCore::run_prefill(int seq, const int32_t* ids, int n, bool want_logits, StepTokens* out, const AfterChunk& after_chunk) {
  Seq& st = seqs_[static_cast<size_t>(seq)];
  backend::Stream& s = *stream_;
  for (int t0 = 0; t0 < n;) {
    const int T = std::min(opt_.prefill_chunk, n - t0);
    const bool sample = out && t0 + T == n;
    TS_RETURN_IF_ERROR(sync());  // the staging block is reused
    bind_batch(&pf_, 1, T);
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
    TS_RETURN_IF_ERROR(upload_metadata(pf_, pf_.h_ids + T));
    // Stage sample params and mtp_sync_kv metadata right after chunk-start sync() while the stream is idle,
    // avoiding mid-stream H2D copies behind a full 40-layer forward pass.
    if (sample) {
      const size_t pb = model_.sampler->params_bytes();
      uint8_t* hp = h_params_.as<uint8_t>() + static_cast<size_t>(opt_.max_batch) * pb;
      model_.sampler->encode(st.params, hp);
      TS_RETURN_IF_ERROR(dev_.copy_to_device_async(params_pf_, 0, hp, pb, s));
    }
    const bool native_mtp = model_.forward->has_mtp() && !model_.forward->has_block_draft();
    const int mtp_mt = native_mtp ? T - 1 : 0;
    const int mtp_poff = native_mtp ? model_.forward->mtp_pos_offset() : 0;
    if (mtp_poff == 1 && st.npast > 0) {
      // The first token of a continuation pairs with the preceding chunk's
      // final hidden row. Keep its metadata separate from the T-1 pairs below.
      Batch& anchor = mtp_[0];
      bind_batch(&anchor, 1, 1);
      anchor.h_seq[0] = seq;
      anchor.h_npast[0] = st.npast;
      anchor.h_ntok[0] = 1;
      anchor.h_tok0[0] = 0;
      anchor.h_tok0[1] = 1;
      anchor.h_logit[0] = -1;
      anchor.h_row[0] = 0;
      anchor.h_pos[0] = st.npast;
      anchor.h_ids[0] = ids[t0];
      TS_RETURN_IF_ERROR(upload_metadata(anchor, anchor.h_ids + 1));
      const ForwardArgs ma = forward_args(anchor, 1, 1, false, st.npast + 1, false);
      TS_RETURN_IF_ERROR(model_.forward->mtp_sync_kv(s, ma, seq));
    }
    const bool do_mtp_sync = (mtp_mt > 0 && st.npast + mtp_poff + mtp_mt <= st.cap);
    if (do_mtp_sync) {
      bind_batch(&mtp_sync_, 1, mtp_mt);
      mtp_sync_.h_seq[0] = seq;
      mtp_sync_.h_npast[0] = st.npast + mtp_poff;
      mtp_sync_.h_ntok[0] = mtp_mt;
      mtp_sync_.h_tok0[0] = 0;
      mtp_sync_.h_tok0[1] = mtp_mt;
      mtp_sync_.h_logit[0] = -1;
      for (int i = 0; i < mtp_mt; ++i) {
        mtp_sync_.h_row[i] = 0;
        mtp_sync_.h_pos[i] = st.npast + i + mtp_poff;
        mtp_sync_.h_ids[i] = ids[t0 + i + 1];
      }
      TS_RETURN_IF_ERROR(upload_metadata(mtp_sync_, mtp_sync_.h_ids + mtp_mt));
    }
    ForwardArgs a = forward_args(pf_, 1, T, false, st.npast + T, sample);
    a.prefill_state_only = !sample && !after_chunk;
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
    TS_RETURN_IF_ERROR(model_.forward->prepare_step(s, a));
    TS_RETURN_IF_ERROR(wait_pending_commit());
    TS_RETURN_IF_ERROR(model_.forward->forward(s, a));
    if (native_mtp && (sample || mtp_poff == 1))
      TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(s, seq, T - 1));
    if (sample) {
      const SampleArgs sa = sample_args(a, params_pf_.data());
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, sa));
      TS_RETURN_IF_ERROR(model_.ops->step_end(s, 1, a.step.row_seq, sa.out_token, last_err_.as<int32_t>(), nullptr, nullptr, nullptr));
    }
    if (do_mtp_sync) {
      ForwardArgs ma = forward_args(mtp_sync_, 1, mtp_mt, false, st.npast + mtp_poff + mtp_mt, false);
      TS_RETURN_IF_ERROR(model_.forward->mtp_sync_kv(s, ma));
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
    dec_.h_ids[b] = live ? st->last_id : 0;
    model_.sampler->encode(live ? st->params : SampleParams{}, h_params_.as<uint8_t>() + static_cast<size_t>(b) * pb);
  }
  dec_.h_tok0[dec_.rows_cap] = n;
  if (rows_hook_) rows_hook_(dec_.h_seq, dec_.h_tok0, dec_.h_ntok);
  // The kernels trust these arrays; a replayed step changes only positions and ids.
  TS_RETURN_IF_ERROR(blocks::attn_check_rows(dec_.rows_cap, B, opt_.max_seqs, dec_.h_seq, dec_.h_tok0, dec_.h_ntok));
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(dec_.dev, 0, dec_.host.data(), dec_.host.size(), *stream_));
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(params_dec_, 0, h_params_.data(), static_cast<size_t>(opt_.max_batch) * pb, *stream_));
  TS_RETURN_IF_ERROR(model_.ops->gather_inputs(*stream_, B, dec_.view.row_seq, last_err_.as<int32_t>(), dec_.d_ids));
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
  ++graph_captures_;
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
    if (lost_.is_ok()) TS_RETURN_IF_ERROR(sync());
  }
  return s;
}

Status StepCore::run_decode(const std::vector<int>& seqs, const std::vector<bool>& want_logits, StepTokens* out) {
  bool batch_reset = false;
  if (seqs != dec_seqs_) {
    dec_seqs_.clear();
    TS_RETURN_IF_ERROR(set_batch(seqs));
    batch_reset = true;
  }
  int len = 1;
  for (int q : seqs) len = std::max(len, seqs_[static_cast<size_t>(q)].npast + 1);
  const int kvb = kv_bucket(len, opt_.max_context);
  if (!batch_reset) {
    for (size_t i = 0; i < seqs.size(); ++i) {
      const Seq& st = seqs_[static_cast<size_t>(seqs[i])];
      dec_.h_npast[i] = st.npast;
      dec_.h_ids[i] = st.last_id;
    }
  }
  const ForwardArgs prep_args = forward_args(dec_, dec_rows_, dec_rows_, true, kvb, true);
  const bool mtp = model_.forward->has_mtp() && !model_.forward->has_block_draft();
  if (mtp && dec_rows_ == 1 && model_.forward->sync_mtp_on_decode()) {
    // Draft zero would pair the previous hidden state with last_id at npast. Reuse the
    // live device row before step_end advances it, using the KV-only prefill path.
    if (opt_.graphs && model_.forward->supports_graphs() && !model_.forward->needs_host_verify_ids()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * mg, mtp_sync_graph(-(seqs[0] + 1), kvb));
      TS_RETURN_IF_ERROR(mg->launch(*stream_));
    } else {
      const ForwardArgs ma = forward_args(dec_, 1, 1, false, kvb, false);
      TS_RETURN_IF_ERROR(model_.forward->mtp_sync_kv(*stream_, ma, seqs[0]));
    }
  }
  TS_RETURN_IF_ERROR(wait_pending_commit());
  if (opt_.graphs && model_.forward->supports_graphs()) {
    TS_ASSIGN_OR_RETURN(backend::Graph * g, graph(dec_rows_, kvb));
    TS_RETURN_IF_ERROR(model_.forward->prepare_step(*stream_, prep_args));
    TS_RETURN_IF_ERROR(g->launch(*stream_));
  } else {
    TS_RETURN_IF_ERROR(model_.forward->prepare_step(*stream_, prep_args));
    TS_RETURN_IF_ERROR(enqueue_decode(dec_rows_, kvb));
  }
  for (int q : seqs) {
    Seq& st = seqs_[static_cast<size_t>(q)];
    st.npast += 1;
    st.fed.push_back(st.last_id);
  }
  TS_RETURN_IF_ERROR(read_step(seqs, want_logits, out));
  if (mtp) {
    for (size_t i = 0; i < seqs.size(); ++i) {
      TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(*stream_, seqs[i], static_cast<int>(i)));
    }
  }
  return Status::ok();
}

Status StepCore::enqueue_speculate(int k, int kv_len, bool greedy) {
  backend::Stream& s = *stream_;
  const bool couple = !greedy && model_.sampler->supports_spec_rng();
  if (model_.forward->has_block_draft()) {
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
    BlockDraftArgs bda;
    bda.step = mtp_[0].view;
    bda.step.rows = 1;
    bda.step.tokens = 1;
    bda.step.decode = true;
    bda.step.kv_len = kv_len;
    bda.seqs = seq_view_;
    bda.kv = kv_.view();
    bda.anchor_ids = spec_ids_.as<int32_t>();
    bda.k = k;
    bda.out_ids = spec_ids_.as<int32_t>() + 1;
    TS_RETURN_IF_ERROR(model_.forward->draft_block(s, bda));
  } else {
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
    for (int j = 0; j < k; ++j) {
      MtpDraftArgs ma;
      ma.step = mtp_[j].view;
      ma.step.input_ids = spec_ids_.as<int32_t>() + j;
      ma.step.rows = 1;
      ma.step.tokens = 1;
      ma.step.decode = true;
      ma.step.kv_len = kv_len;
      ma.seqs = seq_view_;
      ma.kv = kv_.view();
      ma.use_last_hidden = (j == 0);
      ma.logits = logits_.as<float>();
      ma.out_id = couple ? nullptr : (spec_ids_.as<int32_t>() + j + 1);
      TS_RETURN_IF_ERROR(model_.forward->mtp_draft(s, ma));
      if (couple) {
        SampleArgs dsa;
        dsa.step = mtp_[j].view;
        dsa.step.rows = 1;
        dsa.step.tokens = 1;
        dsa.seqs = seq_view_;
        dsa.logits = logits_.as<float>();
        dsa.params = params_pf_.data();
        dsa.out_token = spec_ids_.as<int32_t>() + j + 1;
        dsa.vocab_limit = model_.forward->draft_vocab();
        TS_RETURN_IF_ERROR(model_.sampler->sample(s, dsa));
      }
    }
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->restore_rng(s));
  }

  const int ntok = k + 1;
  ForwardArgs fa = forward_args(pf_, 1, ntok, false, kv_len, false);
  fa.step.input_ids = spec_ids_.as<int32_t>();
  fa.save_steps = spec_fixed_.valid() ? spec_fixed_.data() : nullptr;
  fa.save_step_stride = fixed_view_.stride;
  fa.save_max_steps = k;
  TS_RETURN_IF_ERROR(model_.forward->forward(s, fa));

  const int head_chunk = std::min(limits_.max_rows, 32);
  const bool can_skip_gather = (model_.forward->mtp_pos_offset() == 1);
  for (int off = 0; off < ntok; off += head_chunk) {
    const int n = std::min(head_chunk, ntok - off);
    ForwardArgs ha = forward_args(head_, n, n, true, kv_len, true);
    ha.step.row_seq = head_.view.row_seq + off;
    // Skip device gather when reading contiguous x_[0..ntok-1] on models whose head() accepts null row_logit
    // (NemoChonk and Qwen4). HybridForward::head -> blocks::head requires a non-null row_logit.
    ha.step.row_logit = (can_skip_gather && off == 0 && n == ntok) ? nullptr : (head_.view.row_logit + off);
    ha.logits = logits_.as<float>() + static_cast<size_t>(off) * shape_.logits_ld;
    TS_RETURN_IF_ERROR(model_.forward->head(s, ha));
  }

  const int target_off = kMaxMtpDraft + 1;
  if (greedy) {
    TS_RETURN_IF_ERROR(
        model_.forward->argmax_logits(s, logits_.as<float>(), ntok, shape_.logits_ld, spec_ids_.as<int32_t>() + target_off));
  } else {
    for (int r = 0; r < ntok; ++r) {
      SampleArgs sa;
      sa.step = head_.view;
      sa.step.rows = 1;
      sa.step.tokens = 1;
      sa.step.row_seq = head_.view.row_seq + r;
      sa.step.row_logit = head_.view.row_logit + r;
      sa.seqs = seq_view_;
      sa.logits = logits_.as<float>() + static_cast<size_t>(r) * shape_.logits_ld;
      sa.params = params_pf_.data();
      sa.out_token = spec_ids_.as<int32_t>() + target_off + r;
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, sa));
    }
  }
  return Status::ok();
}

Result<backend::Graph*> StepCore::spec_graph(int k, int kv_len, bool greedy) {
  const auto key = std::make_tuple(k, kv_len, greedy ? 1 : 0);
  auto it = spec_graphs_.find(key);
  if (it != spec_graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  ++graph_captures_;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = enqueue_speculate(k, kv_len, greedy);
  auto g = stream_->end_capture();  // always: the stream must leave the capture
  if (!s.is_ok()) return s.with_context("capturing a speculate graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  spec_graphs_[key] = std::move(g).value();
  return p;
}

Result<backend::Graph*> StepCore::mtp_sync_graph(int mt, int kv_len) {
  const auto key = std::make_pair(mt, kv_len);
  auto it = mtp_sync_graphs_.find(key);
  if (it != mtp_sync_graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  ++graph_captures_;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = mt < 0
                       ? model_.forward->mtp_sync_kv(*stream_, forward_args(dec_, 1, 1, false, kv_len, false), -(mt + 1))
                       : model_.forward->mtp_sync_kv(*stream_, forward_args(mtp_sync_, 1, mt, false, kv_len, false));
  auto g = stream_->end_capture();  // always: the stream must leave the capture
  if (!s.is_ok()) return s.with_context("capturing an mtp sync graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  mtp_sync_graphs_[key] = std::move(g).value();
  return p;
}

Status StepCore::enqueue_spec_draft(int k, int kv_len, bool greedy) {
  backend::Stream& s = *stream_;
  const bool couple = !greedy && model_.sampler->supports_spec_rng();
  if (model_.forward->has_block_draft()) {
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
    BlockDraftArgs bda;
    bda.step = mtp_[0].view;
    bda.step.rows = 1;
    bda.step.tokens = 1;
    bda.step.decode = true;
    bda.step.kv_len = kv_len;
    bda.seqs = seq_view_;
    bda.kv = kv_.view();
    bda.anchor_ids = spec_ids_.as<int32_t>();
    bda.k = k;
    bda.out_ids = spec_ids_.as<int32_t>() + 1;
    bda.host_anchor_ids = mtp_[0].h_ids;
    bda.host_row_seq = mtp_[0].h_seq;
    bda.host_row_npast = mtp_[0].h_npast;
    if (model_.forward->needs_host_verify_ids()) {
      bda.host_out_ids = h_spec_ids_.as<int32_t>() + 1;
    }
    return model_.forward->draft_block(s, bda);
  }
  if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
  for (int j = 0; j < k; ++j) {
    MtpDraftArgs ma;
    ma.step = mtp_[j].view;
    ma.step.input_ids = spec_ids_.as<int32_t>() + j;
    ma.step.rows = 1;
    ma.step.tokens = 1;
    ma.step.decode = true;
    ma.step.kv_len = kv_len;
    ma.seqs = seq_view_;
    ma.kv = kv_.view();
    ma.use_last_hidden = (j == 0);
    ma.logits = logits_.as<float>();
    ma.out_id = couple ? nullptr : (spec_ids_.as<int32_t>() + j + 1);
    TS_RETURN_IF_ERROR(model_.forward->mtp_draft(s, ma));
    if (couple) {
      SampleArgs dsa;
      dsa.step = mtp_[j].view;
      dsa.step.rows = 1;
      dsa.step.tokens = 1;
      dsa.seqs = seq_view_;
      dsa.logits = logits_.as<float>();
      dsa.params = params_pf_.data();
      dsa.out_token = spec_ids_.as<int32_t>() + j + 1;
      dsa.vocab_limit = model_.forward->draft_vocab();
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, dsa));
    }
  }
  if (couple) TS_RETURN_IF_ERROR(model_.sampler->restore_rng(s));
  return Status::ok();
}

Status StepCore::enqueue_spec_verify(int k, int kv_len, bool greedy) {
  backend::Stream& s = *stream_;
  const int ntok = k + 1;
  ForwardArgs fa = forward_args(pf_, 1, ntok, false, kv_len, false);
  fa.step.input_ids = spec_ids_.as<int32_t>();
  fa.save_steps = spec_fixed_.valid() ? spec_fixed_.data() : nullptr;
  fa.save_step_stride = fixed_view_.stride;
  fa.save_max_steps = k;
  TS_RETURN_IF_ERROR(model_.forward->forward(s, fa));

  const int head_chunk = std::min(limits_.max_rows, 32);
  const bool can_skip_gather = (model_.forward->mtp_pos_offset() == 1);
  for (int off = 0; off < ntok; off += head_chunk) {
    const int n = std::min(head_chunk, ntok - off);
    ForwardArgs ha = forward_args(head_, n, n, true, kv_len, true);
    ha.step.row_seq = head_.view.row_seq + off;
    // Skip device gather when reading contiguous x_[0..ntok-1] on models whose head() accepts null row_logit
    // (NemoChonk and Qwen4). HybridForward::head -> blocks::head requires a non-null row_logit.
    ha.step.row_logit = (can_skip_gather && off == 0 && n == ntok) ? nullptr : (head_.view.row_logit + off);
    ha.logits = logits_.as<float>() + static_cast<size_t>(off) * shape_.logits_ld;
    TS_RETURN_IF_ERROR(model_.forward->head(s, ha));
  }

  const int target_off = kMaxMtpDraft + 1;
  if (greedy) {
    TS_RETURN_IF_ERROR(model_.forward->argmax_logits(s, logits_.as<float>(), ntok, shape_.logits_ld,
                                                     spec_ids_.as<int32_t>() + target_off));
  } else {
    for (int r = 0; r < ntok; ++r) {
      SampleArgs sa;
      sa.step = head_.view;
      sa.step.rows = 1;
      sa.step.tokens = 1;
      sa.step.row_seq = head_.view.row_seq + r;
      sa.step.row_logit = head_.view.row_logit + r;
      sa.seqs = seq_view_;
      sa.logits = logits_.as<float>() + static_cast<size_t>(r) * shape_.logits_ld;
      sa.params = params_pf_.data();
      sa.out_token = spec_ids_.as<int32_t>() + target_off + r;
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, sa));
    }
  }
  return Status::ok();
}

Result<backend::Graph*> StepCore::spec_draft_graph(int k, int kv_len, bool greedy) {
  const auto key = std::make_tuple(k, kv_len, greedy ? 1 : 0);
  auto it = spec_draft_graphs_.find(key);
  if (it != spec_draft_graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  ++graph_captures_;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = enqueue_spec_draft(k, kv_len, greedy);
  auto g = stream_->end_capture();
  if (!s.is_ok()) return s.with_context("capturing a spec draft graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  spec_draft_graphs_[key] = std::move(g).value();
  return p;
}

Result<backend::Graph*> StepCore::spec_verify_graph(int k, int kv_len, bool greedy) {
  const auto key = std::make_tuple(k, kv_len, greedy ? 1 : 0);
  auto it = spec_verify_graphs_.find(key);
  if (it != spec_verify_graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  ++graph_captures_;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = enqueue_spec_verify(k, kv_len, greedy);
  auto g = stream_->end_capture();
  if (!s.is_ok()) return s.with_context("capturing a spec verify graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  spec_verify_graphs_[key] = std::move(g).value();
  return p;
}

Status StepCore::speculate(int seq, int k, const std::vector<int32_t>& stop_ids, std::vector<int32_t>* out_ids,
                           uint32_t* out_err) {
  if (!lost_.is_ok()) return lost_;
  const int max_k = max_draft();
  if (max_k <= 0) return unimplemented("speculate: model has no speculative drafter");
  TS_RETURN_IF_ERROR(check(seq));
  Seq& st = seqs_[static_cast<size_t>(seq)];
  if (!st.sampled) return invalid_argument("speculate: sequence %d has not sampled yet", seq);
  if (st.params.use_mask) return invalid_argument("speculate: sequence %d has an active allow mask", seq);
  if (k < 1 || k > max_k || !out_ids || !out_err)
    return invalid_argument("speculate: k=%d (1..%d)", k, max_k);
  if (st.npast + k + 1 > st.cap)
    return invalid_argument("speculate: position %d + %d exceeds cap %d", st.npast, k + 1, st.cap);

  Status s = run_speculate(seq, k, stop_ids, out_ids, out_err);
  if (!s.is_ok()) {
    dec_seqs_.clear();
    st.broken = true;
    if (lost_.is_ok()) TS_RETURN_IF_ERROR(sync());
  }
  return s;
}

Status StepCore::run_speculate(int seq, int k, const std::vector<int32_t>& stop_ids, std::vector<int32_t>* out_ids,
                               uint32_t* out_err) {
  Seq& st = seqs_[static_cast<size_t>(seq)];
  dec_seqs_.clear();
  backend::Stream& s = *stream_;
  auto is_stop = [&](int32_t id) { return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end(); };

  // 0. Zero-cost multi-window prompt-lookup drafter (only active when enabled via --spec-tokens=auto or TS_PROMPT_LOOKUP=1).
  int k_eff = k;
  int lookup_win = 0;
  bool use_lookup = false;
  int32_t lookup_draft[kMaxMtpDraft];
  if (prompt_lookup_) {
    const int max_lookup_k = std::min(max_draft(), st.cap - st.npast - 1);
    const bool allow_w3 = (st.lookup_w3_cooldown <= 0);
    if (st.lookup_w3_cooldown > 0) --st.lookup_w3_cooldown;
    const int k_lookup = match_prompt_lookup(st.fed, st.last_id, max_lookup_k, allow_w3, stop_ids, lookup_draft, &lookup_win);
    if (k_lookup >= 1) {
      use_lookup = true;
      k_eff = k_lookup;
    }
  }

  // 1-3. Stage draft (skipped on prompt-lookup hit), verify forward, and verify head metadata.
  const int ntok = k_eff + 1;
  const int poff = model_.forward->mtp_pos_offset();
  int32_t* h_spec_all = h_spec_ids_.as<int32_t>();
  int32_t* h_draft = h_spec_all + 1;
  const int target_off = kMaxMtpDraft + 1;
  int32_t* h_target = h_spec_all + target_off;

  const bool has_block = model_.forward->has_block_draft();
  const bool host_verify = model_.forward->needs_host_verify_ids();
  const bool host_block_draft = has_block && host_verify;
  const bool sync_lookup_anchor = use_lookup && !has_block && poff == 1;
  if (!use_lookup || sync_lookup_anchor) {
    const int n_mtp = (use_lookup || has_block) ? 1 : k_eff;
    for (int j = 0; j < n_mtp; ++j) {
      const int mpos = has_block ? st.npast : std::max(0, st.npast - 1 + poff + j);
      bind_batch(&mtp_[j], 1, 1);
      mtp_[j].h_seq[0] = seq;
      mtp_[j].h_npast[0] = mpos;
      mtp_[j].h_ntok[0] = 1;
      mtp_[j].h_tok0[0] = 0;
      mtp_[j].h_tok0[1] = 1;
      mtp_[j].h_logit[0] = 0;
      mtp_[j].h_row[0] = 0;
      mtp_[j].h_pos[0] = mpos;
      mtp_[j].h_ids[0] = st.last_id;
      if (!host_block_draft) {
        TS_RETURN_IF_ERROR(upload_metadata(mtp_[j], mtp_[j].h_ids + 1));
      }
    }
    if (!use_lookup && !host_block_draft) {
      TS_RETURN_IF_ERROR(dev_.copy_to_device_async(spec_ids_, 0, mtp_[0].h_ids, 4, s));
    }
  }
  if (use_lookup) {
    h_spec_all[0] = st.last_id;
    for (int j = 0; j < k_eff; ++j) h_draft[j] = lookup_draft[j];
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(spec_ids_, 0, h_spec_all, static_cast<size_t>(ntok) * 4, s));
  }

  bind_batch(&pf_, 1, ntok);
  pf_.h_seq[0] = seq;
  pf_.h_npast[0] = st.npast;
  pf_.h_ntok[0] = ntok;
  pf_.h_tok0[0] = 0;
  pf_.h_tok0[1] = ntok;
  pf_.h_logit[0] = -1;
  for (int i = 0; i < ntok; ++i) {
    pf_.h_row[i] = 0;
    pf_.h_pos[i] = st.npast + i;
  }
  if (use_lookup) {
    pf_.h_ids[0] = st.last_id;
    for (int j = 0; j < k_eff; ++j) pf_.h_ids[1 + j] = lookup_draft[j];
  }
  bind_batch(&head_, ntok, ntok);
  for (int r = 0; r < ntok; ++r) {
    head_.h_seq[r] = seq;
    head_.h_logit[r] = r;
  }
  TS_RETURN_IF_ERROR(upload_metadata(pf_, pf_.h_ids));
  TS_RETURN_IF_ERROR(upload_metadata(head_, head_.h_logit + ntok));

  const int kvb = kv_bucket(st.npast + ntok, opt_.max_context);
  const bool greedy = can_fast_argmax(st.params);
  const bool couple = !greedy && model_.sampler->supports_spec_rng();
  if (!greedy) {
    const size_t pb = model_.sampler->params_bytes();
    uint8_t* hp = h_params_.as<uint8_t>() + static_cast<size_t>(opt_.max_batch) * pb;
    model_.sampler->encode(st.params, hp);
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(params_pf_, 0, hp, pb, s));
  }

  if (use_lookup) {
    // Offset-one MTP normally fills P during the first draft. Lookup skips it,
    // and commit starts at P+1. Use the previous hidden state before verification.
    if (sync_lookup_anchor) {
      const ForwardArgs ma = forward_args(mtp_[0], 1, 1, false, kvb, false);
      TS_RETURN_IF_ERROR(model_.forward->mtp_sync_kv(s, ma, seq));
    }
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
    if (host_verify) {
      ForwardArgs fa = forward_args(pf_, 1, ntok, false, kvb, false);
      TS_RETURN_IF_ERROR(model_.forward->prepare_step(s, fa));
    }
    TS_RETURN_IF_ERROR(wait_pending_commit());
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * vg, spec_verify_graph(k_eff, kvb, greedy));
      TS_RETURN_IF_ERROR(vg->launch(s));
    } else {
      TS_RETURN_IF_ERROR(enqueue_spec_verify(k_eff, kvb, greedy));
    }
  } else if (host_verify) {
    // Two-phase graphed speculate: Phase 1 graph (k MTP drafts) -> D2H sync -> prepare_step (PLE) -> Phase 2 graph.
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * dg, spec_draft_graph(k_eff, kvb, greedy));
      TS_RETURN_IF_ERROR(dg->launch(s));
    } else {
      TS_RETURN_IF_ERROR(enqueue_spec_draft(k_eff, kvb, greedy));
    }
    if (!host_block_draft) {
      TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_draft, spec_ids_, 4, static_cast<size_t>(k_eff) * 4, s));
      TS_RETURN_IF_ERROR(sync());
    }
    pf_.h_ids[0] = st.last_id;
    for (int j = 0; j < k_eff; ++j) pf_.h_ids[1 + j] = h_draft[j];
    ForwardArgs fa = forward_args(pf_, 1, ntok, false, kvb, false);
    TS_RETURN_IF_ERROR(model_.forward->prepare_step(s, fa));
    TS_RETURN_IF_ERROR(wait_pending_commit());
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * vg, spec_verify_graph(k_eff, kvb, greedy));
      TS_RETURN_IF_ERROR(vg->launch(s));
    } else {
      TS_RETURN_IF_ERROR(enqueue_spec_verify(k_eff, kvb, greedy));
    }
  } else {
    TS_RETURN_IF_ERROR(wait_pending_commit());
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * g, spec_graph(k_eff, kvb, greedy));
      TS_RETURN_IF_ERROR(g->launch(s));
    } else {
      TS_RETURN_IF_ERROR(enqueue_speculate(k_eff, kvb, greedy));
    }
  }

  // 4. Greedy / Gumbel-coupled stochastic verification (all sampled on GPU; one tiny sync per round).
  out_ids->clear();
  *out_err = 0;
  const size_t S = static_cast<size_t>(opt_.max_seqs);
  if (couple) {
    TS_RETURN_IF_ERROR(model_.sampler->copy_saved_rng_to_host(s, h_spec_rng_.as<uint64_t>(), opt_.max_seqs));
  }
  if (!use_lookup && !host_verify) {
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_draft, spec_ids_, 4, static_cast<size_t>(k_eff) * 4, s));
  }
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_target, spec_ids_, static_cast<size_t>(target_off) * 4,
                                             static_cast<size_t>(ntok) * 4, s));
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_last_.as<uint32_t>() + S + static_cast<size_t>(seq), last_err_,
                                             (S + static_cast<size_t>(seq)) * 4, 4, s));
  TS_RETURN_IF_ERROR(sync());
  maybe_recycle_stream();
  *out_err = h_last_.as<uint32_t>()[S + static_cast<size_t>(seq)];
  if (*out_err != 0) {
    if (couple) {
      TS_RETURN_IF_ERROR(model_.sampler->set_rng_step(s, seq, h_spec_rng_.as<uint64_t>()[static_cast<size_t>(seq)]));
    }
    TS_RETURN_IF_ERROR(model_.forward->sync_seq_history(s, seq, st.fed));
    out_ids->push_back(h_target[0]);
    return Status::ok();
  }
  int a = 0;
  while (a < k_eff && h_target[a] == h_draft[a]) {
    out_ids->push_back(h_draft[a]);
    if (is_stop(h_draft[a])) break;
    ++a;
  }
  if (out_ids->empty() || !is_stop(out_ids->back())) {
    out_ids->push_back(h_target[a]);
  }

  // 5. Commit GDN state, hidden state, RNG counter, and sequence bookkeeping for the m committed tokens.
  const int m = static_cast<int>(out_ids->size());
  st.spec_rounds += 1;
  st.spec_committed += static_cast<uint64_t>(m);
  if (use_lookup) {
    st.lookup_hits += 1;
    st.lookup_drafted += static_cast<uint64_t>(k_eff);
    st.lookup_accepted += static_cast<uint64_t>(m - 1);
    if (lookup_win == 3 && m - 1 <= 1) st.lookup_w3_cooldown = 16;
  }
  if (couple) {
    TS_RETURN_IF_ERROR(
        model_.sampler->set_rng_step(s, seq, h_spec_rng_.as<uint64_t>()[static_cast<size_t>(seq)] + static_cast<uint64_t>(m)));
  }
  if (spec_fixed_.valid() && fixed_.valid()) {
    TS_RETURN_IF_ERROR(wait_pending_commit());
    // Overlap fixed-state commit on commit_stream_ with commit_verify_hidden + mtp_sync_kv on *stream_.
    // sync() above already completed spec_fixed_ on the GPU.
    const bool use_async_commit = ensure_commit_stream();
    backend::Stream& commit_s = use_async_commit ? *commit_stream_ : s;
    bool launched_commit = false;
    if (model_.forward->uses_gdn_replay()) {
      const int seq_arr[1] = {seq};
      const int m_arr[1] = {m};
      TS_RETURN_IF_ERROR(model_.forward->commit_fixed_states(commit_s, fixed_.data(), fixed_view_.stride,
                                                             spec_fixed_.data(), fixed_view_.stride, k_eff, seq_arr,
                                                             m_arr, 1));
      launched_commit = true;
    } else if (m - 1 < k_eff) {
      TS_RETURN_IF_ERROR(dev_.copy_device_async(fixed_, static_cast<size_t>(seq) * fixed_view_.stride, spec_fixed_,
                                                static_cast<size_t>(m - 1) * fixed_view_.stride, fixed_view_.stride,
                                                commit_s));
      launched_commit = true;
    }
    if (use_async_commit && launched_commit) {
      TS_RETURN_IF_ERROR(finish_async_commit());
    }
  }
  if (!has_block) {
    TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(s, seq, m - 1));
    if (m >= 2 && st.npast + poff + (m - 1) <= st.cap) {
      // Dedicated mtp_sync_ staging buffer: the round readback sync() above guarantees any previous
      // round's mtp_sync_kv DMA has completed, and the next round does not touch mtp_sync_ until after
      // its own readback sync(). No trailing sync() is needed.
      const int mt = m - 1;
      bind_batch(&mtp_sync_, 1, mt);
      mtp_sync_.h_seq[0] = seq;
      mtp_sync_.h_npast[0] = st.npast + poff;
      mtp_sync_.h_ntok[0] = mt;
      mtp_sync_.h_tok0[0] = 0;
      mtp_sync_.h_tok0[1] = mt;
      mtp_sync_.h_logit[0] = -1;
      for (int i = 0; i < mt; ++i) {
        mtp_sync_.h_row[i] = 0;
        mtp_sync_.h_pos[i] = st.npast + poff + i;
        mtp_sync_.h_ids[i] = (*out_ids)[static_cast<size_t>(i)];
      }
      TS_RETURN_IF_ERROR(upload_metadata(mtp_sync_, mtp_sync_.h_ids + mt));
      if (opt_.graphs && model_.forward->supports_graphs() && !host_verify) {
        const int sync_kvb = kv_bucket(st.npast + poff + mt, opt_.max_context);
        TS_ASSIGN_OR_RETURN(backend::Graph * mg, mtp_sync_graph(mt, sync_kvb));
        TS_RETURN_IF_ERROR(mg->launch(s));
      } else {
        ForwardArgs ma = forward_args(mtp_sync_, 1, mt, false, st.npast + poff + mt, false);
        TS_RETURN_IF_ERROR(model_.forward->mtp_sync_kv(s, ma));
      }
    }
  }
  st.fed.push_back(st.last_id);
  for (int i = 0; i < m - 1; ++i) st.fed.push_back((*out_ids)[static_cast<size_t>(i)]);
  TS_RETURN_IF_ERROR(model_.forward->sync_seq_history(s, seq, st.fed));
  st.npast += m;
  st.last_id = out_ids->back();
  h_last_.as<int32_t>()[static_cast<size_t>(seq)] = st.last_id;
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(last_err_, static_cast<size_t>(seq) * 4,
                                               h_last_.as<int32_t>() + static_cast<size_t>(seq), 4, s));
  return Status::ok();
}

Status StepCore::enqueue_verify_batch(int B, int k, int kv_len, bool all_greedy) {
  backend::Stream& s = *stream_;
  const int ntok_per = k + 1;
  const int ntok_tot = B * ntok_per;

  // 1. Batched MTP or block draft: all B sequences in parallel (captured inside the same graph).
  const bool couple = !all_greedy && model_.sampler->supports_spec_rng();
  if (model_.forward->has_block_draft()) {
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
    BlockDraftArgs bda;
    bda.step = mtp_[0].view;
    bda.step.rows = B;
    bda.step.tokens = B;
    bda.step.decode = true;
    bda.step.kv_len = kv_len;
    bda.seqs = seq_view_;
    bda.kv = kv_.view();
    bda.anchor_ids = spec_ids_.as<int32_t>();
    bda.k = k;
    bda.out_ids = spec_ids_.as<int32_t>() + B;
    TS_RETURN_IF_ERROR(model_.forward->draft_block(s, bda));
  } else {
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
    for (int j = 0; j < k; ++j) {
      MtpDraftArgs ma;
      ma.step = mtp_[j].view;
      ma.step.input_ids = spec_ids_.as<int32_t>() + j * B;
      ma.step.rows = B;
      ma.step.tokens = B;
      ma.step.decode = true;
      ma.step.kv_len = kv_len;
      ma.seqs = seq_view_;
      ma.kv = kv_.view();
      ma.use_last_hidden = (j == 0);
      ma.logits = logits_.as<float>();
      ma.out_id = couple ? nullptr : (spec_ids_.as<int32_t>() + (j + 1) * B);
      TS_RETURN_IF_ERROR(model_.forward->mtp_draft(s, ma));
      if (couple) {
        SampleArgs dsa;
        dsa.step = mtp_[j].view;
        dsa.step.rows = B;
        dsa.step.tokens = B;
        dsa.seqs = seq_view_;
        dsa.logits = logits_.as<float>();
        dsa.params = params_dec_.data();
        dsa.out_token = spec_ids_.as<int32_t>() + (j + 1) * B;
        dsa.vocab_limit = model_.forward->draft_vocab();
        TS_RETURN_IF_ERROR(model_.sampler->sample(s, dsa));
      }
    }
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->restore_rng(s));
  }
  // Device-side transpose [k+1][B] -> pf_.d_ids[B][k+1] (zero host sync between draft and verify).
  TS_RETURN_IF_ERROR(model_.forward->transpose_ids(s, spec_ids_.as<int32_t>(), pf_.d_ids, ntok_per, B));

  ForwardArgs fa = forward_args(pf_, B, ntok_tot, false, kv_len, false);
  fa.save_steps = spec_fixed_.valid() ? spec_fixed_.data() : nullptr;
  fa.save_step_stride = fixed_view_.stride;
  fa.save_max_steps = k;
  TS_RETURN_IF_ERROR(model_.forward->forward(s, fa));

  const int head_chunk = std::min(limits_.max_rows, 32);
  for (int off = 0; off < ntok_tot; off += head_chunk) {
    const int n = std::min(head_chunk, ntok_tot - off);
    ForwardArgs ha = forward_args(head_, n, n, true, kv_len, true);
    ha.step.row_seq = head_.view.row_seq + off;
    ha.step.row_logit = head_.view.row_logit + off;
    ha.logits = logits_.as<float>() + static_cast<size_t>(off) * shape_.logits_ld;
    TS_RETURN_IF_ERROR(model_.forward->head(s, ha));
  }

  const int target_off = spec_max_batch_ * (kMaxMtpDraft + 1);
  if (all_greedy) {
    TS_RETURN_IF_ERROR(model_.forward->argmax_logits(s, logits_.as<float>(), ntok_tot, shape_.logits_ld,
                                                     spec_ids_.as<int32_t>() + target_off));
  } else {
    // Position-major logits layout [k+1][B][logits_ld]: each position t has B distinct seq slots,
    // so all B sequences sample in parallel in just k+1 launches instead of B*(k+1) serialized launches.
    for (int t = 0; t < ntok_per; ++t) {
      const int off = t * B;
      SampleArgs sa;
      sa.step = head_.view;
      sa.step.rows = B;
      sa.step.tokens = B;
      sa.step.row_seq = head_.view.row_seq + off;
      sa.step.row_logit = head_.view.row_logit + off;
      sa.seqs = seq_view_;
      sa.logits = logits_.as<float>() + static_cast<size_t>(off) * shape_.logits_ld;
      sa.params = params_dec_.data();
      sa.out_token = spec_ids_.as<int32_t>() + target_off + off;
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, sa));
    }
  }
  return Status::ok();
}

Result<backend::Graph*> StepCore::verify_graph(int B, int k, int kv_len, bool all_greedy) {
  const auto key = std::make_tuple(B, k, kv_len, all_greedy ? 1 : 0);
  auto it = verify_graphs_.find(key);
  if (it != verify_graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  ++graph_captures_;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = enqueue_verify_batch(B, k, kv_len, all_greedy);
  auto g = stream_->end_capture();  // always: the stream must leave the capture
  if (!s.is_ok()) return s.with_context("capturing a batched verify graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  verify_graphs_[key] = std::move(g).value();
  return p;
}

Status StepCore::enqueue_batch_draft(int B, int k, int kv_len, bool all_greedy) {
  backend::Stream& s = *stream_;
  const int ntok_per = k + 1;
  const bool couple = !all_greedy && model_.sampler->supports_spec_rng();
  if (model_.forward->has_block_draft()) {
    if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
    const bool host_block = model_.forward->needs_host_verify_ids();
    BlockDraftArgs bda;
    bda.step = mtp_[0].view;
    bda.step.rows = B;
    bda.step.tokens = B;
    bda.step.decode = true;
    bda.step.kv_len = kv_len;
    bda.seqs = seq_view_;
    bda.kv = kv_.view();
    bda.anchor_ids = spec_ids_.as<int32_t>();
    bda.k = k;
    bda.out_ids = spec_ids_.as<int32_t>() + B;
    bda.host_anchor_ids = mtp_[0].h_ids;
    bda.host_row_seq = mtp_[0].h_seq;
    bda.host_row_npast = mtp_[0].h_npast;
    if (host_block) {
      bda.host_out_ids = h_spec_ids_.as<int32_t>() + B;
    }
    TS_RETURN_IF_ERROR(model_.forward->draft_block(s, bda));
    if (host_block) return Status::ok();
    return model_.forward->transpose_ids(s, spec_ids_.as<int32_t>(), pf_.d_ids, ntok_per, B);
  }
  if (couple) TS_RETURN_IF_ERROR(model_.sampler->save_rng(s));
  for (int j = 0; j < k; ++j) {
    MtpDraftArgs ma;
    ma.step = mtp_[j].view;
    ma.step.input_ids = spec_ids_.as<int32_t>() + j * B;
    ma.step.rows = B;
    ma.step.tokens = B;
    ma.step.decode = true;
    ma.step.kv_len = kv_len;
    ma.seqs = seq_view_;
    ma.kv = kv_.view();
    ma.use_last_hidden = (j == 0);
    ma.logits = logits_.as<float>();
    ma.out_id = couple ? nullptr : (spec_ids_.as<int32_t>() + (j + 1) * B);
    TS_RETURN_IF_ERROR(model_.forward->mtp_draft(s, ma));
    if (couple) {
      SampleArgs dsa;
      dsa.step = mtp_[j].view;
      dsa.step.rows = B;
      dsa.step.tokens = B;
      dsa.seqs = seq_view_;
      dsa.logits = logits_.as<float>();
      dsa.params = params_dec_.data();
      dsa.out_token = spec_ids_.as<int32_t>() + (j + 1) * B;
      dsa.vocab_limit = model_.forward->draft_vocab();
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, dsa));
    }
  }
  if (couple) TS_RETURN_IF_ERROR(model_.sampler->restore_rng(s));
  return model_.forward->transpose_ids(s, spec_ids_.as<int32_t>(), pf_.d_ids, ntok_per, B);
}

Status StepCore::enqueue_batch_verify(int B, int k, int kv_len, bool all_greedy) {
  backend::Stream& s = *stream_;
  const int ntok_per = k + 1;
  const int ntok_tot = B * ntok_per;
  ForwardArgs fa = forward_args(pf_, B, ntok_tot, false, kv_len, false);
  fa.save_steps = spec_fixed_.valid() ? spec_fixed_.data() : nullptr;
  fa.save_step_stride = fixed_view_.stride;
  fa.save_max_steps = k;
  TS_RETURN_IF_ERROR(model_.forward->forward(s, fa));

  const int head_chunk = std::min(limits_.max_rows, 32);
  for (int off = 0; off < ntok_tot; off += head_chunk) {
    const int n = std::min(head_chunk, ntok_tot - off);
    ForwardArgs ha = forward_args(head_, n, n, true, kv_len, true);
    ha.step.row_seq = head_.view.row_seq + off;
    ha.step.row_logit = head_.view.row_logit + off;
    ha.logits = logits_.as<float>() + static_cast<size_t>(off) * shape_.logits_ld;
    TS_RETURN_IF_ERROR(model_.forward->head(s, ha));
  }

  const int target_off = spec_max_batch_ * (kMaxMtpDraft + 1);
  if (all_greedy) {
    TS_RETURN_IF_ERROR(model_.forward->argmax_logits(s, logits_.as<float>(), ntok_tot, shape_.logits_ld,
                                                     spec_ids_.as<int32_t>() + target_off));
  } else {
    for (int t = 0; t < ntok_per; ++t) {
      const int off = t * B;
      SampleArgs sa;
      sa.step = head_.view;
      sa.step.rows = B;
      sa.step.tokens = B;
      sa.step.row_seq = head_.view.row_seq + off;
      sa.step.row_logit = head_.view.row_logit + off;
      sa.seqs = seq_view_;
      sa.logits = logits_.as<float>() + static_cast<size_t>(off) * shape_.logits_ld;
      sa.params = params_dec_.data();
      sa.out_token = spec_ids_.as<int32_t>() + target_off + off;
      TS_RETURN_IF_ERROR(model_.sampler->sample(s, sa));
    }
  }
  return Status::ok();
}

Result<backend::Graph*> StepCore::batch_draft_graph(int B, int k, int kv_len, bool all_greedy) {
  const auto key = std::make_tuple(B, k, kv_len, all_greedy ? 1 : 0);
  auto it = batch_draft_graphs_.find(key);
  if (it != batch_draft_graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  ++graph_captures_;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = enqueue_batch_draft(B, k, kv_len, all_greedy);
  auto g = stream_->end_capture();
  if (!s.is_ok()) return s.with_context("capturing a batched draft graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  batch_draft_graphs_[key] = std::move(g).value();
  return p;
}

Result<backend::Graph*> StepCore::batch_verify_graph(int B, int k, int kv_len, bool all_greedy) {
  const auto key = std::make_tuple(B, k, kv_len, all_greedy ? 1 : 0);
  auto it = batch_verify_graphs_.find(key);
  if (it != batch_verify_graphs_.end()) return it->second.get();
  TS_RETURN_IF_ERROR(sync());
  ++graph_captures_;
  TS_RETURN_IF_ERROR(stream_->begin_capture());
  const Status s = enqueue_batch_verify(B, k, kv_len, all_greedy);
  auto g = stream_->end_capture();
  if (!s.is_ok()) return s.with_context("capturing a batched verify-only graph");
  if (!g.is_ok()) return g.status();
  backend::Graph* p = g.value().get();
  batch_verify_graphs_[key] = std::move(g).value();
  return p;
}

Status StepCore::speculate_batch(const std::vector<int>& seqs, int k, const std::vector<int32_t>& stop_ids,
                                 std::vector<std::vector<int32_t>>* out_ids, std::vector<uint32_t>* out_errs) {
  if (seqs.empty() || !out_ids || !out_errs) return invalid_argument("speculate_batch: empty batch");
  if (seqs.size() == 1) {
    out_ids->assign(1, {});
    out_errs->assign(1, 0);
    return speculate(seqs[0], k, stop_ids, &(*out_ids)[0], &(*out_errs)[0]);
  }
  if (!lost_.is_ok()) return lost_;
  const int max_k = max_draft();
  if (max_k <= 0) return unimplemented("speculate_batch: model has no speculative drafter");
  const int B = static_cast<int>(seqs.size());
  if (B > spec_max_batch_) return invalid_argument("speculate_batch: batch %d exceeds max %d", B, spec_max_batch_);
  if (k < 1 || k > max_k) return invalid_argument("speculate_batch: k=%d (1..%d)", k, max_k);

  for (int b = 0; b < B; ++b) {
    TS_RETURN_IF_ERROR(check(seqs[static_cast<size_t>(b)]));
    const Seq& st = seqs_[static_cast<size_t>(seqs[static_cast<size_t>(b)])];
    if (!st.sampled) return invalid_argument("speculate_batch: sequence %d has not sampled yet", seqs[static_cast<size_t>(b)]);
    if (st.params.use_mask)
      return invalid_argument("speculate_batch: sequence %d has an active allow mask", seqs[static_cast<size_t>(b)]);
    if (st.npast + k + 1 > st.cap)
      return invalid_argument("speculate_batch: sequence %d position %d + %d exceeds cap %d", seqs[static_cast<size_t>(b)],
                              st.npast, k + 1, st.cap);
    if (std::find(seqs.begin(), seqs.begin() + static_cast<long>(b), seqs[static_cast<size_t>(b)]) !=
        seqs.begin() + static_cast<long>(b))
      return invalid_argument("speculate_batch: sequence %d appears twice in the batch", seqs[static_cast<size_t>(b)]);
  }

  Status s = run_speculate_batch(seqs, k, stop_ids, out_ids, out_errs);
  if (!s.is_ok()) {
    dec_seqs_.clear();
    for (int q : seqs) seqs_[static_cast<size_t>(q)].broken = true;
    if (lost_.is_ok()) TS_RETURN_IF_ERROR(sync());
  }
  return s;
}

Status StepCore::run_speculate_batch(const std::vector<int>& seqs, int k, const std::vector<int32_t>& stop_ids,
                                     std::vector<std::vector<int32_t>>* out_ids, std::vector<uint32_t>* out_errs) {
  const int B = static_cast<int>(seqs.size());
  int max_kv = 1;
  bool all_greedy = true;
  for (int b = 0; b < B; ++b) {
    const Seq& st = seqs_[static_cast<size_t>(seqs[static_cast<size_t>(b)])];
    max_kv = std::max(max_kv, st.npast + k + 1);
    if (!can_fast_argmax(st.params)) all_greedy = false;
  }

  dec_seqs_.clear();
  backend::Stream& s = *stream_;
  auto is_stop = [&](int32_t id) { return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end(); };
  const int ntok_per = k + 1;
  const int ntok_tot = B * ntok_per;
  const int kvb = kv_bucket(max_kv, opt_.max_context);

  // 1. Upload draft + verify + head + sampler metadata asynchronously (no mid-round sync).
  const bool has_block = model_.forward->has_block_draft();
  const int poff = model_.forward->mtp_pos_offset();
  const int n_mtp = has_block ? 1 : k;
  for (int j = 0; j < n_mtp; ++j) {
    bind_batch(&mtp_[j], B, B);
    for (int b = 0; b < B; ++b) {
      const int sq = seqs[static_cast<size_t>(b)];
      const int mpos = has_block ? seqs_[static_cast<size_t>(sq)].npast
                                 : std::max(0, seqs_[static_cast<size_t>(sq)].npast - 1 + poff + j);
      mtp_[j].h_seq[b] = sq;
      mtp_[j].h_npast[b] = mpos;
      mtp_[j].h_ntok[b] = 1;
      mtp_[j].h_tok0[b] = b;
      mtp_[j].h_logit[b] = b;
      mtp_[j].h_row[b] = b;
      mtp_[j].h_pos[b] = mpos;
      mtp_[j].h_ids[b] = seqs_[static_cast<size_t>(sq)].last_id;
    }
    mtp_[j].h_tok0[B] = B;
    TS_RETURN_IF_ERROR(upload_metadata(mtp_[j], mtp_[j].h_ids + B));
  }
  TS_RETURN_IF_ERROR(dev_.copy_to_device_async(spec_ids_, 0, mtp_[0].h_ids, static_cast<size_t>(B) * 4, s));

  bind_batch(&pf_, B, ntok_tot);
  for (int b = 0; b < B; ++b) {
    const int sq = seqs[static_cast<size_t>(b)];
    const Seq& st = seqs_[static_cast<size_t>(sq)];
    pf_.h_seq[b] = sq;
    pf_.h_npast[b] = st.npast;
    pf_.h_ntok[b] = ntok_per;
    pf_.h_tok0[b] = b * ntok_per;
    pf_.h_logit[b] = -1;
    for (int j = 0; j < ntok_per; ++j) {
      pf_.h_row[b * ntok_per + j] = b;
      pf_.h_pos[b * ntok_per + j] = st.npast + j;
    }
  }
  pf_.h_tok0[B] = ntok_tot;
  // Position-major head layout: row (t * B + b) gathers hidden token (b * ntok_per + t) for seqs[b].
  bind_batch(&head_, ntok_tot, ntok_tot);
  for (int t = 0; t < ntok_per; ++t) {
    for (int b = 0; b < B; ++b) {
      head_.h_seq[t * B + b] = seqs[static_cast<size_t>(b)];
      head_.h_logit[t * B + b] = b * ntok_per + t;
    }
  }
  TS_RETURN_IF_ERROR(upload_metadata(pf_, pf_.h_ids));
  TS_RETURN_IF_ERROR(upload_metadata(head_, head_.h_logit + ntok_tot));

  const size_t pb = model_.sampler->params_bytes();
  if (!all_greedy) {
    for (int b = 0; b < B; ++b) {
      model_.sampler->encode(seqs_[static_cast<size_t>(seqs[static_cast<size_t>(b)])].params,
                             h_params_.as<uint8_t>() + static_cast<size_t>(b) * pb);
    }
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(params_dec_, 0, h_params_.data(), static_cast<size_t>(B) * pb, s));
  }

  int32_t* h_draft_kb = h_spec_ids_.as<int32_t>() + B;
  const int target_off = spec_max_batch_ * (kMaxMtpDraft + 1);
  int32_t* h_target = h_spec_ids_.as<int32_t>() + target_off;

  // 2. Single CUDA graph (or two-phase graphed for host-PLE models like Qwen4): k batched MTP drafts -> transpose -> verify.
  const bool host_verify = model_.forward->needs_host_verify_ids();
  if (host_verify) {
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * dg, batch_draft_graph(B, k, kvb, all_greedy));
      TS_RETURN_IF_ERROR(dg->launch(s));
    } else {
      TS_RETURN_IF_ERROR(enqueue_batch_draft(B, k, kvb, all_greedy));
    }
    if (!has_block) {
      TS_RETURN_IF_ERROR(
          dev_.copy_to_host_async(h_draft_kb, spec_ids_, static_cast<size_t>(B) * 4, static_cast<size_t>(k * B) * 4, s));
      TS_RETURN_IF_ERROR(sync());
    }
    for (int b = 0; b < B; ++b) {
      const int sq = seqs[static_cast<size_t>(b)];
      pf_.h_ids[b * ntok_per + 0] = seqs_[static_cast<size_t>(sq)].last_id;
      for (int j = 0; j < k; ++j) pf_.h_ids[b * ntok_per + 1 + j] = h_draft_kb[j * B + b];
    }
    ForwardArgs fa = forward_args(pf_, B, ntok_tot, false, kvb, false);
    TS_RETURN_IF_ERROR(model_.forward->prepare_step(s, fa));
    TS_RETURN_IF_ERROR(wait_pending_commit());
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * vg, batch_verify_graph(B, k, kvb, all_greedy));
      TS_RETURN_IF_ERROR(vg->launch(s));
    } else {
      TS_RETURN_IF_ERROR(enqueue_batch_verify(B, k, kvb, all_greedy));
    }
  } else {
    TS_RETURN_IF_ERROR(wait_pending_commit());
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * g, verify_graph(B, k, kvb, all_greedy));
      TS_RETURN_IF_ERROR(g->launch(s));
    } else {
      TS_RETURN_IF_ERROR(enqueue_verify_batch(B, k, kvb, all_greedy));
    }
  }

  const size_t S = static_cast<size_t>(opt_.max_seqs);
  const bool couple = !all_greedy && model_.sampler->supports_spec_rng();
  if (couple) {
    TS_RETURN_IF_ERROR(model_.sampler->copy_saved_rng_to_host(s, h_spec_rng_.as<uint64_t>(), opt_.max_seqs));
  }
  if (!host_verify) {
    TS_RETURN_IF_ERROR(
        dev_.copy_to_host_async(h_draft_kb, spec_ids_, static_cast<size_t>(B) * 4, static_cast<size_t>(k * B) * 4, s));
  }
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_target, spec_ids_, static_cast<size_t>(target_off) * 4,
                                             static_cast<size_t>(ntok_tot) * 4, s));
  TS_RETURN_IF_ERROR(dev_.copy_to_host_async(h_last_.data(), last_err_, 0, S * 8, s));
  TS_RETURN_IF_ERROR(sync());
  maybe_recycle_stream();

  // 5. Accept/reject per sequence (target is position-major [t * B + b]), restore GDN checkpoints, commit hidden states.
  out_ids->assign(static_cast<size_t>(B), {});
  out_errs->assign(static_cast<size_t>(B), 0);
  const bool use_replay = spec_fixed_.valid() && fixed_.valid() && model_.forward->uses_gdn_replay();
  bool any_replay = false;
  int replay_seqs[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  int replay_m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool any_mtp_sync = false;
  bool any_last_update = false;
  int sync_max_kv = 1;
  int sync_tokens = 0;
  if (!has_block) bind_batch(&mtp_sync_, B, ntok_tot);
  for (int b = 0; b < B; ++b) {
    const int sq = seqs[static_cast<size_t>(b)];
    Seq& st = seqs_[static_cast<size_t>(sq)];
    const uint32_t err = h_last_.as<uint32_t>()[S + static_cast<size_t>(sq)];
    (*out_errs)[static_cast<size_t>(b)] = err;
    auto& ids_b = (*out_ids)[static_cast<size_t>(b)];
    if (!has_block) {
      mtp_sync_.h_seq[b] = -1;
      mtp_sync_.h_npast[b] = 0;
      mtp_sync_.h_ntok[b] = 0;
      mtp_sync_.h_tok0[b] = b * ntok_per;
      mtp_sync_.h_logit[b] = -1;
      for (int i = 0; i < ntok_per; ++i) {
        mtp_sync_.h_row[b * ntok_per + i] = -1;
        mtp_sync_.h_pos[b * ntok_per + i] = 0;
        mtp_sync_.h_ids[b * ntok_per + i] = 0;
      }
    }
    if (err != 0) {
      if (couple) {
        TS_RETURN_IF_ERROR(model_.sampler->set_rng_step(s, sq, h_spec_rng_.as<uint64_t>()[static_cast<size_t>(sq)]));
      }
      TS_RETURN_IF_ERROR(model_.forward->sync_seq_history(s, sq, st.fed));
      ids_b.push_back(h_target[b]);
      continue;
    }
    int a = 0;
    while (a < k && h_target[a * B + b] == h_draft_kb[a * B + b]) {
      const int32_t d = h_draft_kb[a * B + b];
      ids_b.push_back(d);
      if (is_stop(d)) break;
      ++a;
    }
    if (ids_b.empty() || !is_stop(ids_b.back())) {
      ids_b.push_back(h_target[a * B + b]);
    }
    const int m = static_cast<int>(ids_b.size());
    if (couple) {
      TS_RETURN_IF_ERROR(
          model_.sampler->set_rng_step(s, sq, h_spec_rng_.as<uint64_t>()[static_cast<size_t>(sq)] + static_cast<uint64_t>(m)));
    }
    if (use_replay) {
      replay_seqs[b] = sq;
      replay_m[b] = m;
      any_replay = true;
    } else if (m - 1 < k && spec_fixed_.valid() && fixed_.valid()) {
      TS_RETURN_IF_ERROR(dev_.copy_device_async(fixed_, static_cast<size_t>(sq) * fixed_view_.stride, spec_fixed_,
                                                static_cast<size_t>(b * k + (m - 1)) * fixed_view_.stride,
                                                fixed_view_.stride, s));
    }
    if (!has_block) {
      TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(s, sq, b * ntok_per + (m - 1)));
      if (m >= 2 && st.npast + poff + (m - 1) <= st.cap) {
        const int mt = m - 1;
        mtp_sync_.h_seq[b] = sq;
        mtp_sync_.h_npast[b] = st.npast + poff;
        mtp_sync_.h_ntok[b] = mt;
        for (int i = 0; i < mt; ++i) {
          mtp_sync_.h_row[b * ntok_per + i] = b;
          mtp_sync_.h_pos[b * ntok_per + i] = st.npast + poff + i;
          mtp_sync_.h_ids[b * ntok_per + i] = ids_b[static_cast<size_t>(i)];
        }
        sync_max_kv = std::max(sync_max_kv, st.npast + poff + mt);
        sync_tokens = b * ntok_per + mt;
        any_mtp_sync = true;
      }
    }
    st.fed.push_back(st.last_id);
    for (int i = 0; i < m - 1; ++i) st.fed.push_back(ids_b[static_cast<size_t>(i)]);
    TS_RETURN_IF_ERROR(model_.forward->sync_seq_history(s, sq, st.fed));
    st.npast += m;
    st.last_id = ids_b.back();
    h_last_.as<int32_t>()[static_cast<size_t>(sq)] = st.last_id;
    any_last_update = true;
  }
  if (use_replay && any_replay) {
    TS_RETURN_IF_ERROR(wait_pending_commit());
    const bool use_async_commit = ensure_commit_stream();
    backend::Stream& commit_s = use_async_commit ? *commit_stream_ : s;
    TS_RETURN_IF_ERROR(model_.forward->commit_fixed_states(commit_s, fixed_.data(), fixed_view_.stride,
                                                           spec_fixed_.data(), fixed_view_.stride, k, replay_seqs,
                                                           replay_m, B));
    if (use_async_commit) {
      TS_RETURN_IF_ERROR(finish_async_commit());
    }
  }
  if (any_mtp_sync) {
    mtp_sync_.h_tok0[B] = sync_tokens;
    TS_RETURN_IF_ERROR(upload_metadata(mtp_sync_, mtp_sync_.h_ids + sync_tokens));
    ForwardArgs ma = forward_args(mtp_sync_, B, sync_tokens, false, sync_max_kv, false);
    TS_RETURN_IF_ERROR(model_.forward->mtp_sync_kv(s, ma));
  }
  if (any_last_update) {
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(last_err_, 0, h_last_.data(), S * 4, s));
  }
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
  maybe_recycle_stream();
  return Status::ok();
}

void StepCore::maybe_recycle_stream() {
  ++token_reads_;
  if (recycle_every_ > 0 && token_reads_ % static_cast<uint64_t>(recycle_every_) == 0) {
    Status r = stream_->recycle();
    if (r.is_ok()) {
      ++recycles_;
    } else {
      // The step itself is complete and its tokens are good. A lost device shows at the next synchronize.
      TS_LOG_WARN("lm: replacing the stream failed (%s); it is tried again later", r.to_string().c_str());
    }
    if (commit_stream_ && !commit_pending_) {
      (void)commit_stream_->recycle();
    }
  }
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
      bind_batch(&head_, head_.rows_cap, head_.tokens_cap);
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
  if (!s.is_ok()) {
    st.broken = true;
    if (lost_.is_ok()) TS_RETURN_IF_ERROR(sync());
  }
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
    if (opt_.graphs && model_.forward->supports_graphs()) {
      TS_ASSIGN_OR_RETURN(backend::Graph * g, graph(dec_rows_, kvb));
      TS_RETURN_IF_ERROR(g->launch(*stream_));
    } else {
      TS_RETURN_IF_ERROR(enqueue_decode(dec_rows_, kvb));
    }
    for (size_t i = 0; i < seqs.size(); ++i) {
      Seq& st = seqs_[static_cast<size_t>(seqs[i])];
      // A subsequent prompt extension needs the hidden row of the forced token.
      if (model_.forward->has_mtp() && !model_.forward->has_block_draft() && model_.forward->mtp_pos_offset() == 1)
        TS_RETURN_IF_ERROR(model_.forward->commit_verify_hidden(*stream_, seqs[i], static_cast<int>(i)));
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
    if (lost_.is_ok()) TS_RETURN_IF_ERROR(sync());
  }
  return s;
}

Status StepCore::warm_graphs(int max_len) {
  if (!lost_.is_ok()) return lost_;
  if (!opt_.graphs || !model_.forward->supports_graphs()) return Status::ok();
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
  for (backend::Buffer* b :
       {&fixed_, &caps_, &last_err_, &logits_, &out_token_, &params_dec_, &params_pf_, &masks_, &lp_, &pf_.dev, &dec_.dev,
        &head_.dev, &mtp_sync_.dev}) {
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
