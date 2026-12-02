// Speculative-decoding support of model::Model:
// drafter captures on prefill chunks and verify steps, and the verify round with on-device acceptance and
// rollback of the target state.
#include <algorithm>
#include <cstring>

#include "kernels/misc/misc.h"
#include "kernels/moe/moe.h"
#include "kernels/sampling/sampling.h"
#include "blocks/inkling2/inkling2_mini.h"
#include "blocks/inkling2/proj.h"
#include "blocks/inkling2/verify_kernels.h"

namespace ts {
namespace model {

namespace misc = kernels::misc;
namespace sampling = kernels::sampling;

namespace {
size_t align256(size_t n) { return (n + 255) & ~size_t{255}; }
// Visits whose raw output is a drafter capture: tuple entries 5, 23, 41 = outputs of visits 4, 22, 40.
int capture_index(int visit) { return visit == 4 ? 0 : visit == 22 ? 1 : visit == 40 ? 2 : -1; }
}  // namespace

Result<backend::Buffer*> Inkling2MiniModel::find_alloc(const void* p, size_t* off) {
  for (backend::Buffer& b : allocs_) {
    const uint8_t* base = static_cast<const uint8_t*>(b.data());
    if (p >= base && static_cast<const uint8_t*>(p) < base + b.size()) {
      *off = static_cast<const uint8_t*>(p) - base;
      return &b;
    }
  }
  return internal_error("model: pointer is not inside a model allocation");
}

Status Inkling2MiniModel::set_capture(CaptureFn fn) {
  TS_RETURN_IF_ERROR(stream_->synchronize());
  if (fn && !cap_final_) {
    const size_t bytes = static_cast<size_t>(buf_.capacity_tokens) * kHidden * 2;
    for (int j = 0; j < 3; ++j) {
      TS_ASSIGN_OR_RETURN(void* p, alloc(bytes));
      cap_h_[j] = static_cast<uint16_t*>(p);
    }
    TS_ASSIGN_OR_RETURN(void* p, alloc(bytes));
    cap_final_ = static_cast<uint16_t*>(p);
    TS_RETURN_IF_ERROR(init_batch_arrays(&cap_head_, buf_.capacity_tokens, buf_.capacity_tokens));
    TS_RETURN_IF_ERROR(stream_->synchronize());
  }
  capture_fn_ = std::move(fn);
  verify_graphs_.clear();
  return Status::ok();
}

Status Inkling2MiniModel::capture_visit(int visit, const StepBatch& batch) {
  const int j = capture_index(visit);
  if (j < 0 || !cap_h_[j]) return Status::ok();
  const uint16_t* src = buf_.role[static_cast<int>(visit_info(visit).x_out)];
  return vkern::copy_rows(*stream_, src, cap_h_[j], batch.tokens);
}

Status Inkling2MiniModel::capture_prefill_chunk(int seq, int npast, int T) {
  BatchArrays& h = cap_head_;
  for (int i = 0; i < T; ++i) {
    h.h_row_seq[i] = seq;
    h.h_row_logit[i] = i;
  }
  TS_RETURN_IF_ERROR(upload_batch(&h, T, T));
  StepBatch hb = h.batch;
  hb.rows = T;
  hb.tokens = T;
  hb.decode = false;
  hb.max_kv_len = 1;
  misc::FinalArgs f;
  f.w = &dm_.weights;
  f.batch = &hb;
  f.buf = &buf_;
  f.out = cap_final_;
  TS_RETURN_IF_ERROR(misc::final_output(*stream_, f));
  CaptureView v;
  for (int j = 0; j < 3; ++j) v.h[j] = cap_h_[j];
  v.final_y = cap_final_;
  v.rows = 1;
  v.tokens = T;
  v.final_pos_major = false;
  v.verify = false;
  v.seq = {seq};
  v.npast = {npast};
  v.ntok = {T};
  v.tok0 = {0};
  v.d_row_seq = pf_.batch.row_seq;
  v.d_row_npast = pf_.batch.row_npast;
  v.d_tok_pos = pf_.batch.tok_pos;
  return capture_fn_(v);
}

Status Inkling2MiniModel::init_verify() {
  if (verify_ready_) return Status::ok();
  const int B = opt_.max_batch;
  const int maxtok = B * kMaxVerifyTokens;
  if (maxtok > buf_.capacity_tokens)
    return invalid_argument("model: verify needs %d token rows, the step buffers hold %d (raise prefill_chunk)", maxtok,
                            buf_.capacity_tokens);
  TS_RETURN_IF_ERROR(init_batch_arrays(&ver_, B, maxtok));
  TS_RETURN_IF_ERROR(init_batch_arrays(&ver_head_, maxtok, maxtok));
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(maxtok) * kLogitsLd * 2));
    ver_raw_ = static_cast<uint16_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(maxtok) * kLogitsLd * 4));
    ver_logits_ = static_cast<float*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(vkern::ring_save_bytes(opt_.kv_dtype, B, kMaxVerifyTokens)));
    ring_save_ = p;
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(B) * sizeof(SampleParams)));
    ver_params_ = static_cast<SampleParams*>(p);
  }
  int32_t** ints[] = {&ver_live_, &ver_out_, &ver_next_, &ver_accept_};
  for (int32_t** q : ints) {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(B) * 4));
    *q = static_cast<int32_t*>(p);
  }
  {
    TS_ASSIGN_OR_RETURN(void* p, alloc(static_cast<size_t>(B) * kMaxVerifyTokens * 4));
    ver_commit_ = static_cast<int32_t*>(p);
  }
  TS_ASSIGN_OR_RETURN(ver_host_, dev_.alloc(align256(static_cast<size_t>(B) * (kMaxVerifyTokens + 2) * 4 +
                                                       static_cast<size_t>(B) * sizeof(SampleParams)),
                                            backend::MemoryKind::kHostPinned));
  TS_RETURN_IF_ERROR(stream_->synchronize());
  verify_ready_ = true;
  return Status::ok();
}

Status Inkling2MiniModel::verify(const VerifyOptions& o, VerifyResult* r) {
  const int R = static_cast<int>(o.seqs.size());
  const int k = o.k, T = o.k + 1;
  if (R < 1 || R > opt_.max_batch) return invalid_argument("model::verify: %d rows (max %d)", R, opt_.max_batch);
  if (k < 1 || T > kMaxVerifyTokens) return invalid_argument("model::verify: k = %d not in 1..%d", k, kMaxVerifyTokens - 1);
  if (!o.drafts || o.drafts_ld < k) return invalid_argument("model::verify: drafts are null or drafts_ld < k");
  if (o.stop_ids.size() > static_cast<size_t>(vkern::kMaxStopIds))
    return invalid_argument("model::verify: %zu stop ids (max %d)", o.stop_ids.size(), vkern::kMaxStopIds);
  int max_end = 0;
  for (int b = 0; b < R; ++b) {
    const int s = o.seqs[b];
    if (s < 0 || s >= opt_.max_seqs || !seqs_[s].used || seqs_[s].npast < 1)
      return invalid_argument("model::verify: row %d: sequence %d is not admitted and prefilled", b, s);
    for (int j = 0; j < b; ++j)
      if (o.seqs[j] == s) return invalid_argument("model::verify: sequence %d appears twice", s);
    if (seqs_[s].npast + T > seqs_[s].cap)
      return out_of_range("model::verify: sequence %d: %d + %d tokens exceed the cap %d", s, seqs_[s].npast, T, seqs_[s].cap);
    if (seqs_[s].params.flags & sampling::kSampleUseMask)
      return invalid_argument("model::verify: sequence %d uses constrained sampling (no speculative decoding)", s);
    max_end = std::max(max_end, seqs_[s].npast + T);
  }
  TS_RETURN_IF_ERROR(init_verify());
  // ver_, ver_head_, and ver_host_ are owned exclusively by verify(), which always synchronizes before
  // returning; skipping an entry sync lets draft() and verify() pipeline back-to-back on the stream.
  backend::Stream& s = *stream_;

  // ---- batch: row b = sequence seqs[b], tokens b*T .. b*T+T-1 at positions n_b .. n_b+k ----
  BatchArrays& v = ver_;
  for (int b = 0; b < v.rows_cap; ++b) {
    const bool live = b < R;
    const int n = live ? seqs_[o.seqs[b]].npast : 0;
    v.h_row_seq[b] = live ? o.seqs[b] : -1;
    v.h_row_npast[b] = n;
    v.h_row_ntok[b] = live ? T : 0;
    v.h_row_tok0[b] = live ? b * T : R * T;
    v.h_row_logit[b] = live ? b * T + k : -1;
  }
  v.h_row_tok0[v.rows_cap] = R * T;
  v.h_row_tok0[R] = R * T;
  for (int t = 0; t < v.tokens_cap; ++t) {
    const bool live = t < R * T;
    v.h_tok_row[t] = live ? t / T : -1;
    v.h_tok_pos[t] = live ? seqs_[o.seqs[t / T]].npast + t % T : 0;
    v.h_input_ids[t] = 0;
    v.h_image_row[t] = -1;
  }
  TS_RETURN_IF_ERROR(upload_batch(&v, R, R * T));
  // head batch, position-major: head row i * R + b = token row b * T + i
  BatchArrays& hv = ver_head_;
  for (int i = 0; i < T; ++i)
    for (int b = 0; b < R; ++b) {
      hv.h_row_seq[i * R + b] = o.seqs[b];
      hv.h_row_logit[i * R + b] = b * T + i;
    }
  TS_RETURN_IF_ERROR(upload_batch(&hv, R * T, R * T));
  // sampler rows
  {
    uint8_t* hp = static_cast<uint8_t*>(ver_host_.data());
    SampleParams* sp = reinterpret_cast<SampleParams*>(hp);
    int32_t* live = reinterpret_cast<int32_t*>(hp + static_cast<size_t>(opt_.max_batch) * sizeof(SampleParams));
    // The rows keep the sequence's flags: kSampleBanThinking (reasoning hard off) holds at every verify
    // position, so a drafted <|content_thinking|> is simply rejected.
    for (int b = 0; b < R; ++b) {
      sp[b] = seqs_[o.seqs[b]].params;
      live[b] = o.seqs[b];
    }
    size_t off = 0;
    TS_ASSIGN_OR_RETURN(backend::Buffer * pb, find_alloc(ver_params_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(*pb, off, sp, static_cast<size_t>(R) * sizeof(SampleParams), s));
    TS_ASSIGN_OR_RETURN(backend::Buffer * lb, find_alloc(ver_live_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_device_async(*lb, off, live, static_cast<size_t>(R) * 4, s));
  }

  // ---- optional trace (stamp kernels after every launcher, as trace_decode) ----
  std::vector<std::pair<std::string, int>> labels;
  if (o.trace) {
    if (!trace_buf_) {
      TS_ASSIGN_OR_RETURN(void* p, alloc((2048 + 1) * 8));
      trace_buf_ = static_cast<uint64_t*>(p);
    }
    trace_labels_ = &labels;
    TS_RETURN_IF_ERROR(kern::stamp(s, trace_buf_));
  }
  struct TraceOff {
    Inkling2MiniModel* m;
    ~TraceOff() { m->trace_labels_ = nullptr; }
  } trace_off{this};

  const bool ring = max_end > kLocalRingTokens;
  int kvb = 64;
  while (kvb < max_end) kvb <<= 1;
  auto enqueue_body = [&]() -> Status {
    TS_RETURN_IF_ERROR(vkern::verify_inputs(s, R, T, v.batch.row_seq, last_tok_, o.drafts, o.drafts_ld,
                                            const_cast<int32_t*>(v.batch.input_ids)));

    // ---- ring rows the chunk overwrites ----
    vkern::RingArgs ra;
    ra.kv = kv_;
    ra.rows = R;
    ra.T = T;
    ra.row_seq = v.batch.row_seq;
    ra.row_npast = v.batch.row_npast;
    ra.accepted = ver_accept_;
    ra.save = ring_save_;
    if (ring) TS_RETURN_IF_ERROR(vkern::ring_save(s, ra));
    TS_RETURN_IF_ERROR(mark("verify_inputs_ring_save", -1));

    // ---- the target over the chunk ----
    StepBatch b = v.batch;
    b.rows = R;
    b.tokens = R * T;
    b.decode = false;
    b.max_kv_len = kvb;
    b.image_row = nullptr;
    const int moe_tile = (R * T <= kernels::moe::kMaxDecodeTokens) ? kMoeDecodeTile : kMoePrefillTile;
    buf_.dispatch.tile_tokens = moe_tile;
    buf_.dispatch.max_tiles = moe_max_tiles(R * T, moe_tile);
    capture_on_ = static_cast<bool>(capture_fn_);
    const Status vs = enqueue_visits(b, nullptr, kPartAll);
    capture_on_ = false;
    TS_RETURN_IF_ERROR(vs);
    StepBatch hb = hv.batch;
    hb.rows = R * T;
    hb.tokens = R * T;
    hb.decode = false;
    hb.max_kv_len = 1;
    uint16_t* final_rows = cap_final_ ? cap_final_ : buf_.u[0];  // u[0] is free after the visits
    {
      misc::FinalArgs f;
      f.w = &dm_.weights;
      f.batch = &hb;
      f.buf = &buf_;
      f.out = final_rows;
      TS_RETURN_IF_ERROR(misc::final_output(s, f));
      TS_RETURN_IF_ERROR(mark("final_output", -1));
    }
    if (capture_fn_) {
      CaptureView cv;
      for (int j = 0; j < 3; ++j) cv.h[j] = cap_h_[j];
      cv.final_y = final_rows;
      cv.rows = R;
      cv.tokens = R * T;
      cv.final_pos_major = true;
      cv.verify = true;
      for (int i = 0; i < R; ++i) {
        cv.seq.push_back(o.seqs[i]);
        cv.npast.push_back(seqs_[o.seqs[i]].npast);
        cv.ntok.push_back(T);
        cv.tok0.push_back(i * T);
      }
      cv.d_row_seq = v.batch.row_seq;
      cv.d_row_npast = v.batch.row_npast;
      cv.d_tok_pos = v.batch.tok_pos;
      TS_RETURN_IF_ERROR(capture_fn_(cv));
      TS_RETURN_IF_ERROR(mark("drafter_consume", -1));
    }
    {
      misc::HeadArgs h;
      h.w = &dm_.weights;
      h.y = final_rows;
      h.rows = R * T;
      h.raw = ver_raw_;
      h.logits = ver_logits_;
      TS_RETURN_IF_ERROR(misc::lm_head(s, h));
      TS_RETURN_IF_ERROR(mark("lm_head", -1));
    }

    // ---- acceptance: sample each position, accept while the sample equals the draft ----
    StepBatch sb = v.batch;
    sb.rows = R;
    sb.row_seq = ver_live_;
    for (int i = 0; i < T; ++i) {
      sampling::SampleArgs a;
      a.logits = ver_logits_ + static_cast<size_t>(i) * R * kLogitsLd;
      a.rows = R;
      a.batch = &sb;
      a.params = ver_params_;
      a.counts = counts_;
      a.seen = seen_;
      a.rng_step = rng_step_;
      a.bias_ids = bias_ids_;
      a.bias_values = bias_values_;
      a.allow_mask = nullptr;
      a.out_token = ver_out_;
      a.next_ids = ver_next_;
      a.seqs = seqtab_;
      a.ws = buf_.ws;
      TS_RETURN_IF_ERROR(sampling::sample(s, a));
      vkern::AcceptArgs ac;
      ac.rows = R;
      ac.T = T;
      ac.i = i;
      ac.live_seq = ver_live_;
      ac.out_token = ver_out_;
      ac.drafts = o.drafts;
      ac.drafts_ld = o.drafts_ld;
      ac.accepted = ver_accept_;
      ac.committed = ver_commit_;
      ac.last_tok = last_tok_;
      ac.tok_log = tok_log_;
      ac.tok_count = tok_count_;
      ac.log_cap = opt_.max_context;
      ac.n_stop = static_cast<int>(o.stop_ids.size());
      for (int j = 0; j < ac.n_stop; ++j) ac.stop[j] = o.stop_ids[j];
      TS_RETURN_IF_ERROR(vkern::accept(s, ac));
      TS_RETURN_IF_ERROR(mark("sample_accept", -1));
    }
    if (ring) TS_RETURN_IF_ERROR(vkern::ring_restore(s, ra));
    return Status::ok();
  };

  if (opt_.graphs && !o.trace) {
    const VerifyGraphKey key(R, k, kvb, ring, static_cast<bool>(capture_fn_), o.drafts, o.drafts_ld, o.stop_ids);
    auto it = verify_graphs_.find(key);
    if (it == verify_graphs_.end()) {
      TS_RETURN_IF_ERROR(s.synchronize());
      TS_RETURN_IF_ERROR(s.begin_capture());
      const Status st = enqueue_body();
      auto g = s.end_capture();
      if (!st.is_ok()) return st.with_context("verify graph capture");
      if (!g.is_ok()) return g.status();
      it = verify_graphs_.emplace(key, std::move(g).value()).first;
    }
    TS_RETURN_IF_ERROR(it->second->launch(s));
  } else {
    TS_RETURN_IF_ERROR(enqueue_body());
  }
  trace_labels_ = nullptr;

  // ---- read back the small results ----
  int32_t* hacc = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ver_host_.data()) +
                                             static_cast<size_t>(opt_.max_batch) * sizeof(SampleParams) +
                                             static_cast<size_t>(opt_.max_batch) * 4);
  int32_t* hcom = hacc + opt_.max_batch;
  uint32_t* herr = static_cast<uint32_t*>(h_last_.data()) + opt_.max_seqs;
  {
    size_t off = 0;
    TS_ASSIGN_OR_RETURN(backend::Buffer * ab, find_alloc(ver_accept_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(hacc, *ab, off, static_cast<size_t>(R) * 4, s));
    TS_ASSIGN_OR_RETURN(backend::Buffer * cb, find_alloc(ver_commit_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(hcom, *cb, off, static_cast<size_t>(R) * T * 4, s));
    TS_ASSIGN_OR_RETURN(backend::Buffer * eb, find_alloc(d_error_, &off));
    TS_RETURN_IF_ERROR(dev_.copy_to_host_async(herr, *eb, off, static_cast<size_t>(opt_.max_seqs) * 4, s));
  }
  if (o.logits) {
    std::vector<float> tmp(static_cast<size_t>(R) * T * kLogitsLd);
    size_t off = 0;
    TS_ASSIGN_OR_RETURN(backend::Buffer * lb, find_alloc(ver_logits_, &off));
    TS_RETURN_IF_ERROR(s.synchronize());
    TS_RETURN_IF_ERROR(dev_.copy_to_host(tmp.data(), *lb, off, tmp.size() * 4));
    o.logits->assign(static_cast<size_t>(R) * T * kVocab, 0.0f);
    for (int b2 = 0; b2 < R; ++b2)
      for (int i = 0; i < T; ++i)
        std::memcpy(o.logits->data() + (static_cast<size_t>(b2) * T + i) * kVocab,
                    tmp.data() + (static_cast<size_t>(i) * R + b2) * kLogitsLd, static_cast<size_t>(kVocab) * 4);
  }
  TS_RETURN_IF_ERROR(s.synchronize());
  if (o.trace) {
    const double hz = kern::wall_clock_hz();
    std::vector<uint64_t> st(labels.size() + 1);
    TS_RETURN_IF_ERROR(read_device(trace_buf_, st.data(), st.size() * 8));
    *o.trace = DecodeTrace{};
    for (size_t i = 0; i < labels.size(); ++i) {
      DecodeTrace::Entry e;
      e.name = labels[i].first;
      e.visit = labels[i].second;
      e.us = static_cast<double>(st[i + 1] - st[i]) * 1e6 / hz;
      o.trace->total_us += e.us;
      o.trace->entries.push_back(e);
    }
  }
  r->accepted.assign(R, 0);
  r->tokens.assign(R, {});
  r->errors.assign(R, 0);
  for (int b2 = 0; b2 < R; ++b2) {
    const int a = hacc[b2];
    if (a < 0 || a > k) return internal_error("model::verify: row %d: accepted count %d", b2, a);
    r->accepted[b2] = a;
    r->errors[b2] = herr[o.seqs[b2]];
    r->tokens[b2].assign(hcom + static_cast<size_t>(b2) * T, hcom + static_cast<size_t>(b2) * T + a + 1);
    seqs_[o.seqs[b2]].npast += a + 1;
    if (std::find(dec_seqs_.begin(), dec_seqs_.end(), o.seqs[b2]) != dec_seqs_.end())
      dec_seqs_.clear();  // the decode batch's device positions are stale: set it again
  }
  return Status::ok();
}

}  // namespace model
}  // namespace ts
