#include "lm/block_sampler.h"

#include <cstring>

#include "core/log.h"

namespace ts {
namespace lm {

namespace bs = blocks::sampler;

static_assert(kMaxTopLogprobs == bs::kMaxTopLogprobs, "the core's arrays have the sampler's width");

Result<std::unique_ptr<BlockSampler>> BlockSampler::create(int sample_rows, const std::vector<int32_t>& ban_ids) {
  if (sample_rows < 1 || sample_rows > bs::kMaxVocab)
    return invalid_argument("sampler: %d sampled rows (1..%d)", sample_rows, bs::kMaxVocab);
  if (ban_ids.size() > static_cast<size_t>(bs::kMaxBans))
    return invalid_argument("sampler: %zu banned ids (at most %d)", ban_ids.size(), bs::kMaxBans);
  // The kernel ignores an id outside the vocabulary; a ban that does nothing is a wrong model description.
  for (int32_t id : ban_ids)
    if (id < 0 || id >= sample_rows) return invalid_argument("sampler: banned id %d is outside [0, %d)", id, sample_rows);
  return std::unique_ptr<BlockSampler>(new BlockSampler(sample_rows, ban_ids));
}

int BlockSampler::mask_words() const { return bs::mask_words(vocab_); }
size_t BlockSampler::params_bytes() const { return sizeof(bs::SampleParams); }

void BlockSampler::encode(const SampleParams& p, void* out) const {
  bs::SampleParams d{};
  d.temperature = p.temperature;
  d.top_p = p.top_p;
  d.min_p = p.min_p;
  d.presence_penalty = p.presence_penalty;
  d.frequency_penalty = p.frequency_penalty;
  d.repetition_penalty = p.repetition_penalty;
  d.top_k = p.top_k;
  d.n_bias = 0;
  d.seed = p.seed;
  if (p.use_mask) d.flags |= bs::kSampleUseMask;
  if (p.ban) d.flags |= bs::kSampleBan;
  if (p.logprobs >= 0) {
    d.flags |= bs::kSampleLogprobs;
    d.top_logprobs = p.logprobs < kMaxTopLogprobs ? p.logprobs : kMaxTopLogprobs;
  }
  std::memcpy(out, &d, sizeof d);
}

Status BlockSampler::allocate(backend::Device& device, backend::Stream& stream, const Limits& limits, const ModelShape& shape) {
  if (shape.sample_rows != vocab_)
    return invalid_argument("sampler: made for %d rows, the model samples %d", vocab_, shape.sample_rows);
  if (limits.max_seqs < 1 || limits.max_rows < 1) return invalid_argument("sampler: no slots or rows");
  dev_ = &device;
  limits_ = limits;
  logits_ld_ = shape.logits_ld;
  build_ = bs::select(vocab_, logits_ld_);
  if (!build_.sample) return internal_error("sampler: no build for this shape");
  const size_t S = static_cast<size_t>(limits.max_seqs), B = static_cast<size_t>(limits.max_rows);
  // History is cleared per slot by reset(); the bias arrays are never read (n_bias is 0) but must exist.
  TS_ASSIGN_OR_RETURN(counts_, device.alloc(S * static_cast<size_t>(bs::counts_ld(vocab_)) * 2));
  TS_ASSIGN_OR_RETURN(seen_, device.alloc(S * static_cast<size_t>(bs::mask_words(vocab_)) * 4));
  TS_ASSIGN_OR_RETURN(rng_, device.alloc(S * 8));
  TS_ASSIGN_OR_RETURN(rng_saved_, device.alloc(S * 8));
  TS_ASSIGN_OR_RETURN(h_rng_, device.alloc(S * 8, backend::MemoryKind::kHostPinned));
  TS_ASSIGN_OR_RETURN(bias_ids_, device.alloc(B * bs::kMaxLogitBias * 4));
  TS_ASSIGN_OR_RETURN(bias_values_, device.alloc(B * bs::kMaxLogitBias * 4));
  TS_ASSIGN_OR_RETURN(ws_, device.alloc(bs::workspace_bytes(vocab_, limits.max_rows)));
  TS_RETURN_IF_ERROR(device.fill_bytes_async(rng_, 0, 0, rng_.size(), stream));
  TS_RETURN_IF_ERROR(device.fill_bytes_async(rng_saved_, 0, 0, rng_saved_.size(), stream));
  TS_RETURN_IF_ERROR(device.fill_bytes_async(bias_ids_, 0, 0xff, bias_ids_.size(), stream));
  TS_RETURN_IF_ERROR(device.fill_bytes_async(bias_values_, 0, 0, bias_values_.size(), stream));
  TS_LOG_INFO("sampler: %d ids, logits stride %d, build %s", vocab_, logits_ld_, build_.name);
  return Status::ok();
}

Status BlockSampler::check_seq(int seq) const {
  if (!build_.sample) return internal_error("sampler: not allocated");
  if (seq < 0 || seq >= limits_.max_seqs) return invalid_argument("sampler: slot %d of %d", seq, limits_.max_seqs);
  return Status::ok();
}

Status BlockSampler::reset(backend::Stream& stream, int seq) {
  TS_RETURN_IF_ERROR(check_seq(seq));
  return bs::seed_history(stream, vocab_, nullptr, 0, seq, counts_.as<uint16_t>(), seen_.as<uint32_t>(), rng_.as<uint64_t>());
}

Status BlockSampler::add_prompt(backend::Stream& stream, int seq, const int32_t* ids, int n) {
  TS_RETURN_IF_ERROR(check_seq(seq));
  return bs::mark_seen(stream, vocab_, ids, n, seq, seen_.as<uint32_t>());
}

Status BlockSampler::sample(backend::Stream& stream, const SampleArgs& a) {
  TS_RETURN_IF_ERROR(check_seq(0));
  if (a.step.rows < 1 || a.step.rows > limits_.max_rows)
    return invalid_argument("sampler: %d rows (1..%d)", a.step.rows, limits_.max_rows);
  if (a.seqs.max_seqs != limits_.max_seqs) return invalid_argument("sampler: %d slots, allocated for %d", a.seqs.max_seqs, limits_.max_seqs);
  bs::SamplerArgs k;
  k.vocab = vocab_;
  k.vocab_limit = a.vocab_limit;
  k.logits_ld = logits_ld_;
  for (size_t i = 0; i < ban_ids_.size(); ++i) k.ban_ids[i] = ban_ids_[i];
  k.logits = a.logits;
  k.rows = a.step.rows;
  k.row_seq = a.step.row_seq;
  k.row_logit = a.step.row_logit;
  k.params = static_cast<const bs::SampleParams*>(a.params);
  k.counts = counts_.as<uint16_t>();
  k.seen = seen_.as<uint32_t>();
  k.rng_step = rng_.as<uint64_t>();
  k.bias_ids = bias_ids_.as<int32_t>();
  k.bias_values = bias_values_.as<float>();
  k.allow_mask = a.allow_mask;
  k.out_token = a.out_token;
  k.out_logprob = a.out_logprob;
  k.top_ids = a.top_ids;
  k.top_logprobs = a.top_logprobs;
  k.error = a.seqs.error;
  k.max_seqs = a.seqs.max_seqs;
  k.ws = ws_.data();
  k.ws_bytes = ws_.size();
  return build_.sample(stream, k);
}

Status BlockSampler::save_rng(backend::Stream& stream) {
  if (!dev_ || !rng_.valid() || !rng_saved_.valid()) return Status::ok();
  return dev_->copy_device_async(rng_saved_, 0, rng_, 0, rng_.size(), stream);
}

Status BlockSampler::restore_rng(backend::Stream& stream) {
  if (!dev_ || !rng_.valid() || !rng_saved_.valid()) return Status::ok();
  return dev_->copy_device_async(rng_, 0, rng_saved_, 0, rng_.size(), stream);
}

Status BlockSampler::copy_saved_rng_to_host(backend::Stream& stream, uint64_t* dst, int max_seqs) {
  if (!dev_ || !rng_saved_.valid() || !dst || max_seqs <= 0) return Status::ok();
  const size_t n = static_cast<size_t>(std::min(max_seqs, limits_.max_seqs)) * sizeof(uint64_t);
  return dev_->copy_to_host_async(dst, rng_saved_, 0, n, stream);
}

Status BlockSampler::set_rng_step(backend::Stream& stream, int seq, uint64_t step) {
  TS_RETURN_IF_ERROR(check_seq(seq));
  if (!dev_ || !rng_.valid() || !h_rng_.valid()) return Status::ok();
  h_rng_.as<uint64_t>()[static_cast<size_t>(seq)] = step;
  return dev_->copy_to_device_async(rng_, static_cast<size_t>(seq) * sizeof(uint64_t),
                                    h_rng_.as<uint64_t>() + static_cast<size_t>(seq), sizeof(uint64_t), stream);
}

}  // namespace lm
}  // namespace ts
