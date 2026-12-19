// On-device token selection for models built from shared blocks. Host
// header. The vocabulary size, the row strides and the banned ids are run-time values. Inkling has its own sampler;
// for the same inputs both give the same token.
//
// Normative definition (the CPU reference tests/blocks/sampler_ref.cpp implements exactly this). V = vocab, the number
// of ids that can be sampled: the tokenizer's count, not the rows of the head. Columns V..logits_ld-1 are never read,
// so an id at or above V is never sampled and is in no log-probability.
// For a batch row b with sequence slot s = row_seq[b], parameters P and logits x_i, i < V:
//   1. raw_i = x_i if finite, else -inf (and the slot's kErrNonFinite bit is set).
//   2. repetition penalty (P.repetition_penalty != 1), on ids whose `seen` bit is set (prompt or
//      generated): v = v > 0 ? v / rp : v * rp.
//   3. frequency / presence (OpenAI), with c = counts[s][i] (generated occurrences, saturating at 65535):
//      v = v - frequency * c; then, if c > 0, v = v - presence.
//   4. logit_bias: v += value for each of the first P.n_bias entries whose id is in [0, V); ids
//      outside are ignored; duplicate ids add up in list order.
//   5. allow mask (flag kSampleUseMask): ids whose bit is clear get v = -inf.
//  5b. bans (flag kSampleBan): v = -inf for each of the ban_ids of SamplerArgs. Logprobs (step 11) stay raw.
//   6. greedy (not P.temperature > 0): the token is argmax v (ties: lower id). Steps 7-9 are skipped.
//   7. l = v / temperature.
//   8. truncation: keep the ids with l >= tau, tau = max(tau_k, tau_p, tau_m), each -inf when off:
//      tau_k (0 < top_k < V): the top_k-th largest l (ties at the boundary are all kept);
//      tau_p (top_p < 1): over the ids kept by top-k in descending l, the l of the first id at which the
//             cumulative softmax probability (renormalised over those ids) reaches top_p;
//      tau_m (min_p > 0): max l + log(min_p), i.e. probability >= min_p * the top probability.
//   9. draw: argmax over the kept ids of l_i + g_i, with the Gumbel noise g_i of blocks/philox.h for
//      (P.seed, rng_step[s], i) (ties: lower id). This samples exactly from softmax(l) over the kept ids.
//  10. if no id survives (everything -inf), the token is 0 and kErrNonFinite is set.
//  11. logprobs (flag kSampleLogprobs): out_logprob = raw_token - logsumexp(raw); top_logprobs: the
//      P.top_logprobs largest raw logits (ties: lower id), best first, with their log-probabilities.
//      These are the model's distribution: no penalties, bias, mask, ban or temperature.
//  12. state: counts[s][token] += 1 (saturating), seen bit of token set, rng_step[s] += 1, out_token[b]
//      and next_ids[b] = token. Rows with row_seq outside [0, max_seqs) or row_logit < 0 are skipped entirely.
// End-of-turn ids have no rule here: an end id is an ordinary id, and the scheduler stops on it.
// The result is deterministic: no float atomics; every reduction has a fixed order.
//
// Kernels: 2. A chunk kernel (ceil(V / 4096) workgroups per row) applies steps 1-7 and reduces each chunk; a row
// kernel merges the chunks. Truncation uses the sorted candidates when they provably contain every kept id (a fast
// path), else an exact radix select over the row's processed logits in the workspace.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace blocks {
namespace sampler {

constexpr int kMaxTopLogprobs = 20;
constexpr int kMaxLogitBias = 300;
constexpr int kMaxBans = 8;
constexpr int kChunk = 4096;                      // ids per chunk workgroup
constexpr int kMaxChunks = 64;                    // a larger vocabulary is refused
constexpr int kMaxVocab = kChunk * kMaxChunks;    // 262,144
constexpr int kCandidates = 64;                   // per chunk (63 are kept: l > the 64th)

enum SampleFlags : uint32_t {
  kSampleLogprobs = 1u << 0,  // fill out_logprob / top_*
  kSampleUseMask = 1u << 1,   // apply allow_mask (constrained decoding)
  kSampleBan = 1u << 2,       // never sample the ban_ids (step 5b)
};

// One per batch row, in device memory. Same fields and layout as the Inkling sampler's parameters.
struct alignas(16) SampleParams {
  float temperature;          // 0 = greedy (argmax; ties -> lower id)
  float top_p;                // 1 = off
  float min_p;                // 0 = off
  float presence_penalty;     // OpenAI semantics over generated tokens (history counts)
  float frequency_penalty;
  float repetition_penalty;   // 1 = off; over prompt + generated tokens (seen bits)
  int32_t top_k;              // 0 = off
  int32_t n_bias;             // logit_bias entries used
  uint64_t seed;
  uint32_t flags;             // SampleFlags
  int32_t top_logprobs;       // 0..20
};
static_assert(sizeof(SampleParams) == 48 && alignof(SampleParams) == 16, "SampleParams is shared with device code");

// Row strides of the state, in elements.
constexpr int mask_words(int vocab) { return (vocab + 31) / 32; }     // allow_mask and seen
constexpr int counts_ld(int vocab) { return (vocab + 63) / 64 * 64; }  // counts
constexpr int chunk_count(int vocab) { return (vocab + kChunk - 1) / kChunk; }

struct SamplerArgs {
  int vocab = 0;                         // V, 1..kMaxVocab
  int vocab_limit = 0;                   // 0 = full V; > 0 caps logit scan to [0, vocab_limit)
  int logits_ld = 0;                     // row stride of logits, >= V
  int32_t ban_ids[kMaxBans] = {-1, -1, -1, -1, -1, -1, -1, -1};  // entries outside [0, V) are ignored
  const float* logits = nullptr;         // f32 [rows][logits_ld]
  int rows = 0;                          // B (host)
  const int32_t* row_seq = nullptr;      // [rows] sequence slot (state row), < 0: skipped
  const int32_t* row_logit = nullptr;    // [rows] < 0: no logits this step, skipped
  const SampleParams* params = nullptr;  // [rows]
  uint16_t* counts = nullptr;            // [max_seqs][counts_ld(V)] generated-token counts (saturating), updated
  uint32_t* seen = nullptr;              // [max_seqs][mask_words(V)] prompt-or-generated bits, updated
  uint64_t* rng_step = nullptr;          // [max_seqs] counter-based RNG position, +1 per sampled token
  const int32_t* bias_ids = nullptr;     // [rows][kMaxLogitBias]
  const float* bias_values = nullptr;    // [rows][kMaxLogitBias]
  const uint32_t* allow_mask = nullptr;  // [rows][mask_words(V)] or nullptr (then kSampleUseMask does nothing)
  int32_t* out_token = nullptr;          // [rows] sampled ids
  int32_t* next_ids = nullptr;           // [rows] next decode step's input ids (optional; may alias out_token)
  float* out_logprob = nullptr;          // [rows] (optional)
  int32_t* top_ids = nullptr;            // [rows][20] (optional, with top_logprobs)
  float* top_logprobs = nullptr;         // [rows][20]
  uint32_t* error = nullptr;             // [max_seqs] sticky error words (model/device_error.h)
  int max_seqs = 0;
  void* ws = nullptr;                    // 256-byte aligned
  size_t ws_bytes = 0;                   // >= workspace_bytes(V, rows)
};

// Queues two kernels; can be captured. Updates counts / seen / rng_step.
Status sample(backend::Stream& stream, const SamplerArgs& args);
// This is the generic build. A model takes the build for its shape once, when it is created: a compiled copy (copies.h)
// when one has exactly this V and stride, else the generic one. Same arguments, same results, bit for bit.
struct Build {
  const char* name;  // for the startup log
  Status (*sample)(backend::Stream&, const SamplerArgs&);
};
Build select(int vocab, int logits_ld);
// 0 for a vocabulary outside 1..kMaxVocab or rows <= 0.
size_t workspace_bytes(int vocab, int rows);

// At admission of slot `seq`: clears its counts and seen bits, marks the n prompt ids (device array; ids outside
// [0, V) are ignored) in `seen`, and resets its RNG position when rng_step is given, so a request with a given seed
// draws the same tokens whatever the slot ran before. Not for graphs.
Status seed_history(backend::Stream& stream, int vocab, const int32_t* prompt_ids, int n, int seq, uint16_t* counts,
                    uint32_t* seen, uint64_t* rng_step);

// Marks the n ids (device array; ids outside [0, V) are ignored) in `seen` of slot `seq`, on top of what it has: a prompt
// that comes in slices. Counts and the RNG position stay. Not for graphs.
Status mark_seen(backend::Stream& stream, int vocab, const int32_t* ids, int n, int seq, uint32_t* seen);

// Test hook: out[i] = noise_bits(seed, step, i) for i < n, computed on the device.
Status philox_fill(backend::Stream& stream, uint64_t seed, uint64_t step, int n, uint32_t* out);

}  // namespace sampler
}  // namespace blocks
}  // namespace ts
