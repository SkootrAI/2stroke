// On-device token selection: the launchers declared in model/layout.h (ts::kernels::sampling::sample,
// sample_workspace_bytes, seed_history) plus helpers. Host header.
//
// Normative definition (the CPU reference in tests/misc/sampling_ref.cpp implements exactly this).
// For a batch row b with sequence slot s, parameters P and the softcapped logits x_i (i < kVocab only;
// columns kVocab..kLogitsLd-1 are never read):
//   1. raw_i = x_i if finite, else -inf (and the row's kErrNonFinite bit is set).
//   2. repetition penalty (P.repetition_penalty != 1), on ids whose `seen` bit is set (prompt or
//      generated): v = v > 0 ? v / rp : v * rp.
//   3. frequency / presence (OpenAI), with c = counts[s][i] (generated occurrences, saturating at 65535):
//      v = v - frequency * c; then, if c > 0, v = v - presence.
//   4. logit_bias: v += value for each of the first P.n_bias entries whose id is in [0, kVocab); ids
//      outside are ignored; duplicate ids add up in list order.
//   5. allow mask (flag kSampleUseMask): ids whose bit is clear get v = -inf.
//  5b. thinking ban (flag kSampleBanThinking): v = -inf for id model::kThinkingTokenId (200008). It holds for
//      every sample of the row (prefill, decode, verify). Logprobs (step 11) stay raw.
//   6. greedy (P.temperature == 0): the token is argmax v (ties: lower id). Steps 7-9 are skipped.
//   7. l = v / temperature.
//   8. truncation: keep the ids with l >= tau, tau = max(tau_k, tau_p, tau_m), each -inf when off:
//      tau_k (0 < top_k < kVocab): the top_k-th largest l (ties at the boundary are all kept);
//      tau_p (top_p < 1): over the ids kept by top-k in descending l, the l of the first id at which the
//             cumulative softmax probability (renormalised over those ids) reaches top_p;
//      tau_m (min_p > 0): max l + log(min_p), i.e. probability >= min_p * the top probability.
//   9. draw: argmax over the kept ids of l_i + g_i, with the Gumbel noise g_i of philox.h for
//      (P.seed, rng_step[s], i) (ties: lower id). This samples exactly from softmax(l) over the kept ids.
//  10. if no id survives (everything -inf), the token is 0 and kErrNonFinite is set.
//  11. logprobs (flag kSampleLogprobs): out_logprob = raw_token - logsumexp(raw); top_logprobs: the
//      P.top_logprobs largest raw logits (ties: lower id), best first, with their log-probabilities.
//      These are the model's distribution: no penalties, bias, mask or temperature.
//  12. state: counts[s][token] += 1 (saturating), seen bit of token set, rng_step[s] += 1, out_token[b]
//      and next_ids[b] = token. Rows with row_seq < 0 or row_logit < 0 are skipped entirely.
// The result is deterministic: no float atomics; every reduction has a fixed order.
//
// Kernels: 2. A chunk kernel (49 workgroups of 4096 ids per row) applies steps 1-7 and reduces each
// chunk (greedy / Gumbel argmax, raw and tempered max and sum-exp, the chunk's 64 largest l as
// candidates, the chunk's top logprobs); a row kernel merges the chunks. Truncation uses the sorted
// candidates when they provably contain every kept id (a fast path), else an exact radix select over the
// row's processed logits in the workspace (integer histograms, fixed-point probability mass).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace sampling {

constexpr int kChunk = 4096;                                    // ids per chunk workgroup
constexpr int kChunks = (model::kVocab + kChunk - 1) / kChunk;  // 49
constexpr int kCandidates = 64;                                 // per chunk (63 are kept: l > the 64th)

// As layout.h's seed_history, and also resets the sequence's RNG position (so a request with a given
// seed draws the same tokens whatever the slot ran before). prompt_ids is a device array of n ids
// (ids outside [0, kVocab) are ignored). 2 kernels (clear, then mark).
Status seed_history(backend::Stream& stream, const int32_t* prompt_ids, int n, int seq, uint16_t* counts,
                    uint32_t* seen, uint64_t* rng_step);

// Test hook: out[i] = noise_bits(seed, step, i) for i < n, computed on the device.
Status philox_fill(backend::Stream& stream, uint64_t seed, uint64_t step, int n, uint32_t* out);

}  // namespace sampling
}  // namespace kernels
}  // namespace ts
