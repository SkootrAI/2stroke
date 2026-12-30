// The serving scheduler: an engine::Engine over an abstract model runner (one GPU, one model).
//
// One scheduler thread owns the runner; submit() and cancel() only touch a mutex-guarded queue and
// flags. Each loop iteration:
//   1. ends cancelled requests (their slot and KV blocks are freed at once);
//   2. admits queued requests in FIFO order while a sequence slot is free, the running count is below
//      max_seqs and the runner has the KV blocks for the request's whole reserved context
//      (cap = min(context cap, prompt + max_tokens)). Every block is reserved at admission, so a
//      running request can never run out of KV memory. Idle prefix-cache sequences are evicted
//      (least recently used first) when a new request needs their slot or blocks;
//   3. prefills: a token budget per iteration (prefill_budget while some stream decodes, prefill_chunk
//      when none does), spent on the prefilling requests in admission order, so running streams keep
//      getting a token every iteration while a long prompt prefills;
//   4. one decode step for the decoding requests (at most max_batch rows; more rotate), and one kToken
//      event per row as soon as the step's tokens are back on the host.
//
// Stop rules per request: the end-of-turn id (unless ignore_eos) and stop_ids end it with kStop (the
// stop token is not delivered); max_tokens with kLength; the reserved context (prompt + generated =
// cap) with kContextLimit when that comes before max_tokens.
//
// Prefix cache: the recurrent parts of a sequence
// (conv histories, the local attention rings) cannot be forked or rolled back, so a cached prefix is a
// whole idle sequence. When a request finishes, its sequence is kept idle with its fed history (prompt +
// every generated token but the last); a later request whose prompt extends that history exactly, whose
// cap fits the idle sequence's reservation and whose sampling does not depend on per-sequence history
// (no explicit seed, no penalties) continues it and prefills only the new suffix. To make such a
// continuation fit, a request reserves prefix_cache_headroom more tokens than it needs when the KV
// blocks are free (never by evicting).
//
// With a runner that can truncate a prompt that does not extend the idle history exactly may still use it:
// when it agrees with the history at least to the end of the idle prompt's stable part (Request::stable_prefix), the
// sequence is cut to the longest common prefix and continued from there. A prompt that leaves the history earlier is
// another conversation and leaves the idle sequence alone. Not with images.
//
// Cache scope: an idle sequence carries a PrefixKey (tenant, model id, KV format, the
// SHA-256 of each image's decoded pixels). A request reuses it only when the keys match (same tenant,
// model and KV format; the idle sequence's images are the first images of the request) and the token
// ids extend its history exactly. A request without a tenant id neither leaves nor reuses an idle
// sequence unless single_tenant is set, so cached_prompt_tokens is only ever non-zero for a hit of the
// same tenant. Eviction: idle sequences only (never a running request), least recently used first, and
// only when evicting them can make room for the request at the head of the queue.
//
// Speculative decoding: with spec_tokens = K > 0 and a
// runner that can speculate, an iteration whose decoding requests are at most spec_max_batch and all
// eligible (speculation on for the request; no presence / frequency / repetition penalty, no logit_bias,
// no constraint, no logprobs, no images; no truncated sampling - top-k, top-p or min-p at a temperature above
// 0 - unless spec_truncated) runs one speculative round for them instead of a decode step: the runner
// drafts k tokens per row and verifies them with the target, committing 1..k+1 tokens per row. k is K cut
// to the tokens every row may still emit minus one (max_tokens and the reserved context), so a round never
// commits past a limit; when that leaves k < 1 the iteration decodes plainly. The round's stop ids are the
// union of the rows' stop ids (end of turn unless ignore_eos, and stop_ids): a stop committed mid-round
// ends that row's round. The committed tokens go through the same stop / length rules as decoded ones,
// one kToken event each, in order; the rest of a round is dropped once its request is done or cancelled
// (its sequence then holds a few undelivered tokens, which only affects whether a later prompt extends
// the cached history).
//
// Reasoning controls: a chat request
// (ReasoningSpec::chat) gets an engine::ReasoningTracker, which counts its thinking-body tokens. A hard-off
// or budgeted request is also steered by it: before each of its samples the scheduler sets the thinking ban
// on the sequence when the tracker wants it, and builds the sample's mask as (constraint mask) AND (tracker
// step mask). A mask stays on in the runner until set_masks clears it, so the scheduler calls set_masks
// whenever a row is masked or was masked on its last sample. No speculative round runs while a row is
// masked, has a forced or guarded sample coming, or is within spec_tokens + 1 thinking tokens of its budget
// (in any tracker state: a round may open a thinking segment and commit body tokens in it).
//
// Device errors: a sampled token that carries an error fails only its own request, before any stop
// rule and before any token of that step or round is delivered; the sequence is removed and never becomes idle, so
// the prefix cache holds no sequence with an error. The other rows go on.
//
// Images: the runner encodes them (set_images) at admission, on the scheduler thread. Constrained
// decoding: the request's TokenConstraint is built at submit(); before each of its samples the
// scheduler fills its mask row and hands it to the runner (set_masks), and after it advances the
// constraint with the sampled id (a rejected id fails the request with kInternal).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/status.h"
#include "engine/engine.h"

namespace ts {
namespace sched {

using engine::TokenId;

// A sampled token and, when asked, its log-probability and the top alternatives.
struct SampledToken {
  TokenId id = 0;
  float logprob = 0.0f;
  std::vector<engine::TokenLogprob> top;
  // Not OK: the device reported a data error on this sequence, in this step or an earlier one since add_sequence
  // (sticky). The token must not be used. The call itself succeeds and the other rows are valid. In
  // a speculative round it is on the row's first token.
  Status error;
};

// Constrained decoding of one request (engine::ConstraintSpec: JSON mode, a JSON schema, a forced tool
// call), driven by the scheduler thread: fill_mask() before every sample of the request, advance() with
// the sampled id after it.
class TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;
  // The ids allowed for the next token: bit (id & 31) of word (id >> 5), `words` words.
  virtual Status fill_mask(uint32_t* mask, size_t words) = 0;
  // Consumes the sampled id. An error means the id was not allowed (the mask was not applied).
  virtual Status advance(TokenId id) = 0;
};
// Builds the constraint of a request at submit() (on the caller's thread; errors reject the request).
using ConstraintFactory = std::function<Result<std::unique_ptr<TokenConstraint>>(const engine::ConstraintSpec&)>;

// What the scheduler needs from a model. Called from the scheduler thread only.
class ModelRunner {
 public:
  virtual ~ModelRunner() = default;

  virtual int max_seqs() const = 0;     // sequence slots
  virtual int max_batch() const = 0;    // decode rows per step
  virtual int max_context() const = 0;  // largest cap
  virtual int prefill_chunk() const = 0;  // largest prefill call
  virtual int blocks_total() const = 0;
  virtual int blocks_free() const = 0;
  virtual int blocks_for_cap(int cap) const = 0;  // blocks add_sequence(cap) takes

  // Admits a sequence that reserves every KV block positions [0, cap) need.
  virtual Result<int> add_sequence(int cap) = 0;
  virtual Status remove_sequence(int seq) = 0;
  // Sampling parameters for the sequence's next tokens (seed included).
  virtual Status set_sampling(int seq, const engine::SamplingParams& params, uint64_t seed) = 0;
  // Appends n ids. When `last`, samples the token after them into *out (with logprobs when
  // top_logprobs >= 0: the log-probability and that many alternatives).
  virtual Status prefill(int seq, const TokenId* ids, int n, bool last, int top_logprobs, SampledToken* out) = 0;
  // Scores every prompt transition (positions 0..n-2 predicting ids[1..n-1]) without sampling.
  virtual Status score_prompt_logprobs(int seq, const TokenId* ids, int n, int top_logprobs,
                                       std::vector<engine::PromptTokenLogprob>* out);
  // One decode step: every sequence feeds its last sampled token and samples the next one.
  // top_logprobs[i] < 0: no logprobs for row i. out has seqs.size() entries.
  virtual Status decode(const std::vector<int>& seqs, const std::vector<int>& top_logprobs,
                        std::vector<SampledToken>* out) = 0;

  // Optional features (the defaults reject them).
  // A sequence can drop its end: only models whose whole state is per position. truncate keeps the
  // first n ids (1 <= n <= its length) of a sequence that is not in a step; n ids then prefill on from there.
  virtual bool can_truncate() const { return false; }
  virtual Status truncate(int seq, int n);
  // Images of a sequence's prompt, called once after add_sequence and before its first prefill: the
  // runner turns them into the rows of the prompt's image placeholders (and may take a while).
  virtual Status set_images(int seq, const std::vector<TokenId>& prompt, const std::vector<vision::Image>& images);
  // Words of one allow-mask row (0: no constrained sampling).
  virtual int mask_words() const { return 0; }
  // The allow masks of the next sample: masks[i] (mask_words() words, or nullptr for no mask) for
  // seqs[i]. A sequence stays masked until a call gives it nullptr (or set_sampling resets it). Called right before prefill(..., last = true) of one sequence, or before decode() with the
  // same seqs in the same order.
  virtual Status set_masks(const std::vector<int>& seqs, const std::vector<const uint32_t*>& masks);
  // Reasoning hard off: bans <|content_thinking|> (200008) on every sample of the sequence,
  // the spec verify positions included, until set_sampling resets it. set_sampling always clears the ban
  // and the mask. A runner without it: the scheduler masks the id instead (see mask_words).
  virtual bool can_ban_thinking() const { return false; }
  virtual Status set_thinking_ban(int seq, bool ban);
  // Speculative decoding: the largest draft length a round may use (0: the runner cannot speculate).
  virtual int max_draft() const { return 0; }
  // One speculative round for distinct decoding sequences (at most max_batch rows): each row drafts k
  // tokens (1 <= k <= max_draft()) after its last sampled token, the target verifies them with the
  // sequence's sampling parameters (exact: the committed tokens are distributed as plain decoding's),
  // and out[i] gets the 1..k+1 committed tokens of row i in order. A committed id in `stop_ids` ends the
  // row's round (it is the row's last committed token). The caller keeps every sequence's position + k + 1
  // within its cap.
  virtual Status speculate(const std::vector<int>& seqs, int k, const std::vector<TokenId>& stop_ids,
                           std::vector<std::vector<SampledToken>>* out);
  // Most stop ids one round takes (more: the scheduler decodes plainly).
  virtual int max_round_stop_ids() const { return 8; }
  // Monotonic count of GPU graph captures performed by this runner (used to exclude graph-capture
  // latency spikes from adaptive speculation timing).
  virtual uint64_t graph_captures() const { return 0; }
};

struct SchedulerOptions {
  engine::ModelInfo info;        // id, max_context (default and largest per-request cap), vocab, end_of_turn
  int max_seqs = 16;             // running requests (prefilling or decoding); clipped to the runner's slots
  int max_queued = 1024;         // submit() fails with kResourceExhausted beyond this
  int prefill_budget = 512;      // prefill tokens per iteration while some stream decodes
  bool prefix_cache = true;      // keep finished sequences idle for prompt continuation
  double prefix_cache_ttl_s = 1800;  // an idle sequence is dropped after this long (0: only under memory pressure)
  int prefix_cache_min_tokens = 64;  // shorter histories are not kept
  // Extra context a sequence reserves (when the blocks are free) so that a later turn, whose prompt
  // is this request's history plus a new message and whose own max_tokens follows, still fits it.
  int prefix_cache_headroom = 2048;
  // Requests without a tenant id share one cache scope (a server with one user). Off: such requests are
  // never cached across requests.
  bool single_tenant = false;
  // The KV element format, part of the cache key (e.g. "fp16", "fp8e4m3").
  std::string kv_format;
  // Checks beyond the scheduler's own, at submit() (e.g. images against the vision encoder's limits).
  std::function<Status(const engine::Request&)> check_request;
  // Constrained decoding (needs ModelRunner::mask_words() > 0). Empty: requests with a constraint are
  // rejected with kInvalidArgument.
  ConstraintFactory make_constraint;
  // Speculative decoding: the draft length K (0: off; clipped to the runner's
  // max_draft()), the largest number of decoding requests an iteration still speculates for (a static
  // rule), and whether requests that do not say (SamplingParams::speculative = -1) speculate.
  int spec_tokens = 0;
  int spec_batch_tokens = -1;  // draft length when active batch >= 2 (-1 = same as spec_tokens, 0 = off for batch)
  int spec_max_batch = 1;
  bool spec_default = true;
  bool spec_auto = false;           // online cost-model adaptive K controller for single-stream decode (--spec-tokens=auto)
  int spec_auto_max_k = 3;          // upper K bound for adaptive controller (3 for 1-layer MTP, 6 for DSpark block draft)
  bool spec_prompt_lookup = false;  // runner may expand single-stream draft via prompt-lookup up to max_draft()
  // Whether truncated sampling (temperature > 0 with 0 < top_k < vocab_size, top_p < 1 or min_p > 0)
  // speculates. true (the default): such requests speculate, and their output follows the
  // verify chunk's logits, which differ slightly from a decode step's. false: they
  // decode plainly.
  bool spec_truncated = true;
};

// The scope part of a prefix-cache key (the token ids are compared separately, as an exact prefix).
struct PrefixKey {
  std::string tenant;
  std::string model;
  std::string kv_format;
  std::vector<std::string> images;  // SHA-256 (32 raw bytes) of each image's width, height and RGB pixels
};
// True when a request with key `request` may continue an idle sequence cached under `cached`: same
// tenant, model and KV format, and cached.images is a prefix of request.images.
bool prefix_key_matches(const PrefixKey& cached, const PrefixKey& request);
// The image part of a key: SHA-256 over width and height (little-endian uint32) and the RGB bytes.
std::string image_key(const vision::Image& image);

class Scheduler final : public engine::Engine {
 public:
  Scheduler(std::unique_ptr<ModelRunner> runner, SchedulerOptions options);
  ~Scheduler() override;

  const engine::ModelInfo& model_info() const override;
  Result<engine::RequestHandle> submit(engine::Request request) override;
  using engine::Engine::cancel;
  void cancel(engine::RequestId id) override;
  engine::EngineStats stats() const override;
  void shutdown() override;

  // The context a request reserves: min(its cap, prompt + max_tokens). For tests and the docs.
  static int reserved_context(int prompt_len, int max_tokens, int cap);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sched
}  // namespace ts
