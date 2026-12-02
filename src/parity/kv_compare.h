// A KV format against FP16 KV on the same weights, with no reference logits: every prompt runs on two cores, one with an FP16 pool and
// one with a pool of the format, and the device compares the logits (blocks/score.h). A row of FP16 logits stays on the device until
// it is used. Both run what serving runs: decode graphs when they are on, and the exact copies.
#pragma once

#include <string>
#include <vector>

#include "lm/dense_forward.h"
#include "lm/kv_type.h"
#include "parity/parity.h"

namespace ts {
namespace parity {

// Every NAME.ids.npy of a folder as a prompt that is scored at all its positions, with no logits.
Result<GoldenSet> open_ids_set(const std::string& dir);

struct KvCompareOptions {
  bool decode = false;  // one id at a time, else as prefill chunks
  float tie = 0.05f;
  int top_k = 5;
};

// One scored position, for runs that are made in parts.
struct KvRow {
  std::string name;
  int position = 0;
  bool natural = true, agree = false, tie = false, bad = false;
  double kl = 0;
};

struct KvCompareResult {
  std::vector<KvRow> rows;    // every position, in the order it was scored
  std::vector<CaseScore> cases;
  PoolScore natural, other;   // prompts of natural text, others
  int bad = 0;                // rows with a value that is not finite
  int errors = 0;             // sequences with an error word (a refused group)
};

// A model over the weights of `base`, with the KV type and an attention of its own. `base` must outlive it.
Result<lm::LmModel> with_kv_type(const lm::LmModel& base, lm::KvType type, std::unique_ptr<lm::Attention> attention,
                                 std::unique_ptr<lm::Sampler> sampler, std::unique_ptr<lm::CoreOps> ops);

// The bar of a format: FP16 against itself must be the same; 8-bit 98 % and 2e-3; 4-bit 96 % and 1e-2. kTooFew under 500 positions.
Result<ParityBar> kv_bar(const std::string& format);
Verdict judge(const KvCompareResult& result, const ParityBar& bar);
// Only the prompts of these names; an error if one is not there.
Status keep_prompts(const std::vector<std::string>& names, GoldenSet* set);
// The rows as text, one line each, and how many sequences had an error: what kv_score_merge.py puts together.
std::string rows_text(const KvCompareResult& result, const std::string& format, const std::string& pool);

// Positions: those of the set's logit files, or all of a set without them. `core` has the format, `fp16` the FP16 pool; one free sequence each.
Result<KvCompareResult> run_kv_compare(lm::StepCore& fp16, lm::StepCore& core, backend::Device& device, const GoldenSet& set,
                                       const KvCompareOptions& options, const ScoreFn& score);

std::vector<std::string> report(const KvCompareResult& result, const ParityBar& bar, const std::string& format, const std::string& pool);

}  // namespace parity
}  // namespace ts
