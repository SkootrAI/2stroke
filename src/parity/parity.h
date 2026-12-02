// Scores a model against reference logits. Rows of the reference run and rows that our CPU reference added are scored apart and
// pooled; prompts that are not natural text are scored but not pooled. The comparison runs on the device (blocks/score.h):
// a reference row goes up, 184 bytes a position come back. For each pool of positions:
//   top-1   the same best id; where the reference's two best are within `tie` logits a mismatch counts as a match and as a tie
//   top-k   how many of the reference's best k ids are among the model's best k
//   KL      natural log, over the whole row
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "blocks/score.h"
#include "core/status.h"
#include "lm/step_core.h"
#include "parity/golden.h"

namespace ts {
namespace parity {

// How the logits of a row differ from the reference's (2stroke-score --diff).
using DiffFn = std::function<Status(backend::Stream&, const blocks::ScoreArgs&, blocks::DiffRow*)>;
struct RowDiff {
  std::string name;
  int position = 0;
  double kl = 0;
  blocks::DiffRow row;
  double mean() const;    // the shift common to the row
  double spread() const;  // the standard deviation around it
  double slope() const;   // of d against the reference logit
  double fit_spread() const;  // around mean and slope
  double p_mean() const;      // weighted with the reference's probabilities
  double p_spread() const;
};

struct ParityOptions {
  DiffFn diff;               // null: no RowDiffs
  bool decode = false;       // feed the prompts one id at a time through decode steps, else as prefill chunks
  int batch = 1;             // decode: copies of each prompt side by side; only the first copy is counted
  bool mixed = false;        // decode: every prompt side by side, joining one after the other and leaving when it ends; each step's
                             // rows are also compared with a batch-1 step of the same prompt. Needs 4 prompts, 2 sequences each
  float tie = 0.05f;
  int top_k = 5;             // 1..blocks::kScoreTop
};

struct CaseScore {
  std::string name;
  int positions = 0, added = 0, agree = 0, ties = 0;  // added: of the positions, from the CPU reference
  bool natural = true;
  double max_kl = 0;
  float max_abs = 0;
};

struct PoolScore {
  int positions = 0, agree = 0, ties = 0;
  int distinct = 0;            // of them with ids no earlier position had; reported, not judged
  double top_k = 0;            // mean share of the reference's best k
  double median_kl = 0, mean_kl = 0, max_kl = 0;
  float max_abs = 0;
  double top1() const { return positions ? static_cast<double>(agree + ties) / positions : 0.0; }
};

struct ParityResult {
  std::vector<CaseScore> cases;
  PoolScore pooled;            // golden + added
  PoolScore golden, added;
  PoolScore other;             // prompts that are not natural text
  bool manifest = false;       // natural text is known
  bool mixed = false;
  PoolScore alone;             // mixed: the rows of the batch against the same prompt alone (natural text)
  PoolScore alone_other;       // and of the prompts that are not natural text
  int most_prompts = 0, wide_steps = 0, steps = 0;  // mixed: the widest step, the steps of at least kMixedPrompts, all steps
  std::vector<RowDiff> diffs;  // with ParityOptions::diff: every counted row
  int bad = 0;                 // rows with a value that is not finite, every pool and copy
  int copies_differ = 0;       // rows of the other copies whose best id is not the first copy's
};

struct ParityBar {
  double top1 = 0.98, median_kl = 2e-3;
  int min_positions = 500;
};
ParityBar bf16_bar();   // 98 %, 2e-3
ParityBar nvfp4_bar();  // 96 %, 1e-2

enum class Verdict { kPass, kFail, kTooFew };
constexpr int kMixedPrompts = 4;

// The pooled score, against the bar; with `mixed` the score against the prompts alone too.
Verdict judge(const ParityResult& result, const ParityBar& bar);
Verdict judge(const PoolScore& score, int bad, const ParityBar& bar);
const char* verdict_name(Verdict v);

// Compares the launcher's way; a parameter so that a test can give a host one.
using ScoreFn = std::function<Status(backend::Stream&, const blocks::ScoreArgs&)>;

// The core's logits rows must hold at least set.vocab values (a model made with all logits).
Result<ParityResult> run_parity(lm::StepCore& core, backend::Device& device, const GoldenSet& set, const ParityOptions& options,
                                const ScoreFn& score);

// Report lines and one JSON line.
std::vector<std::string> report(const ParityResult& result, const ParityBar& bar, const ParityOptions& options);
// A line a row and, per prompt, which kind of difference it has.
std::vector<std::string> report_diffs(const ParityResult& result);
std::string report_json(const ParityResult& result, const ParityBar& bar, const ParityOptions& options);

}  // namespace parity
}  // namespace ts
