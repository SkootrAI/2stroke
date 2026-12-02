// Compares rows of logits with rows of a reference on the device, so a comparison reads back a few hundred bytes a row and
// no logits. For each row over the first `vocab` values of both (values that are not finite count as -inf and are counted):
//   kl        sum p_ref (log p_ref - log p), natural log, FP64, softmax over these `vocab` values of each
//   top       the kScoreTop largest logits' ids, best first, ties to the lower id; ref_top the reference's
//   margin    the reference's largest minus its second largest logit
//   max_abs   the largest |logit - reference|, over values where both are finite
// One launch; a fixed order of every sum, so the same inputs give the same bits. Only queues work.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace blocks {

constexpr int kScoreTop = 20;

struct ScoreRow {
  double kl = 0;
  float margin = 0;
  float max_abs = 0;
  int32_t bad = 0;      // values that are not finite in the row
  int32_t ref_bad = 0;  // and in the reference
  int32_t top[kScoreTop] = {};
  int32_t ref_top[kScoreTop] = {};
};
static_assert(sizeof(ScoreRow) == 184, "ScoreRow is shared with device code");

struct ScoreArgs {
  const float* logits = nullptr;  // [rows][ld]
  int ld = 0;
  const float* ref = nullptr;     // [rows][ref_ld]
  int ref_ld = 0;
  int vocab = 0;                  // at least kScoreTop
  int rows = 0;
  ScoreRow* out = nullptr;        // [rows]
};

// The launcher's checks.
inline Status score_check(const ScoreArgs& a) {
  if (!a.logits || !a.ref || !a.out || a.rows < 1 || a.vocab < kScoreTop || a.ld < a.vocab || a.ref_ld < a.vocab)
    return invalid_argument("score: %d rows, %d values, strides %d and %d", a.rows, a.vocab, a.ld, a.ref_ld);
  return Status::ok();
}

Status score(backend::Stream& stream, const ScoreArgs& args);

// What the difference d = logit - reference of a row looks like, over the values where both are finite; p is the reference's
// softmax over them. FP64 sums; kDiffBands bands of p: over 1e-3, 1e-6, 1e-9, and the rest.
constexpr int kDiffBands = 4;
struct DiffBand {
  double n = 0, d = 0, dd = 0;    // count, sum of d, of d * d
};
struct DiffRow {
  double n = 0, d = 0, dd = 0, r = 0, rr = 0, dr = 0;  // r: the reference logit
  double pd = 0, pdd = 0;         // sums of p d and p d * d
  DiffBand band[kDiffBands];
  double worst_logp = 0;          // log p of the value with the largest |d| (ties to the lower id)
  float worst_logit = 0, worst_ref = 0;
  int32_t worst_id = -1;          // -1: no value is finite in both
  float max_dev = 0;              // the largest |d - mean d|
  float max_abs[kDiffBands] = {};  // the largest |d| of each band
};
static_assert(sizeof(DiffRow) == 200, "DiffRow is shared with device code");

Status score_diff(backend::Stream& stream, const ScoreArgs& args, DiffRow* out);

}  // namespace blocks
}  // namespace ts
