#include "blocks/head.h"

#include "blocks/linear.h"
#include "blocks/rows.h"

namespace ts {
namespace blocks {

Status head(backend::Stream& s, const HeadArgs& a) {
  if (a.step.rows <= 0 || a.step.rows > kDecodeMaxTokens || !a.step.row_logit || !a.scratch || !a.logits)
    return invalid_argument("head: bad arguments (%d rows, at most %d)", a.step.rows, kDecodeMaxTokens);
  TS_RETURN_IF_ERROR(check_matrix(a.w, "head"));
  LinearArgs l;
  l.w = a.w;
  l.x = a.scratch;
  l.ldx = a.ld_scratch;
  l.tokens = a.step.rows;
  l.y = a.logits;
  l.y_type = kernels::dense::DType::kF32;
  l.ldy = a.ld_logits;
  l.path = LinearPath::kAuto;
  // The norm is queued first; refuse a bad matrix call before it.
  if (a.ld_scratch < a.w.k || a.ld_logits < a.w.n) return invalid_argument("head: leading dimensions are too small");
  NormArgs n;
  n.x = a.x;
  n.x_type = a.x_type;
  n.ldx = a.ldx;
  n.gain = a.gain;
  n.width = a.w.k;
  n.eps = a.eps;
  n.gain_bias = a.gain_bias;
  n.step = a.step;
  n.seqs = a.seqs;
  n.logit_rows = true;
  n.h = a.scratch;
  n.ldh = a.ld_scratch;
  TS_RETURN_IF_ERROR(rmsnorm(s, n));
  return linear(s, l);
}

}  // namespace blocks
}  // namespace ts
