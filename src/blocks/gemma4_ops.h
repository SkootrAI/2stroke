// Reusable elementwise kernels for Gemma 4 (and any model with GeGLU, embedding scaling,
// per-layer residual scalars, or final logit softcapping).
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// y[t][i] = gelu_pytorch_tanh(gate[t][i]) * up[t][i], computed in FP32 and rounded to BF16.
Status geglu_mul(backend::Stream& stream, const uint16_t* gate, const uint16_t* up, uint16_t* y,
                 int tokens, int width, int ld_in, int ld_out);

// Multiplies each text token row of x[tokens][ld] by `scale` in place.
// If `embed_row` is non-null, rows where embed_row[t] >= 0 (vision/multimodal rows) are left untouched.
Status bf16_scale_text_rows(backend::Stream& stream, uint16_t* x, const int32_t* embed_row,
                            int tokens, int width, int ld, float scale);

// x[t][i] = (x[t][i] + delta[t][i]) * (d_scalar ? bf16(*d_scalar) : 1.0f) in FP32 -> BF16.
Status bf16_add_scale(backend::Stream& stream, uint16_t* x, const uint16_t* delta, const uint16_t* d_scalar,
                      int tokens, int width, int ld);

// logits[r][i] = cap * tanhf(logits[r][i] / cap) in place (no-op if cap <= 0).
Status logit_softcap(backend::Stream& stream, float* logits, int rows, int vocab, int ld, float cap);

}  // namespace blocks
}  // namespace ts
