// Device kernels of the DSpark drafter (src/spec_decode/drafter.h). Launchers only enqueue work.
// Numerics: RMSNorms in fp32 (y = x * (mean(x^2) + 1e-6)^-1/2, then * w, then bf16), the block stream in fp32,
// projection outputs bf16 (dense::gemv, fp32 accumulation), attention scores and softmax in fp32, RoPE angles
// in double precision.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace spec {
namespace dk {

// Fill tok_meta [3][cap] on the device for a verify capture (rows x T tokens, position-major final_y).
Status fill_verify_meta(backend::Stream& s, int rows, int T, const int32_t* d_row_seq, const int32_t* d_tok_pos,
                        int32_t* tok_meta, size_t cap);

// ---- capture consumption ----
struct FuseArgs {
  const uint16_t* h[3] = {};         // bf16 [tokens][2304] tuple entries 5, 23, 41 (token-row order)
  const uint16_t* final_y = nullptr; // bf16 entry 48, row tok_final[t]
  int tokens = 0;
  const int32_t* tok_seq = nullptr;  // [tokens]
  const int32_t* tok_pos = nullptr;
  const int32_t* tok_final = nullptr;
  const float* alpha = nullptr;      // [4][4] softmaxed fuse weights
  const float* norm[4] = {};         // dflare_norm of layers 0, 1, 2 and of the Markov head
  uint16_t* fused = nullptr;         // bf16 [tokens][4][2304]
  uint16_t* cm = nullptr;            // bf16 [max_seqs][cm_slots][2304]: C_M of the token's position
  int cm_slots = 0;
  int max_seqs = 0;
};
Status fuse_context(backend::Stream& s, const FuseArgs& a);

// K_ctx = RoPE_pos(per-head RMSNorm(k; k_norm_ctx)), V_ctx = v, from kvraw [tokens][2048] (k | v) into the
// layer's context store ctx[seq][slot][2][1024] with slot = pos (positions = max_context) or pos & (ring - 1).
struct CtxPostArgs {
  const uint16_t* kvraw = nullptr;
  int tokens = 0;
  const int32_t* tok_seq = nullptr;
  const int32_t* tok_pos = nullptr;
  const float* k_norm = nullptr;
  uint16_t* ctx = nullptr;
  int positions = 0;
  bool ring = false;
  int max_seqs = 0;
};
Status ctx_post(backend::Stream& s, const CtxPostArgs& a);

// ---- block pass ----
// x[r*S + 0] = f32(bf16(embed_norm * rms(embed[anchor]))), x[r*S + i] = mask_embed (i >= 1).
struct BlockInputArgs {
  int rows = 0, S = 0;
  const int32_t* row_seq = nullptr;
  const int32_t* anchor_ids = nullptr;  // or
  const int32_t* last_tok = nullptr;    // anchor = last_tok[row_seq[r]]
  const uint16_t* embed = nullptr;      // bf16 [201024][2304]
  const float* embed_norm = nullptr;
  const float* mask_embed = nullptr;
  float* x = nullptr;
};
Status block_input(backend::Stream& s, const BlockInputArgs& a);

// out[r] = bf16(rms(x[r]) * w) for rows of 2304 (fp32 in).
Status rmsnorm_rows(backend::Stream& s, const float* x, int rows, const float* w, uint16_t* out);

// In place on qkv [rows*S][5120]: q heads (24) and k heads (8) get the per-head RMSNorm and RoPE at position
// pos[r] + i (slot i); v is left as is.
struct BlockPostArgs {
  uint16_t* qkv = nullptr;
  int rows = 0, S = 0;
  const int32_t* row_pos = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
};
Status block_post(backend::Stream& s, const BlockPostArgs& a);

// Attention of the S block queries of each row: keys = visible context keys (positions lo..p-1 of the layer's
// store, lo = window ? max(0, p - window + 1) : 0) then the S block keys; GQA head h -> kv head h / 3; scale
// 1/sqrt(128); fp32 softmax; bidirectional inside the block (or causal). out bf16 [rows*S][3072].
struct BlockAttnArgs {
  const uint16_t* qkv = nullptr;
  uint16_t* out = nullptr;
  int rows = 0, S = 0;
  const int32_t* row_seq = nullptr;
  const int32_t* row_pos = nullptr;
  const uint16_t* ctx = nullptr;
  int positions = 0;
  bool ring = false;
  int window = 0;  // 0 = every context position
  bool causal = false;
  int max_seqs = 0;
};
Status block_attention(backend::Stream& s, const BlockAttnArgs& a);

// ---- Markov head ----
// z[r] = [bf16(s_{j-1}) ; markov_w1[prev_j] ; Y[r*S + j] ; G], prev_1 = anchor, prev_j = prev[r*prev_ld + j-2].
struct MarkovZArgs {
  int rows = 0, S = 0, j = 1;
  const int32_t* row_seq = nullptr;
  const int32_t* row_pos = nullptr;
  const int32_t* anchor_ids = nullptr;
  const int32_t* last_tok = nullptr;
  const int32_t* prev = nullptr;
  int prev_ld = 0;
  const float* state = nullptr;   // f32 [rows][256] (ignored for j = 1: s_0 = 0)
  const uint16_t* code = nullptr; // bf16 [201024][256]
  const uint16_t* y = nullptr;    // bf16 [rows*S][2304]
  const uint16_t* cm = nullptr;   // bf16 [max_seqs][cm_slots][2304]; G = cm[seq][(p-1) % cm_slots]
  int cm_slots = 0;
  bool g_zero = false;
  uint16_t* z = nullptr;          // bf16 [rows][5120]
};
Status markov_z(backend::Stream& s, const MarkovZArgs& a);

// [g; c; o] = bf16(rnn_out + bias); s_j = sigmoid(g) s_{j-1} + (1 - sigmoid(g)) tanh(c);
// yhat = bf16(Y[r*S + j] + bf16(hidden_out . tanh(o) + hidden_bias)).
struct MarkovCellArgs {
  int rows = 0, S = 0, j = 1;
  const float* rnn_out = nullptr;    // f32 [rows][768] (no bias)
  const float* rnn_bias = nullptr;   // f32 [768]
  float* state = nullptr;            // f32 [rows][256] in/out
  const uint16_t* w_out = nullptr;   // bf16 [2304][256]
  const float* b_out = nullptr;      // f32 [2304]
  const uint16_t* y = nullptr;
  uint16_t* yhat = nullptr;          // bf16 [rows][2304]
};
Status markov_cell(backend::Stream& s, const MarkovCellArgs& a);

// Factored LM-head helpers:
// 1) add_bias_slots: y_bias[(j-1)*rows + r][h] = bf16(y[(r*S + j)*2304 + h] + b_out[h]) for j = 1..k.
Status add_bias_slots(backend::Stream& s, const uint16_t* y, const float* b_out, uint16_t* y_bias,
                      int rows, int S, int k);

// 2) markov_step_u: updates state[r] from rnn_out+rnn_bias and writes u_out[r][0..255] = bf16(tanh(o)).
Status markov_step_u(backend::Stream& s, const float* rnn_out, const float* rnn_bias, float* state,
                     uint16_t* u_out, int rows, int j);

// 3) softcap_inplace: logits[r][0..kVocab-1] = kLogitCap * tanh(logits / kLogitCap).
Status softcap_inplace(backend::Stream& s, float* logits, int rows);

// d_j = argmax over the 200058 logits (ties: lower id) -> drafts[r*8 + j-1]; with pmax, pmax[r*8 + j-1] = q_j(d_j)
// at temperature 1 (the drafter's own confidence, known before d_j is admitted: usable by a non-anticipating
// draft-length rule); with target, logp[r*8 + j-1] = logits[t] - logsumexp(logits). 1 kernel.
struct SelectArgs {
  int rows = 0, j = 1;
  const float* logits = nullptr;  // f32 [rows][kLogitsLd]
  int32_t* drafts = nullptr;
  const int32_t* target = nullptr;
  int target_ld = 0;
  float* logp = nullptr;
  float* pmax = nullptr;
};
Status select(backend::Stream& s, const SelectArgs& a);

}  // namespace dk
}  // namespace spec
}  // namespace ts
