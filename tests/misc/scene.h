// Test scene for the misc kernels: a step's batch, role buffers, scratch buffers, one layer's random
// weights (real shapes) and conv state, with host copies for the CPU references.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "gpu_util.h"
#include "kernels/misc/misc.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace misc_test {

using namespace ts::model;

// One step's worth of state: batch rows with given token counts (0 = inactive row), role buffers,
// the scratch buffers, one layer's weights, conv state for 4 sequences.
struct Scene {
  Pool& pool;
  int rows = 0, T = 0, cap = 0;
  std::vector<int> ntok, npast, seq, tok0, tok_row, pos;
  StepBatch batch;
  StepBuffers buf;
  LayerWeights L;
  ConvStateView conv;
  SeqTable seqs;
  std::vector<float> msgq_h;  // [12][4][D]
  const float* msgq = nullptr;
  std::vector<std::vector<float>> role_h;  // bf16-valued host copies per role [cap][D]
  std::vector<float> h_h;                  // [cap][D]
  // host copies of the layer's small weights
  std::vector<float> attn_q_h, mlp_q_h, norm_h[3], mlp_norm_h, attn_taps_h, mlp_taps_h;
  std::vector<uint16_t> down_h, fg_h;

  Scene(Pool& p, const std::vector<int>& tokens_per_row, uint64_t seed) : pool(p) {
    rows = static_cast<int>(tokens_per_row.size());
    ntok = tokens_per_row;
    int t = 0;
    for (int b = 0; b < rows; ++b) {
      seq.push_back(ntok[b] > 0 ? b % 4 : -1);
      npast.push_back(ntok[b] > 0 ? 5 + 7 * b : 0);
      tok0.push_back(t);
      for (int i = 0; i < ntok[b]; ++i) {
        tok_row.push_back(b);
        pos.push_back(npast[b] + i);
      }
      t += ntok[b];
    }
    tok0.push_back(t);
    T = t;
    // unused token rows past the live ones (bucket padding)
    tok_row.push_back(-1);
    pos.push_back(0);
    T += 1;
    cap = T + 3;  // plane stride differs from T on purpose
    std::vector<int> row_logit(rows);
    for (int b = 0; b < rows; ++b) row_logit[b] = ntok[b] > 0 ? tok0[b + 1] - 1 : -1;
    std::vector<int> ids(T, 7);
    batch.rows = rows;
    batch.tokens = T;
    batch.decode = false;
    batch.max_kv_len = 64;
    batch.row_seq = pool.up(seq);
    batch.row_npast = pool.up(npast);
    batch.row_ntok = pool.up(ntok);
    batch.row_tok0 = pool.up(tok0);
    batch.row_logit = pool.up(row_logit);
    batch.tok_row = pool.up(tok_row);
    batch.tok_pos = pool.up(pos);
    batch.input_ids = pool.up(ids);

    buf.capacity_tokens = cap;
    buf.capacity_rows = rows;
    role_h.resize(kNumRoles);
    for (int r = 1; r < kNumRoles; ++r) {
      role_h[r] = bf16_round(normal(static_cast<size_t>(cap) * kHidden, seed + 11 * r, 0.3 + 0.4 * r));
      buf.role[r] = pool.up(to_bf16(role_h[r]));
    }
    for (int r = 0; r < 3; ++r) buf.u[r] = pool.zeros<uint16_t>(static_cast<size_t>(cap) * kHidden);
    buf.depth = pool.zeros<float>(3ull * cap * kHidden);
    buf.msg = pool.zeros<float>(4ull * cap * kHidden);
    buf.gate_z = pool.zeros<float>(static_cast<size_t>(cap) * 4 * kGateRank);
    buf.gated = pool.zeros<float>(3ull * cap * kHidden);
    h_h = normal(static_cast<size_t>(cap) * kHidden, seed + 99, 1.7);
    buf.h = pool.up(h_h);
    buf.moe_x = pool.zeros<uint16_t>(static_cast<size_t>(cap) * kHidden);
    buf.sync = pool.zeros<uint32_t>(step_sync_words(cap));
    const size_t ws = std::max(kernels::misc::attn_input_workspace_bytes(cap), kernels::misc::mlp_input_workspace_bytes(cap));
    buf.ws.ptr = pool.raw(ws);
    buf.ws.bytes = ws;

    attn_q_h = normal(3ull * kHidden, seed + 1, 1.0);
    mlp_q_h = normal(kHidden, seed + 2, 1.0);
    for (int r = 0; r < 3; ++r) norm_h[r] = bf16_round(normal(kHidden, seed + 3 + r, 0.2, 1.0));
    mlp_norm_h = bf16_round(normal(kHidden, seed + 7, 0.2, 1.0));
    down_h = to_bf16(normal(4ull * kGateRank * kGateIn, seed + 8, 1.0 / std::sqrt(4608.0) * 3.0));
    fg_h = to_bf16(normal(4ull * kHidden * 128, seed + 9, 0.15));
    msgq_h = normal(12ull * 4 * kHidden, seed + 10, 1.0);
    attn_taps_h = bf16_round(normal(4ull * kHidden, seed + 12, 0.4));
    mlp_taps_h = bf16_round(normal(4ull * kHidden, seed + 13, 0.4));
    L.attn_query = pool.up(attn_q_h);
    L.mlp_query = pool.up(mlp_q_h);
    for (int r = 0; r < 3; ++r) L.in_norm[r] = pool.up(norm_h[r]);
    L.mlp_norm = pool.up(mlp_norm_h);
    L.gates.down = pool.up(down_h);
    L.gates.fg = pool.up(fg_h);
    L.attn_sconv_taps = pool.up(attn_taps_h);
    L.mlp_sconv_taps = pool.up(mlp_taps_h);
    msgq = pool.up(msgq_h);

    conv.max_seqs = 4;
    conv.data = pool.zeros<uint16_t>(4ull * kSlots * kConvFrames * kConvWidth);
    seqs.max_seqs = 4;
    seqs.error = pool.zeros<uint32_t>(4);
    seqs.cap = pool.up(std::vector<int>(4, 1 << 20));
  }

  VisitCtx ctx(int visit) {
    VisitCtx c;
    c.visit = visit;
    c.layer = &L;
    c.msg_queries = msgq;
    c.batch = &batch;
    c.buf = &buf;
    c.conv = conv;
    c.seqs = seqs;
    return c;
  }
  const float* role_row(Role r, int t) const { return role_h[static_cast<int>(r)].data() + static_cast<size_t>(t) * kHidden; }
  bool live(int t) const { return tok_row[t] >= 0; }
};


}  // namespace misc_test
}  // namespace ts
