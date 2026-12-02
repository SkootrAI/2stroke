// Internal to src/kernels/attn: the flat parameter block every attention kernel receives, and the
// per-kernel launch functions the attn::attention launcher composes. Not a public interface.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace attn {
namespace detail {

// Everything a kernel of one visit needs, resolved on the host from the VisitCtx (POD, by value).
struct Params {
  // StepBatch (device arrays) and host capacities
  const int32_t* row_seq;
  const int32_t* row_npast;
  const int32_t* row_ntok;
  const int32_t* row_tok0;
  const int32_t* tok_row;
  const int32_t* tok_pos;
  int rows;
  int tokens;
  // layer
  int global;      // 1: global slot (dynamic conv, tau, no window)
  int slot;        // cache slot 0..47 (conv frame row)
  int kind_index;  // index among the 8 global or the 40 local slots
  const float* q_scale;      // [24][128]
  const float* rel_scale;    // [24][16]
  const uint16_t* rel_table; // bf16 [1024][16]
  const float* k_taps;       // [1024][4] lag order
  const float* v_taps;
  // activations
  uint16_t* proj;      // bf16 [Ttot][kProjLd]
  void* kv_new;        // cache dtype [Ttot][2][8][128] (prefill mode)
  uint16_t* attn_out;  // bf16 [Ttot][3072]
  // KV cache
  uint8_t* pool;
  model::KvDType kv_dtype;
  int num_blocks;
  int max_seqs;
  int global_blocks;
  const int32_t* local_table;
  const int32_t* global_table;
  // conv histories, sequence table
  uint16_t* conv;
  const int32_t* cap;
  uint32_t* error;
  // decode split-K
  int chunk;
  int nsplit;
  float* part;  // [rows][8][nsplit][3][kPartFloats]
};

Status launch_decode(backend::Stream& stream, const Params& p);
Status launch_decode_combine(backend::Stream& stream, const Params& p);
Status launch_verify_attend(backend::Stream& stream, const Params& p);
Status launch_verify_combine(backend::Stream& stream, const Params& p);
Status launch_prefill_post(backend::Stream& stream, const Params& p);
Status launch_prefill_attend(backend::Stream& stream, const Params& p);
Status launch_prefill_commit(backend::Stream& stream, const Params& p);

}  // namespace detail
}  // namespace attn
}  // namespace kernels
}  // namespace ts
