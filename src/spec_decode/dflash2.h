// DFlash2 block-diffusion speculative drafter (Nanbeige4.3-3B-Dflash2).
//
// Loads bundled `dflash2.*` tensors from a .2sw TensorList:
//  - 5-layer NVFP4_g16 (or Q8G/BF16 fallback) transformer with GroupedDynamicCausalConv (prepare + finish)
//  - Q8G fc projection + F32 norms on device
//  - Host-mmap predecessor_codebook / successor_codebook (0 GiB GPU VRAM)
//  - Per-sequence lazily-allocated GPU context KV cache
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "kernels/dense/dense.h"
#include "weights/model_source.h"

namespace ts {
namespace spec {

struct DFlash2Config {
  int hidden = 3072;
  int ffn = 10752;
  int n_layers = 5;
  int n_heads = 48;
  int n_kv_heads = 8;
  int head_dim = 128;
  int vocab = 166144;
  int block_size = 8;
  int mask_token_id = 166143;
  int conv_taps = 2;
  int conv_group_size = 16;
  int selector_rank = 256;
  int selector_top_k = 16;
  float rms_eps = 1e-5f;
  float rope_theta = 120000000.0f;
  std::array<int, 5> target_layer_ids = {1, 10, 22, 32, 40};
  int max_ctx = 4096;
  int max_seqs = 4;
};

class DFlash2Drafter {
 public:
  static bool has_tensors(const weights::TensorList& tl);
  static Result<std::unique_ptr<DFlash2Drafter>> create(backend::Device& dev, backend::Stream& stream,
                                                       const weights::TensorList& tl, const DFlash2Config& cfg);
  ~DFlash2Drafter();

  DFlash2Drafter(const DFlash2Drafter&) = delete;
  DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

  const DFlash2Config& config() const { return cfg_; }
  int max_draft() const { return cfg_.block_size - 1; }
  int max_ctx() const { return cfg_.max_ctx; }

  // Project captured target hidden states [T, ld_cap] (5 * hidden BF16 per row) for `count` tokens
  // indexed by `dev_tok_indices` into context KV positions `dev_dst_positions` of sequence `seq`.
  Status consume_captures(backend::Stream& stream, const uint16_t* captured_h, int ld_cap, int seq,
                          const int32_t* dev_tok_indices, const int32_t* dev_dst_positions, int count);

  // Run the 5-layer DFlash2 block-diffusion pass over `blk_embeds_bf16` ([block_size, hidden] BF16 for
  // [anchor_id, mask_token_id, ...]), target `lm_head` top-K, and host-mmap CandidateSelector greedy walk.
  Status draft_greedy(backend::Stream& stream, int seq, int anchor_pos, int32_t anchor_id,
                      const uint16_t* blk_embeds_bf16, const kernels::dense::DenseWeights& lm_head,
                      std::vector<int32_t>* out_drafts);

  Status ensure_seq(int seq);

 private:
  struct Impl;
  DFlash2Drafter(DFlash2Config cfg, std::unique_ptr<Impl> impl);

  DFlash2Config cfg_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace spec
}  // namespace ts
