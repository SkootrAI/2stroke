// The paged KV memory: one device pool of blocks, a block table per sequence slot, and the host's free list. The block
// geometry is a value (blocks::KvLayout); the pool knows block_bytes, block_tokens and layers and nothing of what is in
// a block. A sequence reserves every block its cap needs when it is admitted, so a running one cannot run out.
//
// Order of use: init_tables(), then every other allocation of the model, then init_pool(), which takes what is left.
// blocks_total() and blocks_for_cap() never change after init_pool() and may be read from any thread.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backend/backend.h"
#include "blocks/state.h"
#include "core/status.h"

namespace ts {
namespace lm {

struct KvPoolOptions {
  int max_seqs = 16;
  int max_context = 0;          // sizes the tables; never shrunk
  size_t bytes = 0;             // > 0: the pool's size; 0: automatic
  size_t auto_limit = 0;        // automatic: at most this (0: no limit of its own)
  size_t margin = size_t{2} << 30;  // automatic: device memory left free
};

class KvPool {
 public:
  Status init_tables(backend::Device& device, backend::Stream& stream, const blocks::KvLayout& layout,
                     const KvPoolOptions& options);
  Status init_pool(backend::Device& device, backend::Stream* stream = nullptr);

  int blocks_total() const { return num_blocks_; }
  int blocks_free() const { return static_cast<int>(free_.size()); }
  // Blocks a sequence that holds `cap` positions takes.
  int blocks_for_cap(int cap) const;
  // The longest sequence the whole pool can hold (max_context when it holds that).
  int longest_sequence() const;

  // Gives the slot every block of positions [0, cap) and writes its table. The stream must be synchronized. After an
  // error the slot holds nothing.
  Status reserve(backend::Device& device, int seq, int cap);
  // Clear one layer of a newly reserved slot, coalescing adjacent physical blocks.
  Status clear_layer(backend::Device& device, backend::Stream& stream, int seq, int layer);
  // Returns the slot's blocks (host only: the caller made sure that no work uses them).
  void release(int seq);

  const blocks::KvView& view() const { return view_; }
  const blocks::KvLayout& layout() const { return layout_; }
  // The device blocks a slot holds, in table order. For tests.
  const std::vector<int32_t>& blocks_of(int seq) const { return held_[static_cast<size_t>(seq)]; }

 private:
  blocks::KvLayout layout_;
  KvPoolOptions opt_;
  blocks::KvView view_;
  backend::Buffer table_, pool_;
  int blocks_per_seq_ = 0;
  int num_blocks_ = 0;
  std::vector<int32_t> free_;
  std::vector<std::vector<int32_t>> held_;
};

}  // namespace lm
}  // namespace ts
