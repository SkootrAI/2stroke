// The state a layer may keep per sequence. Two kinds are built: `append` (KV: blocks for the
// reserved context, can be truncated) and `fixed` (a recurrent matrix, a conv tail: fixed bytes per slot, cannot be
// truncated). Device code reads them through KvView and FixedView.
//
// The KV type belongs to the layout, as a value: the core and the pool only use block_tokens, block_bytes and layers,
// and hand the rest to the blocks. A new type (int8, 4-bit, NVFP4, TurboQuant) is a new layout and a codec in the
// attention block; scales live inside the block, and one (token, head) group is the unit of writing, so appending a
// token never rewrites old data.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ts {
namespace blocks {

constexpr int kKvBlockTokens = 16;

struct KvLayout {
  std::string format;      // e.g. "fp16": part of the prefix-cache key and of log lines
  int codec = 0;           // the attention block's option; the core never reads it
  int layers = 0;          // layers that keep KV (0: a model without attention)
  int heads = 0;           // G: KV heads
  int head_dim = 0;        // d
  int block_tokens = kKvBlockTokens;  // positions a block holds: table[p / block_tokens], element p % block_tokens
  size_t block_bytes = 0;  // one layer's block, scales included; a multiple of 256
};

struct FixedLayout {
  std::string name;          // for log lines
  size_t bytes_per_seq = 0;  // 0: none
};

// Everything a model keeps per sequence.
struct StateLayout {
  KvLayout kv;
  FixedLayout fixed;
  bool can_truncate() const { return fixed.bytes_per_seq == 0; }
};

struct KvView {
  void* pool = nullptr;        // [num_blocks][block_bytes]
  const int32_t* table = nullptr;  // [S][layers][blocks_per_seq], -1 = no block
  int num_blocks = 0;
  int max_seqs = 0;
  int layers = 0;
  int blocks_per_seq = 0;
  int block_tokens = 0;
  size_t block_bytes = 0;
  int codec = 0;
  int heads = 0;
  int head_dim = 0;
};

struct FixedView {
  void* data = nullptr;  // [S][stride bytes]; null = none
  size_t stride = 0;
  int max_seqs = 0;
};

}  // namespace blocks
}  // namespace ts
