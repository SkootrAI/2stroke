// Decode attention: every live batch row has one new token. Per row: q/k norm, rotary positions, the
// new K and V into the paged KV, softmax attention over every cached position and the new one, and the head outputs.
// One launch for up to 1,024 keys, one more (combine) above.
//
// Math: q and k normalized per head, then rotated; softmax of q k / sqrt(d) over every earlier position. Norms, rotation, scores, softmax and the value sum are FP32. Keys and values
// are used as stored (the new token's too, so a later step and prefill see the same numbers); q is rounded to FP16 for
// the dot product. Output BF16, rounded once.
//
// Sizes and options are values. The steps of two shapes have an exact copy (attn_copy: every size is a constant); a shape with
// a compiled class (attn_class_name) uses that otherwise; any other shape runs the runtime-size build (head_dim 128
// or 256, up to kMaxQueriesPerGroup queries a KV head). All give the same bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "backend/backend.h"
#include "blocks/kv.h"
#include "blocks/rope.h"
#include "blocks/state.h"
#include "blocks/step.h"
#include "core/status.h"

namespace ts {
namespace blocks {

#if defined(TWOSTROKE_HAVE_HIP)
// Host-side hint for one decode launch. The immutable FP8 matrix must outlive graph replay.
struct AttnPrefetch {
  const void* weights = nullptr;  // [2048][4096], 16-byte aligned
  bool launched = false;
};
#endif

struct AttnShape {
  int heads = 0;     // Hq
  int kv_heads = 0;  // Hkv, divides Hq; query head c uses KV head floor(c / (Hq / Hkv))
  int head_dim = 0;  // d, a value of its own (never width / Hq)
};

enum class AttnBuild { kAuto, kRuntime, kClass, kCopy };  // kAuto: the exact copy, else the compiled class, if there is one

struct AttnOptions {
  double norm_eps = 1e-6;               // inside the root; used where a gain is given
  float norm_gain_bias = 0.0f;          // added to q_gain/k_gain in FP32 (1.0f for 1+w RMSNorm)
  float score_scale = 0.0f;             // 0: 1 / sqrt(head_dim)
  RopePairs rope_pairs = RopePairs::kHalf;
  int rot_dim = 0;                      // channels of a head that are rotated (even, <= head_dim); 0 = all
  bool v_norm = false;                  // scaleless RMSNorm on V per head before KV store (Gemma 4)
  int sliding_window = 0;               // > 0: attend only to keys with q_pos - k_pos < sliding_window
  bool output_gate = false;             // declared: not built
  AttnBuild build = AttnBuild::kAuto;
  int chunk = 0;                        // keys a workgroup takes at most; 0 = 1,024. For tests
};

struct AttnArgs {
  StepView step;
  SeqView seqs;
  KvView kv;
  int layer = 0;                    // KV layer
  const uint16_t* qkv = nullptr;    // [T][qkv_ld] BF16
  int qkv_ld = 0;                   // 0: (Hq + 2 Hkv) d
  int q_off = 0, k_off = -1, v_off = -1;  // first element of q, k and v in a row; -1: q, then k, then v
  const uint16_t* q_gain = nullptr;  // [d] BF16, null = q is not normalized
  const uint16_t* k_gain = nullptr;  // [d] BF16, null = k is not normalized
  const uint64_t* rope = nullptr;    // [rot_dim / 2] rope_turns()
  float* workspace = nullptr;        // attn_workspace_bytes(); may be shared by all layers
  uint16_t* out = nullptr;           // [T][out_ld] BF16
  int out_ld = 0;                    // 0: Hq d
  uint16_t* q_codes = nullptr;       // tests only: [rows][Hq d], the FP16 codes of each live row's normalized, rotated q
};

// Keys a workgroup takes. Measured on gfx1201 with 32 heads: 4,096 keys take 10 % less time at 32,768 keys, 3 % at 40,960, and
// twice the time at 4,096 keys.
constexpr int kAttnChunk = 1024;
constexpr int kAttnMaxChunk = 4096;
#if defined(TWOSTROKE_HAVE_METAL) || defined(TWOSTROKE_ENABLE_METAL)
constexpr int kMaxQueriesPerGroup = 16;
#else
constexpr int kMaxQueriesPerGroup = 8;
#endif

// Workspace of a step of `rows` rows with up to kv_len keys; 0 when no combine runs.
size_t attn_workspace_bytes(const AttnShape& shape, const AttnOptions& options, int rows, int kv_len);
// The exact copy a step uses: "32x8x128", "16x8x128", or "" when a size, an offset, a stride or an option differs from what it
// is compiled for (no padding, q and k norm with eps 1e-6, 1 / sqrt(d), 1,024 keys a split, no test output).
std::string attn_copy(const AttnShape& shape, const AttnOptions& options, const AttnArgs& args);
// The compiled class kAuto picks for a shape, e.g. "d128xq4", or "runtime".
std::string attn_class_name(const AttnShape& shape);

// The row arrays as the host built them, before they go to the device: every live row (0 <= row_seq < max_seqs) has its
// own sequence, and token rows [row_tok0, row_tok0 + row_ntok) of its own inside [0, tokens) (no row_ntok: one). The kernels trust row_tok0: a bad one would read and write out of
// bounds. The row arrays must not change between the launch and its end (the engine uploads them, queues the step and
// waits for its tokens before the next upload): lanes of one workgroup read them at different times and must agree.
Status attn_check_rows(int rows, int tokens, int max_seqs, const int32_t* row_seq, const int32_t* row_tok0,
                       const int32_t* row_ntok = nullptr);

// Queues the decode attention of one layer. Rows with row_seq < 0 or outside the slots touch nothing. Sets
// kErrPastCap (position past the cap, the table or the graph's bucket: nothing is written), kErrKvBlockMissing (a
// block of the history or of the new position is not there: it is skipped) and kErrNonFinite (a non-finite q, k, v or
// output, or one the KV format cannot hold).
Status attn_decode(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnArgs& args);

// The part of attn_check() that needs only the shape and the options.
Status attn_check_shape(const AttnShape& shape, const AttnOptions& options);

// What the launcher checks and how it cuts the keys; also for hosts without a device.
Status attn_check(const AttnShape& shape, const AttnOptions& options, const AttnArgs& args);

}  // namespace blocks
}  // namespace ts
