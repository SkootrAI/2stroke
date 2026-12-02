// Device helpers of the verify step (model/verify_kernels.h).
#include "backend/device_compat.h"
#include "blocks/inkling2/verify_kernels.h"

namespace ts {
namespace model {
namespace vkern {
namespace {

TS_GLOBAL void TS_LAUNCH_BOUNDS(288) copy_rows_kernel(const uint16_t* TS_RESTRICT src, uint16_t* TS_RESTRICT dst) {
  // 2304 bf16 = 288 x 16 bytes per row
  const size_t r = ts_block_x();
  const uint4* s = reinterpret_cast<const uint4*>(src + r * kHidden);
  uint4* d = reinterpret_cast<uint4*>(dst + r * kHidden);
  d[ts_thread_x()] = s[ts_thread_x()];
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
    verify_inputs_kernel(int rows, int T, const int32_t* row_seq, const int32_t* last_tok, const int32_t* drafts,
                         int ld, int32_t* ids) {
  const int t = static_cast<int>(ts_global_x());
  if (t >= rows * T) return;
  const int b = t / T, i = t % T;
  const int s = row_seq[b];
  ids[t] = s < 0 ? 0 : (i == 0 ? last_tok[s] : drafts[static_cast<size_t>(b) * ld + i - 1]);
}

// One workgroup per (row, local slot, chunk index); 256 threads move the K and V slots of one ring row.
template <bool kRestore>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) ring_kernel(RingArgs a, int k_bytes, int v_bytes) {
  const int item = static_cast<int>(ts_block_x());
  const int i = item % a.T;
  const int li = (item / a.T) % kNumLocalSlots;
  const int b = item / (a.T * kNumLocalSlots);
  const int seq = a.row_seq[b];
  if (seq < 0 || seq >= a.kv.max_seqs) return;
  const int pos = a.row_npast[b] + i;
  if (pos < kLocalRingTokens) return;  // the overwritten position pos - 1024 does not exist
  if (kRestore && i <= a.accepted[b]) return;
  const int id = a.kv.local_table[(static_cast<size_t>(seq) * kNumLocalSlots + li) * kLocalRingBlocks +
                                  ((pos >> 4) & (kLocalRingBlocks - 1))];
  if (id < 0 || id >= a.kv.num_blocks) return;
  uint8_t* blk = static_cast<uint8_t*>(a.kv.pool) + static_cast<size_t>(id) * kv_block_bytes(a.kv.dtype);
  const size_t tok_bytes = static_cast<size_t>(kKvHeads) * static_cast<size_t>(k_bytes + v_bytes);
  uint8_t* sv = static_cast<uint8_t*>(a.save) + static_cast<size_t>(item) * tok_bytes;
  const int tid = static_cast<int>(ts_thread_x());
  const int tok = pos & 15;
  const int k_chunks = k_bytes >> 4;  // 16-byte chunks per head
  const int v_chunks = v_bytes >> 4;
  const int total_k = kKvHeads * k_chunks;
  const int total_v = kKvHeads * v_chunks;
  if (tid < total_k) {
    const int g = tid / k_chunks, c = tid % k_chunks;
    uint8_t* cache = blk + kv_k_slot_offset(a.kv.dtype, g, tok) + static_cast<size_t>(c) * 16;
    uint8_t* keep = sv + static_cast<size_t>(tid) * 16;
    if (kRestore) *reinterpret_cast<uint4*>(cache) = *reinterpret_cast<const uint4*>(keep);
    else *reinterpret_cast<uint4*>(keep) = *reinterpret_cast<const uint4*>(cache);
  }
  if (tid < total_v) {
    const int g = tid / v_chunks, c = tid % v_chunks;
    uint8_t* cache = blk + kv_v_slot_offset(a.kv.dtype, g, tok) + static_cast<size_t>(c) * 16;
    uint8_t* keep = sv + static_cast<size_t>(total_k + tid) * 16;
    if (kRestore) *reinterpret_cast<uint4*>(cache) = *reinterpret_cast<const uint4*>(keep);
    else *reinterpret_cast<uint4*>(keep) = *reinterpret_cast<const uint4*>(cache);
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(64) accept_kernel(AcceptArgs a) {
  const int b = static_cast<int>(ts_thread_x());
  if (b >= a.rows) return;
  const int seq = a.live_seq[b];
  if (seq < 0) return;
  const int y = a.out_token[b];
  a.last_tok[seq] = y;
  const int c = a.tok_count[seq];
  if (c < a.log_cap) a.tok_log[static_cast<size_t>(seq) * a.log_cap + c] = y;
  a.tok_count[seq] = c + 1;
  a.committed[b * a.T + a.i] = y;
  const int k = a.T - 1;
  bool stop = false;
  for (int j = 0; j < a.n_stop; ++j) stop = stop || y == a.stop[j];
  if (!stop && a.i < k && y == a.drafts[static_cast<size_t>(b) * a.drafts_ld + a.i]) return;
  a.accepted[b] = a.i;
  a.live_seq[b] = -1;
}

}  // namespace

Status copy_rows(backend::Stream& s, const uint16_t* src, uint16_t* dst, int rows) {
  if (!src || !dst || rows < 0) return invalid_argument("vkern::copy_rows: bad arguments");
  if (rows == 0) return Status::ok();
  return TS_LAUNCH(copy_rows_kernel, dim3(rows), dim3(kHidden / 8), 0, s, src, dst);
}

Status verify_inputs(backend::Stream& s, int rows, int T, const int32_t* row_seq, const int32_t* last_tok,
                     const int32_t* drafts, int drafts_ld, int32_t* input_ids) {
  if (rows <= 0 || T <= 0 || !row_seq || !last_tok || !input_ids || (T > 1 && (!drafts || drafts_ld < T - 1)))
    return invalid_argument("vkern::verify_inputs: bad arguments");
  const int n = rows * T;
  return TS_LAUNCH(verify_inputs_kernel, dim3((n + 255) / 256), dim3(256), 0, s, rows, T, row_seq, last_tok, drafts,
                   drafts_ld, input_ids);
}

size_t ring_save_bytes(KvDType dtype, int rows, int T) {
  return static_cast<size_t>(rows) * kNumLocalSlots * T * kv_token_bytes(dtype);
}

static Status ring_launch(backend::Stream& s, const RingArgs& a, bool restore) {
  if (!a.kv.pool || !a.kv.local_table || a.rows <= 0 || a.T <= 0 || !a.row_seq || !a.row_npast || !a.save ||
      (restore && !a.accepted))
    return invalid_argument("vkern::ring_%s: bad arguments", restore ? "restore" : "save");
  const int items = a.rows * kNumLocalSlots * a.T;
  const int kb = static_cast<int>(kv_k_slot_bytes(a.kv.dtype));
  const int vb = static_cast<int>(kv_v_slot_bytes(a.kv.dtype));
  if (restore) return TS_LAUNCH(ring_kernel<true>, dim3(items), dim3(256), 0, s, a, kb, vb);
  return TS_LAUNCH(ring_kernel<false>, dim3(items), dim3(256), 0, s, a, kb, vb);
}

Status ring_save(backend::Stream& s, const RingArgs& a) { return ring_launch(s, a, false); }
Status ring_restore(backend::Stream& s, const RingArgs& a) { return ring_launch(s, a, true); }

Status accept(backend::Stream& s, const AcceptArgs& a) {
  if (a.rows <= 0 || a.rows > 64 || a.T <= 0 || a.i < 0 || a.i >= a.T || !a.live_seq || !a.out_token || !a.accepted ||
      !a.committed || !a.last_tok || !a.tok_log || !a.tok_count || (a.T > 1 && !a.drafts) || a.n_stop < 0 ||
      a.n_stop > kMaxStopIds)
    return invalid_argument("vkern::accept: bad arguments");
  return TS_LAUNCH(accept_kernel, dim3(1), dim3(64), 0, s, a);
}

}  // namespace vkern
}  // namespace model
}  // namespace ts
