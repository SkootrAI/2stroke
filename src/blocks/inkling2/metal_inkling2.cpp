// Apple Metal implementation of ts::model::{out_proj_fused, kern::*, vkern::*} (proj.h + verify_kernels.h).
#include <algorithm>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "blocks/inkling2/proj.h"
#include "blocks/inkling2/verify_kernels.h"

namespace ts {
namespace model {
namespace {

namespace mtl = ts::backend::metal;

constexpr const char* kInkModelMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

constant int kHidden = 2304;
constant int kQDim = 3072;
constant int kKvHeads = 8;
constant int kNumLocalSlots = 40;
constant int kLocalRingBlocks = 64;
constant int kLocalRingTokens = 1024;
constant int kConvFrames = 4;
constant int kConvWidth = 6656;
constant int kConvSlots = 48;
constant int kConvOffAttn = 2048;
constant float kStaticConvDiv = 2.23606797749979f;  // sqrt(5)

inline float bf16_to_f32(uint16_t b) { return as_type<float>(uint32_t(b) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }

struct OutConvParams {
  int32_t group;
  int32_t groups;
  int32_t max_seqs;
  int32_t slot;
  int32_t boundary;
};

// Fused 1-token Q8G out_proj (2304 x 3072) + attn branch_conv -> h + conv ring update (ZERO SRAM, ZERO barriers!).
// Grid: (kHidden / 16 = 144, 1), TG: 128 (4 warps x 4 rows = 16 channels/TG).
kernel void ink_out_proj_conv_k(device const int8_t* w_q [[buffer(0)]],
                                device const float* w_scales [[buffer(1)]],
                                device const uint16_t* attn_out [[buffer(2)]],
                                device const int32_t* row_seq [[buffer(3)]],
                                device const int32_t* row_npast [[buffer(4)]],
                                device uint16_t* conv [[buffer(5)]],
                                device const float* taps_buf [[buffer(6)]],
                                device const uint16_t* x_in [[buffer(7)]],
                                device float* h_out [[buffer(8)]],
                                constant OutConvParams& p [[buffer(9)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint bid [[threadgroup_position_in_grid]]) {
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int row0 = (int(bid) * 4 + warp) * 4;
  if (row0 >= kHidden) return;

  constexpr int n16 = kQDim >> 4;  // 192
  const bool pow2g = (p.group & (p.group - 1)) == 0;
  const int gshift = pow2g ? int(ctz(uint32_t(p.group))) : 0;
  device const uint4* w0 = reinterpret_cast<device const uint4*>(w_q + size_t(row0) * kQDim);
  device const float* s0 = w_scales + size_t(row0) * size_t(p.groups);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int v = lane; v < n16; v += 32) {
    const int c0 = v << 4;
    const int g = pow2g ? (c0 >> gshift) : (c0 / p.group);
    const uint4 x0 = *reinterpret_cast<device const uint4*>(attn_out + c0);
    const uint4 x1 = *reinterpret_cast<device const uint4*>(attn_out + c0 + 8);
    const half4 v0(half(as_type<float>(x0.x << 16)), half(as_type<float>(x0.x & 0xffff0000u)),
                   half(as_type<float>(x0.y << 16)), half(as_type<float>(x0.y & 0xffff0000u)));
    const half4 v1(half(as_type<float>(x0.z << 16)), half(as_type<float>(x0.z & 0xffff0000u)),
                   half(as_type<float>(x0.w << 16)), half(as_type<float>(x0.w & 0xffff0000u)));
    const half4 v2(half(as_type<float>(x1.x << 16)), half(as_type<float>(x1.x & 0xffff0000u)),
                   half(as_type<float>(x1.y << 16)), half(as_type<float>(x1.y & 0xffff0000u)));
    const half4 v3(half(as_type<float>(x1.z << 16)), half(as_type<float>(x1.z & 0xffff0000u)),
                   half(as_type<float>(x1.w << 16)), half(as_type<float>(x1.w & 0xffff0000u)));
    {
      const uint4 qw = w0[v];
      const float ps = (float(dot(half4(as_type<char4>(qw.x)), v0)) + float(dot(half4(as_type<char4>(qw.y)), v1))) +
                       (float(dot(half4(as_type<char4>(qw.z)), v2)) + float(dot(half4(as_type<char4>(qw.w)), v3)));
      a0 = fma(ps, s0[g], a0);
    }
    {
      const uint4 qw = w0[size_t(n16) + v];
      const float ps = (float(dot(half4(as_type<char4>(qw.x)), v0)) + float(dot(half4(as_type<char4>(qw.y)), v1))) +
                       (float(dot(half4(as_type<char4>(qw.z)), v2)) + float(dot(half4(as_type<char4>(qw.w)), v3)));
      a1 = fma(ps, s0[size_t(p.groups) + g], a1);
    }
    {
      const uint4 qw = w0[size_t(2 * n16) + v];
      const float ps = (float(dot(half4(as_type<char4>(qw.x)), v0)) + float(dot(half4(as_type<char4>(qw.y)), v1))) +
                       (float(dot(half4(as_type<char4>(qw.z)), v2)) + float(dot(half4(as_type<char4>(qw.w)), v3)));
      a2 = fma(ps, s0[size_t(2 * p.groups) + g], a2);
    }
    {
      const uint4 qw = w0[size_t(3 * n16) + v];
      const float ps = (float(dot(half4(as_type<char4>(qw.x)), v0)) + float(dot(half4(as_type<char4>(qw.y)), v1))) +
                       (float(dot(half4(as_type<char4>(qw.z)), v2)) + float(dot(half4(as_type<char4>(qw.w)), v3)));
      a3 = fma(ps, s0[size_t(3 * p.groups) + g], a3);
    }
  }
  a0 = simd_sum(a0);
  a1 = simd_sum(a1);
  a2 = simd_sum(a2);
  a3 = simd_sum(a3);
  if (lane == 0) {
    const int p0 = row_npast[0];
    const float vals[4] = {a0, a1, a2, a3};
    device uint16_t* hbase = conv + (size_t(seq) * kConvSlots + size_t(p.slot)) * (kConvFrames * kConvWidth) + size_t(kConvOffAttn);
    for (int i = 0; i < 4; ++i) {
      const int c = row0 + i;
      const uint16_t zb = f32_to_bf16(vals[i]);
      const float z0 = bf16_to_f32(zb);
      const float4 taps = *reinterpret_cast<device const float4*>(taps_buf + size_t(c) * 4);
      device uint16_t* hist = hbase + size_t(c);
      const float z1 = (p0 - 1 < 0) ? 0.0f : bf16_to_f32(hist[size_t((p0 - 1) & 3) * kConvWidth]);
      const float z2 = (p0 - 2 < 0) ? 0.0f : bf16_to_f32(hist[size_t((p0 - 2) & 3) * kConvWidth]);
      const float z3 = (p0 - 3 < 0) ? 0.0f : bf16_to_f32(hist[size_t((p0 - 3) & 3) * kConvWidth]);
      const float y = round_bf16((((taps.w * z3 + taps.z * z2) + taps.y * z1) + taps.x * z0 + z0) / kStaticConvDiv);
      h_out[c] = p.boundary ? y : (bf16_to_f32(x_in[c]) + y);
      hist[size_t(p0 & 3) * kConvWidth] = zb;
    }
  }
}

struct Bf16ToF16Params {
  int32_t ld_src;
  int32_t ld_dst;
  int32_t rows;
  int32_t cols;
};

kernel void ink_bf16_to_f16_k(device const uint16_t* src [[buffer(0)]],
                              device half* dst [[buffer(1)]],
                              constant Bf16ToF16Params& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
  const size_t total = size_t(p.rows) * size_t(p.cols);
  if (size_t(gid) >= total) return;
  const int r = int(gid / uint(p.cols));
  const int c = int(gid - uint(r) * uint(p.cols));
  dst[size_t(r) * size_t(p.ld_dst) + size_t(c)] = half(bf16_to_f32(src[size_t(r) * size_t(p.ld_src) + size_t(c)]));
}

struct StepEndParams {
  int32_t rows;
  int32_t log_cap;
  int32_t advance;
};

kernel void ink_step_end_k(device const int32_t* row_seq [[buffer(0)]],
                           device int32_t* row_npast [[buffer(1)]],
                           device int32_t* tok_pos [[buffer(2)]],
                           device const int32_t* out_token [[buffer(3)]],
                           device int32_t* last_tok [[buffer(4)]],
                           device int32_t* tok_log [[buffer(5)]],
                           device int32_t* tok_count [[buffer(6)]],
                           constant StepEndParams& p [[buffer(7)]],
                           uint tid [[thread_position_in_threadgroup]]) {
  const int b = int(tid);
  if (b >= p.rows) return;
  const int s = row_seq[b];
  if (s < 0) return;
  const int t = out_token[b];
  last_tok[s] = t;
  const int c = tok_count[s];
  if (c < p.log_cap) tok_log[size_t(s) * size_t(p.log_cap) + size_t(c)] = t;
  tok_count[s] = c + 1;
  if (p.advance) {
    const int n = row_npast[b] + 1;
    row_npast[b] = n;
    tok_pos[b] = n;
  }
}

kernel void ink_gather_inputs_k(device const int32_t* row_seq [[buffer(0)]],
                                device const int32_t* last_tok [[buffer(1)]],
                                device int32_t* input_ids [[buffer(2)]],
                                constant int32_t& rows [[buffer(3)]],
                                uint tid [[thread_position_in_threadgroup]]) {
  const int b = int(tid);
  if (b >= rows) return;
  const int s = row_seq[b];
  input_ids[b] = s >= 0 ? last_tok[s] : 0;
}

kernel void ink_empty_k() {}

kernel void ink_stamp_k(device uint64_t* dst [[buffer(0)]], uint tid [[thread_position_in_threadgroup]]) {
  if (tid == 0) *dst = 0ull;
}

kernel void ink_copy_rows_k(device const uint4* src [[buffer(0)]],
                            device uint4* dst [[buffer(1)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]]) {
  const size_t r = size_t(bid);
  dst[r * (kHidden / 8) + tid] = src[r * (kHidden / 8) + tid];
}

struct VerifyInputsParams {
  int32_t rows;
  int32_t T;
  int32_t drafts_ld;
};

kernel void ink_verify_inputs_k(device const int32_t* row_seq [[buffer(0)]],
                                device const int32_t* last_tok [[buffer(1)]],
                                device const int32_t* drafts [[buffer(2)]],
                                device int32_t* ids [[buffer(3)]],
                                constant VerifyInputsParams& p [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
  const int t = int(gid);
  if (t >= p.rows * p.T) return;
  const int b = t / p.T, i = t - b * p.T;
  const int s = row_seq[b];
  ids[t] = s < 0 ? 0 : (i == 0 ? last_tok[s] : drafts[size_t(b) * size_t(p.drafts_ld) + size_t(i - 1)]);
}

struct RingParams {
  int32_t rows;
  int32_t T;
  int32_t max_seqs;
  int32_t num_blocks;
  int32_t block_bytes;
  int32_t k_bytes;
  int32_t v_bytes;
  int32_t restore;
};

kernel void ink_ring_k(device uint8_t* pool [[buffer(0)]],
                       device const int32_t* local_table [[buffer(1)]],
                       device const int32_t* row_seq [[buffer(2)]],
                       device const int32_t* row_npast [[buffer(3)]],
                       device const int32_t* accepted [[buffer(4)]],
                       device uint8_t* save [[buffer(5)]],
                       constant RingParams& p [[buffer(6)]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint bid [[threadgroup_position_in_grid]]) {
  const int item = int(bid);
  const int i = item % p.T;
  const int li = (item / p.T) % kNumLocalSlots;
  const int b = item / (p.T * kNumLocalSlots);
  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = row_npast[b] + i;
  if (pos < kLocalRingTokens) return;
  if (p.restore && i <= accepted[b]) return;
  const int id = local_table[(size_t(seq) * kNumLocalSlots + size_t(li)) * kLocalRingBlocks +
                             size_t((pos >> 4) & (kLocalRingBlocks - 1))];
  if (id < 0 || id >= p.num_blocks) return;
  device uint8_t* blk = pool + size_t(id) * size_t(p.block_bytes);
  const size_t tok_bytes = size_t(kKvHeads) * size_t(p.k_bytes + p.v_bytes);
  device uint8_t* sv = save + size_t(item) * tok_bytes;
  const int tok = pos & 15;
  const int k_chunks = p.k_bytes >> 4;
  const int v_chunks = p.v_bytes >> 4;
  const int total_k = kKvHeads * k_chunks;
  const int total_v = kKvHeads * v_chunks;
  if (int(tid) < total_k) {
    const int g = int(tid) / k_chunks, c = int(tid) % k_chunks;
    const size_t koff = (size_t(g) * 16u + size_t(tok)) * size_t(p.k_bytes) + size_t(c) * 16u;
    device uint4* cache = reinterpret_cast<device uint4*>(blk + koff);
    device uint4* keep = reinterpret_cast<device uint4*>(sv + size_t(tid) * 16u);
    if (p.restore) *cache = *keep;
    else *keep = *cache;
  }
  if (int(tid) < total_v) {
    const int g = int(tid) / v_chunks, c = int(tid) % v_chunks;
    const size_t voff = size_t(kKvHeads) * 16u * size_t(p.k_bytes) +
                        (size_t(g) * 16u + size_t(tok)) * size_t(p.v_bytes) + size_t(c) * 16u;
    device uint4* cache = reinterpret_cast<device uint4*>(blk + voff);
    device uint4* keep = reinterpret_cast<device uint4*>(sv + size_t(total_k + int(tid)) * 16u);
    if (p.restore) *cache = *keep;
    else *keep = *cache;
  }
}

struct AcceptParams {
  int32_t rows;
  int32_t T;
  int32_t i;
  int32_t drafts_ld;
  int32_t log_cap;
  int32_t n_stop;
  int32_t stop[16];
};

kernel void ink_accept_k(device int32_t* live_seq [[buffer(0)]],
                         device const int32_t* out_token [[buffer(1)]],
                         device const int32_t* drafts [[buffer(2)]],
                         device int32_t* accepted [[buffer(3)]],
                         device int32_t* committed [[buffer(4)]],
                         device int32_t* last_tok [[buffer(5)]],
                         device int32_t* tok_log [[buffer(6)]],
                         device int32_t* tok_count [[buffer(7)]],
                         constant AcceptParams& p [[buffer(8)]],
                         uint tid [[thread_position_in_threadgroup]]) {
  const int b = int(tid);
  if (b >= p.rows) return;
  const int seq = live_seq[b];
  if (seq < 0) return;
  const int y = out_token[b];
  last_tok[seq] = y;
  const int c = tok_count[seq];
  if (c < p.log_cap) tok_log[size_t(seq) * size_t(p.log_cap) + size_t(c)] = y;
  tok_count[seq] = c + 1;
  committed[b * p.T + p.i] = y;
  const int k = p.T - 1;
  bool stop = false;
  for (int j = 0; j < p.n_stop; ++j) stop = stop || (y == p.stop[j]);
  if (!stop && p.i < k && y == drafts[size_t(b) * size_t(p.drafts_ld) + size_t(p.i)]) return;
  accepted[b] = p.i;
  live_seq[b] = -1;
}
)msl";

constexpr const char* kLib = "metal_ink_model";

}  // namespace

Status out_proj_fused(backend::Stream& stream, const VisitCtx& ctx, uint32_t*, bool* did_mlp_read) {
  if (did_mlp_read) *did_mlp_read = false;
  if (!ctx.layer || !ctx.batch || !ctx.buf || ctx.visit < 0 || ctx.visit >= kVisits)
    return invalid_argument("metal model::out_proj_fused: bad ctx");
  const StepBatch& bt = *ctx.batch;
  const StepBuffers& b = *ctx.buf;
  const kernels::dense::DenseWeights& wo = ctx.layer->attn.wo;
  const VisitInfo vi = visit_info(ctx.visit);
  const bool ok = bt.decode && bt.tokens == 1 && bt.rows == 1 && ctx.conv.data && ctx.layer->attn_sconv_taps && b.h &&
                  b.attn_out && (vi.boundary || b.role[static_cast<int>(vi.x_in)]) &&
                  wo.type == kernels::dense::WeightType::kQ8 && wo.data && wo.scales && bt.row_seq && bt.row_npast;
  if (!ok) return kernels::attn::out_proj(stream, ctx);

  const int eff_g = wo.group > 0 ? wo.group : kQDim;
  struct {
    int32_t group, groups, max_seqs, slot, boundary;
  } p{eff_g, (kQDim + eff_g - 1) / eff_g, ctx.conv.max_seqs, vi.slot, vi.boundary ? 1 : 0};
  const void* xin = vi.boundary ? static_cast<const void*>(b.h) : static_cast<const void*>(b.role[static_cast<int>(vi.x_in)]);
  mtl::BufferArg bufs[9] = {
      {0, wo.data},
      {1, wo.scales},
      {2, b.attn_out},
      {3, bt.row_seq},
      {4, bt.row_npast},
      {5, ctx.conv.data},
      {6, ctx.layer->attn_sconv_taps},
      {7, xin},
      {8, b.h},
  };
  mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_out_proj_conv_k";
  d.grid[0] = static_cast<uint32_t>(kHidden / 16);  // 144
  d.tg[0] = 128;
  d.bufs = bufs;
  d.num_bufs = 9;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

namespace kern {

Status bf16_to_f16(backend::Stream& s, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst, int rows, int cols) {
  if (!src || !dst || rows <= 0 || cols <= 0) return invalid_argument("metal kern::bf16_to_f16: bad args");
  struct {
    int32_t ld_src, ld_dst, rows, cols;
  } p{ld_src, ld_dst, rows, cols};
  mtl::BufferArg bufs[2] = {{0, src}, {1, dst}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_bf16_to_f16_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(static_cast<size_t>(rows) * cols), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status step_end(backend::Stream& s, int rows, const int32_t* row_seq, int32_t* row_npast, int32_t* tok_pos,
                const int32_t* out_token, int32_t* last_tok, int32_t* tok_log, int32_t* tok_count, int log_cap,
                bool advance) {
  if (rows <= 0 || rows > 64 || !row_seq || !out_token || !last_tok || !tok_log || !tok_count)
    return invalid_argument("metal kern::step_end: bad args");
  struct {
    int32_t rows, log_cap, advance;
  } p{rows, log_cap, advance ? 1 : 0};
  const void* dummy = last_tok;
  mtl::BufferArg bufs[7] = {
      {0, row_seq},
      {1, row_npast ? static_cast<const void*>(row_npast) : dummy},
      {2, tok_pos ? static_cast<const void*>(tok_pos) : dummy},
      {3, out_token},
      {4, last_tok},
      {5, tok_log},
      {6, tok_count},
  };
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_step_end_k";
  d.grid[0] = 1;
  d.tg[0] = 64;
  d.bufs = bufs;
  d.num_bufs = 7;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  if (rows <= 0 || rows > 64 || !row_seq || !last_tok || !input_ids)
    return invalid_argument("metal kern::gather_inputs: bad args");
  int32_t r = rows;
  mtl::BufferArg bufs[3] = {{0, row_seq}, {1, last_tok}, {2, input_ids}};
  mtl::BytesArg bytes[1] = {{3, &r, sizeof(r)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_gather_inputs_k";
  d.grid[0] = 1;
  d.tg[0] = 64;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status empty(backend::Stream& s) {
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_empty_k";
  d.grid[0] = 1;
  d.tg[0] = 32;
  return mtl::dispatch(s, d);
}

Status stamp(backend::Stream& s, uint64_t* dst) {
  if (!dst) return invalid_argument("metal kern::stamp: null dst");
  mtl::BufferArg bufs[1] = {{0, dst}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_stamp_k";
  d.grid[0] = 1;
  d.tg[0] = 32;
  d.bufs = bufs;
  d.num_bufs = 1;
  return mtl::dispatch(s, d);
}

double wall_clock_hz() { return 1e9; }

}  // namespace kern

namespace vkern {

Status copy_rows(backend::Stream& s, const uint16_t* src, uint16_t* dst, int rows) {
  if (!src || !dst || rows < 0) return invalid_argument("metal vkern::copy_rows: bad args");
  if (rows == 0) return Status::ok();
  mtl::BufferArg bufs[2] = {{0, src}, {1, dst}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_copy_rows_k";
  d.grid[0] = static_cast<uint32_t>(rows);
  d.tg[0] = static_cast<uint32_t>(kHidden / 8);  // 288
  d.bufs = bufs;
  d.num_bufs = 2;
  return mtl::dispatch(s, d);
}

Status verify_inputs(backend::Stream& s, int rows, int T, const int32_t* row_seq, const int32_t* last_tok,
                     const int32_t* drafts, int drafts_ld, int32_t* input_ids) {
  if (rows <= 0 || T <= 0 || !row_seq || !last_tok || !input_ids)
    return invalid_argument("metal vkern::verify_inputs: bad args");
  struct {
    int32_t rows, T, drafts_ld;
  } p{rows, T, drafts_ld};
  mtl::BufferArg bufs[4] = {
      {0, row_seq},
      {1, last_tok},
      {2, drafts ? static_cast<const void*>(drafts) : static_cast<const void*>(last_tok)},
      {3, input_ids},
  };
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_verify_inputs_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(rows * T), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 4;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

size_t ring_save_bytes(KvDType dtype, int rows, int T) {
  return static_cast<size_t>(rows) * kNumLocalSlots * T * kv_token_bytes(dtype);
}

static Status ring_launch(backend::Stream& s, const RingArgs& a, bool restore) {
  if (!a.kv.pool || !a.kv.local_table || a.rows <= 0 || a.T <= 0 || !a.row_seq || !a.row_npast || !a.save ||
      (restore && !a.accepted))
    return invalid_argument("metal vkern::ring: bad args");
  struct {
    int32_t rows, T, max_seqs, num_blocks, block_bytes, k_bytes, v_bytes, restore;
  } p{a.rows,
      a.T,
      a.kv.max_seqs,
      a.kv.num_blocks,
      static_cast<int32_t>(kv_block_bytes(a.kv.dtype)),
      static_cast<int32_t>(kv_k_slot_bytes(a.kv.dtype)),
      static_cast<int32_t>(kv_v_slot_bytes(a.kv.dtype)),
      restore ? 1 : 0};
  mtl::BufferArg bufs[6] = {
      {0, a.kv.pool},
      {1, a.kv.local_table},
      {2, a.row_seq},
      {3, a.row_npast},
      {4, a.accepted ? static_cast<const void*>(a.accepted) : static_cast<const void*>(a.row_seq)},
      {5, a.save},
  };
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_ring_k";
  d.grid[0] = static_cast<uint32_t>(a.rows * kNumLocalSlots * a.T);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 6;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status ring_save(backend::Stream& s, const RingArgs& a) { return ring_launch(s, a, false); }
Status ring_restore(backend::Stream& s, const RingArgs& a) { return ring_launch(s, a, true); }

Status accept(backend::Stream& s, const AcceptArgs& a) {
  if (a.rows <= 0 || a.rows > 64 || a.T <= 0 || a.i < 0 || a.i >= a.T || !a.live_seq || !a.out_token || !a.accepted ||
      !a.committed || !a.last_tok || !a.tok_log || !a.tok_count)
    return invalid_argument("metal vkern::accept: bad args");
  struct {
    int32_t rows, T, i, drafts_ld, log_cap, n_stop;
    int32_t stop[16];
  } p{};
  p.rows = a.rows;
  p.T = a.T;
  p.i = a.i;
  p.drafts_ld = a.drafts_ld;
  p.log_cap = a.log_cap;
  p.n_stop = std::min(a.n_stop, 16);
  for (int j = 0; j < p.n_stop; ++j) p.stop[j] = a.stop[j];
  mtl::BufferArg bufs[8] = {
      {0, a.live_seq},
      {1, a.out_token},
      {2, a.drafts ? static_cast<const void*>(a.drafts) : static_cast<const void*>(a.out_token)},
      {3, a.accepted},
      {4, a.committed},
      {5, a.last_tok},
      {6, a.tok_log},
      {7, a.tok_count},
  };
  mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kInkModelMsl;
  d.kernel_name = "ink_accept_k";
  d.grid[0] = 1;
  d.tg[0] = 64;
  d.bufs = bufs;
  d.num_bufs = 8;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace vkern
}  // namespace model
}  // namespace ts
