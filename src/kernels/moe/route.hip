// Router + dispatch (moe.h route), one kernel.
//
// Grid: (token blocks of 8 tokens) x (expert splits); 9 waves per workgroup. Up to 64 token rows the 128 experts are split
// over 16 workgroups (8 each), so a decode step's 590 KB router read is spread over 16 CUs; above that
// every workgroup computes all 128 logits of its 8 tokens.
//  1. Each workgroup builds the bf16 input of its 8 tokens in LDS: loaded from x, or computed by the
//     depth-read prologue (wave w owns channels 256 w..256 w + 255 of every token; two passes over the
//     sources with the per-source sums meeting in LDS, then the mlp_norm).
//     The workgroups of split 0 write x_out and the fp16 pair-order copy xh.
//  2. Logits: one wave per expert row (FP32 sums of exact bf16 x bf16 products), written to `logits`.
//  3. With one split, each wave selects the top 8 of its token right away. Then every workgroup takes a
//     ticket; the last one (with several splits, it first selects the top 8 of all tokens) builds the
//     dispatch: expert counts and offsets, tiles, and the pairs grouped by expert with ascending token
//     (ranks from per-chunk LDS bitmasks, so the order is deterministic). It returns the ticket to 0.
#include "backend/device_compat.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_device.h"
#include "kernels/moe/route_device.h"

namespace ts {
namespace kernels {
namespace moe {
namespace {

using model::ExpertFormat;
constexpr int kWaves = 9;       // wave w owns channel group w (256 channels) in the input phase
constexpr int kThreads = kWaves * TS_WARP_SIZE;
constexpr int kTT = 8;          // tokens per workgroup
constexpr int kSplitMax = 16;   // expert splits for small token counts
constexpr int H = model::kHidden;
constexpr int E = model::kExperts;
constexpr int K8 = model::kTopK;
constexpr int kGroups = H / (8 * TS_WARP_SIZE);  // 9 groups of 256 channels (8 per lane)
static_assert(kGroups == kWaves, "one channel group per wave");
constexpr int kMaskWords = kThreads / 32;

struct RouteParams {
  int tokens;
  const int32_t* live_tokens;
  const int32_t* tok_row;
  const uint16_t* x;
  int nblocks;
  const uint16_t* blocks[model::kMaxBlocks];
  const float* h;
  const float* query;
  const float* norm;
  uint16_t* x_out;
  const uint16_t* router;
  const float* bias;
  uint16_t* xh;
  float* logits;
  int32_t* ticket;
  model::MoeDispatch d;
};

TS_DEVICE bool is_live(const RouteParams& p, int live, int t) {
  return t < live && (!p.tok_row || p.tok_row[t] >= 0);
}

// Loads 8 consecutive source values (bf16 block j < nblocks, else the f32 partial h).
TS_DEVICE void load_source(const RouteParams& p, int j, size_t at, float v[8]) {
  if (j < p.nblocks) {
    const dev::u32x4_t w = *reinterpret_cast<const dev::u32x4_t*>(p.blocks[j] + at);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = __uint_as_float(w[i] << 16);
      v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
  } else {
    const float4 a = *reinterpret_cast<const float4*>(p.h + at);
    const float4 b = *reinterpret_cast<const float4*>(p.h + at + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
  }
}

// The whole workgroup: X = bf16(norm * rms(DepthRead(query, [blocks..., h]))) of the block's tokens. Wave w
// owns channels 256 w .. 256 w + 255 (8 per lane) of every token; the per-source sums meet in LDS.
// emit(t, x4) receives this lane's 8 bf16 of token t (2 per word). Not-live tokens give zeros.
template <typename Emit>
TS_DEVICE void depth_read_norm(const RouteParams& p, int t0, int nt, int live, Emit&& emit) {
  constexpr int NS = model::kMaxDepthSources;
  TS_SHARED float red[kWaves][kTT][NS][2];
  TS_SHARED float alpha[kTT][NS];   // softmax weight * rinv of each source
  TS_SHARED float red2[kWaves][kTT];
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int tid = static_cast<int>(ts_thread_x());
  const int nsrc = p.nblocks + 1;
  const int c0 = (warp * TS_WARP_SIZE + lane) * 8;
  float q[8];
  {
    const float4 qa = *reinterpret_cast<const float4*>(p.query + c0);
    const float4 qb = *reinterpret_cast<const float4*>(p.query + c0 + 4);
    q[0] = qa.x, q[1] = qa.y, q[2] = qa.z, q[3] = qa.w, q[4] = qb.x, q[5] = qb.y, q[6] = qb.z, q[7] = qb.w;
  }
  // Pass 1: sum of squares and query dot of every (token, source). The loads of all sources of a token
  // are issued together (one memory latency per token).
#pragma unroll 1
  for (int t = 0; t < nt; ++t) {
    const int tt = t0 + t;
    const bool lv = tt < p.tokens && is_live(p, live, tt);
    float v[NS][8];
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      if (lv && j < nsrc) {
        load_source(p, j, static_cast<size_t>(tt) * H + c0, v[j]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[j][i] = 0.0f;
      }
    }
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      if (j >= nsrc) break;
      float ss = 0.0f, dq = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ss = fmaf(v[j][i], v[j][i], ss);
        dq = fmaf(q[i], v[j][i], dq);
      }
      ss = ts_warp_sum(ss);
      dq = ts_warp_sum(dq);
      if (lane == 0) {
        red[warp][t][j][0] = ss;
        red[warp][t][j][1] = dq;
      }
    }
  }
  ts_barrier();
  if (tid < nt) {
    float lg[NS], ri[NS];
    for (int j = 0; j < nsrc; ++j) {
      float ss = 0.0f, dq = 0.0f;
      for (int w = 0; w < kWaves; ++w) {
        ss += red[w][tid][j][0];
        dq += red[w][tid][j][1];
      }
      ri[j] = 1.0f / sqrtf(ss / static_cast<float>(H) + model::kRmsEps);
      lg[j] = (dq * ri[j]) * model::kDepthScale;
    }
    float m = lg[0];
    for (int j = 1; j < nsrc; ++j) m = fmaxf(m, lg[j]);
    float den = 0.0f;
    for (int j = 0; j < nsrc; ++j) den += (lg[j] = expf(lg[j] - m));
    for (int j = 0; j < nsrc; ++j) alpha[tid][j] = lg[j] / den;
    for (int j = 0; j < nsrc; ++j) red[0][tid][j][0] = ri[j];
  }
  ts_barrier();
  // Pass 2, one token at a time: out = sum_j alpha_j * (s_j * rinv_j), its sum of squares over the
  // workgroup, then the norm.
  float w[8];
  {
    const float4 wa = *reinterpret_cast<const float4*>(p.norm + c0);
    const float4 wb = *reinterpret_cast<const float4*>(p.norm + c0 + 4);
    w[0] = wa.x, w[1] = wa.y, w[2] = wa.z, w[3] = wa.w, w[4] = wb.x, w[5] = wb.y, w[6] = wb.z, w[7] = wb.w;
  }
#pragma unroll 1
  for (int t = 0; t < nt; ++t) {
    const int tt = t0 + t;
    const bool lv = tt < p.tokens && is_live(p, live, tt);
    float out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
    if (lv) {
      float v[NS][8];
#pragma unroll
      for (int j = 0; j < NS; ++j)
        if (j < nsrc) load_source(p, j, static_cast<size_t>(tt) * H + c0, v[j]);
#pragma unroll
      for (int j = 0; j < NS; ++j) {
        if (j >= nsrc) break;
        const float a = alpha[t][j], ri = red[0][t][j][0];
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = fmaf(a, v[j][i] * ri, out[i]);
      }
    }
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(out[i], out[i], ss);
    ss = ts_warp_sum(ss);
    if (lane == 0) red2[warp][t] = ss;
    ts_barrier();
    ss = 0.0f;
    for (int ww = 0; ww < kWaves; ++ww) ss += red2[ww][t];
    const float r = 1.0f / sqrtf(ss / static_cast<float>(H) + model::kRmsEps);
    uint32_t x4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      x4[i] = dev::float_to_bf16(w[2 * i] * (out[2 * i] * r)) | (dev::float_to_bf16(w[2 * i + 1] * (out[2 * i + 1] * r)) << 16);
    emit(t, x4);
  }
}

// One wave: the router's top-8 selection of token t (route_device.h).
TS_DEVICE void select_top8(const RouteParams& p, const float* lg, int t, bool live, float* kbuf, float* sbuf) {
  dev::select_top8(p.bias, p.d.topk_expert, p.d.topk_weight, lg, t, live, kbuf, sbuf);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) route_kernel(RouteParams p, int fmt) {
#if defined(TS_DEVICE_CUDA)
  extern __shared__ uint32_t xs_dyn[];
  auto xs = reinterpret_cast<uint32_t (*)[H / 2]>(xs_dyn);
#else
  TS_SHARED uint32_t xs[kTT][H / 2];   // bf16 inputs of the block's tokens
#endif
  TS_SHARED float lgs[kTT][E];         // logits (one split only)
  TS_SHARED float selk[kWaves][E + K8];  // per-wave selection scratch
  TS_SHARED int flag;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int splits = static_cast<int>(ts_grid_dim_y());
  const int split = static_cast<int>(ts_block_y());
  const int t0 = static_cast<int>(ts_block_x()) * kTT;
  const int nt = min(kTT, p.tokens - t0);
  const int live = p.live_tokens ? min(*p.live_tokens, p.tokens) : p.tokens;

  // 1. inputs: wave w handles channel group w of all the block's tokens.
  {
    const int c0 = (warp * TS_WARP_SIZE + lane) * 8;
    auto emit = [&](int t, const uint32_t x4[4]) {
      const int tt = t0 + t;
      const dev::u32x4_t v{x4[0], x4[1], x4[2], x4[3]};
      *reinterpret_cast<dev::u32x4_t*>(&xs[t][c0 / 2]) = v;
      if (split == 0 && tt < p.tokens && is_live(p, live, tt)) {
        if (p.query && p.x_out) *reinterpret_cast<dev::u32x4_t*>(p.x_out + static_cast<size_t>(tt) * H + c0) = v;
        if (p.xh)
          *reinterpret_cast<dev::u32x4_t*>(p.xh + static_cast<size_t>(tt) * H + c0) =
              fmt == 0 ? dev::bf16x8_to_pair_f16<ExpertFormat::kNvfp4>(v) : dev::bf16x8_to_pair_f16<ExpertFormat::kMxfp8>(v);
      }
    };
    if (p.query) {
      depth_read_norm(p, t0, nt, live, emit);
    } else {
      for (int t = 0; t < nt; ++t) {
        const int tt = t0 + t;
        uint32_t x4[4] = {0u, 0u, 0u, 0u};
        if (tt < p.tokens && is_live(p, live, tt)) {
          const dev::u32x4_t v = *reinterpret_cast<const dev::u32x4_t*>(p.x + static_cast<size_t>(tt) * H + c0);
          x4[0] = v[0], x4[1] = v[1], x4[2] = v[2], x4[3] = v[3];
        }
        emit(t, x4);
      }
    }
  }
  ts_barrier();

  // 2. logits
  const int per = E / splits;
  for (int e = split * per + warp; e < (split + 1) * per; e += kWaves) {
    const uint16_t* wrow = p.router + static_cast<size_t>(e) * H;
    if (nt == 1) {
      float acc0 = 0.0f;
#pragma unroll 3
      for (int g = 0; g < kGroups; ++g) {
        const int c0 = (g * TS_WARP_SIZE + lane) * 8;
        const dev::u32x4_t wv = *reinterpret_cast<const dev::u32x4_t*>(wrow + c0);
        const dev::u32x4_t xv = *reinterpret_cast<const dev::u32x4_t*>(&xs[0][c0 / 2]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0 = fmaf(__uint_as_float(wv[i] << 16), __uint_as_float(xv[i] << 16), acc0);
          acc0 = fmaf(__uint_as_float(wv[i] & 0xffff0000u), __uint_as_float(xv[i] & 0xffff0000u), acc0);
        }
      }
      const float v = ts_warp_sum(acc0);
      if (lane == 0) {
        p.logits[static_cast<size_t>(t0) * E + e] = v;
        if (splits == 1) lgs[0][e] = v;
      }
    } else {
      float acc[kTT];
#pragma unroll
      for (int t = 0; t < kTT; ++t) acc[t] = 0.0f;
#pragma unroll 3
      for (int g = 0; g < kGroups; ++g) {
        const int c0 = (g * TS_WARP_SIZE + lane) * 8;
        const dev::u32x4_t wv = *reinterpret_cast<const dev::u32x4_t*>(wrow + c0);
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          w[2 * i] = __uint_as_float(wv[i] << 16);
          w[2 * i + 1] = __uint_as_float(wv[i] & 0xffff0000u);
        }
        for (int t = 0; t < nt; ++t) {
          const dev::u32x4_t xv = *reinterpret_cast<const dev::u32x4_t*>(&xs[t][c0 / 2]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc[t] = fmaf(w[2 * i], __uint_as_float(xv[i] << 16), acc[t]);
            acc[t] = fmaf(w[2 * i + 1], __uint_as_float(xv[i] & 0xffff0000u), acc[t]);
          }
        }
      }
      for (int t = 0; t < nt; ++t) {
        const float v = ts_warp_sum(acc[t]);
        if (lane == 0) {
          p.logits[static_cast<size_t>(t0 + t) * E + e] = v;
          if (splits == 1) lgs[t][e] = v;
        }
      }
    }
  }

  // 3. selection (one split: now; several: in the last workgroup)
  if (splits == 1) {
    ts_barrier();
    const int t = t0 + warp;
    if (warp < kTT && t < p.tokens) select_top8(p, lgs[warp], t, is_live(p, live, t), selk[warp], selk[warp] + E);
  }
  ts_fence_device();
  ts_barrier();
  if (tid == 0) {
    const unsigned total = ts_grid_dim_x() * ts_grid_dim_y();
    const unsigned prev = atomicInc(reinterpret_cast<unsigned*>(p.ticket), total - 1);
    flag = prev == total - 1;
  }
  ts_barrier();
  if (!flag) return;
  ts_fence_device();

  if (splits > 1) {
    for (int t = warp; t < p.tokens; t += kWaves)
      select_top8(p, p.logits + static_cast<size_t>(t) * E, t, is_live(p, live, t), selk[warp], selk[warp] + E);
    ts_fence_device();
    ts_barrier();
  }

  // 4. dispatch (this workgroup alone). Token chunks of kThreads: per chunk, a bitmask per expert of the
  // chunk's tokens that chose it; a pair's place in its expert group is the cursor plus its rank in the mask.
  TS_SHARED int cnt[E];
  TS_SHARED int off[E + 1];
  TS_SHARED int tbase[E + 1];
  TS_SHARED int cur[E];
  TS_SHARED uint32_t mask[E][kMaskWords];
  const int tile = p.d.tile_tokens;
  const bool one_chunk = p.tokens <= kThreads;
  int ex[K8];
  auto build_mask = [&](int c0) {
    for (int i = tid; i < E * kMaskWords; i += kThreads) (&mask[0][0])[i] = 0u;
    ts_barrier();
    const int t = c0 + tid;
#pragma unroll
    for (int j = 0; j < K8; ++j) {
      ex[j] = t < p.tokens ? p.d.topk_expert[t * K8 + j] : -1;
      if (ex[j] >= 0) atomicOr(&mask[ex[j]][tid >> 5], 1u << (tid & 31));
    }
    ts_barrier();
  };
  auto mask_count = [&](int e) {
    int n = 0;
    for (int w = 0; w < kMaskWords; ++w) n += __popc(mask[e][w]);
    return n;
  };
  if (one_chunk) {
    build_mask(0);
    if (tid < E) cnt[tid] = mask_count(tid);
  } else {
    if (tid < E) cnt[tid] = 0;
    ts_barrier();
    for (int t = tid; t < p.tokens; t += kThreads)
#pragma unroll
      for (int j = 0; j < K8; ++j) {
        const int e = p.d.topk_expert[t * K8 + j];
        if (e >= 0) atomicAdd(&cnt[e], 1);
      }
  }
  if (tid < E) cur[tid] = 0;
  ts_barrier();
  if (warp == 0) {
    // Exclusive scans of the counts and tile counts: lane l owns experts 4l .. 4l + 3.
    int c[4], tc[4], cs = 0, ts = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      c[i] = cnt[4 * lane + i];
      tc[i] = (c[i] + tile - 1) / tile;
      cs += c[i];
      ts += tc[i];
    }
    int ci = cs, ti = ts;  // inclusive scans over lanes
#pragma unroll
    for (int m = 1; m < TS_WARP_SIZE; m <<= 1) {
      const int a = ts_shfl_up(ci, m), b = ts_shfl_up(ti, m);
      if (lane >= m) ci += a, ti += b;
    }
    int o = ci - cs, b = ti - ts;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      off[4 * lane + i] = o;
      tbase[4 * lane + i] = b;
      o += c[i];
      b += tc[i];
    }
    if (lane == TS_WARP_SIZE - 1) {
      off[E] = o;
      tbase[E] = b;
      p.d.expert_offset[E] = o;
      *p.d.num_tiles = b;
    }
  }
  ts_barrier();
  if (tid < E) {
    p.d.expert_count[tid] = cnt[tid];
    p.d.expert_offset[tid] = off[tid];
    for (int i = 0, b = tbase[tid]; i < cnt[tid]; i += tile, ++b) {
      p.d.tile_expert[b] = tid;
      p.d.tile_begin[b] = off[tid] + i;
      p.d.tile_len[b] = min(tile, cnt[tid] - i);
    }
  }
  for (int c0 = 0; c0 < p.tokens; c0 += kThreads) {
    if (!one_chunk) build_mask(c0);
    const int t = c0 + tid;
#pragma unroll
    for (int j = 0; j < K8; ++j) {
      const int e = ex[j];
      if (e < 0) continue;
      int rank = __popc(mask[e][tid >> 5] & ((1u << (tid & 31)) - 1u));
      for (int w = 0; w < (tid >> 5); ++w) rank += __popc(mask[e][w]);
      p.d.sorted_pair[off[e] + cur[e] + rank] = t * K8 + j;
    }
    if (one_chunk) break;
    ts_barrier();
    if (tid < E) cur[tid] += mask_count(tid);
    ts_barrier();
  }
}

}  // namespace

size_t route_workspace_bytes(int tokens) {
  const size_t lg = (static_cast<size_t>(tokens) * E * sizeof(float) + 255) & ~size_t{255};
  const size_t xh = (static_cast<size_t>(tokens) * H * 2 + 255) & ~size_t{255};
  return lg + xh;
}

Status route(backend::Stream& stream, const RouteArgs& a) {
  if (a.tokens <= 0) return invalid_argument("moe::route: tokens must be > 0");
  if (!a.router || !a.bias || !a.logits) return invalid_argument("moe::route: router, bias and logits are required");
  const model::MoeDispatch& d = a.dispatch;
  if (!d.topk_expert || !d.topk_weight || !d.expert_count || !d.expert_offset || !d.sorted_pair || !d.num_tiles ||
      !d.tile_expert || !d.tile_begin || !d.tile_len || !d.ticket)
    return invalid_argument("moe::route: a dispatch array is null");
  if (d.tile_tokens < 1) return invalid_argument("moe::route: tile_tokens must be >= 1");
  if (d.max_tiles < model::moe_max_tiles(a.tokens, d.tile_tokens))
    return invalid_argument("moe::route: dispatch.max_tiles %d < moe_max_tiles(%d, %d)", d.max_tiles, a.tokens, d.tile_tokens);
  RouteParams p{};
  p.tokens = a.tokens;
  p.live_tokens = a.live_tokens;
  p.tok_row = a.tok_row;
  p.x = a.x;
  if (a.depth.query) {
    if (a.depth.nblocks < 1 || a.depth.nblocks > model::kMaxBlocks || !a.depth.h || !a.depth.norm)
      return invalid_argument("moe::route: depth read needs 1..4 blocks, h and norm");
    for (int j = 0; j < a.depth.nblocks; ++j)
      if (!a.depth.blocks[j]) return invalid_argument("moe::route: depth block %d is null", j);
    p.nblocks = a.depth.nblocks;
    for (int j = 0; j < a.depth.nblocks; ++j) p.blocks[j] = a.depth.blocks[j];
    p.h = a.depth.h;
    p.query = a.depth.query;
    p.norm = a.depth.norm;
    p.x_out = a.x_out;
  } else if (!a.x) {
    return invalid_argument("moe::route: x (or a depth read) is required");
  }
  p.router = a.router;
  p.bias = a.bias;
  p.xh = a.xh;
  p.logits = a.logits;
  p.ticket = d.ticket;
  p.d = d;
  const int blocks = (a.tokens + kTT - 1) / kTT;
  const int splits = blocks <= 8 ? kSplitMax : 1;
  size_t dyn_smem = 0;
#if defined(TS_DEVICE_CUDA)
  const int smem_rows = a.tokens < kTT ? a.tokens : kTT;
  dyn_smem = static_cast<size_t>(smem_rows) * (H / 2) * sizeof(uint32_t);
  const cudaError_t err =
      cudaFuncSetAttribute(route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem));
  if (err != cudaSuccess) {
    return device_error("moe_route: cudaFuncSetAttribute(MaxDynamicSharedMemorySize=%zu) failed: %s",
                        dyn_smem, cudaGetErrorString(err));
  }
#endif
  return TS_LAUNCH(route_kernel, dim3(blocks, splits), dim3(kThreads), dyn_smem, stream, p,
                   a.format == model::ExpertFormat::kNvfp4 ? 0 : 1);
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
