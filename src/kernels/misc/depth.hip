// Attention-side and MLP-side inputs of a visit: depth reads,
// message reads, message gates and the weighted norms.
//
// Non-gated visits: one workgroup per token row (depth read, norm).
//
// Gated visits (loop layers on passes 2 and 3) run ONE kernel whose workgroups take dynamic tickets
// (buf->sync[0]) and play three parts, in ticket order:
//   1. readers. Attention side: per token row t a depth reader (depth read; the h half of the three
//      gate inputs u = bf16([rms(h) | rms(m)])) and a message reader (the 4 message reads over
//      [A_{p-1}, C_{p-1}]; the m half), which run in parallel. MLP side: one reader per token (depth
//      read over [blocks..., h]; m_mlp from buf->msg plane 3). Each reader adds 1 to flag[t].
//   2. down workgroups, per (token tile of 16, role, 4 rows of down_weight): load their rows, wait for
//      the tile's flags, z = bf16(D u) for each token -> buf->gate_z; then down_done[tile][role] += 1.
//   3. apply workgroups, per (token tile, role, 64 channels): load the forget/gain rows, wait for the
//      readers and stage h and m in LDS, wait until down_done[tile][role] == 16, y = (1 - tanh(F z)) h +
//      tanh(G z) m -> buf->gated, partial sums of y^2 -> ws; the last of the 36 workgroups of (tile,
//      role) applies the weighted norm -> u / moe_x.
// A workgroup only ever waits on workgroups with smaller tickets, which have already started, so the
// scheme cannot deadlock however the hardware schedules workgroups. The last workgroup to finish
// (buf->sync[1]) returns every sync word it used to zero.
//
// Memory reuse: the gate inputs u (bf16 [roles][Ttot][4608]) live in buf->gated (f32
// [roles][Ttot][2304], the same bytes per (role, token)); an apply workgroup overwrites only the
// (role, tile) rows whose down workgroups have all finished. Plane strides of depth / msg / gated are
// buf->capacity_tokens.
#include "backend/device_compat.h"
#include "blocks/wmma_tile.h"
#include "kernels/misc/misc.h"
#include "kernels/misc/misc_device.h"

namespace ts {
namespace kernels {
namespace misc {
namespace {

using namespace model;
using dev::kPerThread;
using dev::kRowThreads;

constexpr int kTile = 16;              // tokens per down / apply work item
constexpr int kDownRowsPerWg = 4;      // down_weight rows per down workgroup (2 warps per row)
constexpr int kDownWgPerRole = kGateRank / kDownRowsPerWg;  // 16
constexpr int kApplyChannels = 64;     // channels per apply workgroup (8 per warp)
constexpr int kApplyWgPerRole = kHidden / kApplyChannels;   // 36
static_assert(kApplyWgPerRole * kApplyChannels == kHidden, "apply split");

// sync word layout: [0] ticket, [1] finished, [2, 2 + T) reader flags, then down_done[ntile * R],
// then apply_done[ntile * R].
constexpr int kSyncTicket = 0;
constexpr int kSyncEnd = 1;
constexpr int kSyncFlags = 2;

int ntiles(int tokens) { return (tokens + kTile - 1) / kTile; }
constexpr int kHoldMaxTokens = 16;  // GateK::hold for decode and verify steps of up to this many tokens

enum Side : int { kAttnLocal = 0, kAttnGlobal = 1, kMlp = 2 };

struct RoleTab {
  const uint16_t* p[kNumRoles];
};

// ---- non-gated attention side -----------------------------------------------------------------------
struct AttnK {
  RoleTab roles;
  int blocks[kMaxBlocks];
  int nb;          // attention-side blocks (-1: layer 0)
  int x_in;
  const float* query;
  const float* norm[3];
  uint16_t* u[3];
  const int32_t* tok_row;
};

template <int NQ>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) attn_plain_kernel(AttnK p) {
  TS_SHARED float red[dev::kRowWarps * NQ * kMaxDepthSources];
  const int t = static_cast<int>(ts_block_x());
  if (p.tok_row[t] < 0) return;
  const size_t row = static_cast<size_t>(t);
  float a[NQ][kPerThread];
  if (p.nb < 0) {
    dev::load_row_bf16(p.roles.p[p.x_in] + row * kHidden, a[0]);  // layer 0: a = E
  } else {
    float s[kMaxDepthSources][kPerThread];
    Role bl[kMaxBlocks];
#pragma unroll
    for (int j = 0; j < kMaxBlocks; ++j) bl[j] = static_cast<Role>(p.blocks[j]);
    const int ns = dev::load_sources<kMaxDepthSources>(p.roles.p, bl, p.nb, row, p.roles.p[p.x_in], nullptr, s);
    dev::depth_read<NQ, kMaxDepthSources>(ns, s, p.query, a, red);
  }
#pragma unroll
  for (int r = 0; r < NQ; ++r) dev::norm_store_bf16(a[r], p.norm[r], p.u[r] + row * kHidden, red);
}

// ---- non-gated MLP side (mlp_read) -------------------------------------------------------------------
struct MlpK {
  RoleTab roles;
  int blocks[kMaxBlocks];
  int nb;
  const float* h;
  const float* query;
  const float* norm;
  uint16_t* out;
  const int32_t* tok_row;
};

TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) mlp_plain_kernel(MlpK p) {
  TS_SHARED float red[dev::kRowWarps * kMaxDepthSources];
  const int t = static_cast<int>(ts_block_x());
  if (p.tok_row[t] < 0) return;
  const size_t row = static_cast<size_t>(t);
  float s[kMaxDepthSources][kPerThread];
  Role bl[kMaxBlocks];
#pragma unroll
  for (int j = 0; j < kMaxBlocks; ++j) bl[j] = static_cast<Role>(p.blocks[j]);
  const int ns = dev::load_sources<kMaxDepthSources>(p.roles.p, bl, p.nb, row, nullptr, p.h, s);
  float r[1][kPerThread];
  dev::depth_read<1, kMaxDepthSources>(ns, s, p.query, r, red);
  dev::norm_store_bf16(r[0], p.norm, p.out + row * kHidden, red);
}

// ---- gated visits --------------------------------------------------------------------------------------
struct GateK {
  RoleTab roles;
  int blocks[kMaxBlocks];
  int nb;
  int x_in;            // attention side: role of x_in
  int msg_a, msg_c;    // attention side: message source roles
  const float* h;      // MLP side: f32 partial value
  const float* query;  // attn_query [1 or 3][2304] or mlp_query [2304]
  const float* msg_q;  // attention side: msg_queries of this loop layer [4][2304]
  const uint16_t* down;  // bf16 [4][64][4608]
  const uint16_t* fg;    // bf16 [4][2304][128]
  const float* norm[3];
  uint16_t* out[3];      // u[0..2] or moe_x
  float* depth;          // [3][cap][2304]
  float* msg;            // [4][cap][2304]
  float* gate_z;         // [cap][4][64]
  float* gated;          // [3][cap][2304] (gate inputs alias it, see the file comment)
  float* partial;        // ws: [ntile * R][36][16]
  uint32_t* sync;
  const int32_t* tok_row;
  int tokens;            // T (grid capacity)
  int cap;               // plane stride (buf->capacity_tokens)
  int ntile;
  int hold;            // > 0: down / apply workgroups load their weights only after `hold` readers loaded theirs
  uint64_t* trace;       // optional: [grid][4] realtime stamps (start, waited, done, kind) for benches
};

template <int SIDE>
struct SideTraits {
  static constexpr int kRoles = SIDE == kMlp ? 1 : 3;
  static constexpr int kQueries = SIDE == kAttnGlobal ? 3 : 1;
  // role index into down_weight / fg / gate_z / msg (q, k, v, mlp)
  static TS_DEVICE int weight_role(int r) { return SIDE == kMlp ? 3 : r; }
};

// sync word after down_done / apply_done: readers that have their inputs in registers (GateK::hold).
TS_DEVICE uint32_t* loaded_word(const GateK& p, int roles) { return p.sync + kSyncFlags + p.tokens + 2 * p.ntile * roles; }

// Small batches: the readers' few loads are the critical path, and the down / apply weights (3.5 MB on the
// attention side) would queue in front of them. Readers announce that their loads are done, and the
// weight loads wait for that.
template <int SIDE>
TS_DEVICE void reader_loaded(const GateK& p) {
  if (p.hold <= 0) return;
  ts_barrier();
  if (ts_thread_x() == 0) dev::atomic_add_acq_rel(loaded_word(p, SideTraits<SIDE>::kRoles), 1);
}
template <int SIDE>
TS_DEVICE void hold_weights(const GateK& p) {
  if (p.hold <= 0) return;
  if (ts_thread_x() == 0) dev::wait_at_least(loaded_word(p, SideTraits<SIDE>::kRoles), static_cast<uint32_t>(p.hold));
  ts_barrier();
}

// Readers. Attention side: ticket t < T is the depth reader of token t (depth read, the h half of the
// three gate inputs), ticket T + t its message reader (the 4 message reads, the m half); they run in
// parallel. MLP side: one reader per token (depth read; m_mlp comes from buf->msg plane 3).
template <int SIDE>
TS_DEVICE void gate_depth_reader(const GateK& p, int t, float* red) {
  using Tr = SideTraits<SIDE>;
  constexpr int NQ = Tr::kQueries;
  const size_t row = static_cast<size_t>(t);
  const size_t cap = static_cast<size_t>(p.cap);
  const int tid = static_cast<int>(ts_thread_x());
  Role bl[kMaxBlocks];
#pragma unroll
  for (int j = 0; j < kMaxBlocks; ++j) bl[j] = static_cast<Role>(p.blocks[j]);
  float m[kPerThread];
  if (SIDE == kMlp) dev::load_row_f32(p.msg + (3 * cap + row) * kHidden, m);  // issued early
  float a[NQ][kPerThread];
  {
    float s[kMaxDepthSources][kPerThread];
    const int ns = SIDE == kMlp ? dev::load_sources<kMaxDepthSources>(p.roles.p, bl, p.nb, row, nullptr, p.h, s)
                                : dev::load_sources<kMaxDepthSources>(p.roles.p, bl, p.nb, row, p.roles.p[p.x_in], nullptr, s);
    if (p.hold > 0) {
      // Use the loaded values once so the announcement follows the loads' completion.
      float any = 0.0f;
#pragma unroll
      for (int j = 0; j < kMaxDepthSources; ++j) any += s[j][0];
      if (SIDE == kMlp) any += m[0];
      if (any == 12345.678f) red[0] = any;  // never true in practice; keeps the dependency
      reader_loaded<SIDE>(p);
    }
    dev::depth_read<NQ, kMaxDepthSources>(ns, s, p.query, a, red);
  }
  if (p.trace && tid == 0) p.trace[4 * t + 1] = ts_wall_clock64();
#pragma unroll
  for (int q = 0; q < NQ; ++q) dev::store_row_f32(p.depth + (q * cap + row) * kHidden, a[q]);
  float rh[NQ];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    float ss[1] = {0.0f};
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) ss[0] = fmaf(a[q][i], a[q][i], ss[0]);
    rh[q] = ss[0];
  }
  {
    float ss[NQ + 1];
#pragma unroll
    for (int q = 0; q < NQ; ++q) ss[q] = rh[q];
    ss[NQ] = 0.0f;
    if (SIDE == kMlp) {
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) ss[NQ] = fmaf(m[i], m[i], ss[NQ]);
    }
    dev::block_sum<NQ + 1>(ss, red);
#pragma unroll
    for (int q = 0; q < NQ; ++q) rh[q] = dev::rms_scale_from_sumsq(ss[q], static_cast<float>(kHidden));
    if (SIDE == kMlp) {
      const float rm = dev::rms_scale_from_sumsq(ss[NQ], static_cast<float>(kHidden));
      uint16_t* u = reinterpret_cast<uint16_t*>(p.gated + row * kHidden);
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) u[kHidden + tid + kRowThreads * i] = dev::float_to_bf16(dev::mul_rn(m[i], rm));
    }
  }
#pragma unroll
  for (int r = 0; r < Tr::kRoles; ++r) {
    const int hq = NQ == 3 ? r : 0;
    uint16_t* u = reinterpret_cast<uint16_t*>(p.gated + (r * cap + row) * kHidden);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) u[tid + kRowThreads * i] = dev::float_to_bf16(dev::mul_rn(a[hq][i], rh[hq]));
  }
}

TS_DEVICE void gate_msg_reader(const GateK& p, int t, float* red) {
  const size_t row = static_cast<size_t>(t);
  const size_t cap = static_cast<size_t>(p.cap);
  const int tid = static_cast<int>(ts_thread_x());
  float ms[2][kPerThread];
  dev::load_row_bf16(p.roles.p[p.msg_a] + row * kHidden, ms[0]);
  dev::load_row_bf16(p.roles.p[p.msg_c] + row * kHidden, ms[1]);
  if (p.hold > 0) {
    if (ms[0][0] + ms[1][0] == 12345.678f) red[0] = 0.0f;  // see gate_depth_reader
    reader_loaded<kAttnLocal>(p);
  }
  float m[4][kPerThread];
  dev::depth_read<4, 2>(2, ms, p.msg_q, m, red);
  if (p.trace && tid == 0) p.trace[4 * (p.tokens + t) + 1] = ts_wall_clock64();
  float ss[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    ss[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) ss[r] = fmaf(m[r][i], m[r][i], ss[r]);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) dev::store_row_f32(p.msg + (r * cap + row) * kHidden, m[r]);
  dev::block_sum<3>(ss, red);
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const float rm = dev::rms_scale_from_sumsq(ss[r], static_cast<float>(kHidden));
    uint16_t* u = reinterpret_cast<uint16_t*>(p.gated + (r * cap + row) * kHidden);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) u[kHidden + tid + kRowThreads * i] = dev::float_to_bf16(dev::mul_rn(m[r][i], rm));
  }
}

template <int SIDE>
TS_DEVICE void wait_readers(const GateK& p, int t0, int t1) {
  constexpr uint32_t kReaders = SIDE == kMlp ? 1 : 2;
  if (ts_thread_x() == 0)
    for (int t = t0; t < t1; ++t) dev::wait_at_least(p.sync + kSyncFlags + t, kReaders);
}

template <int SIDE>
TS_DEVICE void gate_down(const GateK& p, int d, float* part) {
  using Tr = SideTraits<SIDE>;
  constexpr int R = Tr::kRoles;
  const int tile = d / (R * kDownWgPerRole);
  const int rem = d % (R * kDownWgPerRole);
  const int role = rem / kDownWgPerRole;
  const int grp = rem % kDownWgPerRole;
  const int wr = Tr::weight_role(role);
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int k = grp * kDownRowsPerWg + warp / 2;  // down row
  const int half = warp & 1;                       // columns [half * 2304, +2304)
  constexpr int kLoads = kHidden / (TS_WARP_SIZE * 8);  // 9 x 16 bytes per lane
  const uint16_t* wrow = p.down + (static_cast<size_t>(wr) * kGateRank + k) * kGateIn + half * kHidden;
  hold_weights<SIDE>(p);
  uint4 w[kLoads];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) w[i] = *reinterpret_cast<const uint4*>(wrow + (i * TS_WARP_SIZE + lane) * 8);

  const int t0 = tile * kTile;
  const int t1 = min(p.tokens, t0 + kTile);
  wait_readers<SIDE>(p, t0, t1);
  if (p.trace && ts_thread_x() == 0) p.trace[4 * (p.tokens * (SIDE == kMlp ? 1 : 2) + d) + 1] = ts_wall_clock64();
  ts_barrier();
  ts_fence_device();
  const size_t cap = static_cast<size_t>(p.cap);
  // part[tt][warp]: one partial dot per warp and token; no barrier inside the token loop.
  for (int t = t0; t < t1; ++t) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(p.gated + (role * cap + t) * kHidden) + half * kHidden;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const uint4 x = *reinterpret_cast<const uint4*>(u + (i * TS_WARP_SIZE + lane) * 8);
      const uint32_t wv[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
      const uint32_t xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc = fmaf(__uint_as_float(wv[e] << 16), __uint_as_float(xv[e] << 16), acc);
        acc = fmaf(__uint_as_float(wv[e] & 0xffff0000u), __uint_as_float(xv[e] & 0xffff0000u), acc);
      }
    }
    acc = ts_warp_sum(acc);
    if (lane == 0) part[(t - t0) * dev::kRowWarps + warp] = acc;
  }
  ts_barrier();
  const int tid = static_cast<int>(ts_thread_x());
  if (tid < (t1 - t0) * kDownRowsPerWg) {
    const int tt = tid / kDownRowsPerWg, i = tid % kDownRowsPerWg;
    if (p.tok_row[t0 + tt] >= 0) {
      const float z = dev::round_bf16(part[tt * dev::kRowWarps + 2 * i] + part[tt * dev::kRowWarps + 2 * i + 1]);
      p.gate_z[(static_cast<size_t>(t0 + tt) * 4 + wr) * kGateRank + grp * kDownRowsPerWg + i] = z;
    }
  }
  ts_fence_device();
  ts_barrier();
  if (tid == 0) dev::atomic_add_acq_rel(p.sync + kSyncFlags + p.tokens + tile * R + role, 1);
}

template <int SIDE>
TS_DEVICE void gate_apply(const GateK& p, int a, float* lds) {
  using Tr = SideTraits<SIDE>;
  constexpr int R = Tr::kRoles;
  const int tile = a / (R * kApplyWgPerRole);
  const int rem = a % (R * kApplyWgPerRole);
  const int role = rem / kApplyWgPerRole;
  const int chunk = rem % kApplyWgPerRole;
  const int wr = Tr::weight_role(role);
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int sub = lane & 15;   // 0..7 forget values 8*sub..; 8..15 gain values 8*(sub-8)..
  const int pair = lane >> 4;  // which of the 2 channels of a step
  constexpr int kSteps = kApplyChannels / dev::kRowWarps / 2;  // 4
  const int c0 = chunk * kApplyChannels;
  hold_weights<SIDE>(p);
  uint4 w[kSteps];
  int cl[kSteps];  // channel within the chunk
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    cl[s] = warp * 8 + s * 2 + pair;
    w[s] = *reinterpret_cast<const uint4*>(p.fg + (static_cast<size_t>(wr) * kHidden + c0 + cl[s]) * 128 + sub * 8);
  }
  float* zs = lds;                       // [16][64] z
  float* ys = zs + kTile * kGateRank;    // [16][64] y
  float* hs = ys + kTile * kGateRank;    // [16][64] h
  float* mv = hs + kTile * kGateRank;    // [16][64] m
  const int t0 = tile * kTile;
  const int t1 = min(p.tokens, t0 + kTile);
  const size_t cap = static_cast<size_t>(p.cap);
  const int hplane = SIDE == kAttnGlobal ? role : 0;
  const int mplane = SIDE == kMlp ? 3 : role;
  uint32_t* down_done = p.sync + kSyncFlags + p.tokens;
  uint32_t* apply_done = down_done + p.ntile * R;
  // h and m of the tile are ready once the readers are: stage them while the down workgroups run.
  wait_readers<SIDE>(p, t0, t1);
  ts_barrier();
  ts_fence_device();
  for (int i = tid; i < kTile * kApplyChannels; i += kRowThreads) {
    const int t = t0 + i / kApplyChannels;
    const int c = c0 + i % kApplyChannels;
    hs[i] = t < t1 ? p.depth[(static_cast<size_t>(hplane) * cap + t) * kHidden + c] : 0.0f;
    mv[i] = t < t1 ? p.msg[(static_cast<size_t>(mplane) * cap + t) * kHidden + c] : 0.0f;
  }
  if (tid == 0) dev::wait_at_least(down_done + tile * R + role, kDownWgPerRole);
  if (p.trace && tid == 0)
    p.trace[4 * (p.tokens * (SIDE == kMlp ? 1 : 2) + p.ntile * R * kDownWgPerRole + a) + 1] = ts_wall_clock64();
  ts_barrier();
  ts_fence_device();
  for (int i = tid; i < kTile * kGateRank; i += kRowThreads) {
    const int t = t0 + i / kGateRank;
    zs[i] = t < t1 ? p.gate_z[(static_cast<size_t>(t) * 4 + wr) * kGateRank + i % kGateRank] : 0.0f;
  }
  ts_barrier();
  for (int t = t0; t < t1; ++t) {
    const int tt = t - t0;
    const float* z = zs + tt * kGateRank + (sub & 7) * 8;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const uint32_t wv[4] = {w[s].x, w[s].y, w[s].z, w[s].w};
      float acc = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc = fmaf(__uint_as_float(wv[e] << 16), z[2 * e], acc);
        acc = fmaf(__uint_as_float(wv[e] & 0xffff0000u), z[2 * e + 1], acc);
      }
      acc += ts_shfl_xor(acc, 1);
      acc += ts_shfl_xor(acc, 2);
      acc += ts_shfl_xor(acc, 4);
      const float gz = ts_shfl_down(acc, 8);  // lane sub 0 receives the gain sum of lane sub 8
      if (sub == 0) {
        const int e = tt * kApplyChannels + cl[s];
        ys[e] = dev::gate_apply(acc, gz, hs[e], mv[e]);
      }
    }
  }
  ts_barrier();
  for (int i = tid; i < (t1 - t0) * kApplyChannels; i += kRowThreads) {
    const int t = t0 + i / kApplyChannels;
    p.gated[(static_cast<size_t>(role) * cap + t) * kHidden + c0 + i % kApplyChannels] = ys[i];
  }
  if (tid < t1 - t0) {
    float ss = 0.0f;
    for (int c = 0; c < kApplyChannels; ++c) ss = fmaf(ys[tid * kApplyChannels + c], ys[tid * kApplyChannels + c], ss);
    p.partial[((static_cast<size_t>(tile) * R + role) * kApplyWgPerRole + chunk) * kTile + tid] = ss;
  }
  ts_fence_device();
  ts_barrier();
  __shared__ uint32_t ticket;
  if (tid == 0) ticket = dev::atomic_add_acq_rel(apply_done + tile * R + role, 1);
  ts_barrier();
  if (ticket != kApplyWgPerRole - 1) return;
  ts_fence_device();
  // Last apply workgroup of (tile, role): weighted norm of the tile's rows.
  float* rs = lds;  // [16] rms scales (zs is no longer needed)
  if (tid < t1 - t0) {
    float tot = 0.0f;
    for (int c = 0; c < kApplyWgPerRole; ++c)
      tot += p.partial[((static_cast<size_t>(tile) * R + role) * kApplyWgPerRole + c) * kTile + tid];
    rs[tid] = dev::rms_scale_from_sumsq(tot, static_cast<float>(kHidden));
  }
  ts_barrier();
  const float* nw = p.norm[role];
  uint16_t* out = p.out[role];
  for (int t = t0; t < t1; ++t) {
    if (p.tok_row[t] < 0) continue;
    const float r = rs[t - t0];
    const float* y = p.gated + (static_cast<size_t>(role) * cap + t) * kHidden;
    float yv[kPerThread];
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) yv[i] = y[tid + kRowThreads * i];
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int c = tid + kRowThreads * i;
      out[static_cast<size_t>(t) * kHidden + c] = dev::float_to_bf16(dev::mul_rn(nw[c], dev::mul_rn(yv[i], r)));
    }
  }
}

template <int SIDE>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) gate_kernel(GateK p) {
  using Tr = SideTraits<SIDE>;
  constexpr int R = Tr::kRoles;
  TS_SHARED float lds[4 * kTile * kGateRank];  // 16 KB; also the reduction scratch of the readers
  __shared__ uint32_t my_ticket;
  if (ts_thread_x() == 0) my_ticket = dev::atomic_add_acq_rel(p.sync + kSyncTicket, 1);
  ts_barrier();
  const int id = static_cast<int>(my_ticket);
  const int n_read = p.tokens * (SIDE == kMlp ? 1 : 2);
  const int n_down = p.ntile * R * kDownWgPerRole;
  const uint64_t t_start = p.trace ? ts_wall_clock64() : 0;
  if (id < n_read) {
    const int t = id % p.tokens;
    if (p.tok_row[t] >= 0) {
      if (SIDE == kMlp || id < p.tokens)
        gate_depth_reader<SIDE>(p, t, lds);
      else
        gate_msg_reader(p, t, lds);
    } else {
      reader_loaded<SIDE>(p);  // inactive row: nothing to load, but every reader is counted
    }
    ts_fence_device();
    ts_barrier();
    if (ts_thread_x() == 0) dev::atomic_add_acq_rel(p.sync + kSyncFlags + t, 1);
  } else if (id < n_read + n_down) {
    gate_down<SIDE>(p, id - n_read, lds);
  } else {
    gate_apply<SIDE>(p, id - n_read - n_down, lds);
  }
  if (p.trace && ts_thread_x() == 0) {
    p.trace[4 * id + 0] = t_start;
    p.trace[4 * id + 2] = ts_wall_clock64();
    p.trace[4 * id + 3] = id < n_read ? 0 : id < n_read + n_down ? 1 : 2;
  }
  // The last workgroup to finish clears the sync words for the next launch.
  ts_barrier();
  __shared__ uint32_t fin;
  if (ts_thread_x() == 0) fin = dev::atomic_add_acq_rel(p.sync + kSyncEnd, 1);
  ts_barrier();
  const uint32_t grid = static_cast<uint32_t>(ts_grid_dim_x());
  if (fin != grid - 1) return;
  const int words = kSyncFlags + p.tokens + 2 * p.ntile * R + 1;  // + the loaded word
  for (int i = static_cast<int>(ts_thread_x()); i < words; i += kRowThreads) p.sync[i] = 0;
}

// Fast non-spinning WMMA/MMA prefill path for T >= 64 (CUDA + ROCm): splits readers, Tensor Core /
// WMMA gate_down, and fused gate_apply + RMSNorm without inter-block spin-waiting or 16-token
// weight re-reads.
template <int SIDE>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) gate_readers_prefill_kernel(GateK p) {
  TS_SHARED float red[256];
  const int id = static_cast<int>(ts_block_x());
  const int t = id % p.tokens;
  if (p.tok_row[t] < 0) return;
  if (SIDE == kMlp || id < p.tokens)
    gate_depth_reader<SIDE>(p, t, red);
  else
    gate_msg_reader(p, t, red);
}

template <int SIDE>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) gate_down_prefill_kernel(GateK p) {
  using Tr = SideTraits<SIDE>;
  namespace tile = ::ts::blocks::tile;
  constexpr int kBM = 64;
  constexpr int kBK = 64;
  constexpr int kStride = kBK + 8;  // bf16 per row in LDS
  TS_SHARED __attribute__((aligned(16))) uint16_t us[kBM][kStride];
  TS_SHARED __attribute__((aligned(16))) uint16_t ws[kGateRank][kStride];

  const int t0 = static_cast<int>(ts_block_x()) * kBM;
  const int role = static_cast<int>(ts_block_y());
  const int wr = Tr::weight_role(role);
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  // 8 warps = 4 (M) x 2 (N): each warp owns 16 tokens x 32 outputs (2 x 16x16 tiles).
  const int wm = (warp >> 1) * 16;
  const int wn = (warp & 1) * 32;
  const size_t cap = static_cast<size_t>(p.cap);

  tile::float8 acc[2];
  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  acc[0] = acc[1] = zero8;

  // 256 threads load 64 rows x 64 bf16 = 4096 bf16 (16 bf16 = 2 uint4 per thread).
  const int r_ld = tid >> 2;         // 0..63
  const int k_ld = (tid & 3) * 16;   // 0, 16, 32, 48
  const int tok_ld = t0 + r_ld;
  const bool tok_ok = tok_ld < p.tokens && p.tok_row[tok_ld] >= 0;
  const uint16_t* u_row = tok_ok ? reinterpret_cast<const uint16_t*>(p.gated + (role * cap + tok_ld) * kHidden) : nullptr;
  const uint16_t* w_row = p.down + (static_cast<size_t>(wr) * kGateRank + r_ld) * kGateIn;

  for (int kb = 0; kb < kGateIn; kb += kBK) {
    if (u_row) {
      *reinterpret_cast<uint4*>(&us[r_ld][k_ld]) = *reinterpret_cast<const uint4*>(u_row + kb + k_ld);
      *reinterpret_cast<uint4*>(&us[r_ld][k_ld + 8]) = *reinterpret_cast<const uint4*>(u_row + kb + k_ld + 8);
    } else {
      *reinterpret_cast<uint4*>(&us[r_ld][k_ld]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&us[r_ld][k_ld + 8]) = make_uint4(0, 0, 0, 0);
    }
    *reinterpret_cast<uint4*>(&ws[r_ld][k_ld]) = *reinterpret_cast<const uint4*>(w_row + kb + k_ld);
    *reinterpret_cast<uint4*>(&ws[r_ld][k_ld + 8]) = *reinterpret_cast<const uint4*>(w_row + kb + k_ld + 8);
    ts_barrier();
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
      const tile::Operand a = tile::load_a(&us[wm][ks], kStride, lane);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const tile::Operand b = tile::load_b(&ws[wn + j * 16][ks], kStride, lane);
        acc[j] = tile::mul_add(a, b, acc[j]);
      }
    }
    ts_barrier();
  }

#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int tr = t0 + wm + tile::result_row(lane, e);
      const int col = wn + j * 16 + tile::result_col(lane, e);
      if (tr < p.tokens && p.tok_row[tr] >= 0) {
        p.gate_z[(static_cast<size_t>(tr) * 4 + wr) * kGateRank + col] = dev::round_bf16(acc[j][e]);
      }
    }
  }
}

template <int SIDE>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) gate_apply_prefill_kernel(GateK p) {
  using Tr = SideTraits<SIDE>;
  namespace tile = ::ts::blocks::tile;
  constexpr int kBM = 32;
  constexpr int kZStride = kGateRank + 8;
  TS_SHARED __attribute__((aligned(16))) uint16_t zs[kBM][kZStride];
  TS_SHARED float sumsq[kBM];

  const int t0 = static_cast<int>(ts_block_x()) * kBM;
  const int role = static_cast<int>(ts_block_y());
  const int wr = Tr::weight_role(role);
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const size_t cap = static_cast<size_t>(p.cap);
  const int hplane = SIDE == kAttnGlobal ? role : 0;
  const int mplane = SIDE == kMlp ? 3 : role;

  if (tid < kBM) sumsq[tid] = 0.0f;
  // Stage Z[32][64] as bf16 (gate_down already rounded gate_z to bf16).
  for (int idx = tid; idx < kBM * kGateRank; idx += kRowThreads) {
    const int tt = idx / kGateRank;
    const int k = idx % kGateRank;
    const int t = t0 + tt;
    const float zf = (t < p.tokens && p.tok_row[t] >= 0) ? p.gate_z[(static_cast<size_t>(t) * 4 + wr) * kGateRank + k] : 0.0f;
    zs[tt][k] = dev::float_to_bf16(zf);
  }
  ts_barrier();

  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  float ss_reg[2][8];
#pragma unroll
  for (int tm = 0; tm < 2; ++tm)
#pragma unroll
    for (int e = 0; e < 8; ++e) ss_reg[tm][e] = 0.0f;

  for (int c0 = 0; c0 < kHidden; c0 += 128) {
    const int ch_base = c0 + warp * 16;
    const uint16_t* fg_base = p.fg + (static_cast<size_t>(wr) * kHidden + ch_base) * 128;
    tile::float8 f_acc[2] = {zero8, zero8};
    tile::float8 g_acc[2] = {zero8, zero8};

#pragma unroll
    for (int ks = 0; ks < kGateRank; ks += 16) {
      const tile::Operand bf = tile::load_b(fg_base + ks, 128, lane);
      const tile::Operand bg = tile::load_b(fg_base + 64 + ks, 128, lane);
#pragma unroll
      for (int tm = 0; tm < 2; ++tm) {
        const tile::Operand a = tile::load_a(&zs[tm * 16][ks], kZStride, lane);
        f_acc[tm] = tile::mul_add(a, bf, f_acc[tm]);
        g_acc[tm] = tile::mul_add(a, bg, g_acc[tm]);
      }
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int lr = tm * 16 + tile::result_row(lane, e);
        const int tr = t0 + lr;
        const int col = tile::result_col(lane, e);
        if (tr < p.tokens && p.tok_row[tr] >= 0) {
          const size_t t = static_cast<size_t>(tr);
          const float h = p.depth[(static_cast<size_t>(hplane) * cap + t) * kHidden + ch_base + col];
          const float m = p.msg[(static_cast<size_t>(mplane) * cap + t) * kHidden + ch_base + col];
          const float y = dev::gate_apply(f_acc[tm][e], g_acc[tm][e], h, m);
          p.gated[(static_cast<size_t>(role) * cap + t) * kHidden + ch_base + col] = y;
          ss_reg[tm][e] = fmaf(y, y, ss_reg[tm][e]);
        }
      }
    }
  }
#pragma unroll
  for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int lr = tm * 16 + tile::result_row(lane, e);
      const int tr = t0 + lr;
      if (tr < p.tokens && p.tok_row[tr] >= 0) atomicAdd(&sumsq[lr], ss_reg[tm][e]);
    }
  }
  ts_barrier();

  const float* nw = p.norm[role];
  uint16_t* out = p.out[role];
  const int t1 = min(p.tokens, t0 + kBM);
  for (int t = t0; t < t1; ++t) {
    if (p.tok_row[t] < 0) continue;
    const float r = dev::rms_scale_from_sumsq(sumsq[t - t0], static_cast<float>(kHidden));
    const float* y = p.gated + (static_cast<size_t>(role) * cap + t) * kHidden;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int c = tid + kRowThreads * i;
      out[static_cast<size_t>(t) * kHidden + c] = dev::float_to_bf16(dev::mul_rn(nw[c], dev::mul_rn(y[c], r)));
    }
  }
}

#if defined(TS_DEVICE_CUDA)

// Non-spinning CUDA decode path for T < 64: splits readers, down, apply, and norm into
// separate back-to-back CUDA Graph nodes with zero inter-block spin-waiting or sync atomics.
template <int SIDE>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) gate_down_nospin_kernel(GateK p) {
  using Tr = SideTraits<SIDE>;
  TS_SHARED float part[kTile * dev::kRowWarps];
  const int tile = static_cast<int>(ts_block_z());
  const int role = static_cast<int>(ts_block_y());
  const int grp = static_cast<int>(ts_block_x());
  const int wr = Tr::weight_role(role);
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int k = grp * kDownRowsPerWg + warp / 2;
  const int half = warp & 1;
  constexpr int kLoads = kHidden / (TS_WARP_SIZE * 8);
  const uint16_t* wrow = p.down + (static_cast<size_t>(wr) * kGateRank + k) * kGateIn + half * kHidden;
  uint4 w[kLoads];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) w[i] = ts_nt_load(reinterpret_cast<const uint4*>(wrow + (i * TS_WARP_SIZE + lane) * 8));

  const int t0 = tile * kTile;
  const int t1 = min(p.tokens, t0 + kTile);
  const size_t cap = static_cast<size_t>(p.cap);
  for (int t = t0; t < t1; ++t) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(p.gated + (role * cap + t) * kHidden) + half * kHidden;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const uint4 x = *reinterpret_cast<const uint4*>(u + (i * TS_WARP_SIZE + lane) * 8);
      const uint32_t wv[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
      const uint32_t xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc = fmaf(__uint_as_float(wv[e] << 16), __uint_as_float(xv[e] << 16), acc);
        acc = fmaf(__uint_as_float(wv[e] & 0xffff0000u), __uint_as_float(xv[e] & 0xffff0000u), acc);
      }
    }
    acc = ts_warp_sum(acc);
    if (lane == 0) part[(t - t0) * dev::kRowWarps + warp] = acc;
  }
  ts_barrier();
  const int tid = static_cast<int>(ts_thread_x());
  if (tid < (t1 - t0) * kDownRowsPerWg) {
    const int tt = tid / kDownRowsPerWg, i = tid % kDownRowsPerWg;
    if (p.tok_row[t0 + tt] >= 0) {
      const float z = dev::round_bf16(part[tt * dev::kRowWarps + 2 * i] + part[tt * dev::kRowWarps + 2 * i + 1]);
      p.gate_z[(static_cast<size_t>(t0 + tt) * 4 + wr) * kGateRank + grp * kDownRowsPerWg + i] = z;
    }
  }
}

template <int SIDE>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) gate_apply_nospin_kernel(GateK p) {
  using Tr = SideTraits<SIDE>;
  constexpr int R = Tr::kRoles;
  TS_SHARED float zs[kTile * kGateRank];
  TS_SHARED float ys[kTile * kApplyChannels];
  TS_SHARED float hs[kTile * kApplyChannels];
  TS_SHARED float mv[kTile * kApplyChannels];
  const int tile = static_cast<int>(ts_block_z());
  const int role = static_cast<int>(ts_block_y());
  const int chunk = static_cast<int>(ts_block_x());
  const int wr = Tr::weight_role(role);
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int sub = lane & 15;
  const int pair = lane >> 4;
  constexpr int kSteps = kApplyChannels / dev::kRowWarps / 2;
  const int c0 = chunk * kApplyChannels;
  uint4 w[kSteps];
  int cl[kSteps];
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    cl[s] = warp * 8 + s * 2 + pair;
    w[s] = ts_nt_load(reinterpret_cast<const uint4*>(p.fg + (static_cast<size_t>(wr) * kHidden + c0 + cl[s]) * 128 + sub * 8));
  }
  const int t0 = tile * kTile;
  const int t1 = min(p.tokens, t0 + kTile);
  const size_t cap = static_cast<size_t>(p.cap);
  const int hplane = SIDE == kAttnGlobal ? role : 0;
  const int mplane = SIDE == kMlp ? 3 : role;
  for (int i = tid; i < (t1 - t0) * kApplyChannels; i += kRowThreads) {
    const int t = t0 + i / kApplyChannels;
    const int c = c0 + i % kApplyChannels;
    hs[i] = p.depth[(static_cast<size_t>(hplane) * cap + t) * kHidden + c];
    mv[i] = p.msg[(static_cast<size_t>(mplane) * cap + t) * kHidden + c];
  }
  for (int i = tid; i < (t1 - t0) * kGateRank; i += kRowThreads) {
    const int t = t0 + i / kGateRank;
    zs[i] = p.gate_z[(static_cast<size_t>(t) * 4 + wr) * kGateRank + i % kGateRank];
  }
  ts_barrier();
  for (int t = t0; t < t1; ++t) {
    const int tt = t - t0;
    const float* z = zs + tt * kGateRank + (sub & 7) * 8;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const uint32_t wv[4] = {w[s].x, w[s].y, w[s].z, w[s].w};
      float acc = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc = fmaf(__uint_as_float(wv[e] << 16), z[2 * e], acc);
        acc = fmaf(__uint_as_float(wv[e] & 0xffff0000u), z[2 * e + 1], acc);
      }
      acc += ts_shfl_xor(acc, 1);
      acc += ts_shfl_xor(acc, 2);
      acc += ts_shfl_xor(acc, 4);
      const float gz = ts_shfl_down(acc, 8);
      if (sub == 0) {
        const int e = tt * kApplyChannels + cl[s];
        ys[e] = dev::gate_apply(acc, gz, hs[e], mv[e]);
      }
    }
  }
  ts_barrier();
  for (int i = tid; i < (t1 - t0) * kApplyChannels; i += kRowThreads) {
    const int t = t0 + i / kApplyChannels;
    p.gated[(static_cast<size_t>(role) * cap + t) * kHidden + c0 + i % kApplyChannels] = ys[i];
  }
  if (tid < t1 - t0) {
    float ss = 0.0f;
    for (int c = 0; c < kApplyChannels; ++c) ss = fmaf(ys[tid * kApplyChannels + c], ys[tid * kApplyChannels + c], ss);
    p.partial[((static_cast<size_t>(tile) * R + role) * kApplyWgPerRole + chunk) * kTile + tid] = ss;
  }
}

template <int SIDE>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreads) gate_norm_nospin_kernel(GateK p) {
  using Tr = SideTraits<SIDE>;
  constexpr int R = Tr::kRoles;
  const int t = static_cast<int>(ts_block_x());
  const int role = static_cast<int>(ts_block_y());
  if (t >= p.tokens || p.tok_row[t] < 0) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int tile = t / kTile;
  const int tt = t % kTile;
  TS_SHARED float r_shared;
  if (tid == 0) {
    float tot = 0.0f;
    for (int c = 0; c < kApplyWgPerRole; ++c)
      tot += p.partial[((static_cast<size_t>(tile) * R + role) * kApplyWgPerRole + c) * kTile + tt];
    r_shared = dev::rms_scale_from_sumsq(tot, static_cast<float>(kHidden));
  }
  ts_barrier();
  const float r = r_shared;
  const float* nw = p.norm[role];
  const float* y = p.gated + (static_cast<size_t>(role) * static_cast<size_t>(p.cap) + t) * kHidden;
  uint16_t* out = p.out[role];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int c = tid + kRowThreads * i;
    out[static_cast<size_t>(t) * kHidden + c] = dev::float_to_bf16(dev::mul_rn(nw[c], dev::mul_rn(y[c], r)));
  }
}
#endif

// ---- host side -------------------------------------------------------------------------------------------
Status check_ctx(const VisitCtx& ctx, const char* who) {
  if (ctx.visit < 0 || ctx.visit >= kVisits) return invalid_argument("%s: visit %d", who, ctx.visit);
  if (!ctx.layer || !ctx.batch || !ctx.buf) return invalid_argument("%s: layer, batch and buf must be set", who);
  const StepBatch& b = *ctx.batch;
  if (b.tokens <= 0 || !b.tok_row) return invalid_argument("%s: batch tokens %d / tok_row", who, b.tokens);
  if (b.tokens > ctx.buf->capacity_tokens)
    return invalid_argument("%s: %d tokens exceed the buffer capacity %d", who, b.tokens, ctx.buf->capacity_tokens);
  return Status::ok();
}

RoleTab role_tab(const StepBuffers& buf) {
  RoleTab t{};
  for (int r = 0; r < kNumRoles; ++r) t.p[r] = buf.role[r];
  return t;
}

Status check_roles(const RoleTab& t, const VisitInfo& vi, int nb, bool need_x_in, const char* who) {
  for (int j = 0; j < nb; ++j)
    if (!t.p[static_cast<int>(vi.blocks[j])]) return invalid_argument("%s: block role %d is null", who, j);
  if (need_x_in && !t.p[static_cast<int>(vi.x_in)]) return invalid_argument("%s: x_in role is null", who);
  return Status::ok();
}

size_t gate_ws_bytes(int tokens, int roles) {
  return static_cast<size_t>(ntiles(tokens)) * roles * kApplyWgPerRole * kTile * sizeof(float);
}

uint64_t* g_gate_trace = nullptr;

Status launch_gated(backend::Stream& stream, const VisitCtx& ctx, bool mlp) {
  const VisitInfo vi = visit_info(ctx.visit);
  const LayerWeights& L = *ctx.layer;
  StepBuffers& buf = *ctx.buf;
  const char* who = mlp ? "misc::mlp_input" : "misc::attn_input";
  const int T = ctx.batch->tokens;
  const int R = mlp ? 1 : 3;
  if (!L.gates.down || !L.gates.fg) return invalid_argument("%s: gate weights are null", who);
  if (!buf.depth || !buf.msg || !buf.gate_z || !buf.gated || !buf.sync)
    return invalid_argument("%s: depth / msg / gate_z / gated / sync buffers must be set", who);
  if (!buf.ws.ptr || buf.ws.bytes < gate_ws_bytes(T, R)) return invalid_argument("%s: workspace too small", who);
  GateK p{};
  p.roles = role_tab(buf);
  for (int j = 0; j < kMaxBlocks; ++j) p.blocks[j] = static_cast<int>(vi.blocks[j]);
  p.down = L.gates.down;
  p.fg = L.gates.fg;
  p.depth = buf.depth;
  p.msg = buf.msg;
  p.gate_z = buf.gate_z;
  p.gated = buf.gated;
  p.partial = static_cast<float*>(buf.ws.ptr);
  p.sync = buf.sync;
  p.tok_row = ctx.batch->tok_row;
  p.tokens = T;
  p.cap = buf.capacity_tokens;
  p.ntile = ntiles(T);
  p.trace = g_gate_trace;
  p.hold = T <= kHoldMaxTokens ? T * (mlp ? 1 : 2) : 0;
  if (mlp) {
    p.nb = vi.mlp_blocks;
    TS_RETURN_IF_ERROR(check_roles(p.roles, vi, p.nb, false, who));
    p.h = buf.h;
    p.query = L.mlp_query;
    p.norm[0] = L.mlp_norm;
    p.out[0] = buf.moe_x;
    if (!p.h || !p.query || !p.norm[0] || !p.out[0]) return invalid_argument("%s: h / query / norm / moe_x null", who);
  } else {
    p.nb = vi.attn_blocks;
    TS_RETURN_IF_ERROR(check_roles(p.roles, vi, p.nb, true, who));
    p.x_in = static_cast<int>(vi.x_in);
    p.msg_a = static_cast<int>(vi.msg_a);
    p.msg_c = static_cast<int>(vi.msg_c);
    if (!p.roles.p[p.msg_a] || !p.roles.p[p.msg_c]) return invalid_argument("%s: message source roles are null", who);
    if (!ctx.msg_queries) return invalid_argument("%s: msg_queries is null", who);
    p.query = L.attn_query;
    p.msg_q = ctx.msg_queries + static_cast<size_t>(vi.layer - kLoopBegin) * 4 * kHidden;
    for (int r = 0; r < 3; ++r) {
      p.norm[r] = L.in_norm[r];
      p.out[r] = buf.u[r];
      if (!p.norm[r] || !p.out[r]) return invalid_argument("%s: norm / u %d is null", who, r);
    }
    if (!p.query) return invalid_argument("%s: attn_query is null", who);
  }
  if (static_cast<size_t>(kSyncFlags + T + 2 * p.ntile * R + 1) > step_sync_words(buf.capacity_tokens))
    return invalid_argument("%s: sync buffer too small", who);
  if (T >= 64) {
    p.hold = 0;
    const unsigned n_read = static_cast<unsigned>(T * (mlp ? 1 : 2));
    const dim3 down_grid(backend::div_up(T, 64), static_cast<unsigned>(R));
    const dim3 apply_grid(backend::div_up(T, 32), static_cast<unsigned>(R));
    if (mlp) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(gate_readers_prefill_kernel<kMlp>, dim3(n_read), dim3(kRowThreads), 0, stream, p));
      TS_RETURN_IF_ERROR(TS_LAUNCH(gate_down_prefill_kernel<kMlp>, down_grid, dim3(kRowThreads), 0, stream, p));
      return TS_LAUNCH(gate_apply_prefill_kernel<kMlp>, apply_grid, dim3(kRowThreads), 0, stream, p);
    }
    if (vi.global) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(gate_readers_prefill_kernel<kAttnGlobal>, dim3(n_read), dim3(kRowThreads), 0, stream, p));
      TS_RETURN_IF_ERROR(TS_LAUNCH(gate_down_prefill_kernel<kAttnGlobal>, down_grid, dim3(kRowThreads), 0, stream, p));
      return TS_LAUNCH(gate_apply_prefill_kernel<kAttnGlobal>, apply_grid, dim3(kRowThreads), 0, stream, p);
    }
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_readers_prefill_kernel<kAttnLocal>, dim3(n_read), dim3(kRowThreads), 0, stream, p));
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_down_prefill_kernel<kAttnLocal>, down_grid, dim3(kRowThreads), 0, stream, p));
    return TS_LAUNCH(gate_apply_prefill_kernel<kAttnLocal>, apply_grid, dim3(kRowThreads), 0, stream, p);
  }
#if defined(TS_DEVICE_CUDA)
  p.hold = 0;
  const unsigned n_read = static_cast<unsigned>(T * (mlp ? 1 : 2));
  const dim3 down_grid(kDownWgPerRole, static_cast<unsigned>(R), static_cast<unsigned>(p.ntile));
  const dim3 apply_grid(kApplyWgPerRole, static_cast<unsigned>(R), static_cast<unsigned>(p.ntile));
  const dim3 norm_grid(static_cast<unsigned>(T), static_cast<unsigned>(R));
  if (mlp) {
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_readers_prefill_kernel<kMlp>, dim3(n_read), dim3(kRowThreads), 0, stream, p));
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_down_nospin_kernel<kMlp>, down_grid, dim3(kRowThreads), 0, stream, p));
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_apply_nospin_kernel<kMlp>, apply_grid, dim3(kRowThreads), 0, stream, p));
    return TS_LAUNCH(gate_norm_nospin_kernel<kMlp>, norm_grid, dim3(kRowThreads), 0, stream, p);
  }
  if (vi.global) {
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_readers_prefill_kernel<kAttnGlobal>, dim3(n_read), dim3(kRowThreads), 0, stream, p));
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_down_nospin_kernel<kAttnGlobal>, down_grid, dim3(kRowThreads), 0, stream, p));
    TS_RETURN_IF_ERROR(TS_LAUNCH(gate_apply_nospin_kernel<kAttnGlobal>, apply_grid, dim3(kRowThreads), 0, stream, p));
    return TS_LAUNCH(gate_norm_nospin_kernel<kAttnGlobal>, norm_grid, dim3(kRowThreads), 0, stream, p);
  }
  TS_RETURN_IF_ERROR(TS_LAUNCH(gate_readers_prefill_kernel<kAttnLocal>, dim3(n_read), dim3(kRowThreads), 0, stream, p));
  TS_RETURN_IF_ERROR(TS_LAUNCH(gate_down_nospin_kernel<kAttnLocal>, down_grid, dim3(kRowThreads), 0, stream, p));
  TS_RETURN_IF_ERROR(TS_LAUNCH(gate_apply_nospin_kernel<kAttnLocal>, apply_grid, dim3(kRowThreads), 0, stream, p));
  return TS_LAUNCH(gate_norm_nospin_kernel<kAttnLocal>, norm_grid, dim3(kRowThreads), 0, stream, p);
#endif
  const int grid = T * (mlp ? 1 : 2) + p.ntile * R * (kDownWgPerRole + kApplyWgPerRole);
  if (mlp) return TS_LAUNCH(gate_kernel<kMlp>, dim3(grid), dim3(kRowThreads), 0, stream, p);
  if (vi.global) return TS_LAUNCH(gate_kernel<kAttnGlobal>, dim3(grid), dim3(kRowThreads), 0, stream, p);
  return TS_LAUNCH(gate_kernel<kAttnLocal>, dim3(grid), dim3(kRowThreads), 0, stream, p);
}

}  // namespace

void debug_set_gate_trace(uint64_t* trace) { g_gate_trace = trace; }

size_t attn_input_workspace_bytes(int tokens) { return gate_ws_bytes(tokens, 3); }
size_t mlp_input_workspace_bytes(int tokens) { return gate_ws_bytes(tokens, 1); }

Status attn_input(backend::Stream& stream, const VisitCtx& ctx) {
  TS_RETURN_IF_ERROR(check_ctx(ctx, "misc::attn_input"));
  const VisitInfo vi = visit_info(ctx.visit);
  if (vi.gated) return launch_gated(stream, ctx, false);
  const LayerWeights& L = *ctx.layer;
  AttnK p{};
  p.roles = role_tab(*ctx.buf);
  for (int j = 0; j < kMaxBlocks; ++j) p.blocks[j] = static_cast<int>(vi.blocks[j]);
  p.nb = vi.attn_blocks;
  TS_RETURN_IF_ERROR(check_roles(p.roles, vi, p.nb < 0 ? 0 : p.nb, true, "misc::attn_input"));
  p.x_in = static_cast<int>(vi.x_in);
  p.query = L.attn_query;
  if (p.nb >= 0 && !p.query) return invalid_argument("misc::attn_input: attn_query is null");
  p.tok_row = ctx.batch->tok_row;
  const int nq = vi.global ? 3 : 1;
  for (int r = 0; r < nq; ++r) {
    p.norm[r] = L.in_norm[r];
    p.u[r] = ctx.buf->u[r];
    if (!p.norm[r] || !p.u[r]) return invalid_argument("misc::attn_input: norm / u %d is null", r);
  }
  if (vi.global) return TS_LAUNCH(attn_plain_kernel<3>, dim3(ctx.batch->tokens), dim3(kRowThreads), 0, stream, p);
  return TS_LAUNCH(attn_plain_kernel<1>, dim3(ctx.batch->tokens), dim3(kRowThreads), 0, stream, p);
}

Status mlp_input(backend::Stream& stream, const VisitCtx& ctx) {
  TS_RETURN_IF_ERROR(check_ctx(ctx, "misc::mlp_input"));
  if (!visit_info(ctx.visit).gated) return invalid_argument("misc::mlp_input: visit %d is not gated", ctx.visit);
  return launch_gated(stream, ctx, true);
}

Status mlp_read(backend::Stream& stream, const VisitCtx& ctx) {
  TS_RETURN_IF_ERROR(check_ctx(ctx, "misc::mlp_read"));
  const VisitInfo vi = visit_info(ctx.visit);
  const LayerWeights& L = *ctx.layer;
  MlpK p{};
  p.roles = role_tab(*ctx.buf);
  for (int j = 0; j < kMaxBlocks; ++j) p.blocks[j] = static_cast<int>(vi.blocks[j]);
  p.nb = vi.mlp_blocks;
  TS_RETURN_IF_ERROR(check_roles(p.roles, vi, p.nb, false, "misc::mlp_read"));
  p.h = ctx.buf->h;
  p.query = L.mlp_query;
  p.norm = L.mlp_norm;
  p.out = ctx.buf->moe_x;
  p.tok_row = ctx.batch->tok_row;
  if (!p.h || !p.query || !p.norm || !p.out) return invalid_argument("misc::mlp_read: h / query / norm / moe_x null");
  return TS_LAUNCH(mlp_plain_kernel, dim3(ctx.batch->tokens), dim3(kRowThreads), 0, stream, p);
}

}  // namespace misc
}  // namespace kernels
}  // namespace ts
