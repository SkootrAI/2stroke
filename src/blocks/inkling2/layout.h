// The device-memory contract for Inkling 2 Mini on gfx1201 / gfx1151: what every tensor, activation
// and per-sequence state looks like in device memory, and the launcher prototypes the kernel
// families (attn, moe, misc, sampling) implement. This header holds declarations only.
//
// Conventions used throughout:
//  - "bf16" / "f16" data is passed as uint16_t bit patterns; "f32" as float. Row-major, C order.
//  - [a][b][c] is a nested row-major array; the last index is contiguous.
//  - Every device buffer base is 256-byte aligned (kDeviceAlign). Every activation row stride
//    ("ld", in elements) is a multiple of 64 elements, so rows are 128-byte aligned and satisfy
//    the dense GEMV/GEMM rules (kernels/dense/dense.h: ldx % 8 == 0, 16-byte aligned rows).
//  - Token rows: one step processes Ttot token rows packed sequence by sequence (all tokens of
//    batch row 0, then batch row 1, ...). Decode: Ttot = B and token row b belongs to batch row b.
//  - Positions are absolute, unpadded token indices of the sequence (0 = its first token),
//    used for tau and for delta alike.
//  - Anything that changes from step to step (positions, lengths, sequence slots, block tables,
//    token ids, routing, sampling parameters) lives in device memory and is read by the kernels,
//    never baked into launch arguments, so decode steps can be captured once into a graph per
//    batch bucket and replayed (backend/backend.h, Stream::begin_capture).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "kernels/dense/dense.h"
#include "core/device_error.h"

namespace ts {
namespace model {

// =====================================================================================================
// 1. Model constants (config.json text_config of Inkling 2 Mini; the loader asserts them)
// =====================================================================================================

constexpr int kHidden = 2304;          // H
constexpr int kLayers = 24;            // physical layers
constexpr int kLoopBegin = 6;          // loop_config.core_start
constexpr int kLoopEnd = 18;           // loop_config.core_end (exclusive)
constexpr int kLoopLayers = kLoopEnd - kLoopBegin;  // 12
constexpr int kPasses = 3;             // loop_config.num_passes
constexpr int kVisits = kLayers + (kPasses - 1) * kLoopLayers;  // 48 layer visits per token
constexpr int kSlots = kVisits;        // 48 cache slots per sequence
constexpr int kBlockEvery = 6;         // n_layers_per_attn_res_block
constexpr int kMaxBlocks = 4;          // completed blocks in the block list, at most
constexpr int kMaxDepthSources = kMaxBlocks + 1;  // + the partial value

constexpr int kHeads = 24;             // query heads
constexpr int kKvHeads = 8;            // key/value heads (GQA group of 3, head h -> kv head h / 3)
constexpr int kGqa = kHeads / kKvHeads;
constexpr int kHeadDim = 128;
constexpr int kQDim = kHeads * kHeadDim;      // 3072
constexpr int kKvDim = kKvHeads * kHeadDim;   // 1024
constexpr int kRelDim = 16;                   // d_rel
constexpr int kRelExtent = 1024;              // rel_extent == sliding_window_size
constexpr int kWindow = 1024;                 // local keys visible iff 0 <= delta <= kWindow - 1
constexpr int kDynTaps = kKvHeads * 4;        // rows of k/v_sconv.weight_proj (g * 4 + lag)

constexpr int kExperts = 128;
constexpr int kTopK = 8;
constexpr int kInter = 1152;                  // expert intermediate size I
constexpr int kW13Rows = 2 * kInter;          // 2304 (stored order: row 2i = gate i, 2i+1 = up i)
constexpr int kNvfp4Layers = 20;              // layers 0..19 NVFP4, 20..23 MXFP8

constexpr int kVocab = 200058;                // unpadded_vocab_size: LM head rows, sampled ids
constexpr int kVocabEmbed = 201024;           // rows of embed.weight (all kept; ids < kVocab used)
constexpr int kLogitsLd = 200064;             // logits row stride (kVocab rounded up to 64)

constexpr int kConvTaps = 4;                  // sconv_kernel_size
constexpr int kGateRank = 64;                 // loop_config.gate_rank
constexpr int kGateIn = 2 * kHidden;          // 4608: [rms(stream) | rms(message)]
constexpr int kImageTokenId = 200054;
constexpr int kThinkingTokenId = 200008;  // <|content_thinking|>: kSampleBanThinking never samples it

// Numeric constants. All are applied as one IEEE fp32 operation with the constant rounded to
// fp32; "div" constants are true divisions.
constexpr float kRmsEps = 1e-6f;              // every RMS norm (weighted and unweighted)
constexpr float kDepthScale = 1.0f / 48.0f;   // depth-read logit = dot * fp32(1/48)
constexpr float kQkClip = 22.627416997969522f;  // L2 clip of query and key heads
constexpr float kRelClip = 8.0f;              // L2 clip of relative-state heads
constexpr float kClipEps = 1e-6f;             // f = min(clip / (n + eps), 1)
constexpr float kAttnScale = 0.08838834764831845f;  // multiplied into the bf16 score
constexpr float kLogScaleFloor = 8192.0f;     // tau(p) = 1 + 0.1 ln(max((p + 1) / 8192, 1)), global only
constexpr float kLogScaleAlpha = 0.1f;
constexpr float kStaticConvDiv = 2.2360679774997896f;  // static convs: (y + z) / sqrt(5)
constexpr float kDynConvDiv = 3.0f;           // global k/v dynamic conv: (y + z) / 3
constexpr float kGateCap = 4.0f;              // mlp_gate_softcap
constexpr float kUpCap = 25.0f;               // mlp_up_softcap
constexpr float kRouteScale = 8.0f;           // route_scale
constexpr float kRouteNormEps = 1e-20f;
constexpr float kLogitCap = 30.0f;            // final_logit_softcapping

constexpr size_t kDeviceAlign = 256;          // base alignment of every device buffer

// =====================================================================================================
// 2. Layer kinds, the 48 visits, cache slots, and activation roles
// =====================================================================================================

constexpr bool layer_is_global(int l) { return (l + 1) % kBlockEvery == 0; }  // 5, 11, 17, 23
constexpr bool layer_is_loop(int l) { return l >= kLoopBegin && l < kLoopEnd; }
constexpr bool layer_is_boundary(int l) { return l % kBlockEvery == 0; }     // 0, 6, 12, 18
constexpr bool layer_is_nvfp4(int l) { return l < kNvfp4Layers; }

enum class LayerKind : uint8_t {
  kLocal = 0,       // 0-4, 18-22
  kGlobal = 1,      // 5, 23
  kLocalLoop = 2,   // 6-10, 12-16
  kGlobalLoop = 3,  // 11, 17
};
constexpr LayerKind layer_kind(int l) {
  return layer_is_loop(l) ? (layer_is_global(l) ? LayerKind::kGlobalLoop : LayerKind::kLocalLoop)
                          : (layer_is_global(l) ? LayerKind::kGlobal : LayerKind::kLocal);
}

// Visit v (0..47) in execution order: 0-5 layers 0-5; 6-17 loop pass 1; 18-29 pass 2; 30-41 pass 3;
// 42-47 layers 18-23. Pass is 1 for every non-loop visit.
constexpr int visit_layer(int v) { return v < 18 ? v : (v < 30 ? v - 12 : v - 24); }
constexpr int visit_pass(int v) { return (v >= 18 && v < 30) ? 2 : ((v >= 30 && v < 42) ? 3 : 1); }
// Cache slot: the layer index, except loop layers on passes 2 and 3.
constexpr int visit_slot(int v) {
  return visit_pass(v) == 1 ? visit_layer(v) : kLayers + (visit_pass(v) - 2) * kLoopLayers + (visit_layer(v) - kLoopBegin);
}
// The physical layer whose weights and attention type a slot uses.
constexpr int slot_layer(int s) { return s < kLayers ? s : kLoopBegin + (s - kLayers) % kLoopLayers; }
constexpr bool slot_is_global(int s) { return layer_is_global(slot_layer(s)); }  // 5,11,17,23,29,35,41,47
// Dense index of a slot among the 8 global slots, or among the 40 local slots.
constexpr int slot_kind_index(int s) {
  int i = 0;
  for (int t = 0; t < s; ++t) i += (slot_is_global(t) == slot_is_global(s)) ? 1 : 0;
  return i;
}
constexpr int kNumGlobalSlots = 8;
constexpr int kNumLocalSlots = kSlots - kNumGlobalSlots;  // 40

// Activation roles. Every bf16 [Ttot][kHidden] vector that outlives a visit has a fixed role buffer,
// so the block list, the loop snapshot and the message sources need no copies: the visit that
// produces a stream writes it straight into its role buffer, and a boundary "push" is implicit
// (the pushed x_in already sits in the role buffer that the later depth reads name).
//   kE      normed embedding E (block b_0)
//   kXpre   X_pre, the stream leaving layer 5 (block b_1; every pass restarts layer 6 from it)
//   kA0/kA1 A_p, the stream entering layer 12 on pass p: pass 1 and 3 write kA0, pass 2 kA1
//   kC0/kC1 C_p, the stream leaving layer 17 on pass p: pass 1 and 3 write kC0, pass 2 kC1
//   kStream the running stream between those points (updated in place)
// Pass 2 reads its messages from (kA0, kC0) = (A_1, C_1), pass 3 from (kA1, kC1) = (A_2, C_2). After
// the loop, A_3 = kA0 and C_3 = kC0.
enum class Role : uint8_t { kNone = 0, kE, kXpre, kA0, kA1, kC0, kC1, kStream };
constexpr int kNumRoles = 8;

constexpr Role pass_a_role(int pass) { return pass == 2 ? Role::kA1 : Role::kA0; }
constexpr Role pass_c_role(int pass) { return pass == 2 ? Role::kC1 : Role::kC0; }

struct VisitInfo {
  int layer = 0;
  int pass = 1;            // 1..3
  int slot = 0;
  LayerKind kind = LayerKind::kLocal;
  bool global = false;
  bool boundary = false;   // x_in is pushed (it is blocks[attn_blocks]); h restarts from the branch
  bool gated = false;      // loop layer on pass 2 or 3: message gates active
  int attn_blocks = 0;     // completed blocks the attention-side read sees (-1: layer 0, no read)
  int mlp_blocks = 0;      // completed blocks the MLP-side read sees (after the boundary push)
  int attn_queries = 1;    // depth-read query rows on the attention side (3 on global layers)
  Role x_in = Role::kStream;
  Role x_out = Role::kStream;
  Role blocks[kMaxBlocks] = {Role::kE, Role::kXpre, Role::kA0, Role::kC0};  // block list, in order
  Role msg_a = Role::kNone;  // message sources [A_{p-1}, C_{p-1}] (gated visits)
  Role msg_c = Role::kNone;
};

constexpr VisitInfo visit_info(int v) {
  VisitInfo vi;
  const int l = visit_layer(v);
  const int p = visit_pass(v);
  vi.layer = l;
  vi.pass = p;
  vi.slot = visit_slot(v);
  vi.kind = layer_kind(l);
  vi.global = layer_is_global(l);
  vi.boundary = layer_is_boundary(l);
  vi.gated = layer_is_loop(l) && p >= 2;
  vi.attn_blocks = l == 0 ? -1 : (l - 1) / kBlockEvery + 1;
  vi.mlp_blocks = l / kBlockEvery + 1;
  vi.attn_queries = vi.global ? 3 : 1;
  vi.x_in = l == 0 ? Role::kE : l == 6 ? Role::kXpre : l == 12 ? pass_a_role(p) : l == 18 ? Role::kC0 : Role::kStream;
  vi.x_out = l == 5 ? Role::kXpre : l == 11 ? pass_a_role(p) : l == 17 ? pass_c_role(p) : Role::kStream;
  vi.blocks[0] = Role::kE;
  vi.blocks[1] = Role::kXpre;
  vi.blocks[2] = layer_is_loop(l) ? pass_a_role(p) : Role::kA0;
  vi.blocks[3] = Role::kC0;
  if (vi.gated) {
    vi.msg_a = p == 2 ? Role::kA0 : Role::kA1;
    vi.msg_c = p == 2 ? Role::kC0 : Role::kC1;
  }
  return vi;
}

// Final depth read sources: [E, X_pre, A_3, C_3, x_24].
constexpr Role kFinalSources[kMaxDepthSources] = {Role::kE, Role::kXpre, Role::kA0, Role::kC0, Role::kStream};

namespace detail {
constexpr bool check_visit_table() {
  int globals = 0;
  for (int v = 0; v < kVisits; ++v) {
    const VisitInfo vi = visit_info(v);
    if (vi.slot < 0 || vi.slot >= kSlots) return false;
    if (slot_layer(vi.slot) != vi.layer) return false;
    if (slot_is_global(vi.slot) != vi.global) return false;
    for (int u = 0; u < v; ++u)
      if (visit_info(u).slot == vi.slot) return false;  // each slot belongs to exactly one visit
    // A boundary pushes x_in: it must be the role the next reads name as block[attn_blocks].
    if (vi.boundary && vi.blocks[vi.attn_blocks < 0 ? 0 : vi.attn_blocks] != vi.x_in) return false;
    if (vi.mlp_blocks != (vi.boundary ? vi.attn_blocks + 1 + (vi.attn_blocks < 0 ? 1 : 0) : vi.attn_blocks))
      return false;
    if (vi.global) ++globals;
  }
  return globals == kNumGlobalSlots;
}
}  // namespace detail

static_assert(detail::check_visit_table(), "visit table: slots, block counts or roles are inconsistent");
static_assert(visit_slot(47) == 23 && visit_slot(18) == 24 && visit_slot(41) == 47, "slot formula");
static_assert(slot_kind_index(5) == 0 && slot_kind_index(47) == 7 && slot_kind_index(46) == 39, "slot indices");
static_assert(visit_info(29).global && visit_info(29).slot == 35 && visit_info(29).gated, "visit 29 = layer 17 pass 2");
static_assert(visit_info(47).mlp_blocks == 4 && visit_info(0).mlp_blocks == 1, "block counts");

// =====================================================================================================
// 3. Weight layouts
// =====================================================================================================
//
// Precision of stored weights:
//  - Dense projections (attention q/k/v/rel/sink/gate/out, k/v weight_proj, LM head): Q8G int8 with
//    FP32 group scales, group 128 (kernels/dense/dense_format.h). The int8 production path.
//  - Router mlp.gate.weight: stored BF16 (the checkpoint values), math in FP32. The reference keeps
//    it as an FP32 parameter whose values are exactly these BF16 values, so BF16 storage is lossless
//    and halves its 28 MB/token read. (Deliberate.)
//  - Controllers (message gates): BF16 as stored. down_weight is a BF16 matmul; forget/gain are FP32
//    math on the exact upcast of the stored BF16 values.
//  - Small vectors (norm gains, conv taps, depth-read and message queries, clip scales, router bias):
//    FP32. Values that are BF16 in the checkpoint are upcast exactly at load, so the math is the
//    reference's "bf16 parameter promoted by an fp32 activation". Exception: the relative-bias table
//    (rel_logits_proj.proj) is BF16, transposed, so the attention kernel can hold it in LDS.
//  - Embedding: BF16 as stored, all 201024 rows (a gather; never quantized).
//  - Experts: the checkpoint's NVFP4 / MXFP8 codes and scales, unchanged in value, re-laid-out in
//    16-row tiles (below). Kernels dequantize on the fly (native-code kernels are allowed; the exact dequant that
//    stays closest to the reference is given below).

using kernels::dense::DenseWeights;  // Q8G (type kQ8, group 128), BF16 or F32; [n][k]

// ---- 3.1 Stacked attention input projections (Q8G, group 128) ---------------------------------------
// The six projections of a layer that read the query-side input Xq are one Q8G matrix (wq_side), the
// ones reading Xk and Xv are two more (wk_side, wv_side); attn::project runs all three in one launch.
// Row ranges (output index within the matrix), all starting at multiples of 16 rows:
//   wq_side [6560][2304]: wq_du 0..3071 | gate_attn 3072..6143 | wr_du 6144..6527 |
//                         attn_sink_proj 6528..6551 | 8 zero rows 6552..6559
//   wk_side [1024 or 1056][2304]: wk_dv 0..1023 | global layers: k_sconv.weight_proj 1024..1055
//   wv_side [1024 or 1056][2304]: wv_dv 0..1023 | global layers: v_sconv.weight_proj 1024..1055
// The projection output of a token is one bf16 row of kProjLd elements at these fixed offsets (local
// layers leave the kw/vw ranges unwritten):
constexpr int kProjQ = 0;          // [24][128] q_raw; attn::attention overwrites it with the clipped q
constexpr int kProjGate = 3072;    // [3072] output-gate pre-activation (sigmoid applied in attention)
constexpr int kProjRel = 6144;     // [24][16] relative states raw; overwritten in place when clipped
constexpr int kProjSink = 6528;    // [24] sink logits (+ 8 padding)
constexpr int kProjK = 6560;       // [1024] k_lin (conv input)
constexpr int kProjKw = 7584;      // [32] dynamic k taps, g * 4 + lag (global layers)
constexpr int kProjV = 7616;       // [1024] v_lin
constexpr int kProjVw = 8640;      // [32] dynamic v taps (global layers)
constexpr int kProjLd = 8704;      // row stride (8672 used, rounded to 64)
constexpr int kWqSideRows = 6560;
constexpr int kWkSideRowsLocal = kKvDim;
constexpr int kWkSideRowsGlobal = kKvDim + kDynTaps;
static_assert(kProjGate == kProjQ + kQDim && kProjRel == kProjGate + kQDim && kProjSink == kProjRel + kHeads * kRelDim,
              "q-side offsets");
static_assert(kProjK == kProjQ + kWqSideRows && kProjKw == kProjK + kKvDim && kProjV == kProjKw + kDynTaps &&
                  kProjVw == kProjV + kKvDim && kProjVw + kDynTaps <= kProjLd && kProjLd % 64 == 0,
              "k/v-side offsets");
static_assert(kProjK % 16 == 0 && kProjV % 16 == 0 && kProjKw % 16 == 0 && kProjVw % 16 == 0, "16-row aligned");

// ---- 3.2 Routed experts: NVFP4 (layers 0..19) and MXFP8 (layers 20..23) -----------------------------
enum class ExpertFormat : uint8_t {
  kNvfp4 = 0,  // E2M1 codes, 2 per byte (low nibble = even k); E4M3 scale per 16 k; FP32 gs per expert
  kMxfp8 = 1,  // E4M3 codes, 1 per byte; UE8M0 scale (2^(s-127)) per 32 k; no global scale
};
constexpr int expert_block(ExpertFormat f) { return f == ExpertFormat::kNvfp4 ? 16 : 32; }
constexpr int expert_row_code_bytes(ExpertFormat f, int cols) { return f == ExpertFormat::kNvfp4 ? cols / 2 : cols; }
constexpr int expert_row_scale_bytes(ExpertFormat f, int cols) { return cols / expert_block(f); }

// Tiled layout ("T16"). A matrix is [rows][cols] per expert (W13: 2304 x 2304, rows in STORED order,
// i.e. row 2i = gate i, row 2i+1 = up i, kept so one wave holds the gate/up pair of a channel in
// adjacent lanes for the fused SwiGLU; W2: 2304 x 1152, as stored). Rows are grouped in bands of 16.
//
// Codes plane: per expert, per band, the band's codes are stored column-chunk by column-chunk, a chunk
// being 16 bytes of one row (NVFP4: 32 consecutive k, byte j = k 2j (low nibble) and 2j+1 (high);
// MXFP8: 16 consecutive k, byte j = k j):
//     codes[e][band = n / 16][chunk c][row n % 16][16 bytes]
//     byte offset = e * code_plane + band * 16 * row_code_bytes + c * 256 + (n % 16) * 16
// So the 32 lanes of a wave read 512 contiguous bytes (16 rows x 2 chunks) per 16-byte load, and a
// 16 x 32 (NVFP4) or 16 x 16 (MXFP8) tile for a WMMA B operand is one 256-byte slab.
//
// Scales plane: the same tiling with 4-byte words (4 consecutive block scales of one row):
//     scales[e][band][word w][row n % 16][4 bytes], byte i of word w = block scale 4w + i of row n
//     byte offset = e * scale_plane + band * 16 * row_scale_bytes + w * 64 + (n % 16) * 4
// NVFP4: one word covers 64 k (2 code chunks); MXFP8: one word covers 128 k (8 code chunks).
// All row byte counts divide (1152/576/2304/1152 by 16; 144/72/72/36 by 4), every band and plane size
// is a multiple of 256, so expert strides are fixed and aligned: no padding is needed.
//
// Dequantization (the form closest to the reference:
//   NVFP4: w = bf16( (E2M1(code) * f32(E4M3(s_blk))) * gs[e] ),  gs[e] = f32(bf16(amax[e])) / f32(bf16(denom))
//   MXFP8: w = E4M3(code) * 2^(s - 127)  (exact in bf16)
// gs is precomputed by the loader (amax and denominator rounded to bf16 first; denominator 2688 checked).
struct ExpertMatrix {
  ExpertFormat format = ExpertFormat::kNvfp4;
  int rows = 0;                    // 2304 (W13 and W2)
  int cols = 0;                    // 2304 (W13) or 1152 (W2): the reduction axis
  const uint8_t* codes = nullptr;  // [128][code_plane bytes], T16
  const uint8_t* scales = nullptr; // [128][scale_plane bytes], T16
  const float* gscale = nullptr;   // NVFP4: [128] per-expert global scale; MXFP8: nullptr

  size_t code_plane() const { return static_cast<size_t>(rows) * expert_row_code_bytes(format, cols); }
  size_t scale_plane() const { return static_cast<size_t>(rows) * expert_row_scale_bytes(format, cols); }
  // Bytes one expert's matrix costs to read once (codes + scales).
  size_t expert_bytes() const { return code_plane() + scale_plane(); }
};

constexpr size_t t16_code_offset(int row_code_bytes, int n, int chunk) {
  return static_cast<size_t>(n / 16) * 16 * row_code_bytes + static_cast<size_t>(chunk) * 256 + (n % 16) * 16;
}
constexpr size_t t16_scale_offset(int row_scale_bytes, int n, int word) {
  return static_cast<size_t>(n / 16) * 16 * row_scale_bytes + static_cast<size_t>(word) * 64 + (n % 16) * 4;
}
static_assert(expert_row_code_bytes(ExpertFormat::kNvfp4, 2304) % 16 == 0 && expert_row_code_bytes(ExpertFormat::kNvfp4, 1152) % 16 == 0 &&
                  expert_row_code_bytes(ExpertFormat::kMxfp8, 2304) % 16 == 0 && expert_row_code_bytes(ExpertFormat::kMxfp8, 1152) % 16 == 0,
              "code rows are whole 16-byte chunks");
static_assert(expert_row_scale_bytes(ExpertFormat::kNvfp4, 2304) % 4 == 0 && expert_row_scale_bytes(ExpertFormat::kNvfp4, 1152) % 4 == 0 &&
                  expert_row_scale_bytes(ExpertFormat::kMxfp8, 2304) % 4 == 0 && expert_row_scale_bytes(ExpertFormat::kMxfp8, 1152) % 4 == 0,
              "scale rows are whole 4-byte words");
static_assert((static_cast<size_t>(kW13Rows) * expert_row_scale_bytes(ExpertFormat::kMxfp8, kInter)) % kDeviceAlign == 0,
              "smallest scale plane (MXFP8 W2, 82944 B) keeps expert strides 256-byte aligned");
static_assert(t16_code_offset(1152, 17, 3) == 16 * 1152 + 3 * 256 + 16, "T16 code offset");

struct ExpertWeights {
  ExpertMatrix w13;  // [128][2304 stored-order gate/up rows][2304]
  ExpertMatrix w2;   // [128][2304][1152]
};

// ---- 3.3 Per-layer and model weights -----------------------------------------------------------------
// Conv taps of all four short convs are stored in LAG order, [channel][4] FP32, lag 0 = current token:
//   static convs (attn_sconv, mlp_sconv, local k/v_sconv): taps[c][lag] = weight[c][0][3 - lag]
//   dynamic convs (global k/v): taps[c][lag] = static_w[lag][c]; the per-token part comes from kProjKw/Vw
// so every conv is y_t[c] = sum_lag taps[c][lag] * z_{t - lag}[c] (plus the dynamic part), then
// (y + z_t) / kStaticConvDiv or / kDynConvDiv.
struct AttnWeights {
  DenseWeights wq_side;                 // Q8G [6560][2304] (3.1)
  DenseWeights wk_side;                 // Q8G [1024 | 1056][2304]
  DenseWeights wv_side;                 // Q8G [1024 | 1056][2304]
  DenseWeights wo;                      // Q8G [2304][3072] wo_ud
  const float* q_clip_scale = nullptr;  // f32 [24][128]
  const float* rel_clip_scale = nullptr;  // f32 [24][16]
  const uint16_t* rel_table = nullptr;  // bf16 [1024][16]: rel_table[c][i] = rel_logits_proj.proj[i][c]
  const float* k_taps = nullptr;        // f32 [1024][4] lag order
  const float* v_taps = nullptr;        // f32 [1024][4] lag order
};

// Message gates of a loop layer, roles in the merged order: 0 = q (controllers.attn), 1 = k,
// 2 = v, 3 = mlp.
struct GateWeights {
  const uint16_t* down = nullptr;  // bf16 [4][64][4608] down_weight; columns [rms(h) | rms(m)]
  const uint16_t* fg = nullptr;    // bf16 [4][2304][128]: [g][c][0..63] = forget_weight[c], [64..127] = gain_weight[c]
};

struct LayerWeights {
  const float* attn_query = nullptr;  // f32 [attn_queries][2304] (attn_res.attn_queries.(l-1)); null for layer 0
  const float* mlp_query = nullptr;   // f32 [2304] attn_res.mlp_queries.l
  const float* in_norm[3] = {nullptr, nullptr, nullptr};  // f32 [2304] q/k/v norms (local: all = attn_norm)
  const float* mlp_norm = nullptr;    // f32 [2304]
  const float* attn_sconv_taps = nullptr;  // f32 [2304][4] lag order
  const float* mlp_sconv_taps = nullptr;   // f32 [2304][4] lag order
  AttnWeights attn;
  const uint16_t* router = nullptr;   // bf16 [128][2304] mlp.gate.weight, FP32 math
  const float* router_bias = nullptr; // f32 [128] mlp.gate.bias (selection only)
  ExpertWeights experts;
  GateWeights gates;                  // loop layers only
};

struct ModelWeights {
  const uint16_t* embed = nullptr;        // bf16 [201024][2304]
  const float* embed_norm = nullptr;      // f32 [2304]
  LayerWeights layers[kLayers];
  const float* msg_queries = nullptr;     // f32 [12][4][2304], merged in the order q, k, v, mlp
  const float* output_query = nullptr;    // f32 [2304]
  const float* final_norm = nullptr;      // f32 [2304]
  DenseWeights lm_head;                   // Q8G [200058][2304]; rows >= 200058 are never on the device
};

// =====================================================================================================
// 4. Per-sequence state: paged KV cache, conv histories, sequence table
// =====================================================================================================
//
// Each sequence occupies one sequence slot s in [0, max_seqs). Its state for all 48 cache slots is:
//  - KV: global slots keep every position in a paged list of blocks; local slots keep a ring of the
//    last kLocalRingTokens positions in kLocalRingBlocks blocks (allocated lazily, then reused).
//  - Conv histories: kConvFrames (16) frames per conv (k, v, attn, mlp) per cache slot.
//  - Position counter n (tokens processed), context cap, sticky error word.

enum class KvDType : uint8_t {
  kF16 = 0,       // FP16 K, FP16 V
  kFp8E4M3 = 1,   // E4M3 K, E4M3 V
  kFp16Int8 = 2,  // FP16 K, int8 + f32 scale V
  kInt8Pair = 3,  // int8 + f32 scale K, int8 + f32 scale V
  kInt4 = 4,      // int4 + e5m3/16 K, int4 + e5m3/16 V
  kNvfp4 = 5,     // nvfp4 + e4m3/16 + f32 K, nvfp4 + e4m3/16 + f32 V
  kTurbo4 = 6,    // FWHT32 + int4 + e5m3/16 K, int4 + e5m3/16 V
};
constexpr int kv_elem_bytes(KvDType t) { return t == KvDType::kF16 ? 2 : 1; }
constexpr size_t kv_k_slot_bytes(KvDType t) {
  switch (t) {
    case KvDType::kF16:
    case KvDType::kFp16Int8: return 256;
    case KvDType::kFp8E4M3: return 128;
    case KvDType::kInt8Pair: return 144;
    case KvDType::kInt4:
    case KvDType::kNvfp4:
    case KvDType::kTurbo4: return 80;
  }
  return 256;
}
constexpr size_t kv_v_slot_bytes(KvDType t) {
  switch (t) {
    case KvDType::kF16: return 256;
    case KvDType::kFp8E4M3: return 128;
    case KvDType::kFp16Int8:
    case KvDType::kInt8Pair: return 144;
    case KvDType::kInt4:
    case KvDType::kNvfp4:
    case KvDType::kTurbo4: return 80;
  }
  return 256;
}
constexpr const char* kv_dtype_name(KvDType t) {
  switch (t) {
    case KvDType::kF16: return "fp16";
    case KvDType::kFp8E4M3: return "fp8";
    case KvDType::kFp16Int8: return "fp16+int8";
    case KvDType::kInt8Pair: return "int8-pair";
    case KvDType::kInt4: return "int4";
    case KvDType::kNvfp4: return "nvfp4";
    case KvDType::kTurbo4: return "turbo4";
  }
  return "fp16";
}

constexpr int kKvBlockTokens = 16;
constexpr int kLocalRingBlocks = 64;                        // 1024 positions: 1023 past + current
constexpr int kLocalRingTokens = kLocalRingBlocks * kKvBlockTokens;
static_assert(kLocalRingTokens >= kWindow, "a local ring must hold the window");

// One block: K[8 heads][16 tokens][kv_k_slot_bytes] then V[8][16][kv_v_slot_bytes].
constexpr size_t kv_token_bytes(KvDType t) { return static_cast<size_t>(kKvHeads) * (kv_k_slot_bytes(t) + kv_v_slot_bytes(t)); }
constexpr size_t kv_block_bytes(KvDType t) { return static_cast<size_t>(kKvBlockTokens) * kv_token_bytes(t); }
constexpr size_t kv_k_slot_offset(KvDType t, int g, int tok) {
  return (static_cast<size_t>(g) * kKvBlockTokens + static_cast<size_t>(tok)) * kv_k_slot_bytes(t);
}
constexpr size_t kv_v_slot_offset(KvDType t, int g, int tok) {
  return static_cast<size_t>(kKvHeads) * kKvBlockTokens * kv_k_slot_bytes(t) +
         (static_cast<size_t>(g) * kKvBlockTokens + static_cast<size_t>(tok)) * kv_v_slot_bytes(t);
}
constexpr size_t kv_k_index(int g, int tok, int d) { return (static_cast<size_t>(g) * kKvBlockTokens + tok) * kHeadDim + d; }
constexpr size_t kv_v_index(int g, int tok, int d) {
  return static_cast<size_t>(kKvHeads) * kKvBlockTokens * kHeadDim + kv_k_index(g, tok, d);
}
static_assert(kv_block_bytes(KvDType::kF16) == 65536 && kv_block_bytes(KvDType::kFp8E4M3) == 32768 &&
                  kv_block_bytes(KvDType::kTurbo4) == 20480,
              "block size");

// Where position p of sequence s lives in cache slot `slot`:
//   global (gi = slot_kind_index(slot)): block = global_table[(s * 8 + gi) * global_blocks + p / 16]
//   local  (li = slot_kind_index(slot)): block = local_table[(s * 40 + li) * 64 + (p / 16) % 64]
//   element token index within the block = p % 16.
// Between steps, local ring index i = p % 1024 holds the latest position p < n with that residue, so the
// ring holds exactly positions max(0, n - 1024) .. n - 1 (one more than the 1023 a query needs). Kernels
// derive a key's absolute position from the query position and the ring index (p_key = the largest
// p < n_visible with p % 1024 == i), so delta is exact. Table entries are -1 until allocated; the host
// allocator fills them (small async copies from pinned memory) before the step that first writes the
// block. Rollback (speculative decoding) of r tokens: global slots need nothing (truncation by position);
// the local rings stay at 1024 positions, and the verify step saves the ring rows its chunk overwrites
// and restores the rejected ones (src/model/verify.cpp); the conv frames hold every chunk position up to
// kConvFrames - 3 = 13 back, so a chunk of up to 13 tokens rolls back for free.
struct KvCacheView {
  void* pool = nullptr;                 // [num_blocks][kv_block_bytes(dtype)]
  KvDType dtype = KvDType::kF16;
  int num_blocks = 0;
  int max_seqs = 0;
  int global_blocks = 0;                // table length per (sequence, global slot) = ceil(max cap / 16)
  const int32_t* local_table = nullptr;   // [max_seqs][40][64] block ids
  const int32_t* global_table = nullptr;  // [max_seqs][8][global_blocks] block ids
};

// Conv histories, bf16 [max_seqs][48][kConvFrames][kConvWidth]. The conv input z of position p is
// frame p & (kConvFrames - 1); the four convs share a frame row at fixed channel offsets. Zeroed when a
// sequence is admitted (misc::reset_sequence). Rule: a (sequence, channel) history is read and written by
// the same thread, which reads every frame it needs before writing (decode: one token; prefill: the thread
// walks the chunk in order and writes the chunk's last min(T, kConvFrames) frames).
// 3 frames are needed; 16 keep the conv inputs of the last 16 positions, so after a speculative verify
// chunk of T <= 13 tokens of which only a prefix is kept, the frames of the kept prefix's last 3
// positions are still there (rollback without a snapshot). 10.2 MB per sequence.
constexpr int kConvFrames = 16;
static_assert((kConvFrames & (kConvFrames - 1)) == 0 && kConvFrames >= 4, "frame index is p & (kConvFrames - 1)");
constexpr int kConvOffK = 0;
constexpr int kConvOffV = 1024;
constexpr int kConvOffAttn = 2048;
constexpr int kConvOffMlp = 4352;
constexpr int kConvWidth = 6656;
static_assert(kConvOffV == kConvOffK + kKvDim && kConvOffAttn == kConvOffV + kKvDim && kConvOffMlp == kConvOffAttn + kHidden &&
                  kConvWidth == kConvOffMlp + kHidden && kConvWidth % 64 == 0,
              "conv channel offsets");
constexpr size_t conv_index(int seq, int slot, int frame, int channel) {
  return ((static_cast<size_t>(seq) * kSlots + slot) * kConvFrames + frame) * kConvWidth + channel;
}

struct ConvStateView {
  uint16_t* data = nullptr;  // bf16 [max_seqs][48][kConvFrames][6656]
  int max_seqs = 0;
};

struct SeqTable {
  const int32_t* cap = nullptr;  // [max_seqs] per-request context cap (positions >= cap are refused)
  uint32_t* error = nullptr;     // [max_seqs] sticky DeviceError bits (device_error.h)
  int max_seqs = 0;
};
// The position counter n of a sequence is authoritative on the host (it schedules the tokens) and
// reaches the kernels as StepBatch::row_npast.

// =====================================================================================================
// 5. One step: the batch descriptor (device arrays, refreshed by the host each step)
// =====================================================================================================
//
// A step processes B batch rows (one sequence each, distinct sequence slots) with T_b >= 1 new
// tokens each, Ttot = sum T_b token rows. A decode step has T_b = 1 for all rows. Graph buckets:
// decode graphs are captured per (B, max_kv_len) bucket, B in {1, 2, 4, 8, 16, ...} and max_kv_len a
// power of two (it sizes the attention grids); rows beyond the live ones are inactive
// (row_seq = -1, row_ntok = 0): kernels must not touch per-sequence state for them, and their outputs
// are undefined. The host checks npast + ntok <= cap before it enqueues a row.
struct StepBatch {
  // host values (fixed per captured graph; only capacities and modes)
  int rows = 0;            // B (bucket size)
  int tokens = 0;          // Ttot capacity used for grid sizing (decode: == rows)
  bool decode = true;      // every live row has exactly one new token (enables the direct KV write)
  int max_kv_len = 0;      // upper bound of npast + ntok over the rows (attention grid sizing)
  // device arrays
  const int32_t* row_seq = nullptr;    // [B] sequence slot, -1 = inactive row
  const int32_t* row_npast = nullptr;  // [B] n: tokens of the sequence processed before this step
  const int32_t* row_ntok = nullptr;   // [B] T_b (0 for inactive rows)
  const int32_t* row_tok0 = nullptr;   // [B + 1] first token row of batch row b; row_tok0[B] = live Ttot
  const int32_t* row_logit = nullptr;  // [B] token row whose logits are needed (the row's last), -1 = none
  const int32_t* tok_row = nullptr;    // [Ttot] batch row of each token row, -1 = unused token row
  const int32_t* tok_pos = nullptr;    // [Ttot] absolute position = row_npast[b] + index in the chunk
  const int32_t* input_ids = nullptr;  // [Ttot] token ids (decode: written by the previous step's sampler)
  const int32_t* image_row = nullptr;  // [Ttot] row into the image features for placeholder tokens, else -1;
                                       // nullptr = text only
};

// =====================================================================================================
// 6. Activation buffers (one set per engine, sized for the largest step; reused by every visit)
// =====================================================================================================
//
// All [Ttot][...] buffers are row-major with the row stride given. The roles are the only buffers that
// carry data between visits; everything else is per-visit scratch.
struct Workspace {
  void* ptr = nullptr;  // 256-byte aligned
  size_t bytes = 0;
};

// MoE dispatch, written by moe::route, read by gate_up / down / combine. Pair id = t * 8 + j for token
// row t and selection j. Selections are sorted by increasing expert id, so the combine's left-to-right
// sum over j is the model's "increasing expert index" order.
constexpr int kMoeDecodeTile = 16;    // tokens per (expert, tile) work item in decode
constexpr int kMoePrefillTile = 64;   // in prefill (WMMA)
constexpr int moe_max_tiles(int tokens, int tile) {
  const int pairs = tokens * kTopK;
  return (pairs < kExperts ? pairs : kExperts) + pairs / tile;  // >= sum_e ceil(count_e / tile)
}
struct MoeDispatch {
  int32_t* topk_expert = nullptr;   // [Ttot][8] ascending expert ids
  float* topk_weight = nullptr;     // [Ttot][8] routing weights (sum 8.0 per token)
  int32_t* expert_count = nullptr;  // [128]
  int32_t* expert_offset = nullptr; // [129] exclusive prefix sum of expert_count
  int32_t* sorted_pair = nullptr;   // [Ttot * 8] pair ids grouped by expert, ascending t inside a group
  int32_t* num_tiles = nullptr;     // [1]
  int32_t* tile_expert = nullptr;   // [max_tiles]
  int32_t* tile_begin = nullptr;    // [max_tiles] index into sorted_pair
  int32_t* tile_len = nullptr;      // [max_tiles] 1..tile_tokens
  int32_t* ticket = nullptr;        // [1] route's last-workgroup counter: zero when allocated, and every
                                    // route launch leaves it zero again (not in the shared ws, which other
                                    // launchers overwrite; a memset per visit would cost a launch)
  int tile_tokens = kMoeDecodeTile; // host
  int max_tiles = 0;                // host: moe_max_tiles(tokens, tile_tokens); grids are sized by it
};

struct StepBuffers {
  int capacity_tokens = 0;              // allocated Ttot
  int capacity_rows = 0;                // allocated B
  uint16_t* role[kNumRoles] = {};       // bf16 [Ttot][2304] per Role (role[kNone] = nullptr)
  uint16_t* u[3] = {};                  // bf16 [Ttot][2304] attention inputs Xq, Xk, Xv (normed)
  // gated-visit scratch (misc::attn_input / misc::mlp_input)
  float* depth = nullptr;               // f32 [3][Ttot][2304] depth-read outputs (a or a_q, a_k, a_v; MLP: r)
  float* msg = nullptr;                 // f32 [4][Ttot][2304] messages m_q, m_k, m_v, m_mlp
  float* gate_z = nullptr;              // f32 [Ttot][4][64] gate bottleneck z (after the bf16 matmul)
  float* gated = nullptr;               // f32 [3][Ttot][2304] gate outputs before the norm
  // attention
  uint16_t* proj = nullptr;             // bf16 [Ttot][kProjLd] (3.1 offsets)
  void* kv_new = nullptr;               // cache dtype [Ttot][2][8][128]: this step's K, V (prefill mode)
  uint16_t* attn_out = nullptr;         // bf16 [Ttot][3072] gated attention output (wo input)
  uint16_t* attn_conv_in = nullptr;     // bf16 [Ttot][2304] wo output before attn_sconv (prefill: the conv of
                                        // token t needs the wo outputs of t-1..t-3 of the same chunk)
  float* h = nullptr;                   // f32 [Ttot][2304] post-attention partial value h
  // MoE
  uint16_t* moe_x = nullptr;            // bf16 [Ttot][2304] RMSNorm_mlp(r), the router and expert input
  MoeDispatch dispatch;
  uint16_t* act = nullptr;              // bf16 [Ttot * 8][1152] SwiGLU output, rows in sorted_pair order
  uint16_t* expert_out = nullptr;       // bf16 [Ttot * 8][2304] expert outputs o, rows in pair order
  // head
  uint16_t* final_y = nullptr;          // bf16 [B][2304] normed final state of each row's logit token
  float* logits = nullptr;              // f32 [B][kLogitsLd] softcapped logits; columns >= kVocab undefined
  uint16_t* head_raw = nullptr;         // bf16 [B][kLogitsLd] LM head output before the softcap (misc::lm_head)
  Workspace ws;                         // shared scratch, >= max of the *_workspace_bytes() queries
  // Ticket / flag words for kernels whose workgroups hand work to each other (misc::attn_input and
  // misc::mlp_input on gated visits; free for other launchers). Zeroed once at allocation; every
  // kernel that uses it returns it to all-zero before it finishes. One launcher at a time per stream.
  uint32_t* sync = nullptr;             // [step_sync_words(capacity_tokens)]
};
constexpr size_t step_sync_words(int tokens) { return static_cast<size_t>(2) * tokens + 64; }

// =====================================================================================================
// 7. Kernel interface conventions and launcher prototypes
// =====================================================================================================
//
//  - A launcher is a host function `Status f(backend::Stream&, const Args&)`. It only enqueues work on
//    the stream: it never synchronizes, allocates, frees or copies, so it can be captured into a graph.
//    It may enqueue more than one kernel; its comment states the expected kernel count.
//  - It validates on the host what it can cheaply (null pointers, 256-byte alignment, shapes, enum
//    values, tokens <= capacity) and returns kInvalidArgument without enqueuing anything. A failed
//    launch returns kDeviceError (TS_LAUNCH). Data errors found on the device set SeqTable::error bits.
//  - Batch rows and positions come from StepBatch device arrays; host ints in the args are capacities
//    that size grids. Workgroups whose row/tile/position is beyond the live count exit at once.
//  - Temporary memory comes from StepBuffers::ws; launchers that need some export a
//    *_workspace_bytes() query. No launcher keeps state between calls.
//  - Determinism: a launcher gives bit-identical results for identical inputs (no float atomics in
//    reductions whose order matters).
//  - Visit-level launchers take a VisitCtx: the visit index selects the weights, slot and roles (2),
//    and each launcher documents what it reads and writes.

struct VisitCtx {
  int visit = 0;                       // 0..47
  const LayerWeights* layer = nullptr; // &ModelWeights::layers[visit_info(visit).layer]
  const float* msg_queries = nullptr;  // ModelWeights::msg_queries (gated visits)
  const StepBatch* batch = nullptr;
  StepBuffers* buf = nullptr;
  KvCacheView kv;
  ConvStateView conv;
  SeqTable seqs;
};

}  // namespace model

namespace kernels {

// ---- misc: embedding, depth reads + gates + norms, final norm, LM head, sequence reset --------------
namespace misc {

struct EmbedArgs {
  const model::ModelWeights* w = nullptr;
  const model::StepBatch* batch = nullptr;  // input_ids, image_row
  const uint16_t* image_features = nullptr; // bf16 [n][2304] projector output (image_row indexes it)
  uint16_t* out = nullptr;                  // role kE: bf16 [Ttot][2304]
  model::SeqTable seqs;                     // kErrBadToken
};
// E = bf16(embed_norm * rms(embed[id])); image placeholder rows take image_features[image_row] as is
// (no embed_norm). 1 kernel.
Status embed(backend::Stream& stream, const EmbedArgs& args);

// Attention side of a visit : depth read over [blocks..., x_in] (1 or 3 queries;
// layer 0: a = E), on gated visits the q/k/v message reads over [msg_a, msg_c] and Gate_attn/k/v, then
// the q/k/v norms; writes u[0..2] (bf16). Non-gated local visits write u[0] only (Xq = Xk = Xv), and
// attn::project then reads u[0] for all three. Gated visits use depth/msg/gate_z/gated scratch.
// Kernels: 1. Gated visits run one kernel whose workgroups take dynamic tickets from buf->sync: the
// first Ttot are per-token readers (depth + message reads, gate inputs), the next ones the gate down
// projection (they wait on the readers' flags), the last ones the gate apply (they wait on the down
// counters) and the norm (last workgroup of a token tile). A workgroup only waits on workgroups that
// took earlier tickets, so it cannot deadlock. Uses buf->ws (attn_input_workspace_bytes, kernels/misc).
Status attn_input(backend::Stream& stream, const model::VisitCtx& ctx);

// MLP side of a GATED visit only : r = depth read over [blocks..., h], m_mlp,
// Gate_mlp, mlp_norm -> buf->moe_x. Non-gated visits do this inside moe::route (misc::mlp_read is the
// unfused form). Kernels: 1 (the ticket scheme of attn_input). m_mlp comes from buf->msg[3], written by
// this visit's attn_input.
Status mlp_input(backend::Stream& stream, const model::VisitCtx& ctx);

struct FinalArgs {
  const model::ModelWeights* w = nullptr;
  const model::StepBatch* batch = nullptr;  // row_logit selects the token row of each batch row
  const model::StepBuffers* buf = nullptr;  // roles kE, kXpre, kA0, kC0, kStream
  uint16_t* out = nullptr;                  // bf16 [B][2304] = buf->final_y
};
// y = bf16(final_norm * rms(DepthRead(output_query, kFinalSources))) for each live batch row. 1 kernel.
Status final_output(backend::Stream& stream, const FinalArgs& args);

struct HeadArgs {
  const model::ModelWeights* w = nullptr;
  const uint16_t* y = nullptr;  // bf16 [rows][2304]
  int rows = 0;                 // B (host); the dense launcher splits above 16 columns
  uint16_t* raw = nullptr;      // bf16 [rows][kLogitsLd] scratch: the head output before the softcap
  float* logits = nullptr;      // f32 [rows][kLogitsLd]
};
// logits = 30 * tanh(f32(bf16(y . W^T)) / 30) over the 200058 head rows (Q8G GEMV: the head
// output is rounded to bf16 before the softcap). Kernels: 1 dense GEMV per 16 rows (bf16 out to raw),
// then 1 softcap kernel. (The dense epilogue applies its softcap before the output rounding, so the
// bf16 rounding point needs the second kernel until dense has a "round, then softcap" epilogue.)
Status lm_head(backend::Stream& stream, const HeadArgs& args);

// Zero the conv histories and the error word of sequence slot `seq` (admission; not graph-captured).
Status reset_sequence(backend::Stream& stream, const model::ConvStateView& conv, const model::SeqTable& seqs, int seq);

}  // namespace misc

// ---- attn: projections, attention core (with q/k/v post-processing and the KV write), output --------
namespace attn {

// proj[t] = [wq_side u_q | wk_side u_k | wv_side u_v] at the 3.1 offsets (Q8G, bf16 out). One launch for
// the three matrices (decode GEMV, prefill WMMA GEMM). Reads buf->u (only u[0] on visits that are neither
// global nor gated), writes buf->proj. 1 kernel. (proj holds the whole chunk, so the k/v convs of
// attn::attention see every earlier chunk token.)
Status project(backend::Stream& stream, const model::VisitCtx& ctx);

// Everything from proj to attn_out for one visit:
//  - q: per-head scaled L2 clip (q_clip_scale, 22.627), bf16, global: * tau(p), bf16 (in place at kProjQ);
//  - relative states: scaled clip (8.0), bf16, global: * tau(p), bf16 (in place at kProjRel);
//  - k, v: conv over [history frames, chunk] (local static taps / global static + dynamic taps,
//    / sqrt(5) or / 3), bf16; keys plain L2 clip, values unweighted RMS; conv frames updated;
//  - KV write: decode mode writes the new K/V straight into the slot (local ring index p % 1024
//    overwrites p - 1024, which no query of the step can see); prefill mode writes them to buf->kv_new
//    (in the cache dtype), attends over [cache positions < n, kv_new], and commits kv_new to the cache
//    afterwards (a local slot keeps the chunk's last min(T, 1024) positions);
//  - scores: bf16(q.k), * kAttnScale -> bf16, + bias bf16(sum_i s[h,i] * rel_table[delta][i]) for
//    0 <= delta < 1024 else 0, causal, local window 0 <= delta <= 1023; sink column (unscaled), fp32
//    softmax over S + 1, drop the sink, weights bf16, o = sum w v (bf16);
//  - o_gated = bf16(f32(o) * sigmoid(f32(gate))) -> buf->attn_out.
// Kernels: decode 1 (+1 split-K combine when max_kv_len is long); prefill 3 (post, attention, commit).
Status attention(backend::Stream& stream, const model::VisitCtx& ctx);
size_t attention_workspace_bytes(int rows, int tokens, int max_kv_len);

// o = bf16(attn_out . wo^T); c = f32(bf16((sum_lag taps * z + o) / sqrt(5))) with z = o and the attn
// conv frames (updated); h = boundary ? c : f32(x_in) + c -> buf->h. Decode: 1 kernel (Q8G GEMV with the
// conv + residual epilogue). Prefill: 2 kernels (GEMM -> buf->attn_conv_in, then conv + residual, one
// thread per channel walking the chunk).
Status out_proj(backend::Stream& stream, const model::VisitCtx& ctx);

}  // namespace attn

// ---- moe: router, experts, combine ------------------------------------------------------------------
namespace moe {

// Non-gated visits: first X = bf16(mlp_norm * rms(DepthRead(mlp_query, [blocks..., h]))) -> buf->moe_x
// (gated visits: misc::mlp_input already wrote it). Then logit = f32(X) . f32(router) (fp32), s =
// sigmoid, top-8 of s + bias (exact ties: lower expert id), g = 8 * s / (sum s + 1e-20), and the
// MoeDispatch (counts, offsets, sorted pairs, tiles). 1 kernel (the last workgroup, by ticket, does the
// selection and the dispatch).
Status route(backend::Stream& stream, const model::VisitCtx& ctx);

// For every dispatch tile: gate/up = bf16(x . W13 rows) (stored order: gate i = row 2i, up i = row 2i+1),
// act = bf16(4 tanh(gate/4) * sigmoid(gate) * 25 tanh(up/25)) -> buf->act (sorted order). 1 kernel.
Status gate_up(backend::Stream& stream, const model::VisitCtx& ctx);

// For every dispatch tile: o = bf16(act . W2^T) -> buf->expert_out at the pair's row. 1 kernel.
Status down(backend::Stream& stream, const model::VisitCtx& ctx);

// y = bf16(sum_{j=0..7} g_j * f32(o_j)) (fp32, left to right = ascending expert id); d = bf16((sum_lag
// mlp taps * z + y) / sqrt(5)) with z = y and the mlp conv frames (updated); x_out = bf16(h + f32(d))
// -> role x_out. 1 kernel (expert_out holds the whole chunk, so prefill needs no extra pass). (May later
// be fused into the next visit's misc::attn_input.)
Status combine(backend::Stream& stream, const model::VisitCtx& ctx);

}  // namespace moe

// ---- sampling: on-device token selection --------------------------------------------------------------
namespace sampling {

constexpr int kMaxTopLogprobs = 20;
constexpr int kMaxLogitBias = 300;
constexpr int kMaskWords = model::kLogitsLd / 32;  // 6252 allow-mask words per row

enum SampleFlags : uint32_t {
  kSampleLogprobs = 1u << 0,  // fill out_logprob / top_*
  kSampleUseMask = 1u << 1,   // apply allow_mask (constrained decoding)
  kSampleBanThinking = 1u << 2,  // never sample model::kThinkingTokenId (reasoning hard off, see sampling.h)
};

// One per batch row, in device memory (written by the host when a request starts or its params change).
struct alignas(16) SampleParams {
  float temperature;          // 0 = greedy (argmax; ties -> lower id)
  float top_p;                // 1 = off
  float min_p;                // 0 = off
  float presence_penalty;     // OpenAI semantics over generated tokens (history counts)
  float frequency_penalty;
  float repetition_penalty;   // 1 = off; over prompt + generated tokens (seen bits)
  int32_t top_k;              // 0 = off
  int32_t n_bias;             // logit_bias entries used
  uint64_t seed;
  uint32_t flags;             // SampleFlags
  int32_t top_logprobs;       // 0..20
};
static_assert(sizeof(SampleParams) == 48 && alignof(SampleParams) == 16, "SampleParams is shared with device code");

struct SampleArgs {
  const float* logits = nullptr;        // f32 [rows][kLogitsLd]; columns >= kVocab are ignored
  int rows = 0;                         // B (host)
  const model::StepBatch* batch = nullptr;  // row_seq (history, rng), inactive rows skipped
  const SampleParams* params = nullptr; // [rows]
  uint16_t* counts = nullptr;           // [max_seqs][kLogitsLd] generated-token counts (saturating), updated
  uint32_t* seen = nullptr;             // [max_seqs][kMaskWords] prompt-or-generated bits, updated
  uint64_t* rng_step = nullptr;         // [max_seqs] counter-based RNG position, +1 per sampled token
  const int32_t* bias_ids = nullptr;    // [rows][kMaxLogitBias]
  const float* bias_values = nullptr;   // [rows][kMaxLogitBias]
  const uint32_t* allow_mask = nullptr; // [rows][kMaskWords] or nullptr
  int32_t* out_token = nullptr;         // [rows] sampled ids (the host copies these back asynchronously)
  int32_t* next_ids = nullptr;          // [rows] next decode step's StepBatch::input_ids (may alias)
  float* out_logprob = nullptr;         // [rows] log-softmax of the softcapped logits (temperature 1, no
                                        // penalties or bias) at the sampled id
  int32_t* top_ids = nullptr;           // [rows][20]
  float* top_logprobs = nullptr;        // [rows][20]
  model::SeqTable seqs;                 // kErrNonFinite
  model::Workspace ws;                  // >= sample_workspace_bytes(rows)
};
// Penalties, bias, mask, temperature, top-k / top-p / min-p, draw; updates counts / seen / rng_step.
// Kernels: 1-2.
Status sample(backend::Stream& stream, const SampleArgs& args);
size_t sample_workspace_bytes(int rows);

// Marks a request's prompt ids in `seen` (and clears its counts) at admission. Not graph-captured.
Status seed_history(backend::Stream& stream, const int32_t* prompt_ids, int n, int seq, uint16_t* counts,
                    uint32_t* seen);

}  // namespace sampling
}  // namespace kernels
}  // namespace ts
