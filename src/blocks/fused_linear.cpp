// Capability-driven fused linear & megakernel dispatcher across precisions (BF16, FP8, Q8_0, NVFP4, Octane).
#include "blocks/fused_linear.h"

#include <cstring>

#include "blocks/decode_copies.h"
#include "blocks/qwen4_ops.h"

namespace ts {
namespace blocks {

bool can_fuse(FusionOp op, const MatrixDesc& m, const char* arch) {
  (void)arch;
  if (!matrix_supports_fusion(m, op)) return false;

  switch (m.format) {
    case MatrixFormat::kBF16:
      // Supported across HIP, CUDA, and Metal: kGemv, kSwiglu, kHcSiluUpMix, kRmsnormLinear.
      return true;

    case MatrixFormat::kFP8:
#if defined(TWOSTROKE_HAVE_HIP)
      if (op == FusionOp::kHcUpMixPrefill && arch != nullptr && std::strncmp(arch, "gfx12", 5) != 0) {
        return false;
      }
      return true;
#elif defined(TWOSTROKE_HAVE_CUDA)
      return op != FusionOp::kHcUpMixPrefill;
#elif defined(TWOSTROKE_HAVE_METAL)
      switch (op) {
        case FusionOp::kGemv:
        case FusionOp::kSwiglu:
        case FusionOp::kSharedGateRouter:
        case FusionOp::kBf16PairedGemv:
        case FusionOp::kHcSiluUpMix:
        case FusionOp::kRmsnormLinear:
          return true;
        default:
          return false;
      }
#else
      return false;
#endif

    case MatrixFormat::kQ8_0:
      if (m.scales != nullptr) {
#if defined(TWOSTROKE_HAVE_HIP)
        if (op == FusionOp::kHcUpMixPrefill && arch != nullptr && std::strncmp(arch, "gfx12", 5) != 0) {
          return false;
        }
        switch (op) {
          case FusionOp::kGemv:
          case FusionOp::kSwiglu:
          case FusionOp::kHcPackedMix:
          case FusionOp::kOutHcInjectRmsnorm:
          case FusionOp::kOutHcInjectMix:
          case FusionOp::kSharedGateRouterDown:
          case FusionOp::kSharedGateRouter:
          case FusionOp::kRouterDown:
          case FusionOp::kGdnProj:
          case FusionOp::kBf16PairedGemv:
          case FusionOp::kHcSiluUpMix:
          case FusionOp::kHcUpMixPrefill:
          case FusionOp::kB4CooperativeVerify:
            return true;
          default:
            return false;
        }
#elif defined(TWOSTROKE_HAVE_CUDA)
        switch (op) {
          case FusionOp::kGemv:
          case FusionOp::kSwiglu:
          case FusionOp::kHcSiluUpMix:
          case FusionOp::kGdnProj:
          case FusionOp::kSharedGateRouter:
          case FusionOp::kRouterDown:
          case FusionOp::kBf16PairedGemv:
            return true;
          default:
            return false;
        }
#elif defined(TWOSTROKE_HAVE_METAL)
        switch (op) {
          case FusionOp::kGemv:
          case FusionOp::kSwiglu:
          case FusionOp::kHcSiluUpMix:
          case FusionOp::kSharedGateRouter:
          case FusionOp::kBf16PairedGemv:
            return true;
          default:
            return false;
        }
#else
        return op == FusionOp::kGemv || op == FusionOp::kSwiglu;
#endif
      }
      // Interleaved kQ8_0 (scales == nullptr): matrix_supports_fusion already limits to kGemv/kSwiglu.
      return true;

    case MatrixFormat::kNVFP4:
    case MatrixFormat::kOctane:
      // matrix_supports_fusion already limits to kGemv/kSwiglu.
      return true;
  }
  return false;
}

bool can_fuse_pair(FusionOp op, const MatrixDesc& a, const MatrixDesc& b, const char* arch) {
  return a.format == b.format && can_fuse(op, a, arch) && can_fuse(op, b, arch);
}

Status fused_hc_packed_mix(backend::Stream& s, const Fp8Args& down, const MatrixDesc& up, uint16_t* out,
                           int ld_out, bool& launched, const void* prefetched) {
  launched = false;
  if (!can_fuse_pair(FusionOp::kHcPackedMix, down.w, up, device_arch(s))) {
    return Status::ok();
  }
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
  return try_fp8_hc_packed_mix(s, down, up, out, ld_out, launched, prefetched);
#else
  (void)out;
  (void)ld_out;
  (void)prefetched;
  return Status::ok();
#endif
}

Status fused_out_hc_inject_rmsnorm(backend::Stream& s, const Fp8Args& out, uint16_t* hyper,
                                   const uint16_t* inject_logits, const uint16_t* next_gain,
                                   uint16_t* hc_norm_out, float eps, float gain_bias, bool& launched,
                                   int ld_inj) {
  launched = false;
  if (!can_fuse(FusionOp::kOutHcInjectRmsnorm, out.w, device_arch(s))) {
    return Status::ok();
  }
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
  return fp8_gemv_hc_inject_rmsnorm(s, out, hyper, inject_logits, next_gain, hc_norm_out, eps, gain_bias,
                                    launched, ld_inj);
#else
  (void)hyper;
  (void)inject_logits;
  (void)next_gain;
  (void)hc_norm_out;
  (void)eps;
  (void)gain_bias;
  (void)ld_inj;
  return Status::ok();
#endif
}

Status fused_out_hc_inject_mix(backend::Stream& s, const Fp8Args& out, uint16_t* hyper,
                               const uint16_t* inject_logits, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, float eps, float gain_bias,
                               const Fp8Args& mlp_down, const MatrixDesc& mlp_up,
                               uint16_t* mixed_out, int ld_mixed, bool& launched) {
  launched = false;
  const char* arch = device_arch(s);
  if (!can_fuse_pair(FusionOp::kOutHcInjectMix, out.w, mlp_down.w, arch) ||
      !can_fuse_pair(FusionOp::kOutHcInjectMix, out.w, mlp_up, arch)) {
    return Status::ok();
  }
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
  return fp8_gemv_hc_inject_mix(s, out, hyper, inject_logits, next_gain, hc_norm_out, eps, gain_bias,
                                mlp_down, mlp_up, mixed_out, ld_mixed, launched);
#else
  (void)hyper;
  (void)inject_logits;
  (void)next_gain;
  (void)hc_norm_out;
  (void)eps;
  (void)gain_bias;
  (void)mixed_out;
  (void)ld_mixed;
  return Status::ok();
#endif
}

Status fused_shared_gate_router_down(backend::Stream& s, const Fp8Args& glu, const uint16_t* router_sgate,
                                     uint16_t* router_logits, int ld_router, const Fp8Args& down,
                                     int32_t* topk_ids, float* topk_weights, bool norm_topk_prob,
                                     bool& launched) {
  launched = false;
  const char* arch = device_arch(s);
  if ((glu.glu && !can_fuse_pair(FusionOp::kSharedGateRouterDown, glu.w, glu.w_up, arch)) ||
      !can_fuse_pair(FusionOp::kSharedGateRouterDown, glu.w, down.w, arch)) {
    return Status::ok();
  }
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
  return fp8_shared_gate_router_down(s, glu, router_sgate, router_logits, ld_router, down, topk_ids,
                                     topk_weights, norm_topk_prob, launched);
#else
  (void)router_sgate;
  (void)router_logits;
  (void)ld_router;
  (void)topk_ids;
  (void)topk_weights;
  (void)norm_topk_prob;
  return Status::ok();
#endif
}

Status fused_gdn_proj(backend::Stream& s, const Fp8Args& qkvz, const MatrixDesc& ab, uint16_t* y_ab,
                      int ld_ab, bool& launched) {
  launched = false;
  if (!can_fuse(FusionOp::kGdnProj, qkvz.w, device_arch(s))) {
    return Status::ok();
  }
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
  return try_fp8_gdn_proj(s, qkvz, ab, y_ab, ld_ab, launched);
#else
  (void)ab;
  (void)y_ab;
  (void)ld_ab;
  return Status::ok();
#endif
}

Status fused_bf16_paired_gemv(backend::Stream& s, const Fp8Args& a, const MatrixDesc& bf16, uint16_t* y_bf16,
                              int ld_bf16, bool& launched) {
  launched = false;
  if (bf16.format != MatrixFormat::kBF16 || !can_fuse(FusionOp::kBf16PairedGemv, a.w, device_arch(s))) {
    return Status::ok();
  }
#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA) || defined(TWOSTROKE_HAVE_METAL)
  return try_fp8_bf16_paired_gemv(s, a, bf16, y_bf16, ld_bf16, launched);
#else
  (void)y_bf16;
  (void)ld_bf16;
  return Status::ok();
#endif
}

Status fused_hc_silu_up_mix(backend::Stream& s, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                            const MatrixDesc& up_w, uint16_t* out, int ld_out, int tokens, int hc_count,
                            int width, int hc_lowrank, bool& launched) {
  launched = false;
  if (!can_fuse(FusionOp::kHcSiluUpMix, up_w, device_arch(s))) {
    return Status::ok();
  }
  Status st;
  if (up_w.format == MatrixFormat::kBF16) {
    st = qwen4_hc_silu_up_mix(s, h_norm, hc_down, ld_down, static_cast<const uint16_t*>(up_w.data), out,
                              ld_out, tokens, hc_count, width, hc_lowrank);
  } else {
    st = qwen4_hc_silu_up_mix_fp8(s, h_norm, hc_down, ld_down, up_w, out, ld_out, tokens, hc_count, width,
                                  hc_lowrank);
  }
  if (st.ok()) launched = true;
  return st;
}

Status fused_hc_up_mix_prefill(backend::Stream& s, const MatrixDesc& up, const uint16_t* hc_down, int ld_down,
                               const uint16_t* norm, uint16_t* out, int ld_out, int tokens, bool& launched,
                               const uint8_t* x_fp8, const float* x_sc,
                               const uint8_t* h_norm_fp8, const float* h_norm_sc) {
  launched = false;
  if (!can_fuse(FusionOp::kHcUpMixPrefill, up, device_arch(s))) {
    return Status::ok();
  }
#if defined(TWOSTROKE_HAVE_HIP)
  Status st = fp8_hc_up_mix_gfx12(s, up, hc_down, ld_down, norm, out, ld_out, tokens, x_fp8, x_sc,
                                  h_norm_fp8, h_norm_sc);
  if (st.ok()) launched = true;
  return st;
#else
  (void)hc_down;
  (void)ld_down;
  (void)norm;
  (void)out;
  (void)ld_out;
  (void)tokens;
  (void)x_fp8;
  (void)x_sc;
  (void)h_norm_fp8;
  (void)h_norm_sc;
  return Status::ok();
#endif
}

}  // namespace blocks
}  // namespace ts
