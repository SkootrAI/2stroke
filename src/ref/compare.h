// Comparison metrics for parity checks: per-row top-1 agreement,
// KL(ref || ours) over the full softmax in float64, and max |logit difference|; plus tensor
// difference stats in bf16 ulps.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ts {
namespace ref {

struct LogitStats {
  int64_t rows = 0;
  int64_t top1_agree = 0;
  double median_kl = 0, max_kl = 0, mean_kl = 0;
  double max_abs = 0;
  std::vector<double> kl;       // per row
  std::vector<double> maxabs;   // per row
  std::vector<int64_t> argmax_ref, argmax_ours;
  double top1_rate() const { return rows ? static_cast<double>(top1_agree) / rows : 0.0; }
};

// ref and ours: [rows, vocab] row-major.
LogitStats compare_logits(const float* ref, const float* ours, int64_t rows, int64_t vocab);

struct TensorStats {
  int64_t n = 0;
  int64_t exact = 0;      // bit-identical elements
  double max_abs = 0;
  double max_ulps = 0;    // in bf16 ulps of the reference value
  int64_t worst_index = -1;
  double rel_rms = 0;     // ||a - b|| / ||a||
};
TensorStats compare_tensor(const float* ref, const float* ours, int64_t n);

std::string format_logit_stats(const std::string& name, const LogitStats& s);
std::string format_tensor_stats(const TensorStats& s);

}  // namespace ref
}  // namespace ts
