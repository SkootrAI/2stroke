// The rule of the 2 % gate: a run-time build must be within 2 % of the build with constants, on both sides (one that is much
// faster says that the other is no baseline). The first reading decides. Only a reading whose own spread is above 1 %, in either
// build, is taken again, twice: then the median of the three decides.
#pragma once

#include <algorithm>
#include <vector>

namespace ts {
namespace blocks_test {

struct GateReading {
  double ratio = 1;     // run-time over constants
  double spread_a = 0;  // percent, of the run-time build's readings
  double spread_b = 0;  // of the other's
};
enum class GateVerdict { kOk, kSlower, kNoBaseline };

inline bool gate_inside(double ratio) { return ratio >= 0.98 && ratio <= 1.02; }
inline bool gate_repeats(const GateReading& first) {
  return !gate_inside(first.ratio) && std::max(first.spread_a, first.spread_b) > 1.0;
}
// What decides, of the first reading and, when gate_repeats() asked for them, two more.
inline double gate_ratio(std::vector<double> ratios) {
  if (ratios.size() < 3) return ratios.front();
  std::sort(ratios.begin(), ratios.end());
  return ratios[ratios.size() / 2];
}
inline GateVerdict gate_verdict(double ratio) {
  if (gate_inside(ratio)) return GateVerdict::kOk;
  return ratio < 0.98 ? GateVerdict::kNoBaseline : GateVerdict::kSlower;  // not a number: kSlower
}
inline const char* gate_name(GateVerdict v) {
  return v == GateVerdict::kOk ? "ok" : v == GateVerdict::kSlower ? "MISS" : "MISS (the build with constants is slower: no baseline)";
}

}  // namespace blocks_test
}  // namespace ts
