#include <cmath>

#include "core/test.h"
#include "speed_gate.h"

namespace {

using namespace ts::blocks_test;

TEST(speed_gate_bounds) {
  for (double r : {0.98, 0.999, 1.0, 1.02}) CHECK(gate_verdict(r) == GateVerdict::kOk);
  for (double r : {1.0201, 1.0207, 2.0}) CHECK(gate_verdict(r) == GateVerdict::kSlower);
  for (double r : {0.9799, 0.9561, 0.5}) CHECK(gate_verdict(r) == GateVerdict::kNoBaseline);
  CHECK(gate_verdict(std::nan("")) != GateVerdict::kOk);
}

TEST(speed_gate_repeats_only_noisy_readings) {
  CHECK(!gate_repeats({0.9561, 0.1, 0.0}));  // quiet and outside: the first reading decides
  CHECK(!gate_repeats({1.0207, 1.0, 1.0}));  // not above 1 %
  CHECK(gate_repeats({1.0207, 1.01, 0.1}));
  CHECK(gate_repeats({0.975, 0.1, 7.6}));
  CHECK(!gate_repeats({1.0, 9.0, 9.0}));  // inside: nothing to repeat
  CHECK(!gate_repeats({1.019, 5.0, 0.0}));
}

TEST(speed_gate_decides) {
  CHECK_EQ(gate_ratio({1.05}), 1.05);
  CHECK_EQ(gate_ratio({1.05, 1.0, 1.01}), 1.01);
  CHECK_EQ(gate_ratio({0.9, 1.05, 1.06}), 1.05);
  CHECK(gate_verdict(gate_ratio({1.05, 1.0, 1.01})) == GateVerdict::kOk);
  CHECK(gate_verdict(gate_ratio({1.05, 1.03, 1.0})) == GateVerdict::kSlower);
}

}  // namespace
