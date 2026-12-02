// The device of the GPU processes of the block tests and benches, with the operation trace of tools/2stroke-digest: a second
// thread writes the open operation, the last kernel and the last 64 operations to a file every 2 s, so a stall names
// what it waits for. File: $TWOSTROKE_BLOCKS_TRACE (default blocks_trace.txt, and .stalls next to it).
#pragma once

#include <cstdlib>
#include <memory>
#include <vector>

#include "backend/backend.h"
#include "ops.h"

namespace ts {
namespace blocks_test {

// Destroy after every stream, event and buffer of it.
struct TracedDevice {
  std::unique_ptr<backend::Device> real;
  std::vector<digest::Alloc> allocs;
  std::unique_ptr<digest::OpTrace> trace;
  std::unique_ptr<digest::ForwardingDevice> dev;

  explicit TracedDevice(std::unique_ptr<backend::Device> d) : real(std::move(d)) {
    digest::OpTrace::Options o;
    const char* p = std::getenv("TWOSTROKE_BLOCKS_TRACE");
    o.path = p && *p ? p : "blocks_trace.txt";
    o.echo = false;
    trace = std::make_unique<digest::OpTrace>(o);
    dev = std::make_unique<digest::ForwardingDevice>(*real, &allocs, trace.get());
  }
};

}  // namespace blocks_test
}  // namespace ts
