// Apple Metal backend and pure-C++ MSL kernel dispatch interface.
// No Objective-C types appear in this header, so kernel launchers can be plain C++ files.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "backend/backend.h"

namespace ts {
namespace backend {
namespace metal {

Result<std::unique_ptr<Backend>> create_metal_backend();

struct BufferArg {
  int index = 0;
  const void* ptr = nullptr;  // device pointer (may be offset inside an allocated Buffer; null -> skipped)
};

struct BytesArg {
  int index = 0;
  const void* data = nullptr;
  size_t size = 0;
};

struct Dispatch {
  const char* library_name = nullptr;  // cache key for compiled MTLLibrary
  const char* msl_source = nullptr;    // MSL source text (compiled once per device)
  const char* kernel_name = nullptr;   // MSL kernel function name
  uint32_t grid[3] = {1, 1, 1};        // threadgroups per grid
  uint32_t tg[3] = {1, 1, 1};          // threads per threadgroup
  uint32_t smem_bytes = 0;             // optional threadgroup memory at index 0
  const BufferArg* bufs = nullptr;
  int num_bufs = 0;
  const BytesArg* bytes = nullptr;
  int num_bytes = 0;
};

// Compiles (once, cached) and dispatches (or records into an active graph capture) an MSL compute kernel.
Status dispatch(Stream& stream, const Dispatch& d);

// Returns a persistent per-device scratch buffer of at least `bytes` for `tag` (nullptr if allocation fails
// or if growth is requested during graph capture). Freed automatically when the MetalDevice is destroyed.
void* scratch_buffer(Stream& stream, const char* tag, size_t bytes);

// Releases a persistent per-device scratch buffer for `tag` (no-op if not present or during graph capture).
// Caller must synchronize the stream first if the buffer may still be in flight on the GPU.
void release_scratch(Stream& stream, const char* tag);

}  // namespace metal
}  // namespace backend
}  // namespace ts
