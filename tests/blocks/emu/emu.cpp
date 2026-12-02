// Fibers of the host device layer (device_compat.h).
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "backend/device_compat.h"

// A context switch that saves what the calling convention says: callee-saved registers and the stack pointer.
extern "C" void ts_emu_switch(void** save_sp, void* load_sp);
#if defined(__APPLE__)
#define TS_SYM(x) "_" #x
#else
#define TS_SYM(x) #x
#endif
#if defined(__aarch64__)
__asm__(
    ".text\n.p2align 2\n.globl " TS_SYM(ts_emu_switch) "\n" TS_SYM(ts_emu_switch) ":\n"
    "sub sp, sp, #160\n"
    "stp x19, x20, [sp, #0]\nstp x21, x22, [sp, #16]\nstp x23, x24, [sp, #32]\nstp x25, x26, [sp, #48]\n"
    "stp x27, x28, [sp, #64]\nstp x29, x30, [sp, #80]\nstp d8, d9, [sp, #96]\nstp d10, d11, [sp, #112]\n"
    "stp d12, d13, [sp, #128]\nstp d14, d15, [sp, #144]\n"
    "mov x9, sp\nstr x9, [x0]\nmov sp, x1\n"
    "ldp x19, x20, [sp, #0]\nldp x21, x22, [sp, #16]\nldp x23, x24, [sp, #32]\nldp x25, x26, [sp, #48]\n"
    "ldp x27, x28, [sp, #64]\nldp x29, x30, [sp, #80]\nldp d8, d9, [sp, #96]\nldp d10, d11, [sp, #112]\n"
    "ldp d12, d13, [sp, #128]\nldp d14, d15, [sp, #144]\n"
    "add sp, sp, #160\nret\n");
constexpr size_t kFrame = 160, kReturnAt = 88;
#elif defined(__x86_64__)
__asm__(
    ".text\n.globl " TS_SYM(ts_emu_switch) "\n" TS_SYM(ts_emu_switch) ":\n"
    "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
    "movq %rsp, (%rdi)\nmovq %rsi, %rsp\n"
    "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");
constexpr size_t kFrame = 64, kReturnAt = 48;  // six registers, the return address, and 8 bytes for the alignment
#else
#error "emu: no context switch for this processor"
#endif

namespace ts {
namespace emu {

State g;

namespace {

constexpr size_t kStack = size_t{256} << 10;
constexpr unsigned kLanes = 32;

struct Warp {
  std::vector<uint8_t> buf[2];  // two generations: a lane may be one exchange ahead of a reader
  unsigned arrived = 0;
  unsigned gen = 0;
};

struct Fiber {
  void* sp = nullptr;
  std::vector<uint8_t> stack = std::vector<uint8_t>(kStack);
  bool done = false;
};

std::vector<Fiber> fibers;
std::vector<Warp> warps;
void* home = nullptr;
const std::function<void()>* body = nullptr;
unsigned live = 0, waiting = 0, barrier_gen = 0;

void yield() {
  const unsigned me = g.tid;
  ts_emu_switch(&fibers[me].sp, home);
  g.tid = me;
}

extern "C" void ts_emu_entry() {
  const unsigned me = g.tid;
  (*body)();
  fibers[me].done = true;
  --live;
  // A thread that ends lets the others pass the barrier they wait at.
  if (live > 0 && waiting == live) {
    waiting = 0;
    ++barrier_gen;
  }
  ts_emu_switch(&fibers[me].sp, home);
}

}  // namespace

void barrier() {
  const unsigned gen = barrier_gen;
  if (++waiting == live) {
    waiting = 0;
    ++barrier_gen;
    return;
  }
  while (barrier_gen == gen) yield();
}

const void* exchange(const void* mine, size_t n) {
  Warp& w = warps[g.tid / kLanes];
  const unsigned gen = w.gen;
  std::vector<uint8_t>& b = w.buf[gen & 1];
  if (b.size() < n * kLanes + 64) b.resize(n * kLanes + 64);
  uint8_t* base = b.data() + (64 - reinterpret_cast<uintptr_t>(b.data()) % 64) % 64;
  std::memcpy(base + (g.tid % kLanes) * n, mine, n);
  if (++w.arrived == kLanes) {
    w.arrived = 0;
    ++w.gen;
  } else {
    while (w.gen == gen) yield();
  }
  return base;
}

void run(dim3 grid, dim3 block, const std::function<void()>& fn) {
  g.threads = block.x;
  g.grid = grid;
  if (fibers.size() < block.x) fibers.resize(block.x);
  warps.assign((block.x + kLanes - 1) / kLanes, Warp());
  body = &fn;
  for (unsigned bz = 0; bz < grid.z; ++bz)
  for (unsigned by = 0; by < grid.y; ++by)
    for (unsigned bx = 0; bx < grid.x; ++bx) {
      g.block = dim3(bx, by, bz);
      live = block.x;
      waiting = 0;
      for (Warp& w : warps) w.arrived = 0;
      for (unsigned t = 0; t < block.x; ++t) {
        Fiber& f = fibers[t];
        f.done = false;
        const uintptr_t top = (reinterpret_cast<uintptr_t>(f.stack.data()) + kStack) / 64 * 64;
        uint8_t* frame = reinterpret_cast<uint8_t*>(top - kFrame);
        std::memset(frame, 0, kFrame);
        void (*start)() = &ts_emu_entry;
        std::memcpy(frame + kReturnAt, &start, sizeof start);
        f.sp = frame;
      }
      unsigned left = block.x;
      for (unsigned rounds = 0; left > 0; ++rounds) {
        left = 0;
        for (unsigned t = 0; t < block.x; ++t) {
          if (fibers[t].done) continue;
          g.tid = t;
          ts_emu_switch(&home, fibers[t].sp);
          left += !fibers[t].done;
        }
        if (rounds > 10000000u) {
          std::fprintf(stderr, "emu: a block does not finish (a missing barrier or shuffle)\n");
          std::abort();
        }
      }
    }
}

}  // namespace emu
}  // namespace ts
