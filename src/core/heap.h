// The process heap of a program that uses a GPU.
#pragma once

namespace ts {

// Freed memory stays mapped: no mmap per large block, no trimming, one arena. Giving pages back to the system while the
// driver has them registered makes it stop and restart the GPU's queues, and the R9700 was seen to hang there.
// Called before the first GPU call; later calls do nothing. Returns false when it is off (TWOSTROKE_HEAP_KEEP=0, to
// compare) or the C library has no such settings.
bool keep_heap_mapped();

}  // namespace ts
