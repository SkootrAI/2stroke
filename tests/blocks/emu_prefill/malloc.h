// For hosts without it: the record process asks the heap to keep freed memory mapped.
#pragma once
#if defined(__APPLE__)
#define M_MMAP_THRESHOLD 0
#define M_TRIM_THRESHOLD 0
inline int mallopt(int, int) { return 1; }
#else
#include_next <malloc.h>
#endif
