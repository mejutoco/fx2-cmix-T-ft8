#pragma once
// Compile-check shim for the optional glibc heap-trimming hint on macOS.
#include <stdlib.h>
static inline int malloc_trim(size_t) { return 0; }
