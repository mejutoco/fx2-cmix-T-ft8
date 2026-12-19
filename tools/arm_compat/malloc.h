#pragma once
// macOS declares malloc/free/aligned_alloc in stdlib.h.
#include <stdlib.h>
// glibc's optional heap-trimming hint has no macOS equivalent. This does not
// participate in predictions or allocation success/failure decisions.
static inline int malloc_trim(size_t) { return 0; }
