/* Cache-line aligned allocation. 64 bytes covers a cache line and an AVX-512
 * register, so aligned SIMD loads are always legal on buffers from here. */
#ifndef PL_ALLOC_H
#define PL_ALLOC_H
#include <stdio.h>
#include <stdlib.h>

#define PL_ALIGN 64

static inline void *pl_alloc(size_t bytes) {
    /* aligned_alloc requires the size to be a multiple of the alignment. */
    size_t rounded = (bytes + PL_ALIGN - 1) / PL_ALIGN * PL_ALIGN;
    void *p = aligned_alloc(PL_ALIGN, rounded ? rounded : PL_ALIGN);
    if (!p) {
        fprintf(stderr, "pl_alloc: out of memory (%zu bytes)\n", bytes);
        exit(1);
    }
    return p;
}

static inline float *pl_alloc_floats(size_t count) {
    return (float *)pl_alloc(count * sizeof(float));
}
#endif
