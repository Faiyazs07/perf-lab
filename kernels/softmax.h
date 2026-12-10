#ifndef SOFTMAX_H
#define SOFTMAX_H
#include "threads.h"

/* Row-wise softmax over a rows x cols row-major matrix, as in attention:
 *     y[r][j] = exp(x[r][j] - m) / sum_k exp(x[r][k] - m),  m = max_k x[r][k]
 * Subtracting the row max keeps every exponent <= 0, so nothing overflows.
 * Entries of -INFINITY (masked positions) give 0. x and y may be the same
 * buffer. */
typedef void (*softmax_fn)(int rows, int cols, const float *x, float *y);

void softmax_3pass(int rows, int cols, const float *x, float *y);
void softmax_online(int rows, int cols, const float *x, float *y);

/* kernels/softmax_avx2.c: need AVX2 and FMA, checked at run time. */
int softmax_avx2_available(void);
void softmax_avx2_3pass(int rows, int cols, const float *x, float *y);
void softmax_avx2_online(int rows, int cols, const float *x, float *y);

/* kernels/softmax_mt.c: rows split across pl_threads() threads. */
void softmax_avx2_3pass_mt(int rows, int cols, const float *x, float *y);

typedef struct {
    const char *name;
    softmax_fn fn;
    int (*available)(void); /* NULL = portable; else checked at run time */
} softmax_kernel;

extern const softmax_kernel softmax_kernels[]; /* terminated by {0} */

static inline int softmax_kernel_available(const softmax_kernel *k) {
    return !k->available || k->available();
}
#endif
