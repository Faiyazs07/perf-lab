/* Portable softmax kernels. */
#include <math.h>
#include <stddef.h>
#include "softmax.h"

/* Three passes over each row: find the max, write exp(x - max) and sum it,
 * then scale by 1/sum. Reads the row twice and writes it twice.
 *
 * The sums in this file are accumulated in double: adding millions of
 * floats into one float sum loses about 3e-3 relative accuracy on a 4M-column
 * row (measured by tests/test_softmax.c). The extra cost is negligible next
 * to expf. */
void softmax_3pass(int rows, int cols, const float *x, float *y) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *yr = y + (size_t)r * cols;
        float m = -INFINITY;
        for (int j = 0; j < cols; j++) m = fmaxf(m, xr[j]);
        double sum = 0.0;
        for (int j = 0; j < cols; j++) {
            yr[j] = expf(xr[j] - m);
            sum += yr[j];
        }
        float inv = (float)(1.0 / sum);
        for (int j = 0; j < cols; j++) yr[j] *= inv;
    }
}

/* Online softmax (Milakov & Gimelshein, 2018): one pass keeps a running
 * max m and a running sum d of exp(x - m). When a larger value arrives, the
 * sum so far is rescaled by exp(m_old - m_new). A second pass writes
 * exp(x - m) / d. Memory traffic drops from 3 reads + 2 writes per element
 * to 2 reads + 1 write, but exp is evaluated twice per element instead of
 * once. */
void softmax_online(int rows, int cols, const float *x, float *y) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *yr = y + (size_t)r * cols;
        float m = -INFINITY;
        double d = 0.0;
        for (int j = 0; j < cols; j++) {
            float v = xr[j];
            if (v > m) {
                /* exp(-inf - finite) = 0 handles the first finite value. */
                d = d * expf(m - v) + 1.0;
                m = v;
            } else if (v != -INFINITY) {
                /* Skipping -inf matters while m is still -inf: a leading
                 * masked entry would add exp(-inf + inf) = NaN. Same rule
                 * as the scalar tail of softmax_avx2_online. */
                d += expf(v - m);
            }
        }
        float inv = (float)(1.0 / d);
        for (int j = 0; j < cols; j++) yr[j] = expf(xr[j] - m) * inv;
    }
}

const softmax_kernel softmax_kernels[] = {
    {"3pass", softmax_3pass, 0},
    {"online", softmax_online, 0},
    {"avx2_3pass", softmax_avx2_3pass, softmax_avx2_available},
    {"avx2_online", softmax_avx2_online, softmax_avx2_available},
    {"avx2_3pass_mt", softmax_avx2_3pass_mt, softmax_avx2_available},
    {0, 0, 0},
};
