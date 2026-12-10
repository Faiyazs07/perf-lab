/* Portable softmax kernels. */
#include <math.h>
#include <stddef.h>
#include "softmax.h"

/* Three passes over each row: find the max, write exp(x - max) and sum it,
 * then scale by 1/sum. Reads the row twice and writes it twice. */
void softmax_3pass(int rows, int cols, const float *x, float *y) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *yr = y + (size_t)r * cols;
        float m = -INFINITY;
        for (int j = 0; j < cols; j++) m = fmaxf(m, xr[j]);
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) {
            yr[j] = expf(xr[j] - m);
            sum += yr[j];
        }
        float inv = 1.0f / sum;
        for (int j = 0; j < cols; j++) yr[j] *= inv;
    }
}

const softmax_kernel softmax_kernels[] = {
    {"3pass", softmax_3pass, 0},
    {0, 0, 0},
};
