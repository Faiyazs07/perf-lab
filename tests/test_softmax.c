/* Checks every softmax kernel against a double-precision reference.
 * Shapes include a single column and widths that are not multiples of the
 * SIMD width; inputs include values large enough to overflow exp() if the
 * row max were not subtracted. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "alloc.h"
#include "softmax.h"

static void reference(int rows, int cols, const float *x, double *y) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        double m = -INFINITY, sum = 0.0;
        for (int j = 0; j < cols; j++) m = fmax(m, xr[j]);
        for (int j = 0; j < cols; j++) sum += exp((double)xr[j] - m);
        for (int j = 0; j < cols; j++) y[(size_t)r * cols + j] = exp((double)xr[j] - m) / sum;
    }
}

static float uniform(float lo, float hi) { return lo + (hi - lo) * (rand() / (float)RAND_MAX); }

/* Relative error per element. Outputs whose reference is below 1e-30
 * (underflow, or exactly 0 for -inf inputs) are judged by absolute error
 * instead; a fixed absolute floor would hide real errors on long rows, where
 * every output is tiny (about 2e-7 at 4M columns). */
static int check(const softmax_kernel *k, const char *what, int rows, int cols, const float *x) {
    size_t n = (size_t)rows * cols;
    float *y = pl_alloc_floats(n);
    double *ref = pl_alloc(n * sizeof(double));
    reference(rows, cols, x, ref);
    k->fn(rows, cols, x, y);
    double worst = 0.0, tol = 1e-5;
    for (size_t i = 0; i < n; i++) {
        double e = ref[i] >= 1e-30 ? fabs(y[i] - ref[i]) / ref[i] : fabs(y[i] - ref[i]);
        if (!(e <= worst)) worst = e; /* also catches NaN */
    }
    int ok = worst <= tol;
    printf("%-14s %-9s %4dx%-5d max_rel_err=%.2e %s\n", k->name, what, rows, cols, worst,
           ok ? "ok" : "FAIL");
    free(y);
    free(ref);
    return ok;
}

int main(void) {
    int shapes[][2] = {{1, 1}, {3, 7}, {4, 8}, {5, 33}, {8, 128}, {2, 1000}, {16, 4096}, {1, 4194304}};
    int failed = 0;
    srand(3);
    for (const softmax_kernel *k = softmax_kernels; k->name; k++) {
        if (!softmax_kernel_available(k)) {
            printf("%-14s skipped: not supported on this CPU\n", k->name);
            continue;
        }
        for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
            int rows = shapes[s][0], cols = shapes[s][1];
            size_t n = (size_t)rows * cols;
            float *x = pl_alloc_floats(n);
            for (size_t i = 0; i < n; i++) x[i] = uniform(-10.0f, 10.0f);
            failed += !check(k, "uniform", rows, cols, x);
            /* exp(1000) overflows float; only a max-subtracting kernel passes. */
            for (size_t i = 0; i < n; i++) x[i] = uniform(990.0f, 1000.0f);
            failed += !check(k, "large", rows, cols, x);
            /* Attention-style masking: every other entry -inf (never the first). */
            for (size_t i = 0; i < n; i++) x[i] = (i % cols) % 2 ? -INFINITY : uniform(-5.0f, 5.0f);
            failed += !check(k, "masked", rows, cols, x);
            /* Same, but starting with -inf: the running max is still -inf
             * when the first masked entries arrive. Needs one finite entry. */
            if (cols > 1) {
                for (size_t i = 0; i < n; i++) x[i] = (i % cols) % 2 ? uniform(-5.0f, 5.0f) : -INFINITY;
                failed += !check(k, "lead-mask", rows, cols, x);
            }
            free(x);
        }
    }
    if (failed) { printf("%d check(s) failed\n", failed); return 1; }
    printf("all checks passed\n");
    return 0;
}
