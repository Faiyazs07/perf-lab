/* Times each matmul variant, checks it against the naive result, prints CSV. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "matmul.h"
#include "alloc.h"

typedef void (*kernel_fn)(int, const float *, const float *, float *);

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double time_kernel(kernel_fn f, int n, const float *A, const float *B, float *C, int reps) {
    double best = 1e30;
    f(n, A, B, C); /* warm-up: faults in pages and fills caches before timing */
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        f(n, A, B, C);
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }
    return best;
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 512;
    int reps = argc > 2 ? atoi(argv[2]) : 3;
    if (n < 1 || n > 16384 || reps < 1) {
        fprintf(stderr, "usage: %s [n (1..16384)] [reps (>=1)]\n", argv[0]);
        return 2;
    }
    size_t nn = (size_t)n * n;
    float *A = pl_alloc_floats(nn), *B = pl_alloc_floats(nn);
    float *ref = pl_alloc_floats(nn), *C = pl_alloc_floats(nn);
    srand(42);
    for (int i = 0; i < n * n; i++) { A[i] = rand() / (float)RAND_MAX; B[i] = rand() / (float)RAND_MAX; }

    struct { const char *name; kernel_fn f; } k[] = {
        {"naive", matmul_naive},
        {"ikj", matmul_ikj},
    };
    matmul_naive(n, A, B, ref);
    double flops = 2.0 * n * n * (double)n;
    /* Inputs are in [0, 1], so each output is about n/4 and float rounding error
     * grows with both the magnitude and the length of the sum: scale by n*n. */
    float tol = 1e-6f * n * n + 1e-6f;
    int bad = 0;
    printf("kernel,n,seconds,gflops,max_abs_err\n");
    for (unsigned i = 0; i < sizeof k / sizeof k[0]; i++) {
        double s = time_kernel(k[i].f, n, A, B, C, reps);
        float err = 0;
        for (int j = 0; j < n * n; j++) { float d = fabsf(C[j] - ref[j]); if (d > err) err = d; }
        printf("%s,%d,%.6f,%.3f,%.2e\n", k[i].name, n, s, flops / s / 1e9, err);
        if (!(err <= tol)) {
            fprintf(stderr, "%s: max error %.2e exceeds %.2e\n", k[i].name, err, tol);
            bad = 1;
        }
    }
    free(A); free(B); free(ref); free(C);
    return bad;
}
