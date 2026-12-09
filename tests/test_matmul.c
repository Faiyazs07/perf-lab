/* Checks every matmul kernel against a double-precision reference.
 * Sizes include 1, primes and non-powers of two so edge handling is exercised. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "matmul.h"
#include "alloc.h"

typedef void (*kernel_fn)(int, const float *, const float *, float *);

static void reference(int n, const float *A, const float *B, double *C) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++)
                s += (double)A[i * n + k] * (double)B[k * n + j];
            C[i * n + j] = s;
        }
}

/* Each output is a dot product of n terms in [-1, 1]; float accumulation error
 * grows roughly with n, so the tolerance scales with n. */
static int check(const char *name, kernel_fn f, int n) {
    size_t nn = (size_t)n * n;
    float *A = pl_alloc_floats(nn), *B = pl_alloc_floats(nn), *C = pl_alloc_floats(nn);
    double *R = pl_alloc(nn * sizeof(double));
    for (int i = 0; i < n * n; i++) {
        A[i] = 2.0f * rand() / (float)RAND_MAX - 1.0f;
        B[i] = 2.0f * rand() / (float)RAND_MAX - 1.0f;
    }
    reference(n, A, B, R);
    f(n, A, B, C);
    double worst = 0.0, tol = 1e-6 * n + 1e-6;
    for (int i = 0; i < n * n; i++) {
        double d = fabs((double)C[i] - R[i]);
        if (d > worst) worst = d;
    }
    int ok = worst <= tol;
    printf("%-8s n=%-4d max_err=%.2e tol=%.2e %s\n", name, n, worst, tol, ok ? "ok" : "FAIL");
    free(A); free(B); free(C); free(R);
    return ok;
}

int main(void) {
    struct { const char *name; kernel_fn f; } k[] = {
        {"naive", matmul_naive},
        {"ikj", matmul_ikj},
    };
    int sizes[] = {1, 2, 3, 7, 16, 33, 64, 127, 200};
    int failed = 0;
    srand(1);
    for (unsigned i = 0; i < sizeof k / sizeof k[0]; i++)
        for (unsigned s = 0; s < sizeof sizes / sizeof sizes[0]; s++)
            failed += !check(k[i].name, k[i].f, sizes[s]);
    if (failed) { printf("%d check(s) failed\n", failed); return 1; }
    printf("all checks passed\n");
    return 0;
}
