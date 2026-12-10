/* Measures exp256_ps against double-precision exp over its working range and
 * checks the special cases softmax relies on. */
#include <math.h>
#include <stdio.h>
#include "simd_exp.h"

static int avx2_available(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

__attribute__((target("avx2,fma"))) static void exp8(const float *in, float *out) {
    _mm256_storeu_ps(out, exp256_ps(_mm256_loadu_ps(in)));
}

int main(void) {
    if (!avx2_available()) { printf("skipped: AVX2/FMA not supported\n"); return 0; }
    int failed = 0;

    /* Dense sweep of [-87, 88]: about 1.75 million points. */
    double worst = 0.0;
    float worst_x = 0.0f;
    for (float x0 = -87.0f; x0 < 88.0f; x0 += 8e-4f) {
        float in[8], out[8];
        for (int i = 0; i < 8; i++) in[i] = x0 + i * 1e-4f;
        exp8(in, out);
        for (int i = 0; i < 8; i++) {
            double ref = exp((double)in[i]);
            double e = fabs(out[i] - ref) / ref;
            if (!(e <= worst)) { worst = e; worst_x = in[i]; }
        }
    }
    /* Tolerance: a few ulp of float (1 ulp ~ 1.2e-7 relative). */
    int ok = worst <= 4e-7;
    printf("range [-87, 88]: max_rel_err=%.2e at x=%g %s\n", worst, worst_x, ok ? "ok" : "FAIL");
    failed += !ok;

    float special[8] = {0.0f, -INFINITY, -100.0f, -87.5f, 1.0f, -1.0f, 88.0f, -0.0f};
    float expect[8] = {1.0f, 0.0f, 0.0f, 0.0f, 2.7182817f, 0.36787945f, 1.6516363e38f, 1.0f};
    float out[8];
    exp8(special, out);
    for (int i = 0; i < 8; i++) {
        double e = expect[i] == 0.0f ? fabs(out[i]) : fabs(out[i] - expect[i]) / expect[i];
        int good = expect[i] == 0.0f ? out[i] == 0.0f : e <= 4e-7;
        printf("exp(%g) = %.8g (expected %.8g) %s\n", special[i], out[i], expect[i], good ? "ok" : "FAIL");
        failed += !good;
    }
    if (failed) { printf("%d check(s) failed\n", failed); return 1; }
    printf("all checks passed\n");
    return 0;
}
