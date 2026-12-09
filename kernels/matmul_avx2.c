/* AVX2 + FMA matmul kernels.
 *
 * Functions are compiled with __attribute__((target(...))) instead of a global
 * -mavx2, so the rest of the program stays portable and the registry can check
 * the CPU at run time (see matmul_avx2_available). */
#include <immintrin.h>
#include "matmul.h"

#define AVX2 __attribute__((target("avx2,fma")))

#ifndef BLOCK_I
#define BLOCK_I 64
#endif
#ifndef BLOCK_K
#define BLOCK_K 128
#endif
#ifndef BLOCK_J
#define BLOCK_J 256
#endif

static inline int min_int(int a, int b) { return a < b ? a : b; }

int matmul_avx2_available(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

/* Same tiling as matmul_blocked, but the innermost j loop is written with
 * intrinsics: broadcast A[i][k] once, then C[i][j..j+7] += a * B[k][j..j+7]
 * with one fused multiply-add per 8 floats. A scalar tail handles the last
 * (je - jj) % 8 columns. Loads are unaligned because row starts are only
 * aligned when n is a multiple of 16. */
AVX2 void matmul_avx2_blocked(int n, const float *A, const float *B, float *C) {
    for (int i = 0; i < n * n; i++) C[i] = 0.0f;
    for (int ii = 0; ii < n; ii += BLOCK_I) {
        int ie = min_int(ii + BLOCK_I, n);
        for (int kk = 0; kk < n; kk += BLOCK_K) {
            int ke = min_int(kk + BLOCK_K, n);
            for (int jj = 0; jj < n; jj += BLOCK_J) {
                int je = min_int(jj + BLOCK_J, n);
                for (int i = ii; i < ie; i++) {
                    float *c = C + (size_t)i * n;
                    for (int k = kk; k < ke; k++) {
                        float a = A[(size_t)i * n + k];
                        __m256 va = _mm256_set1_ps(a);
                        const float *b = B + (size_t)k * n;
                        int j = jj;
                        for (; j + 8 <= je; j += 8) {
                            __m256 vc = _mm256_loadu_ps(c + j);
                            vc = _mm256_fmadd_ps(va, _mm256_loadu_ps(b + j), vc);
                            _mm256_storeu_ps(c + j, vc);
                        }
                        for (; j < je; j++) c[j] += a * b[j];
                    }
                }
            }
        }
    }
}
