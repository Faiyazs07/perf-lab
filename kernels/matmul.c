/* Single-precision matmul kernels: C = A * B (n x n, row-major). */
#include "matmul.h"
#include "tiles.h"

void matmul_naive(int n, const float *A, const float *B, float *C) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++)
                sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

/* i-k-j order: walks B and C row-wise, so the inner loop is unit-stride. */
void matmul_ikj(int n, const float *A, const float *B, float *C) {
    for (int i = 0; i < n * n; i++) C[i] = 0.0f;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i * n + k];
            for (int j = 0; j < n; j++)
                C[i * n + j] += a * B[k * n + j];
        }
}

/* Cache-blocked i-k-j. For large n a full row of B no longer stays in cache
 * between uses; working on BLOCK_K x BLOCK_J tiles of B keeps a tile resident
 * while every row in the BLOCK_I strip of A reuses it. Tile sizes are compile-
 * time constants so they can be swept with -DBLOCK_I=... etc. */
void matmul_blocked(int n, const float *A, const float *B, float *C) {
    for (int i = 0; i < n * n; i++) C[i] = 0.0f;
    for (int ii = 0; ii < n; ii += BLOCK_I) {
        int ie = min_int(ii + BLOCK_I, n);
        for (int kk = 0; kk < n; kk += BLOCK_K) {
            int ke = min_int(kk + BLOCK_K, n);
            for (int jj = 0; jj < n; jj += BLOCK_J) {
                int je = min_int(jj + BLOCK_J, n);
                for (int i = ii; i < ie; i++)
                    for (int k = kk; k < ke; k++) {
                        float a = A[i * n + k];
                        for (int j = jj; j < je; j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
            }
        }
    }
}

const matmul_kernel matmul_kernels[] = {
    {"naive", matmul_naive, 0},
    {"ikj", matmul_ikj, 0},
    {"blocked", matmul_blocked, 0},
    {"avx2_blocked", matmul_avx2_blocked, matmul_avx2_available},
    {"avx2_packed", matmul_avx2_packed, matmul_avx2_available},
    {"avx2_packed_mt", matmul_avx2_packed_mt, matmul_avx2_available},
#ifdef PL_HAVE_BLAS
    {"openblas", matmul_openblas, 0},
    {"openblas_mt", matmul_openblas_mt, 0},
#endif
    {0, 0, 0},
};
