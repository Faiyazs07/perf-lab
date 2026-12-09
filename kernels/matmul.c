/* Naive and loop-reordered single-precision matmul: C = A * B (n x n, row-major). */
#include "matmul.h"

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

const matmul_kernel matmul_kernels[] = {
    {"naive", matmul_naive},
    {"ikj", matmul_ikj},
    {0, 0},
};
