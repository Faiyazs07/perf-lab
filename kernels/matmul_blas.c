/* OpenBLAS baseline. Built only when cblas.h is available (see Makefile);
 * the registry lists these kernels only when PL_HAVE_BLAS is defined.
 *
 * Two entries for a fair comparison: "openblas" pins OpenBLAS to one thread
 * (compare with avx2_packed); "openblas_mt" uses the same thread count as
 * the *_mt kernels. The thread count is set on every call because OpenBLAS
 * keeps it as global state. */
#include <cblas.h>
#include "matmul.h"

static void sgemm(int n, const float *A, const float *B, float *C) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                1.0f, A, n, B, n, 0.0f, C, n);
}

void matmul_openblas(int n, const float *A, const float *B, float *C) {
    openblas_set_num_threads(1);
    sgemm(n, A, B, C);
}

void matmul_openblas_mt(int n, const float *A, const float *B, float *C) {
    openblas_set_num_threads(matmul_threads());
    sgemm(n, A, B, C);
}
