#ifndef MATMUL_H
#define MATMUL_H

/* All kernels compute C = A * B for n x n row-major single-precision matrices. */
typedef void (*matmul_fn)(int n, const float *A, const float *B, float *C);

void matmul_naive(int n, const float *A, const float *B, float *C);
void matmul_ikj(int n, const float *A, const float *B, float *C);
void matmul_blocked(int n, const float *A, const float *B, float *C);

/* kernels/matmul_avx2.c: need AVX2 and FMA, checked at run time. */
int matmul_avx2_available(void);
void matmul_avx2_blocked(int n, const float *A, const float *B, float *C);
void matmul_avx2_packed(int n, const float *A, const float *B, float *C);
void matmul_avx2_packed_mt(int n, const float *A, const float *B, float *C);

/* kernels/matmul_blas.c: OpenBLAS baseline, only with PL_HAVE_BLAS. */
void matmul_openblas(int n, const float *A, const float *B, float *C);
void matmul_openblas_mt(int n, const float *A, const float *B, float *C);

/* kernels/threads.c: thread count for the *_mt kernels. Set explicitly, else
 * the PL_THREADS environment variable, else the number of online CPUs. */
void matmul_set_threads(int t);
int matmul_threads(void);

/* Every kernel the tests and benchmark should cover, terminated by {0}.
 * available is NULL for portable kernels; otherwise it reports whether this
 * CPU has the instructions the kernel needs (e.g. AVX2), and callers skip the
 * kernel when it returns 0. */
typedef struct {
    const char *name;
    matmul_fn fn;
    int (*available)(void);
} matmul_kernel;

static inline int matmul_kernel_available(const matmul_kernel *k) {
    return !k->available || k->available();
}

extern const matmul_kernel matmul_kernels[];
#endif
