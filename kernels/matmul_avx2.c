/* AVX2 + FMA matmul kernels.
 *
 * Functions are compiled with __attribute__((target(...))) instead of a global
 * -mavx2, so the rest of the program stays portable and the registry can check
 * the CPU at run time (see matmul_avx2_available). */
#include <immintrin.h>
#include "matmul.h"
#include "tiles.h"

#define AVX2 __attribute__((target("avx2,fma")))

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

/* ---- Packed, register-blocked kernel (GotoBLAS/BLIS structure) ----------
 *
 * The 8-wide kernel above loads and stores C on every k, so it is limited by
 * load/store traffic rather than FMA throughput. Here a 6 x 16 block of C is
 * held in 12 ymm registers for the whole k loop: each step loads 16 floats of
 * B (2 registers), broadcasts 6 values of A, and issues 12 FMAs.
 *
 * To make those loads contiguous, A and B are first copied ("packed"):
 *   B[kc x nc] -> panels of 16 columns, stored k-major: Bp[panel][k][16]
 *   A[mc x kc] -> panels of 6 rows,     stored k-major: Ap[panel][k][6]
 * Panels at the matrix edge are zero-padded, so the micro-kernel always runs
 * on a full 6 x 16 tile; only the write-back to C is clipped.
 *
 * Loop sizes: a KC x NC block of packed B is reused by every A panel, and an
 * MC x KC block of packed A is reused by every B panel. Defaults were picked
 * with scripts/tile_sweep.py on the dev container (48 KiB L1d and 2 MiB L2
 * per core): MC=48 beat MC=96 in an interleaved A/B at KC=256 (6 runs each,
 * medians about 79 vs 77 GFLOP/s, so ~2-3%). An earlier, non-interleaved
 * comparison suggested 10-15%; that did not hold up. */
#define MR 6
#define NR 16
#ifndef MC
#define MC 48
#endif
#ifndef KC
#define KC 256
#endif
#ifndef NC
#define NC 1024
#endif

#include "alloc.h"

static void pack_b(int n, const float *B, int k0, int kc, int j0, int nc, float *Bp) {
    for (int jp = 0; jp < nc; jp += NR) {
        int w = min_int(NR, nc - jp);
        for (int k = 0; k < kc; k++) {
            const float *src = B + (size_t)(k0 + k) * n + j0 + jp;
            int j = 0;
            for (; j < w; j++) *Bp++ = src[j];
            for (; j < NR; j++) *Bp++ = 0.0f;
        }
    }
}

static void pack_a(int n, const float *A, int i0, int mc, int k0, int kc, float *Ap) {
    for (int ip = 0; ip < mc; ip += MR) {
        int h = min_int(MR, mc - ip);
        for (int k = 0; k < kc; k++) {
            int r = 0;
            for (; r < h; r++) *Ap++ = A[(size_t)(i0 + ip + r) * n + k0 + k];
            for (; r < MR; r++) *Ap++ = 0.0f;
        }
    }
}

/* C[0..h)[0..w) += Ap (6 x kc) * Bp (kc x 16). ldc is C's row stride. */
AVX2 static void micro_6x16(int kc, const float *Ap, const float *Bp, float *C, int ldc,
                            int h, int w) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
    for (int k = 0; k < kc; k++) {
        __m256 b0 = _mm256_load_ps(Bp), b1 = _mm256_load_ps(Bp + 8);
        __m256 a;
        a = _mm256_broadcast_ss(Ap + 0); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(Ap + 1); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(Ap + 2); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(Ap + 3); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(Ap + 4); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(Ap + 5); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
        Ap += MR;
        Bp += NR;
    }
    __m256 acc[MR][2] = {{c00, c01}, {c10, c11}, {c20, c21}, {c30, c31}, {c40, c41}, {c50, c51}};
    if (h == MR && w == NR) {
        for (int r = 0; r < MR; r++) {
            float *c = C + (size_t)r * ldc;
            _mm256_storeu_ps(c, _mm256_add_ps(_mm256_loadu_ps(c), acc[r][0]));
            _mm256_storeu_ps(c + 8, _mm256_add_ps(_mm256_loadu_ps(c + 8), acc[r][1]));
        }
    } else {
        /* Edge tile: spill to a buffer and add only the valid part. */
        float tmp[MR][NR] __attribute__((aligned(32)));
        for (int r = 0; r < MR; r++) {
            _mm256_store_ps(tmp[r], acc[r][0]);
            _mm256_store_ps(tmp[r] + 8, acc[r][1]);
        }
        for (int r = 0; r < h; r++)
            for (int j = 0; j < w; j++) C[(size_t)r * ldc + j] += tmp[r][j];
    }
}

/* Computes rows [row0, row1) of C, using the matching rows of A and all of B.
 * Row ranges are independent, which is what the threaded kernel relies on. */
AVX2 static void packed_rows(int n, const float *A, const float *B, float *C,
                             int row0, int row1) {
    /* Packed buffers are sized for full blocks, rounded up to whole panels. */
    float *Bp = pl_alloc_floats((size_t)KC * ((NC + NR - 1) / NR * NR));
    float *Ap = pl_alloc_floats((size_t)KC * ((MC + MR - 1) / MR * MR));
    for (size_t i = (size_t)row0 * n; i < (size_t)row1 * n; i++) C[i] = 0.0f;
    for (int jc = 0; jc < n; jc += NC) {
        int nc = min_int(NC, n - jc);
        for (int pc = 0; pc < n; pc += KC) {
            int kc = min_int(KC, n - pc);
            pack_b(n, B, pc, kc, jc, nc, Bp);
            for (int ic = row0; ic < row1; ic += MC) {
                int mc = min_int(MC, row1 - ic);
                pack_a(n, A, ic, mc, pc, kc, Ap);
                for (int jr = 0; jr < nc; jr += NR)
                    for (int ir = 0; ir < mc; ir += MR)
                        micro_6x16(kc, Ap + (size_t)ir * kc, Bp + (size_t)jr * kc,
                                   C + (size_t)(ic + ir) * n + jc + jr, n,
                                   min_int(MR, mc - ir), min_int(NR, nc - jr));
            }
        }
    }
    free(Ap);
    free(Bp);
}

void matmul_avx2_packed(int n, const float *A, const float *B, float *C) {
    packed_rows(n, A, B, C, 0, n);
}

/* ---- Multithreaded packed kernel (POSIX threads) -------------------------
 *
 * C is split into contiguous row ranges, one per thread, each a multiple of
 * MR so no micro-tile straddles two threads. Ranges are disjoint, so threads
 * never write the same cache line except possibly at a range boundary, and
 * need no locks. Each thread packs its own copy of B: that duplicates O(n^2)
 * work per thread against O(n^3 / threads) compute, which is small for the
 * sizes measured here, and avoids a barrier between packing and compute. */
#include <pthread.h>

typedef struct {
    int n, row0, row1;
    const float *A, *B;
    float *C;
} rows_job;

static void *rows_worker(void *arg) {
    rows_job *j = arg;
    packed_rows(j->n, j->A, j->B, j->C, j->row0, j->row1);
    return NULL;
}

void matmul_avx2_packed_mt(int n, const float *A, const float *B, float *C) {
    int t = pl_threads();
    int panels = (n + MR - 1) / MR;
    if (t > panels) t = panels;
    if (t <= 1) { packed_rows(n, A, B, C, 0, n); return; }

    pthread_t tid[t];
    rows_job job[t];
    for (int i = 0; i < t; i++) {
        /* Spread panels evenly; the first (panels % t) threads get one extra. */
        int p0 = i * (panels / t) + min_int(i, panels % t);
        int p1 = p0 + panels / t + (i < panels % t);
        job[i] = (rows_job){n, p0 * MR, min_int(p1 * MR, n), A, B, C};
    }
    /* Thread 0's share runs on the calling thread. */
    for (int i = 1; i < t; i++) pthread_create(&tid[i], NULL, rows_worker, &job[i]);
    rows_worker(&job[0]);
    for (int i = 1; i < t; i++) pthread_join(tid[i], NULL);
}
