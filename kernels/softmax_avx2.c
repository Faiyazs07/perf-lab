/* AVX2/FMA softmax kernels. Compiled with target attributes, so the build
 * does not need -march=native; the registry checks the CPU at run time. */
#include <math.h>
#include <stddef.h>
#include "simd_exp.h"
#include "softmax.h"

#define AVX2 __attribute__((target("avx2,fma")))

/* Sums are accumulated in float vectors over at most SUM_BLOCK columns and
 * then added into a double. One float sum over a 4M-column row loses about
 * 4e-4 relative accuracy even split over 8 lanes; blocks of 1024 keep it
 * near float rounding. SUM_BLOCK must be a multiple of 8. */
#define SUM_BLOCK 1024

int softmax_avx2_available(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

AVX2 static inline float hmax(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

AVX2 static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* Row max with four independent accumulators: vmaxps has a latency of about
 * 4 cycles, so one accumulator would leave the unit idle (the scalar fmaxf
 * chain in softmax_3pass is the extreme case). */
AVX2 static float row_max(const float *x, int n) {
    __m256 m0 = _mm256_set1_ps(-INFINITY), m1 = m0, m2 = m0, m3 = m0;
    int j = 0;
    for (; j + 32 <= n; j += 32) {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(x + j));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(x + j + 8));
        m2 = _mm256_max_ps(m2, _mm256_loadu_ps(x + j + 16));
        m3 = _mm256_max_ps(m3, _mm256_loadu_ps(x + j + 24));
    }
    for (; j + 8 <= n; j += 8) m0 = _mm256_max_ps(m0, _mm256_loadu_ps(x + j));
    float m = hmax(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
    for (; j < n; j++) m = x[j] > m ? x[j] : m;
    return m;
}

/* Same three passes as softmax_3pass, vectorized: max, exp + sum, scale.
 * The tail (cols % 8) uses scalar expf. */
AVX2 void softmax_avx2_3pass(int rows, int cols, const float *x, float *y) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *yr = y + (size_t)r * cols;
        float m = row_max(xr, cols);
        __m256 vm = _mm256_set1_ps(m);
        double sum = 0.0;
        int j = 0;
        /* Blocked summation: a float vector sum over at most SUM_BLOCK
         * columns, folded into a double after each block. */
        while (j + 8 <= cols) {
            int end = j + SUM_BLOCK < cols ? j + SUM_BLOCK : cols;
            __m256 vs = _mm256_setzero_ps();
            for (; j + 8 <= end; j += 8) {
                __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + j), vm));
                _mm256_storeu_ps(yr + j, e);
                vs = _mm256_add_ps(vs, e);
            }
            sum += hsum(vs);
        }
        for (; j < cols; j++) sum += (yr[j] = expf(xr[j] - m));
        float inv = (float)(1.0 / sum);
        __m256 vinv = _mm256_set1_ps(inv);
        j = 0;
        for (; j + 8 <= cols; j += 8) _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_loadu_ps(yr + j), vinv));
        for (; j < cols; j++) yr[j] *= inv;
    }
}

/* Online softmax, vectorized. Each of the 8 lanes keeps its own running max
 * m and sum d over the columns it sees; the lanes are merged at the end of
 * the row as D = sum_i d_i * exp(m_i - M) with M = max_i m_i. Then a second
 * pass writes exp(x - M) / D.
 *
 * -inf needs care: when a lane has only seen -inf, m is -inf and
 * (-inf) - (-inf) is NaN. The rescale factor is forced to 1 when the max did
 * not change, and the new term to 0 when the input is -inf. The first guard
 * is defensive: exp256_ps clamps NaN to about 1e-38, and it only ever
 * multiplies a lane sum that is still 0, so removing it does not change the
 * test results. The second guard is needed for an exact 0.
 *
 * Measured on the dev container this is about half the speed of
 * softmax_avx2_3pass (4.6 vs 8.5-8.9 GB/s at 4096x4096; 3.9 vs 5.5 GB/s with
 * 4M-column rows that do not fit in L2): it evaluates exp three times per
 * element instead of once, and the pass it saves is cheap. Online softmax
 * pays off when the saved pass is expensive, e.g. when fused into attention
 * so the scores never need to be stored. */
AVX2 void softmax_avx2_online(int rows, int cols, const float *x, float *y) {
    const __m256 ninf = _mm256_set1_ps(-INFINITY), one = _mm256_set1_ps(1.0f);
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * cols;
        float *yr = y + (size_t)r * cols;
        /* Row state (M, D) in double; each block of SUM_BLOCK columns is
         * reduced to its own (m, d) and merged in, like the tiles of
         * FlashAttention. */
        float M = -INFINITY;
        double D = 0.0;
        int j = 0;
        while (j + 8 <= cols) {
            int end = j + SUM_BLOCK < cols ? j + SUM_BLOCK : cols;
            __m256 vm = ninf, vd = _mm256_setzero_ps();
            for (; j + 8 <= end; j += 8) {
                __m256 v = _mm256_loadu_ps(xr + j);
                __m256 mn = _mm256_max_ps(vm, v);
                __m256 scale = _mm256_blendv_ps(exp256_ps(_mm256_sub_ps(vm, mn)), one,
                                                _mm256_cmp_ps(vm, mn, _CMP_EQ_OQ));
                __m256 term = _mm256_andnot_ps(_mm256_cmp_ps(v, ninf, _CMP_EQ_OQ),
                                               exp256_ps(_mm256_sub_ps(v, mn)));
                vd = _mm256_fmadd_ps(vd, scale, term);
                vm = mn;
            }
            /* Merge the block's 8 lanes into the row state. */
            float ml[8], dl[8], bm = M;
            _mm256_storeu_ps(ml, vm);
            _mm256_storeu_ps(dl, vd);
            for (int i = 0; i < 8; i++) bm = ml[i] > bm ? ml[i] : bm;
            if (bm != M) D *= expf(M - bm); /* M = -inf gives 0, and D is 0 then */
            for (int i = 0; i < 8; i++)
                if (dl[i] != 0.0f) D += dl[i] * (ml[i] == bm ? 1.0f : expf(ml[i] - bm));
            M = bm;
        }
        /* Scalar tail: same update as softmax_online. */
        for (; j < cols; j++) {
            float v = xr[j];
            if (v > M) {
                D = D * (M == -INFINITY ? 0.0f : expf(M - v)) + 1.0;
                M = v;
            } else if (v != -INFINITY) {
                D += expf(v - M);
            }
        }
        float inv = (float)(1.0 / D);
        __m256 vmax = _mm256_set1_ps(M), vinv = _mm256_set1_ps(inv);
        j = 0;
        for (; j + 8 <= cols; j += 8)
            _mm256_storeu_ps(yr + j, _mm256_mul_ps(exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + j), vmax)), vinv));
        for (; j < cols; j++) yr[j] = expf(xr[j] - M) * inv;
    }
}
