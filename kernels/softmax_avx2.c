/* AVX2/FMA softmax kernels. Compiled with target attributes, so the build
 * does not need -march=native; the registry checks the CPU at run time. */
#include <math.h>
#include <stddef.h>
#include "simd_exp.h"
#include "softmax.h"

#define AVX2 __attribute__((target("avx2,fma")))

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
        __m256 vm = _mm256_set1_ps(m), vs = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= cols; j += 8) {
            __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + j), vm));
            _mm256_storeu_ps(yr + j, e);
            vs = _mm256_add_ps(vs, e);
        }
        float sum = hsum(vs);
        for (; j < cols; j++) sum += (yr[j] = expf(xr[j] - m));
        __m256 vinv = _mm256_set1_ps(1.0f / sum);
        float inv = 1.0f / sum;
        j = 0;
        for (; j + 8 <= cols; j += 8) _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_loadu_ps(yr + j), vinv));
        for (; j < cols; j++) yr[j] *= inv;
    }
}
