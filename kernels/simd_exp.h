/* Vectorized single-precision exp for AVX2/FMA, 8 lanes at a time.
 *
 * exp(x) = 2^n * exp(r), with n = round(x / ln2) and r = x - n*ln2 in
 * [-ln2/2, ln2/2]. ln2 is split into a high part with few mantissa bits and
 * a small correction, so n*ln2_hi is exact and r keeps its accuracy.
 * exp(r) uses the Cephes expf polynomial (degree 6 counting the 1 + r
 * terms); 2^n is built by writing n + 127 into the float exponent field.
 *
 * Inputs below -87.33 (where expf underflows to subnormals) return 0,
 * including -INFINITY; inputs above 88.37 are clamped and return about
 * 2.4e38 rather than +inf. Softmax only ever passes x - max <= 0.
 * Accuracy is measured by tests/test_exp.c. */
#ifndef PL_SIMD_EXP_H
#define PL_SIMD_EXP_H
#include <immintrin.h>

__attribute__((target("avx2,fma"))) static inline __m256 exp256_ps(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 lo = _mm256_set1_ps(-87.3365478515625f);
    __m256 underflow = _mm256_cmp_ps(x, lo, _CMP_LT_OQ); /* true for -inf too */
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    /* n = round(x * log2(e)) */
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    /* r = x - n*ln2, with ln2 = 0.693359375 - 2.12194440e-4 */
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);

    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    __m256 r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));

    /* 2^n: n + 127 in the exponent bits. n is in [-126, 128] after clamping;
     * n = 128 only at the top of the range and still gives a finite result
     * because p < 1 there. */
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    __m256 result = _mm256_mul_ps(p, _mm256_castsi256_ps(e));
    return _mm256_andnot_ps(underflow, result);
}
#endif
