/* Measures peak single-precision FLOP/s with a loop of independent FMAs.
 *
 * FMA has a latency of about 4 cycles and modern cores issue 2 per cycle, so
 * at least 8 independent accumulator chains are needed to keep both units
 * busy; 12 are used. The loop touches no memory, so the result is the compute
 * ceiling for the roofline. Prints CSV: isa,threads,gflops.
 *
 * usage: peak [-t max_threads] */
#include <immintrin.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define CHAINS 12
#define ITERS 50000000L

/* Without full unrolling GCC keeps acc[] on the stack and each FMA becomes
 * load + FMA + store; store-to-load forwarding then limits the loop to about
 * a quarter of peak (34.6 vs 130.7 GFLOP/s for AVX2 on the dev container).
 * Unrolled, all chains live in registers. */
#define UNROLL_CHAINS _Pragma("GCC unroll 12")

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Each iteration: CHAINS FMAs x 8 lanes x 2 flops. */
__attribute__((target("avx2,fma"))) static float fma_avx2(long iters) {
    __m256 acc[CHAINS], x = _mm256_set1_ps(0.999999f), y = _mm256_set1_ps(1e-7f);
    for (int c = 0; c < CHAINS; c++) acc[c] = _mm256_set1_ps((float)c);
    for (long i = 0; i < iters; i++)
        UNROLL_CHAINS
        for (int c = 0; c < CHAINS; c++) acc[c] = _mm256_fmadd_ps(acc[c], x, y);
    __m256 s = acc[0];
    for (int c = 1; c < CHAINS; c++) s = _mm256_add_ps(s, acc[c]);
    return _mm256_cvtss_f32(s);
}

/* Each iteration: CHAINS FMAs x 16 lanes x 2 flops. */
__attribute__((target("avx512f"))) static float fma_avx512(long iters) {
    __m512 acc[CHAINS], x = _mm512_set1_ps(0.999999f), y = _mm512_set1_ps(1e-7f);
    for (int c = 0; c < CHAINS; c++) acc[c] = _mm512_set1_ps((float)c);
    for (long i = 0; i < iters; i++)
        UNROLL_CHAINS
        for (int c = 0; c < CHAINS; c++) acc[c] = _mm512_fmadd_ps(acc[c], x, y);
    __m512 s = acc[0];
    for (int c = 1; c < CHAINS; c++) s = _mm512_add_ps(s, acc[c]);
    return _mm512_reduce_add_ps(s);
}

typedef struct {
    int wide; /* 1 = AVX-512 */
    float sink;
} job;

static void *worker(void *arg) {
    job *j = arg;
    j->sink = j->wide ? fma_avx512(ITERS) : fma_avx2(ITERS);
    return NULL;
}

/* Runs `threads` copies at once and returns aggregate GFLOP/s (best of 3). */
static double measure(int wide, int threads) {
    double best = 0;
    for (int rep = 0; rep < 3; rep++) {
        pthread_t tid[threads];
        job jobs[threads];
        double t0 = now_sec();
        for (int i = 0; i < threads; i++) {
            jobs[i].wide = wide;
            pthread_create(&tid[i], NULL, worker, &jobs[i]);
        }
        for (int i = 0; i < threads; i++) pthread_join(tid[i], NULL);
        double dt = now_sec() - t0;
        double flops = (double)threads * ITERS * CHAINS * (wide ? 16 : 8) * 2;
        if (flops / dt / 1e9 > best) best = flops / dt / 1e9;
    }
    return best;
}

int main(int argc, char **argv) {
    int max_t = (int)sysconf(_SC_NPROCESSORS_ONLN), opt;
    while ((opt = getopt(argc, argv, "t:")) != -1) {
        if (opt == 't' && atoi(optarg) > 0) max_t = atoi(optarg);
        else { fprintf(stderr, "usage: %s [-t max_threads]\n", argv[0]); return 2; }
    }
    __builtin_cpu_init();
    int has[2] = {__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"),
                  __builtin_cpu_supports("avx512f")};
    const char *name[2] = {"avx2_fma", "avx512_fma"};
    printf("isa,threads,gflops\n");
    for (int w = 0; w < 2; w++) {
        if (!has[w]) { fprintf(stderr, "skipping %s: not supported\n", name[w]); continue; }
        printf("%s,1,%.1f\n", name[w], measure(w, 1));
        if (max_t > 1) printf("%s,%d,%.1f\n", name[w], max_t, measure(w, max_t));
    }
    return 0;
}
