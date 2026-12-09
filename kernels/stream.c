/* Measures sustainable memory bandwidth with a STREAM-style triad:
 *     a[i] = b[i] + s * c[i]
 * This is the memory ceiling for the roofline.
 *
 * Bytes are counted the STREAM way: 12 per element (read b, read c, write a).
 * The CPU also reads a before writing it (write-allocate), so the hardware
 * moves about 16 bytes per element and real DRAM traffic is ~4/3 the reported
 * figure. Arrays default to 1 GiB each so they cannot fit in cache, even on
 * hosts with very large L3s. Prints CSV: test,threads,mib_per_array,gb_per_s.
 *
 * usage: stream [-t max_threads] [-m MiB_per_array] */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include "alloc.h"

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct {
    float *a;
    const float *b, *c;
    size_t lo, hi;
} job;

static void *triad(void *arg) {
    job *j = arg;
    const float s = 3.0f;
    for (size_t i = j->lo; i < j->hi; i++) j->a[i] = j->b[i] + s * j->c[i];
    return NULL;
}

/* Each thread owns one contiguous slice, also during initialization, so on
 * multi-socket machines pages land on the socket that will use them. */
static void *init(void *arg) {
    job *j = arg;
    for (size_t i = j->lo; i < j->hi; i++) {
        j->a[i] = 0.0f;
        ((float *)j->b)[i] = 1.0f;
        ((float *)j->c)[i] = 2.0f;
    }
    return NULL;
}

static void run(void *(*fn)(void *), job *jobs, int threads) {
    pthread_t tid[threads];
    for (int i = 1; i < threads; i++) pthread_create(&tid[i], NULL, fn, &jobs[i]);
    fn(&jobs[0]);
    for (int i = 1; i < threads; i++) pthread_join(tid[i], NULL);
}

static double measure(float *a, float *b, float *c, size_t n, int threads) {
    job jobs[threads];
    for (int i = 0; i < threads; i++)
        jobs[i] = (job){a, b, c, n * i / threads, n * (i + 1) / threads};
    run(init, jobs, threads);
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = now_sec();
        run(triad, jobs, threads);
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }
    /* Check one element so the compiler cannot drop the work. */
    if (a[n / 2] != 7.0f) { fprintf(stderr, "triad produced a wrong result\n"); exit(1); }
    return 12.0 * n / best / 1e9;
}

int main(int argc, char **argv) {
    int max_t = (int)sysconf(_SC_NPROCESSORS_ONLN), opt;
    long mib = 1024;
    while ((opt = getopt(argc, argv, "t:m:")) != -1) {
        if (opt == 't' && atoi(optarg) > 0) max_t = atoi(optarg);
        else if (opt == 'm' && atol(optarg) > 0) mib = atol(optarg);
        else { fprintf(stderr, "usage: %s [-t max_threads] [-m MiB_per_array]\n", argv[0]); return 2; }
    }
    size_t n = (size_t)mib * 1024 * 1024 / sizeof(float);
    float *a = pl_alloc_floats(n), *b = pl_alloc_floats(n), *c = pl_alloc_floats(n);
    printf("test,threads,mib_per_array,gb_per_s\n");
    printf("triad,1,%ld,%.1f\n", mib, measure(a, b, c, n, 1));
    if (max_t > 1) printf("triad,%d,%ld,%.1f\n", max_t, mib, measure(a, b, c, n, max_t));
    free(a); free(b); free(c);
    return 0;
}
