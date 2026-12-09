/* Times each matmul variant, checks it against the naive result, prints CSV. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <unistd.h>
#include "matmul.h"
#include "alloc.h"

typedef void (*kernel_fn)(int, const float *, const float *, float *);

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct { double best, median; } timing;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Best is the least-disturbed run; median shows how noisy the machine was. */
static timing time_kernel(kernel_fn f, int n, const float *A, const float *B, float *C, int reps) {
    double *t = malloc(sizeof(double) * reps);
    f(n, A, B, C); /* warm-up: faults in pages and fills caches before timing */
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        f(n, A, B, C);
        t[r] = now_sec() - t0;
    }
    qsort(t, reps, sizeof(double), cmp_double);
    timing out = {t[0], reps % 2 ? t[reps / 2] : 0.5 * (t[reps / 2 - 1] + t[reps / 2])};
    free(t);
    return out;
}

/* Writes '#' comment lines describing the machine and build, so a CSV file
 * always says where its numbers came from. Readers skip lines starting '#'. */
static void print_machine_info(void) {
    char model[256] = "unknown";
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof line, f)) {
            if (strncmp(line, "model name", 10) == 0) {
                char *v = strchr(line, ':');
                if (v) {
                    v += 1 + (v[1] == ' ');
                    v[strcspn(v, "\n")] = 0;
                    snprintf(model, sizeof model, "%s", v);
                }
                break;
            }
        }
        fclose(f);
    }
    printf("# cpu: %s\n", model);
    printf("# online_cpus: %ld\n", sysconf(_SC_NPROCESSORS_ONLN));
#ifdef __VERSION__
    printf("# compiler: %s\n", __VERSION__);
#endif
#ifdef PL_CFLAGS
    printf("# cflags: %s\n", PL_CFLAGS);
#endif
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 512;
    int reps = argc > 2 ? atoi(argv[2]) : 3;
    if (n < 1 || n > 16384 || reps < 1) {
        fprintf(stderr, "usage: %s [n (1..16384)] [reps (>=1)]\n", argv[0]);
        return 2;
    }
    size_t nn = (size_t)n * n;
    float *A = pl_alloc_floats(nn), *B = pl_alloc_floats(nn);
    float *ref = pl_alloc_floats(nn), *C = pl_alloc_floats(nn);
    srand(42);
    for (int i = 0; i < n * n; i++) { A[i] = rand() / (float)RAND_MAX; B[i] = rand() / (float)RAND_MAX; }

    struct { const char *name; kernel_fn f; } k[] = {
        {"naive", matmul_naive},
        {"ikj", matmul_ikj},
    };
    matmul_naive(n, A, B, ref);
    double flops = 2.0 * n * n * (double)n;
    /* Inputs are in [0, 1], so each output is about n/4 and float rounding error
     * grows with both the magnitude and the length of the sum: scale by n*n. */
    float tol = 1e-6f * n * n + 1e-6f;
    int bad = 0;
    print_machine_info();
    printf("kernel,n,reps,best_s,median_s,gflops,max_abs_err\n");
    for (unsigned i = 0; i < sizeof k / sizeof k[0]; i++) {
        timing tm = time_kernel(k[i].f, n, A, B, C, reps);
        float err = 0;
        for (int j = 0; j < n * n; j++) { float d = fabsf(C[j] - ref[j]); if (d > err) err = d; }
        printf("%s,%d,%d,%.6f,%.6f,%.3f,%.2e\n", k[i].name, n, reps, tm.best, tm.median,
               flops / tm.best / 1e9, err);
        if (!(err <= tol)) {
            fprintf(stderr, "%s: max error %.2e exceeds %.2e\n", k[i].name, err, tol);
            bad = 1;
        }
    }
    free(A); free(B); free(ref); free(C);
    return bad;
}
