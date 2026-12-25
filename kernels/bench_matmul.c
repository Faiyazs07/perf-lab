/* Times each matmul variant, checks it against the reference result, prints CSV. */
#include <math.h>
#include "bench_common.h"
#include "matmul.h"
#include "alloc.h"
#ifdef PL_HAVE_BLAS
#include <cblas.h>
#endif

/* Times one kernel: an untimed warm-up run (faults in pages, fills caches),
 * then reps timed runs. */
static timing time_kernel(matmul_fn f, int n, const float *A, const float *B, float *C, int reps) {
    double *t = malloc(sizeof(double) * reps);
    f(n, A, B, C);
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        f(n, A, B, C);
        t[r] = now_sec() - t0;
    }
    timing out = summarize(t, reps);
    free(t);
    return out;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [-n size] [-r reps] [-t threads] [-k kernel[,kernel...]]\n"
            "  -n  matrix size, 1..16384 (default 512)\n"
            "  -r  timed repetitions per kernel (default 3)\n"
            "  -t  threads for *_mt kernels (default: PL_THREADS or all CPUs)\n"
            "  -k  comma-separated kernels to run (default: all)\n"
            "kernels:", prog);
    for (const matmul_kernel *k = matmul_kernels; k->name; k++) fprintf(stderr, " %s", k->name);
    fprintf(stderr, "\n");
}

int main(int argc, char **argv) {
    int n = 512, reps = 3, opt;
    const char *only = NULL;
    while ((opt = getopt(argc, argv, "n:r:t:k:h")) != -1) {
        switch (opt) {
        case 'n': n = atoi(optarg); break;
        case 'r': reps = atoi(optarg); break;
        case 'k': only = optarg; break;
        case 't':
            if (atoi(optarg) < 1) { usage(argv[0]); return 2; }
            pl_set_threads(atoi(optarg));
            break;
        default: usage(argv[0]); return opt == 'h' ? 0 : 2;
        }
    }
    if (optind != argc || n < 1 || n > 16384 || reps < 1) { usage(argv[0]); return 2; }
    if (only) {
        const char *names[64];
        int count = 0;
        for (const matmul_kernel *k = matmul_kernels; k->name && count < 63; k++) names[count++] = k->name;
        names[count] = NULL;
        if (!all_known(only, names)) { usage(argv[0]); return 2; }
    }
    size_t nn = (size_t)n * n;
    float *A = pl_alloc_floats(nn), *B = pl_alloc_floats(nn);
    float *ref = pl_alloc_floats(nn), *C = pl_alloc_floats(nn);
    srand(42);
    for (int i = 0; i < n * n; i++) { A[i] = rand() / (float)RAND_MAX; B[i] = rand() / (float)RAND_MAX; }

    /* Reference result. ikj is used rather than naive because naive takes
     * seconds at n >= 1024 (column-stride reads of B); ikj is itself checked
     * against a double-precision reference by tests/test_matmul.c. */
    matmul_ikj(n, A, B, ref);
    double flops = 2.0 * n * n * (double)n;
    /* Inputs are in [0, 1], so each output is about n/4 and float rounding error
     * grows with both the magnitude and the length of the sum: scale by n*n. */
    float tol = 1e-6f * n * n + 1e-6f;
    int bad = 0;
    print_machine_info();
#ifdef PL_HAVE_BLAS
    /* OpenBLAS picks a kernel per CPU at run time; record which one. */
    printf("# openblas: %s (core %s)\n", openblas_get_config(), openblas_get_corename());
#endif
    printf("# threads: %d\n", pl_threads());
    printf("kernel,n,reps,best_s,median_s,gflops,max_abs_err\n");
    for (const matmul_kernel *k = matmul_kernels; k->name; k++) {
        if (only && !in_list(only, k->name)) continue;
        if (!matmul_kernel_available(k)) {
            fprintf(stderr, "skipping %s: not supported on this CPU\n", k->name);
            continue;
        }
        timing tm = time_kernel(k->fn, n, A, B, C, reps);
        float err = 0;
        for (int j = 0; j < n * n; j++) { float d = fabsf(C[j] - ref[j]); if (d > err) err = d; }
        printf("%s,%d,%d,%.6f,%.6f,%.3f,%.2e\n", k->name, n, reps, tm.best, tm.median,
               flops / tm.best / 1e9, err);
        if (!(err <= tol)) {
            fprintf(stderr, "%s: max error %.2e exceeds %.2e\n", k->name, err, tol);
            bad = 1;
        }
    }
    free(A); free(B); free(ref); free(C);
    return bad;
}
