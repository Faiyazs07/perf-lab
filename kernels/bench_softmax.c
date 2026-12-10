/* Times each softmax kernel on a rows x cols matrix, checks it against the
 * 3-pass kernel, prints CSV.
 *
 * Softmax does a few flops per element but must read x and write y, so it is
 * usually limited by memory bandwidth. Throughput is reported as GB/s of
 * minimum traffic (4 bytes read + 4 bytes written per element), which can be
 * compared directly with bin/stream; kernels that read x twice move more
 * bytes than this counts. */
#include <math.h>
#include "alloc.h"
#include "bench_common.h"
#include "softmax.h"

static timing time_kernel(softmax_fn f, int rows, int cols, const float *x, float *y, int reps) {
    double *t = malloc(sizeof(double) * reps);
    f(rows, cols, x, y); /* warm-up */
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        f(rows, cols, x, y);
        t[r] = now_sec() - t0;
    }
    timing out = summarize(t, reps);
    free(t);
    return out;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [-m rows] [-n cols] [-r reps] [-t threads] [-k kernel[,kernel...]]\n"
            "  -m  rows (default 4096)\n"
            "  -n  columns (default 4096)\n"
            "  -r  timed repetitions per kernel (default 5)\n"
            "  -t  threads for *_mt kernels (default: PL_THREADS or all CPUs)\n"
            "  -k  comma-separated kernels to run (default: all)\n"
            "kernels:", prog);
    for (const softmax_kernel *k = softmax_kernels; k->name; k++) fprintf(stderr, " %s", k->name);
    fprintf(stderr, "\n");
}

int main(int argc, char **argv) {
    int rows = 4096, cols = 4096, reps = 5, opt;
    const char *only = NULL;
    while ((opt = getopt(argc, argv, "m:n:r:t:k:h")) != -1) {
        switch (opt) {
        case 'm': rows = atoi(optarg); break;
        case 'n': cols = atoi(optarg); break;
        case 'r': reps = atoi(optarg); break;
        case 'k': only = optarg; break;
        case 't':
            if (atoi(optarg) < 1) { usage(argv[0]); return 2; }
            pl_set_threads(atoi(optarg));
            break;
        default: usage(argv[0]); return opt == 'h' ? 0 : 2;
        }
    }
    if (optind != argc || rows < 1 || cols < 1 || (double)rows * cols > 1e9 || reps < 1) {
        usage(argv[0]);
        return 2;
    }
    if (only) {
        const char *names[64];
        int count = 0;
        for (const softmax_kernel *k = softmax_kernels; k->name && count < 63; k++) names[count++] = k->name;
        names[count] = NULL;
        if (!all_known(only, names)) { usage(argv[0]); return 2; }
    }

    size_t n = (size_t)rows * cols;
    float *x = pl_alloc_floats(n), *y = pl_alloc_floats(n), *ref = pl_alloc_floats(n);
    srand(42);
    for (size_t i = 0; i < n; i++) x[i] = 20.0f * rand() / (float)RAND_MAX - 10.0f;
    softmax_3pass(rows, cols, x, ref); /* checked against double precision by the tests */

    print_machine_info();
    printf("# threads: %d\n", pl_threads());
    printf("kernel,rows,cols,reps,best_s,median_s,gb_per_s,max_rel_err\n");
    int bad = 0;
    for (const softmax_kernel *k = softmax_kernels; k->name; k++) {
        if (only && !in_list(only, k->name)) continue;
        if (!softmax_kernel_available(k)) {
            fprintf(stderr, "skipping %s: not supported on this CPU\n", k->name);
            continue;
        }
        timing tm = time_kernel(k->fn, rows, cols, x, y, reps);
        double err = 0.0;
        for (size_t i = 0; i < n; i++) {
            double e = fabs((double)y[i] - ref[i]) / fmax(ref[i], 1e-30);
            if (!(e <= err)) err = e;
        }
        printf("%s,%d,%d,%d,%.6f,%.6f,%.2f,%.2e\n", k->name, rows, cols, reps, tm.best, tm.median,
               8.0 * n / tm.best / 1e9, err);
        if (!(err <= 1e-4)) {
            fprintf(stderr, "%s: max relative error %.2e exceeds 1e-4\n", k->name, err);
            bad = 1;
        }
    }
    free(x); free(y); free(ref);
    return bad;
}
