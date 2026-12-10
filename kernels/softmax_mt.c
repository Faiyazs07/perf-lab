/* Multithreaded softmax: rows are independent, so each thread runs a
 * single-threaded kernel on a contiguous block of rows. No locks: threads
 * write disjoint rows, and pl_threads() caps the thread count. */
#include <pthread.h>
#include <stddef.h>
#include "softmax.h"

typedef struct {
    softmax_fn fn;
    int rows, cols;
    const float *x;
    float *y;
} rows_job;

static void *run_rows(void *arg) {
    rows_job *j = arg;
    j->fn(j->rows, j->cols, j->x, j->y);
    return NULL;
}

static void parallel_rows(softmax_fn fn, int rows, int cols, const float *x, float *y) {
    int t = pl_threads();
    if (t > rows) t = rows;
    if (t <= 1) { fn(rows, cols, x, y); return; }
    pthread_t tid[t];
    rows_job job[t];
    for (int i = 0; i < t; i++) {
        /* The first rows % t threads take one extra row. */
        int r0 = i * (rows / t) + (i < rows % t ? i : rows % t);
        int n = rows / t + (i < rows % t);
        size_t off = (size_t)r0 * cols;
        job[i] = (rows_job){fn, n, cols, x + off, y + off};
    }
    for (int i = 1; i < t; i++) pthread_create(&tid[i], NULL, run_rows, &job[i]);
    run_rows(&job[0]);
    for (int i = 1; i < t; i++) pthread_join(tid[i], NULL);
}

void softmax_avx2_3pass_mt(int rows, int cols, const float *x, float *y) {
    parallel_rows(softmax_avx2_3pass, rows, cols, x, y);
}
