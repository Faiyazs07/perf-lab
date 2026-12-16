/* See api.h. Looks kernels up in the matmul and softmax registries. */
#include <stddef.h>
#include <string.h>
#include "api.h"
#include "matmul.h"
#include "softmax.h"

static const matmul_kernel *find_matmul(const char *name) {
    for (const matmul_kernel *k = matmul_kernels; k->name; k++)
        if (strcmp(k->name, name) == 0) return k;
    return NULL;
}

static const softmax_kernel *find_softmax(const char *name) {
    for (const softmax_kernel *k = softmax_kernels; k->name; k++)
        if (strcmp(k->name, name) == 0) return k;
    return NULL;
}

int pl_matmul_count(void) {
    int n = 0;
    while (matmul_kernels[n].name) n++;
    return n;
}

const char *pl_matmul_name(int i) {
    return i >= 0 && i < pl_matmul_count() ? matmul_kernels[i].name : NULL;
}

int pl_matmul_available(const char *name) {
    const matmul_kernel *k = find_matmul(name);
    return k ? matmul_kernel_available(k) : -1;
}

int pl_matmul_run(const char *name, int n, const float *A, const float *B, float *C) {
    const matmul_kernel *k = find_matmul(name);
    if (!k) return -1;
    if (!matmul_kernel_available(k)) return -2;
    k->fn(n, A, B, C);
    return 0;
}

int pl_softmax_count(void) {
    int n = 0;
    while (softmax_kernels[n].name) n++;
    return n;
}

const char *pl_softmax_name(int i) {
    return i >= 0 && i < pl_softmax_count() ? softmax_kernels[i].name : NULL;
}

int pl_softmax_available(const char *name) {
    const softmax_kernel *k = find_softmax(name);
    return k ? softmax_kernel_available(k) : -1;
}

int pl_softmax_run(const char *name, int rows, int cols, const float *x, float *y) {
    const softmax_kernel *k = find_softmax(name);
    if (!k) return -1;
    if (!softmax_kernel_available(k)) return -2;
    k->fn(rows, cols, x, y);
    return 0;
}
