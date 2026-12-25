/* Stable C API for calling kernels by name, used by the Python bindings
 * (bench/perflab). Plain ints and pointers only, so ctypes needs no struct
 * definitions and the registries can change freely.
 *
 * Run functions return 0 on success, -1 for an unknown kernel name and -2 if
 * the kernel needs instructions this CPU lacks. */
#ifndef PL_API_H
#define PL_API_H

int pl_matmul_count(void);
const char *pl_matmul_name(int i); /* NULL if out of range */
int pl_matmul_available(const char *name); /* 1, 0, or -1 if unknown */
int pl_matmul_run(const char *name, int n, const float *A, const float *B, float *C);

int pl_softmax_count(void);
const char *pl_softmax_name(int i);
int pl_softmax_available(const char *name);
int pl_softmax_run(const char *name, int rows, int cols, const float *x, float *y);

void pl_set_threads(int t);
int pl_threads(void);
#endif
