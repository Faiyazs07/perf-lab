/* Thread count for the multithreaded (*_mt) kernels. Set explicitly with
 * pl_set_threads, else the PL_THREADS environment variable, else the number
 * of online CPUs. */
#ifndef PL_THREADS_H
#define PL_THREADS_H
void pl_set_threads(int t);
int pl_threads(void);
#endif
