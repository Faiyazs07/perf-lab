/* Thread-count setting shared by the multithreaded kernels. */
#include <stdlib.h>
#include <unistd.h>
#include "threads.h"

static int requested_threads; /* 0 = not set: use PL_THREADS or all CPUs */

void pl_set_threads(int t) { requested_threads = t > 0 ? t : 0; }

int pl_threads(void) {
    if (requested_threads > 0) return requested_threads;
    const char *env = getenv("PL_THREADS");
    if (env && atoi(env) > 0) return atoi(env);
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    return cpus > 0 ? (int)cpus : 1;
}
