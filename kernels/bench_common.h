/* Helpers shared by the benchmark programs (bench_matmul, bench_softmax). */
#ifndef PL_BENCH_COMMON_H
#define PL_BENCH_COMMON_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static inline double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct { double best, median; } timing;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Best is the least-disturbed run; median shows how noisy the machine was.
 * Sorts t in place. */
static inline timing summarize(double *t, int reps) {
    qsort(t, reps, sizeof(double), cmp_double);
    timing out = {t[0], reps % 2 ? t[reps / 2] : 0.5 * (t[reps / 2 - 1] + t[reps / 2])};
    return out;
}

/* Writes '#' comment lines describing the machine and build, so a CSV file
 * always says where its numbers came from. Readers skip lines starting '#'. */
static inline void print_machine_info(void) {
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
#ifdef PL_COMMIT
    printf("# commit: %s\n", PL_COMMIT);
#endif
    printf("# cpu: %s\n", model);
    printf("# online_cpus: %ld\n", sysconf(_SC_NPROCESSORS_ONLN));
#ifdef __VERSION__
    printf("# compiler: %s\n", __VERSION__);
#endif
#ifdef PL_CFLAGS
    printf("# cflags: %s\n", PL_CFLAGS);
#endif
}

/* True if name appears as a whole entry in the comma-separated list. */
static inline int in_list(const char *list, const char *name) {
    size_t len = strlen(name);
    for (const char *p = list; *p;) {
        size_t seg = strcspn(p, ",");
        if (seg == len && strncmp(p, name, len) == 0) return 1;
        p += seg + (p[seg] == ',');
    }
    return 0;
}

/* Checks that every entry of a comma-separated list is one of names[]
 * (NULL-terminated), so a typo is not silently skipped. Returns 1 if all
 * are known; otherwise prints the first unknown one and returns 0. */
static inline int all_known(const char *list, const char *const *names) {
    for (const char *p = list; *p;) {
        size_t seg = strcspn(p, ",");
        int found = 0;
        for (const char *const *n = names; *n; n++)
            if (strlen(*n) == seg && strncmp(p, *n, seg) == 0) found = 1;
        if (!found) {
            fprintf(stderr, "unknown kernel '%.*s'\n", (int)seg, p);
            return 0;
        }
        p += seg + (p[seg] == ',');
    }
    return 1;
}
#endif
