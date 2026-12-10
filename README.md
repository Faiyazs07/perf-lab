# PerfLab

A CPU performance-engineering lab: hand-optimized C/C++ kernels, a benchmark harness, a profiler trace analyzer, and CI that catches performance regressions.

> **Status: in progress.** The matmul kernels (scalar, cache-blocked, AVX2, multithreaded), the OpenBLAS baseline and the roofline tooling work today. Everything else is listed in the roadmap and checked off as it lands. Results are only added here once they are measured.

## Why

Most ML runtime is spent in a handful of kernels (matmul, softmax, attention). This project works through how those kernels get fast on real hardware, and builds the tooling to measure and explain the results.

## What's here

| Part | What it does | Status |
|---|---|---|
| `kernels/` | Matmul variants in C, checked against a double-precision reference; peak FLOP/s and bandwidth probes | matmul done |
| `scripts/` | Size sweeps, tile-size tuning, thread scaling, roofline chart | done for matmul |
| `bench/` | Python harness that runs kernels and small PyTorch models | planned |
| `analyzer/` | Parses PyTorch profiler traces, flags idle gaps and memory-bound ops, WebGL timeline | planned |
| `.github/workflows/` | Builds, tests (plus ASan/UBSan and TSan) and benchmarks on every push and PR | regression gate planned |

## Quick start

```bash
make test           # correctness tests (also: make asan, make tsan)
make bench          # builds and runs a 512x512 benchmark
make bench N=1024   # bigger size
./bin/bench_matmul -n 1024 -r 5 -k ikj   # one kernel, five timed runs
make roofline       # measure peak FLOP/s and bandwidth, draw results/roofline_*.svg
```

OpenBLAS kernels are included automatically when `cblas.h` is installed (`apt install libopenblas-dev`); build with `BLAS=0` to leave them out.

Output is CSV: kernel, size, repetitions, best and median time, GFLOPS (from the best time), and the max error against the reference (`ikj`) result. The run exits non-zero if any kernel is wrong.

## Roadmap

- [x] Naive matmul + correctness check
- [x] Loop reordering (i-k-j) for unit-stride access
- [x] Cache blocking
- [x] SIMD (AVX2) inner loop
- [x] Packed 6x16 register-blocked AVX2 micro-kernel
- [x] Multithreading with POSIX threads
- [x] OpenBLAS baseline and roofline chart (percent of CPU peak)
- [ ] Softmax kernel
- [ ] PyTorch profiler trace analyzer
- [ ] WebGL timeline viewer
- [ ] CI regression gate (fail PRs that get slower) and results dashboard

## Results

Every number below comes from a saved receipt in [`benchmarks/`](benchmarks/INDEX.md):
the full CSV with the commit it was built from, the command, the CPU, compiler
and flags. Receipts are recorded with `scripts/record.py`, which refuses to
measure uncommitted code.

Machine: the development container, not a dedicated benchmark machine. Intel
Xeon @ 2.1 GHz, 4 vCPUs (AVX-512 capable), gcc 13.3 `-O2 -march=native`,
OpenBLAS 0.3.26 (Cooperlake core). Run-to-run noise here is about ±15%.

Matmul, n = 1024, best of 7, commit `47d9d95`
([1 thread](benchmarks/2026-12-10_47d9d9545694_matmul-1thread.csv),
[4 threads](benchmarks/2026-12-10_47d9d9545694_matmul-4threads.csv)):

| Kernel | Threads | GFLOP/s | vs ikj |
|---|---|---|---|
| naive | 1 | 0.74 | 0.14x |
| ikj (loop reorder) | 1 | 5.2 | 1x |
| blocked (scalar) | 1 | 4.7 | 0.9x |
| avx2_blocked | 1 | 29.0 | 5.6x |
| avx2_packed (6x16 micro-kernel) | 1 | 80.5 | 15.4x |
| openblas | 1 | 152.3 | 29.2x |
| avx2_packed_mt | 4 | 293.9 | 56.3x |
| openblas_mt | 4 | 557.6 | 106.8x |

What the numbers say:
- **ikj is the baseline**, not naive. Naive reads B down a column and its
  speed varies 2x between runs (0.31 to 0.74 GFLOP/s across receipts), so
  ratios against it are unstable.
- **Scalar cache blocking does not help on this CPU** (0.9x): the scalar loop
  is limited by compute, not by cache misses. Blocking pays off once the
  inner loop is vectorized.
- **The packed micro-kernel is the big step** (avx2_blocked → avx2_packed,
  2.8x): it keeps a 6x16 block of C in registers instead of reloading it.
- **Threads scale 3.7x on 4 vCPUs.**
- **OpenBLAS is still about 1.9x faster** because it uses 16-wide AVX-512
  FMAs on this CPU; these kernels use 8-wide AVX2.

Peak AVX2 FMA throughput ([receipt](benchmarks/2026-12-10_47d9d9545694_peak-flops.csv))
was 89.4 GFLOP/s on one core and 363.8 on four in the same session, which puts
avx2_packed at 90% and avx2_packed_mt at 81% of peak. The peak probe itself
varies with the CPU's turbo clock (up to 130.7 GFLOP/s on one core in another
run); against that, avx2_packed is at 62%.
