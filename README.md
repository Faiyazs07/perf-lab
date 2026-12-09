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

Measured on the development container, not a dedicated benchmark machine: an
Intel Xeon @ 2.1 GHz (4 vCPUs, AVX-512 capable), gcc 13.3 `-O2 -march=native`,
OpenBLAS 0.3.26 (Cooperlake core). n = 1024, best of 5. Run-to-run noise on
this machine is about ±15%, so treat these as approximate.

| Kernel | Threads | GFLOP/s | vs naive | vs ikj | % of AVX2 peak |
|---|---|---|---|---|---|
| naive | 1 | 0.31 | 1x | | |
| ikj (loop reorder) | 1 | 5.3 | 17x | 1x | 5% |
| blocked | 1 | 6.1 | 20x | 1.1x | 6% |
| avx2_blocked | 1 | 26.0 | 85x | 4.9x | 26% |
| avx2_packed (6x16 micro-kernel) | 1 | 80.2 | 261x | 15x | 79% |
| openblas | 1 | 126.3 | 411x | 24x | (uses AVX-512) |
| avx2_packed_mt | 4 | 268.3 | 874x | 50x | 66% |
| openblas_mt | 4 | 454.5 | 1480x | 85x | (uses AVX-512) |

Ceilings from `make roofline` on the same machine: AVX2 FMA peak 101 GFLOP/s on
one core (130 in other runs) and 409 on four; AVX-512 190 and 715; triad
bandwidth 11.2 GB/s on one thread and 43 GB/s on four. The "% of AVX2 peak"
column uses the ceiling from the same run (101 / 409); against the 130 GFLOP/s
seen in other runs, avx2_packed would be about 62%.

Notes:
- The naive kernel is unusually slow at n = 1024 because it reads B down a
  column; most of the speedup over naive is fixing that access pattern, which
  is why the table also compares with ikj.
- OpenBLAS is faster mainly because it uses 16-wide AVX-512 FMAs here; these
  kernels use 8-wide AVX2.
