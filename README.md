# PerfLab

A CPU performance-engineering lab: hand-optimized C/C++ kernels, a benchmark harness, a profiler trace analyzer, and CI that catches performance regressions.

> **Status: in progress.** The naive and loop-reordered matmul kernels and the benchmark below work today. Everything else is listed in the roadmap and checked off as it lands. Results are only added here once they are measured.

## Why

Most ML runtime is spent in a handful of kernels (matmul, softmax, attention). This project works through how those kernels get fast on real hardware, and builds the tooling to measure and explain the results.

## What's here

| Part | What it does | Status |
|---|---|---|
| `kernels/` | Matmul variants in C, checked against a reference result | naive + ikj done |
| `bench/` | Python harness that runs kernels and small PyTorch models | planned |
| `analyzer/` | Parses PyTorch profiler traces, flags idle gaps and memory-bound ops, WebGL timeline | planned |
| `.github/workflows/` | Builds and benchmarks on every push and PR | basic version done |

## Quick start

```bash
make bench          # builds and runs a 512x512 benchmark
make bench N=1024   # bigger size
./bin/bench_matmul -n 1024 -r 5 -k ikj   # one kernel, five timed runs
```

Output is CSV: kernel, size, repetitions, best and median time, GFLOPS (from the best time), and the max error against the reference (`ikj`) result. The run exits non-zero if any kernel is wrong.

## Roadmap

- [x] Naive matmul + correctness check
- [x] Loop reordering (i-k-j) for unit-stride access
- [ ] Cache blocking
- [ ] SIMD (AVX2) inner loop
- [ ] Multithreading with POSIX threads
- [ ] OpenBLAS baseline and roofline chart (percent of CPU peak)
- [ ] Softmax kernel
- [ ] PyTorch profiler trace analyzer
- [ ] WebGL timeline viewer
- [ ] CI regression gate (fail PRs that get slower) and results dashboard

## Results

Filled in as each step is measured, with the machine and compiler flags used.

| Kernel | Size | GFLOPS | Speedup vs naive |
|---|---|---|---|
| | | | |
