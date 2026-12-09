# PerfLab plan

This is the working plan. Each phase lands as a series of small commits; every
commit builds and passes `make test`. A result is only written into the README
once it has been measured, together with the machine and flags that produced it.

## Goal

Learn and demonstrate how ML kernels get fast on real CPUs, and build the
tooling to measure, explain, and protect that performance:

1. **Kernels** – take matmul and softmax from naive code to cache-blocked,
   SIMD, multithreaded versions; compare with OpenBLAS and the machine's
   roofline.
2. **Analysis** – read PyTorch profiler traces from real models, flag idle
   gaps and memory-bound operators, and show them on a WebGL timeline.
3. **Guarding** – reproducible benchmarks in Docker, and a CI gate that fails a
   pull request which makes a kernel more than 5% slower.

## Phases

| # | Phase | Main pieces |
|---|---|---|
| 0 | Groundwork | license, `make test`, sanitizer build, aligned allocation, odd-size correctness tests, relative error check |
| 1 | Benchmark harness | warm-up, median and best time, size sweep, JSON output, CLI options, machine info |
| 2 | Cache blocking | blocked matmul, tile parameters, tile sweep script, packing |
| 3 | SIMD | AVX2/FMA inner loop, register-blocked micro-kernel, edge handling, runtime dispatch |
| 4 | POSIX threads | row partitioning, thread count setting, scaling study |
| 5 | Baseline and roofline | OpenBLAS sgemm, peak FLOP/s and bandwidth probes, roofline chart |
| 6 | Softmax | naive, stable, online, AVX2 with fast exp, threaded; accuracy vs double reference |
| 7 | Python harness (`bench/`) | ctypes bindings, pytest, comparison with PyTorch |
| 8 | Trace analyzer (`analyzer/`) | trace capture for 10 models, parser, idle gaps, memory-bound classification, CLI report |
| 9 | WebGL timeline | static viewer, pan/zoom, highlighted findings |
| 10 | Docker, CI gate, dashboard | pinned image, baseline, noise-aware comparison, 5% gate, GitHub Pages dashboard |
| 11 | NKI tie-in (optional) | softmax and matmul tile in NKI on the Neuron CPU simulator |
| 12 | Results and write-up | measured tables, charts, design notes |

## Rules

- One change per commit; the tree builds and tests pass after every commit.
- No result is claimed before it is measured.
- Benchmarks record the CPU model, core count, compiler, and flags.
