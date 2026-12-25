# PerfLab

A CPU performance-engineering lab: hand-optimized C/C++ kernels, a benchmark harness, a profiler trace analyzer, and CI that catches performance regressions.

**[Live demo](https://faiyazs07.github.io/perf-lab/)**: the results page and an interactive WebGL timeline of real PyTorch traces. **[Checkpoint 1](docs/CHECKPOINT.md)**: a one-page summary of the results.

> **Status: checkpoint 1.** The matmul and softmax kernels (scalar, AVX2, multithreaded), the OpenBLAS baseline, the roofline tooling, the benchmark receipts, the PyTorch trace analyzer, the WebGL timeline viewer, the results site and the CI performance gate work today. Results are only added here once they are measured.

## Why

Most ML runtime is spent in a handful of kernels (matmul, softmax, attention). This project works through how those kernels get fast on real hardware, and builds the tooling to measure and explain the results.

## What's here

| Part | What it does | Status |
|---|---|---|
| `kernels/` | Matmul and softmax variants in C, checked against double-precision references; vectorized exp; peak FLOP/s and bandwidth probes | matmul and softmax done |
| `benchmarks/` | Saved benchmark receipts: CSV + the commit that produced it | ongoing |
| `scripts/` | Size sweeps, tile-size tuning, thread scaling, roofline chart | done for matmul |
| `bench/` | Python bindings (ctypes) for every kernel, pytest suite, comparison with NumPy and PyTorch | done |
| `analyzer/` | `perftrace`: parses PyTorch profiler traces, flags idle gaps and memory-bound ops | done |
| `site/` | Results page and WebGL trace timeline, built from the receipts by `scripts/build_site.py` and published to [GitHub Pages](https://faiyazs07.github.io/perf-lab/) | done |
| `.github/workflows/` | Builds, tests (plus ASan/UBSan and TSan) and benchmarks on every push and PR; fails PRs that make a kernel over 5% more expensive ([how](docs/PERF_GATE.md)) | done |

## Quick start

```bash
make test           # correctness tests (also: make asan, make tsan)
make bench          # builds and runs a 512x512 benchmark
make bench-softmax  # softmax on a 4096x4096 matrix
make bench N=1024   # bigger size
./bin/bench_matmul -n 1024 -r 5 -k ikj   # one kernel, five timed runs
make roofline       # measure peak FLOP/s and bandwidth, draw results/roofline_*.svg
```

From Python (needs NumPy):

```bash
make lib                              # builds bin/libperflab.so
cd bench && python3 -m pytest -q      # bindings vs NumPy in float64
python3 bench/compare.py              # PerfLab vs NumPy (and PyTorch if installed)
```

```python
import numpy as np, perflab           # run from bench/, or pip install -e bench
a = np.random.rand(512, 512).astype(np.float32)
c = perflab.matmul(a, a, kernel="avx2_packed_mt")
y = perflab.softmax(a, kernel="avx2_3pass", out=a)   # in place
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
- [x] Softmax kernel (scalar, online, AVX2 with vectorized exp, multithreaded)
- [x] PyTorch profiler trace analyzer
- [x] WebGL timeline viewer ([live](https://faiyazs07.github.io/perf-lab/))
- [x] CI regression gate: fails PRs that make a kernel more than 5% more expensive ([why instruction counts](docs/PERF_GATE.md))
- [x] Results site built from the receipts ([live](https://faiyazs07.github.io/perf-lab/))

## Results

Every number below comes from a saved receipt in [`benchmarks/`](benchmarks/INDEX.md):
the full CSV with the commit it was built from, the command, the CPU, compiler
and flags. Receipts are recorded with `scripts/record.py`, which refuses to
measure uncommitted code.

Machine: the development container, not a dedicated benchmark machine. Intel
Xeon @ 2.1 GHz, 4 vCPUs (AVX-512 capable), gcc 13.3 `-O2 -march=native`,
OpenBLAS 0.3.26 (Cooperlake core). Run-to-run noise here is about ±15%.

Matmul, n = 1024, best of 7, commit `2369410`
([1 thread](benchmarks/2026-12-10_2369410f72eb_matmul-1thread.csv),
[4 threads](benchmarks/2026-12-10_2369410f72eb_matmul-4threads.csv)):

![Matmul GFLOP/s per optimization step](docs/img/matmul_ladder.svg)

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

Peak AVX2 FMA throughput ([receipt](benchmarks/2026-12-10_2369410f72eb_peak-flops.csv))
was 89.4 GFLOP/s on one core and 363.8 on four in the same session, which puts
avx2_packed at 90% and avx2_packed_mt at 81% of peak. The peak probe itself
varies with the CPU's turbo clock (up to 130.7 GFLOP/s on one core in another
run); against that, avx2_packed is at 62%.

### Softmax

Row-wise softmax, as in attention. Throughput is GB/s of minimum traffic
(read x once, write y once), so it compares directly with memory bandwidth.
Receipts: [1 thread](benchmarks/2026-12-10_b887065a99ac_softmax-1thread-4096.csv),
[1 vs 4 threads](benchmarks/2026-12-10_b887065a99ac_softmax-mt-512MiB.csv),
[bandwidth](benchmarks/2026-12-10_b887065a99ac_stream-bandwidth.csv), commit `b887065`.

| Kernel | Shape | Threads | GB/s |
|---|---|---|---|
| 3pass (scalar expf) | 4096 x 4096 | 1 | 1.19 |
| online (scalar) | 4096 x 4096 | 1 | 1.11 |
| avx2_3pass | 4096 x 4096 | 1 | 8.60 |
| avx2_online | 4096 x 4096 | 1 | 4.54 |
| avx2_3pass | 16384 x 8192 | 1 | 8.63 |
| avx2_3pass_mt | 16384 x 8192 | 4 | 32.70 |

Triad bandwidth in the same session: 10.9 GB/s on one thread, 38.5 GB/s on four.

What the numbers say:
- **Scalar softmax is compute-bound, not memory-bound** (1.2 GB/s against
  11 GB/s available). Library `expf` dominates, and the `fmaxf` max pass is
  a serial dependency chain that takes as long as the exp pass.
- **A vectorized exp is the main win** (7.2x): `exp256_ps` evaluates 8 exps
  per call to within 1.2e-7 relative error (about 1 ulp).
- **Online softmax is slower here** (4.5 vs 8.6 GB/s): it evaluates exp three
  times per element to save one pass over data that is already in cache. Its
  benefit shows up when fused into attention, not as a standalone kernel.
- **With 4 threads softmax becomes memory-bound**: 32.7 GB/s on a matrix
  larger than the L3, 85% of the measured triad bandwidth.
- **Long rows need careful summation.** Summing a 4M-column row into one
  float lost up to 0.3% accuracy. The scalar kernels now sum in double and
  the AVX2 kernels sum 1024-column blocks in float and add the blocks in
  double, keeping the error near 1e-6.

### From Python, next to NumPy and PyTorch

`bench/compare.py`, two runs at commit `91394be`
([run 1](benchmarks/2026-12-16_91394be510bf_vs-numpy-torch-run1.csv),
[run 2](benchmarks/2026-12-16_91394be510bf_vs-numpy-torch-run2.csv)).
PyTorch 2.16.0+cpu, NumPy 2.5.3, 4 threads each; every result is checked
against NumPy in float64. Each call allocates its output, as NumPy and
PyTorch do.

| Operation | Implementation | Run 1 | Run 2 |
|---|---|---|---|
| matmul 1024 (GFLOP/s) | perflab avx2_packed (1 thread) | 74.8 | 77.4 |
| | perflab avx2_packed_mt | 258.3 | 209.0 |
| | NumPy (OpenBLAS) | 301.3 | 407.9 |
| | PyTorch | 443.5 | 551.5 |
| softmax 4096x4096 (GB/s) | perflab avx2_3pass (1 thread) | 5.36 | 5.28 |
| | perflab avx2_3pass_mt | 14.29 | 18.29 |
| | NumPy | 1.53 | 1.52 |
| | PyTorch `torch.softmax` | 9.30 | 9.15 |

- PyTorch's matmul is 1.7-2.6x faster than PerfLab's threaded kernel: it
  uses AVX-512 on this CPU and a far more tuned GEMM.
- PerfLab's threaded softmax is 1.5-2.0x faster than `torch.softmax` here,
  and 9-12x faster than the NumPy expression.
- Multithreaded results vary by up to 35% between runs on this shared
  machine; single-threaded results agree within 4%.

### Trace analyzer: 60 PyTorch traces

`analyzer/` reads a PyTorch profiler trace, rebuilds the call tree, and reports
where time goes, the idle gaps between operators, and which operators are
memory-bound. The trace has input shapes but no FLOP counts, so FLOPs and
bytes are estimated per operator from the shapes, then compared with the
roofline measured on this machine (peak FLOP/s and STREAM bandwidth from the
receipts).

```
pip install -e analyzer
perftrace trace.json --receipts benchmarks --threads 4
python3 analyzer/scripts/capture.py --out traces      # 10 models x 6 configs
python3 analyzer/scripts/corpus.py traces             # one CSV row per trace
```

The corpus is ten open-source architectures (ResNet-18/50, MobileNetV3-Small,
EfficientNet-B0, ConvNeXt-T, ViT-B/16, BERT-base, DistilBERT, GPT-2, T5-small)
at batch 1, 4 and 16 on 1 and 4 threads: 60 traces, each of 3 inference
iterations after 3 warm-up runs. Weights are random because pretrained
checkpoints can't be downloaded here. The operators and shapes are the same.
Summary receipt:
[`trace-corpus-60`](benchmarks/2026-12-16_1d46b6a5dd41_trace-corpus-60.csv).

![Memory-bound share of operator time per model](docs/img/memory_bound_by_model.svg)

What it found:

- **Transformers are matmul-bound; mobile CNNs are memory-bound.** In BERT and
  DistilBERT, `addmm` takes 83-89% of operator self time and only 3-7% of
  classified time is memory-bound. MobileNetV3 (depthwise convolutions) is
  81-100% memory-bound, and EfficientNet-B0 is 71-80%.
- **The memory-bound op differs by model.** It is `max_pool2d` or
  `batch_norm` in ResNets, `gelu` in BERT and ViT, and `mul` in GPT-2 (its
  GELU is written as elementwise multiplies). These are the fusion candidates.
- **EfficientNet-B0 on 1 thread at batch 1 and 4 hits `_slow_conv2d_forward`**,
  PyTorch's fallback convolution path, as its top operator. On 4 threads and
  at batch 16 the same model uses oneDNN. This is not explained yet.
- **Warm-up matters for idle time.** A single cold ResNet-18 forward was 23%
  idle, with a 5 ms gap after `max_pool2d`. After warm-up the gap is gone and
  ResNet-18 idle time is 1-7%. One run at batch 16 on 4 threads read 25% idle.
  Three reruns read 3.6-4.9%
  ([receipt](benchmarks/2026-12-22_cb50a28959a2_resnet18-b16-t4-idle-rerun.csv)),
  so it was noise from the shared machine, not the model.
- Small models are dispatch-bound: MobileNetV3 at batch 1 is ~20% idle, and
  4 threads are no faster than 1 (10.6 vs 9.6 ms).

Limits: FLOP and byte counts are estimates (minimum traffic, nominal FLOPs per
elementwise op). Only operators with an estimator are classified. Timings come
from one capture on a shared 4-vCPU machine.

