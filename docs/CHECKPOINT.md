# Checkpoint 1: kernels, a trace analyzer, a CI gate and a live demo

**[Live demo](https://faiyazs07.github.io/perf-lab/)**: the headline numbers, charts and an interactive WebGL
timeline of the traces below.

A one-page summary of where PerfLab stands. Every number links to a receipt in
[`benchmarks/`](../benchmarks/INDEX.md): the CSV output plus the commit it was
built from, the command, CPU, compiler and flags.

Machine: a shared cloud container (Intel Xeon @ 2.1 GHz, 4 vCPUs, gcc 13.3),
not a dedicated benchmark box. Single-thread results repeat within about 15%,
multithreaded within about 35%.

## 1. Matrix multiply: 56x faster than a straightforward loop

![Matmul GFLOP/s per optimization step](img/matmul_ladder.svg)

| Step | GFLOP/s | vs i-k-j loop |
|---|---:|---:|
| Loop reorder (i-k-j), the baseline | 5.2 | 1x |
| AVX2 SIMD + cache blocking | 29.0 | 5.6x |
| Packed 6x16 register micro-kernel | 80.5 | 15x |
| + 4 threads | 293.9 | 56x |
| OpenBLAS, 4 threads (reference) | 557.6 | 107x |

[1-thread receipt](../benchmarks/2026-12-10_2369410f72eb_matmul-1thread.csv),
[4-thread receipt](../benchmarks/2026-12-10_2369410f72eb_matmul-4threads.csv).
The packed kernel reaches 90% of the AVX2 FMA peak measured in the same
session ([receipt](../benchmarks/2026-12-10_2369410f72eb_peak-flops.csv)).
It is still about half of OpenBLAS, which uses AVX-512 on this CPU and much
more tuning.

What didn't work, and is kept on record: scalar cache blocking alone is
*slower* than the reordered loop (0.9x). Blocking pays off only once the inner
loop is vectorized.

## 2. Softmax: within 15% of memory bandwidth

- AVX2 softmax with a vectorized `exp`: 8.60 GB/s vs 1.19 GB/s scalar on one
  thread, a 7.2x speedup
  ([receipt](../benchmarks/2026-12-10_b887065a99ac_softmax-1thread-4096.csv)).
- Multithreaded on a 512 MiB input: 32.7 GB/s, which is 85% of the 38.5 GB/s
  STREAM triad bandwidth measured on the same machine
  ([softmax](../benchmarks/2026-12-10_b887065a99ac_softmax-mt-512MiB.csv),
  [bandwidth](../benchmarks/2026-12-10_b887065a99ac_stream-bandwidth.csv)).
- From Python, 1.5-2.0x faster than `torch.softmax` and 9-12x faster than
  NumPy at 4096x4096
  ([run 1](../benchmarks/2026-12-16_91394be510bf_vs-numpy-torch-run1.csv),
  [run 2](../benchmarks/2026-12-16_91394be510bf_vs-numpy-torch-run2.csv)).
- Found and fixed along the way: summing a 4-million-element row in float
  lost accuracy (relative error up to 3e-3). A test tolerance had hidden it.
  The kernel now does blocked summation in double, at no measured speed cost.

## 3. Trace analyzer: 60 PyTorch traces from 10 models

`perftrace` reads PyTorch profiler traces, rebuilds the operator call tree,
finds idle gaps, and classifies each operator as memory- or compute-bound.
The trace has shapes but no FLOP counts, so FLOPs and bytes are estimated from
the input shapes. The ridge point comes from this machine's measured peak and
bandwidth.

![Memory-bound share of operator time per model](img/memory_bound_by_model.svg)

The corpus covers ResNet-18/50, MobileNetV3, EfficientNet-B0, ConvNeXt-T,
ViT-B/16, BERT, DistilBERT, GPT-2 and T5-small, at batch 1/4/16 on 1/4
threads. Weights are random because pretrained checkpoints can't be downloaded
here; the operators and shapes are the same either way
([receipt](../benchmarks/2026-12-16_1d46b6a5dd41_trace-corpus-60.csv)).

- Transformers spend 83-89% of operator time in matmul (`addmm`); only 3-7%
  is memory-bound.
- Mobile CNNs are the opposite: MobileNetV3 is 81-100% memory-bound and
  EfficientNet-B0 71-80%. Their depthwise convolutions do too little math per
  byte to use the CPU's FLOPs.
- The memory-bound hot spot differs per model (`max_pool2d`/`batch_norm` in
  ResNets, `gelu` in BERT and ViT, `mul` in GPT-2). These are the fusion
  candidates.
- Warm-up matters. A cold ResNet-18 trace showed a 5 ms idle gap that vanished
  after warm-up. A 25%-idle outlier was rerun three times and read 3.6-4.9%,
  so it was machine noise
  ([receipt](../benchmarks/2026-12-22_cb50a28959a2_resnet18-b16-t4-idle-rerun.csv)).
- Open: EfficientNet-B0 on 1 thread falls back to PyTorch's slow convolution
  path at batch 1 and 4. Not explained yet.

## 4. A CI gate that fails slower code

Every pull request is benchmarked against its base, and the `perf-gate` job
fails it if any kernel gets more than 5% more expensive. It gates on
instruction counts from Valgrind, which are exact from run to run. Wall-clock
time on a shared runner is too noisy for a 5% line: two identical builds
differed by up to 12% (AVX2 kernels) and 23% (threaded kernels). Timings are
still reported next to the counts ([how and why](PERF_GATE.md)).

To check that it works, a commit shrank the packed kernel's K tile from 256 to
64. The gate failed it in CI at +5.58% instructions on `avx2_packed`, and
locally at +5.87% ([receipt](../benchmarks/2026-12-25_d0c0f9f84628_perf-gate-catches-slowdown.csv)). The change was then reverted.

## 5. Live trace viewer

The [results site](https://faiyazs07.github.io/perf-lab/) draws every operator of four of the traces
(ResNet-18, MobileNetV3, BERT, GPT-2) with WebGL instancing, colored
compute- or memory-bound against the measured roofline, with idle gaps
marked. Visitors can open their own PyTorch trace; it is parsed in the
browser, never uploaded, and its idle percentage matches `perftrace` on the
same file (5.5% for ResNet-18). Every number on the site is read from the
receipts by `scripts/build_site.py`.

## How it's kept honest

- No number goes in the README until a receipt exists. `scripts/record.py`
  refuses to measure uncommitted code.
- Every kernel is checked against a double-precision reference. Tests also
  run under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer
  in CI on every push.
- When a receipt contradicted an earlier claim, the claim was corrected in a
  new commit, not rewritten. For example, an MC tile-size change measured
  2-3% faster, not the 10-15% first written.

## Next

1. An AVX-512 micro-kernel, to close the gap with OpenBLAS on this CPU.
2. Fused memory-bound operators (the analyzer's top candidates: `gelu`,
   `batch_norm`, `max_pool2d`), measured against PyTorch's.
3. An attention kernel built from the matmul and softmax pieces.
