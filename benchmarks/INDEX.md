# Benchmark receipts

Each row is one saved run. The CSV holds the full output, including the CPU,
compiler, flags and thread count. Runs recorded on the development container
share its hardware with other workloads, so expect about ±15% run-to-run noise.

On 2026-12-22 the commit author metadata was rewritten across the branch's
history. That changed every commit hash, so the
hashes in these receipts, their file names and the docs were rewritten to the
new hashes in the same pass. The code in every commit and every measured
number are unchanged.

| Date (UTC) | Commit | Label | Command | Best result | File |
|---|---|---|---|---|---|
| 2026-12-10 | `43f4568daa24` | baseline-naive-ikj | `./bin/bench_matmul 1024 5` | ikj: 4.9 GFLOP/s | [2026-12-10_43f4568daa24_baseline-naive-ikj.csv](2026-12-10_43f4568daa24_baseline-naive-ikj.csv) |
| 2026-12-10 | `501ce3e17af6` | cache-blocking | `./bin/bench_matmul -n 1024 -r 5` | ikj: 4.9 GFLOP/s | [2026-12-10_501ce3e17af6_cache-blocking.csv](2026-12-10_501ce3e17af6_cache-blocking.csv) |
| 2026-12-10 | `e7753e7293e9` | avx2-blocked | `./bin/bench_matmul -n 1024 -r 5` | avx2_blocked: 24.0 GFLOP/s | [2026-12-10_e7753e7293e9_avx2-blocked.csv](2026-12-10_e7753e7293e9_avx2-blocked.csv) |
| 2026-12-10 | `4cb149799f18` | avx2-packed-6x16 | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed: 77.5 GFLOP/s | [2026-12-10_4cb149799f18_avx2-packed-6x16.csv](2026-12-10_4cb149799f18_avx2-packed-6x16.csv) |
| 2026-12-10 | `7e5ae41a9f75` | avx2-packed-mc48 | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed: 77.7 GFLOP/s | [2026-12-10_7e5ae41a9f75_avx2-packed-mc48.csv](2026-12-10_7e5ae41a9f75_avx2-packed-mc48.csv) |
| 2026-12-10 | `03c7b689f7a1` | pthreads | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed_mt: 295.1 GFLOP/s | [2026-12-10_03c7b689f7a1_pthreads.csv](2026-12-10_03c7b689f7a1_pthreads.csv) |
| 2026-12-10 | `0efc98dbbfa9` | openblas-baseline | `./bin/bench_matmul -n 1024 -r 5` | openblas_mt: 554.9 GFLOP/s | [2026-12-10_0efc98dbbfa9_openblas-baseline.csv](2026-12-10_0efc98dbbfa9_openblas-baseline.csv) |
| 2026-12-10 | `2369410f72eb` | matmul-1thread | `./bin/bench_matmul -n 1024 -r 7 -t 1 -k naive,ikj,blocked,avx2_blocked,avx2_packed,openblas` | openblas: 152.3 GFLOP/s | [2026-12-10_2369410f72eb_matmul-1thread.csv](2026-12-10_2369410f72eb_matmul-1thread.csv) |
| 2026-12-10 | `2369410f72eb` | matmul-4threads | `./bin/bench_matmul -n 1024 -r 7 -k avx2_packed_mt,openblas_mt` | openblas_mt: 557.6 GFLOP/s | [2026-12-10_2369410f72eb_matmul-4threads.csv](2026-12-10_2369410f72eb_matmul-4threads.csv) |
| 2026-12-10 | `2369410f72eb` | peak-flops | `./bin/peak` | avx512_fma: 658.0 GFLOP/s | [2026-12-10_2369410f72eb_peak-flops.csv](2026-12-10_2369410f72eb_peak-flops.csv) |
| 2026-12-10 | `4d74e8fb4199` | softmax-avx2-3pass | `./bin/bench_softmax -m 4096 -n 4096 -r 7` | avx2_3pass: 8.6 GB/s | [2026-12-10_4d74e8fb4199_softmax-avx2-3pass.csv](2026-12-10_4d74e8fb4199_softmax-avx2-3pass.csv) |
| 2026-12-10 | `b887065a99ac` | softmax-1thread-4096 | `./bin/bench_softmax -m 4096 -n 4096 -r 7 -t 1` | avx2_3pass_mt: 8.6 GB/s | [2026-12-10_b887065a99ac_softmax-1thread-4096.csv](2026-12-10_b887065a99ac_softmax-1thread-4096.csv) |
| 2026-12-10 | `b887065a99ac` | softmax-mt-512MiB | `./bin/bench_softmax -m 16384 -n 8192 -r 5 -k avx2_3pass,avx2_3pass_mt` | avx2_3pass_mt: 32.7 GB/s | [2026-12-10_b887065a99ac_softmax-mt-512MiB.csv](2026-12-10_b887065a99ac_softmax-mt-512MiB.csv) |
| 2026-12-10 | `b887065a99ac` | stream-bandwidth | `./bin/stream` | triad: 38.5 GB/s | [2026-12-10_b887065a99ac_stream-bandwidth.csv](2026-12-10_b887065a99ac_stream-bandwidth.csv) |
| 2026-12-16 | `91394be510bf` | vs-numpy-torch-run1 | `python3 bench/compare.py` | matmul torch: 443.5 GFLOP/s; softmax perflab:avx2_3pass_mt: 14.3 GB/s | [2026-12-16_91394be510bf_vs-numpy-torch-run1.csv](2026-12-16_91394be510bf_vs-numpy-torch-run1.csv) |
| 2026-12-16 | `91394be510bf` | vs-numpy-torch-run2 | `python3 bench/compare.py` | matmul torch: 551.5 GFLOP/s; softmax perflab:avx2_3pass_mt: 18.3 GB/s | [2026-12-16_91394be510bf_vs-numpy-torch-run2.csv](2026-12-16_91394be510bf_vs-numpy-torch-run2.csv) |
| 2026-12-16 | `1d46b6a5dd41` | trace-corpus-60 | `python3 analyzer/scripts/corpus.py traces` |  | [2026-12-16_1d46b6a5dd41_trace-corpus-60.csv](2026-12-16_1d46b6a5dd41_trace-corpus-60.csv) |
| 2026-12-22 | `cb50a28959a2` | resnet18-b16-t4-idle-rerun | `python3 analyzer/scripts/corpus.py /tmp/rerun` |  | [2026-12-22_cb50a28959a2_resnet18-b16-t4-idle-rerun.csv](2026-12-22_cb50a28959a2_resnet18-b16-t4-idle-rerun.csv) |
| 2026-12-25 | `d0c0f9f84628` | perf-gate-catches-slowdown | `python3 scripts/perf_gate.py --base /tmp/perfgate/base-6b0a34c --head /tmp/perfgate/head-332dc7d --timing-rounds 0` |  | [2026-12-25_d0c0f9f84628_perf-gate-catches-slowdown.csv](2026-12-25_d0c0f9f84628_perf-gate-catches-slowdown.csv) |
