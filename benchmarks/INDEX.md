# Benchmark receipts

Each row is one saved run. The CSV holds the full output, including the CPU,
compiler, flags and thread count. Runs recorded on the development container
share its hardware with other workloads, so expect about ±15% run-to-run noise.

On 2026-12-22 the commit author was changed from the assistant to the repo
owner across the branch's history. That changed every commit hash, so the
hashes in these receipts, their file names and the docs were rewritten to the
new hashes in the same pass. The code in every commit and every measured
number are unchanged.

| Date (UTC) | Commit | Label | Command | Best result | File |
|---|---|---|---|---|---|
| 2026-12-10 | `97a584bd0cee` | baseline-naive-ikj | `./bin/bench_matmul 1024 5` | ikj: 4.9 GFLOP/s | [2026-12-10_97a584bd0cee_baseline-naive-ikj.csv](2026-12-10_97a584bd0cee_baseline-naive-ikj.csv) |
| 2026-12-10 | `6d1cbc1ec8a6` | cache-blocking | `./bin/bench_matmul -n 1024 -r 5` | ikj: 4.9 GFLOP/s | [2026-12-10_6d1cbc1ec8a6_cache-blocking.csv](2026-12-10_6d1cbc1ec8a6_cache-blocking.csv) |
| 2026-12-10 | `4bfd7225543f` | avx2-blocked | `./bin/bench_matmul -n 1024 -r 5` | avx2_blocked: 24.0 GFLOP/s | [2026-12-10_4bfd7225543f_avx2-blocked.csv](2026-12-10_4bfd7225543f_avx2-blocked.csv) |
| 2026-12-10 | `e2999fdc0303` | avx2-packed-6x16 | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed: 77.5 GFLOP/s | [2026-12-10_e2999fdc0303_avx2-packed-6x16.csv](2026-12-10_e2999fdc0303_avx2-packed-6x16.csv) |
| 2026-12-10 | `5c4edf61a277` | avx2-packed-mc48 | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed: 77.7 GFLOP/s | [2026-12-10_5c4edf61a277_avx2-packed-mc48.csv](2026-12-10_5c4edf61a277_avx2-packed-mc48.csv) |
| 2026-12-10 | `b1e5019f1e05` | pthreads | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed_mt: 295.1 GFLOP/s | [2026-12-10_b1e5019f1e05_pthreads.csv](2026-12-10_b1e5019f1e05_pthreads.csv) |
| 2026-12-10 | `81048bcbcde8` | openblas-baseline | `./bin/bench_matmul -n 1024 -r 5` | openblas_mt: 554.9 GFLOP/s | [2026-12-10_81048bcbcde8_openblas-baseline.csv](2026-12-10_81048bcbcde8_openblas-baseline.csv) |
| 2026-12-10 | `516d98949f94` | matmul-1thread | `./bin/bench_matmul -n 1024 -r 7 -t 1 -k naive,ikj,blocked,avx2_blocked,avx2_packed,openblas` | openblas: 152.3 GFLOP/s | [2026-12-10_516d98949f94_matmul-1thread.csv](2026-12-10_516d98949f94_matmul-1thread.csv) |
| 2026-12-10 | `516d98949f94` | matmul-4threads | `./bin/bench_matmul -n 1024 -r 7 -k avx2_packed_mt,openblas_mt` | openblas_mt: 557.6 GFLOP/s | [2026-12-10_516d98949f94_matmul-4threads.csv](2026-12-10_516d98949f94_matmul-4threads.csv) |
| 2026-12-10 | `516d98949f94` | peak-flops | `./bin/peak` | avx512_fma: 658.0 GFLOP/s | [2026-12-10_516d98949f94_peak-flops.csv](2026-12-10_516d98949f94_peak-flops.csv) |
| 2026-12-10 | `384d2325a5d2` | softmax-avx2-3pass | `./bin/bench_softmax -m 4096 -n 4096 -r 7` | avx2_3pass: 8.6 GB/s | [2026-12-10_384d2325a5d2_softmax-avx2-3pass.csv](2026-12-10_384d2325a5d2_softmax-avx2-3pass.csv) |
| 2026-12-10 | `16eaf37fd634` | softmax-1thread-4096 | `./bin/bench_softmax -m 4096 -n 4096 -r 7 -t 1` | avx2_3pass_mt: 8.6 GB/s | [2026-12-10_16eaf37fd634_softmax-1thread-4096.csv](2026-12-10_16eaf37fd634_softmax-1thread-4096.csv) |
| 2026-12-10 | `16eaf37fd634` | softmax-mt-512MiB | `./bin/bench_softmax -m 16384 -n 8192 -r 5 -k avx2_3pass,avx2_3pass_mt` | avx2_3pass_mt: 32.7 GB/s | [2026-12-10_16eaf37fd634_softmax-mt-512MiB.csv](2026-12-10_16eaf37fd634_softmax-mt-512MiB.csv) |
| 2026-12-10 | `16eaf37fd634` | stream-bandwidth | `./bin/stream` | triad: 38.5 GB/s | [2026-12-10_16eaf37fd634_stream-bandwidth.csv](2026-12-10_16eaf37fd634_stream-bandwidth.csv) |
| 2026-12-16 | `9dd7705591b9` | vs-numpy-torch-run1 | `python3 bench/compare.py` | matmul torch: 443.5 GFLOP/s; softmax perflab:avx2_3pass_mt: 14.3 GB/s | [2026-12-16_9dd7705591b9_vs-numpy-torch-run1.csv](2026-12-16_9dd7705591b9_vs-numpy-torch-run1.csv) |
| 2026-12-16 | `9dd7705591b9` | vs-numpy-torch-run2 | `python3 bench/compare.py` | matmul torch: 551.5 GFLOP/s; softmax perflab:avx2_3pass_mt: 18.3 GB/s | [2026-12-16_9dd7705591b9_vs-numpy-torch-run2.csv](2026-12-16_9dd7705591b9_vs-numpy-torch-run2.csv) |
| 2026-12-16 | `627934acb33c` | trace-corpus-60 | `python3 analyzer/scripts/corpus.py traces` |  | [2026-12-16_627934acb33c_trace-corpus-60.csv](2026-12-16_627934acb33c_trace-corpus-60.csv) |
| 2026-12-22 | `3aad38db9fa8` | resnet18-b16-t4-idle-rerun | `python3 analyzer/scripts/corpus.py /tmp/claude-0/s/913912996473/scratchpad/rerun` |  | [2026-12-22_3aad38db9fa8_resnet18-b16-t4-idle-rerun.csv](2026-12-22_3aad38db9fa8_resnet18-b16-t4-idle-rerun.csv) |
