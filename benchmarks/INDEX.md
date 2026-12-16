# Benchmark receipts

Each row is one saved run. The CSV holds the full output, including the CPU,
compiler, flags and thread count. Runs recorded on the development container
share its hardware with other workloads, so expect about ±15% run-to-run noise.

| Date (UTC) | Commit | Label | Command | Best result | File |
|---|---|---|---|---|---|
| 2026-12-10 | `97a584bd0cee` | baseline-naive-ikj | `./bin/bench_matmul 1024 5` | ikj: 4.9 GFLOP/s | [2026-12-10_97a584bd0cee_baseline-naive-ikj.csv](2026-12-10_97a584bd0cee_baseline-naive-ikj.csv) |
| 2026-12-10 | `d44f73add169` | cache-blocking | `./bin/bench_matmul -n 1024 -r 5` | ikj: 4.9 GFLOP/s | [2026-12-10_d44f73add169_cache-blocking.csv](2026-12-10_d44f73add169_cache-blocking.csv) |
| 2026-12-10 | `28452f0fecc0` | avx2-blocked | `./bin/bench_matmul -n 1024 -r 5` | avx2_blocked: 24.0 GFLOP/s | [2026-12-10_28452f0fecc0_avx2-blocked.csv](2026-12-10_28452f0fecc0_avx2-blocked.csv) |
| 2026-12-10 | `a94bb67e2eca` | avx2-packed-6x16 | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed: 77.5 GFLOP/s | [2026-12-10_a94bb67e2eca_avx2-packed-6x16.csv](2026-12-10_a94bb67e2eca_avx2-packed-6x16.csv) |
| 2026-12-10 | `e26b60efbceb` | avx2-packed-mc48 | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed: 77.7 GFLOP/s | [2026-12-10_e26b60efbceb_avx2-packed-mc48.csv](2026-12-10_e26b60efbceb_avx2-packed-mc48.csv) |
| 2026-12-10 | `25b92e440adc` | pthreads | `./bin/bench_matmul -n 1024 -r 5` | avx2_packed_mt: 295.1 GFLOP/s | [2026-12-10_25b92e440adc_pthreads.csv](2026-12-10_25b92e440adc_pthreads.csv) |
| 2026-12-10 | `6b4dbef68dbc` | openblas-baseline | `./bin/bench_matmul -n 1024 -r 5` | openblas_mt: 554.9 GFLOP/s | [2026-12-10_6b4dbef68dbc_openblas-baseline.csv](2026-12-10_6b4dbef68dbc_openblas-baseline.csv) |
| 2026-12-10 | `47d9d9545694` | matmul-1thread | `./bin/bench_matmul -n 1024 -r 7 -t 1 -k naive,ikj,blocked,avx2_blocked,avx2_packed,openblas` | openblas: 152.3 GFLOP/s | [2026-12-10_47d9d9545694_matmul-1thread.csv](2026-12-10_47d9d9545694_matmul-1thread.csv) |
| 2026-12-10 | `47d9d9545694` | matmul-4threads | `./bin/bench_matmul -n 1024 -r 7 -k avx2_packed_mt,openblas_mt` | openblas_mt: 557.6 GFLOP/s | [2026-12-10_47d9d9545694_matmul-4threads.csv](2026-12-10_47d9d9545694_matmul-4threads.csv) |
| 2026-12-10 | `47d9d9545694` | peak-flops | `./bin/peak` | avx512_fma: 658.0 GFLOP/s | [2026-12-10_47d9d9545694_peak-flops.csv](2026-12-10_47d9d9545694_peak-flops.csv) |
| 2026-12-10 | `3830167ba2ac` | softmax-avx2-3pass | `./bin/bench_softmax -m 4096 -n 4096 -r 7` | avx2_3pass: 8.6 GB/s | [2026-12-10_3830167ba2ac_softmax-avx2-3pass.csv](2026-12-10_3830167ba2ac_softmax-avx2-3pass.csv) |
| 2026-12-10 | `4f5d3c9c6459` | softmax-1thread-4096 | `./bin/bench_softmax -m 4096 -n 4096 -r 7 -t 1` | avx2_3pass_mt: 8.6 GB/s | [2026-12-10_4f5d3c9c6459_softmax-1thread-4096.csv](2026-12-10_4f5d3c9c6459_softmax-1thread-4096.csv) |
| 2026-12-10 | `4f5d3c9c6459` | softmax-mt-512MiB | `./bin/bench_softmax -m 16384 -n 8192 -r 5 -k avx2_3pass,avx2_3pass_mt` | avx2_3pass_mt: 32.7 GB/s | [2026-12-10_4f5d3c9c6459_softmax-mt-512MiB.csv](2026-12-10_4f5d3c9c6459_softmax-mt-512MiB.csv) |
| 2026-12-10 | `4f5d3c9c6459` | stream-bandwidth | `./bin/stream` | triad: 38.5 GB/s | [2026-12-10_4f5d3c9c6459_stream-bandwidth.csv](2026-12-10_4f5d3c9c6459_stream-bandwidth.csv) |
| 2026-12-16 | `1de7061cabd6` | vs-numpy-torch-run1 | `python3 bench/compare.py` | matmul torch: 443.5 GFLOP/s; softmax perflab:avx2_3pass_mt: 14.3 GB/s | [2026-12-16_1de7061cabd6_vs-numpy-torch-run1.csv](2026-12-16_1de7061cabd6_vs-numpy-torch-run1.csv) |
| 2026-12-16 | `1de7061cabd6` | vs-numpy-torch-run2 | `python3 bench/compare.py` | matmul torch: 551.5 GFLOP/s; softmax perflab:avx2_3pass_mt: 18.3 GB/s | [2026-12-16_1de7061cabd6_vs-numpy-torch-run2.csv](2026-12-16_1de7061cabd6_vs-numpy-torch-run2.csv) |
| 2026-12-16 | `b6c25507559f` | trace-corpus-60 | `python3 analyzer/scripts/corpus.py traces` |  | [2026-12-16_b6c25507559f_trace-corpus-60.csv](2026-12-16_b6c25507559f_trace-corpus-60.csv) |
