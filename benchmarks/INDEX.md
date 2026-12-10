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
