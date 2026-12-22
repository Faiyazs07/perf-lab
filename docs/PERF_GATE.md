# Performance regression gate

Every pull request is checked by the `perf-gate` job in
`.github/workflows/bench.yml`. It builds the benchmarks twice on the same
runner, once from the base commit and once from the pull request, and runs
`scripts/perf_gate.py` to compare them kernel by kernel.

- **Blocking:** the job fails if any kernel executes more than 5% more
  instructions than on the base commit.
- **Report only:** both builds are also timed, and the times appear in the
  job summary next to the instruction counts.

## Why instruction counts gate and time only reports

Measured on a 4-core shared cloud VM (Intel Xeon @ 2.10GHz, gcc 13.3, `-O2`),
the same kind of machine a GitHub-hosted runner is.

**Wall-clock time is too noisy for a 5% line.** Two copies of the *same*
binary were timed against each other: runs interleaved in random order, best
of 15 separate processes per build, repeated 6 times.

| Kernels | Largest difference between identical builds |
|---|---|
| scalar (`blocked`, `3pass`, `online`) | 2.1% |
| AVX2 single-thread (`avx2_*`) | 12.4% |
| multithreaded (`*_mt`) | 23.2% |

Most of the noise is between processes, not between repetitions inside one:
the same pinned core ran `ikj` at either about 7.3 ms or about 12 ms per
process, so taking the best of many repetitions in one process does not help.
One identical pair also showed a steady 11-18% gap across all six trials, so
more repeats would not remove it either.

**Instruction counts are exact.** Valgrind's callgrind, collecting only inside
the kernel function and its worker threads, gave the same count on every run
(including the threaded kernels, over repeated runs).

**They track real slowdowns.** Shrinking the `avx2_packed` K tile from 256 to
64 made it 6.7% slower in time and raised its instruction count 5.9%, so the
gate fails it. A cache-simulated cycle estimate
(instructions + 10 x L1 misses + 100 x LL misses) got the same change backwards
(7.7% *cheaper*), because the simulator does not model hardware prefetch, so
the gate uses plain instruction counts.

## What it cannot see

A change that keeps the same instructions but uses memory worse (a worse
access order, false sharing between threads, a different alignment) can be
slower without costing more instructions. That is what the timing table is
for: the gate will not fail on it, so a reviewer should read the table and
treat a large or consistent slowdown there as a real one.

Instruction count can also rise while time falls (for example unrolling that
removes a dependency chain). If a pull request is meant to do that, say so in
the description; the gate stays red until the threshold or the change is
adjusted.

## Running it locally

```bash
sudo apt-get install valgrind
git worktree add /tmp/base origin/main
make -C /tmp/base BLAS=0 CFLAGS="-O2 -Wall -Wextra" bin/bench_matmul bin/bench_softmax
make BLAS=0 CFLAGS="-O2 -Wall -Wextra" bin/bench_matmul bin/bench_softmax
python3 scripts/perf_gate.py --base /tmp/base --head .
```

`--timing-rounds 0` skips the timing report (the instruction counts take
about 30 seconds). Threaded kernels run with 2 threads so their counts do not
depend on how many cores the machine has. OpenBLAS kernels are not gated:
they are a baseline, not code in this repository.
