#!/usr/bin/env python3
"""Compare PerfLab kernels with NumPy and (if installed) PyTorch, from Python.

Times each implementation on the same float32 inputs, best of --reps after a
warm-up call, and checks every result against NumPy in float64. Matmul is
reported in GFLOP/s; softmax in GB/s of minimum traffic (8 bytes per
element), like the C benchmarks. Timings include the Python call overhead,
which is negligible at the default sizes.

NumPy's matmul calls the BLAS it was built with (usually OpenBLAS) using all
cores; set OPENBLAS_NUM_THREADS / OMP_NUM_THREADS to change that, and
--torch-threads for PyTorch.

Example:
    make lib && python3 bench/compare.py --n 1024 --rows 4096 --cols 4096
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perflab  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


def best_time(fn, reps: int) -> float:
    fn()  # warm-up
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def softmax_ref(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1024, help="matmul size")
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--cols", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--torch-threads", type=int, default=0, help="0 = PyTorch default")
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    print(f"# python: {platform.python_version()} numpy: {np.__version__} "
          f"torch: {torch.__version__ if torch else 'not installed'}")
    print(f"# perflab threads: {perflab.threads()} "
          f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}")
    if torch and args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    if torch:
        print(f"# torch threads: {torch.get_num_threads()}")
    print("op,impl,shape,best_s,throughput,unit,max_err")

    failed = 0

    def report(op, impl, shape, fn, check, flops_or_bytes, unit, tol):
        nonlocal failed
        t = best_time(fn, args.reps)
        err = check(fn())
        print(f"{op},{impl},{shape},{t:.6f},{flops_or_bytes / t / 1e9:.2f},{unit},{err:.2e}")
        if not err <= tol:
            print(f"{impl}: error {err:.2e} exceeds {tol:.0e}", file=sys.stderr)
            failed += 1

    # --- matmul ---
    n = args.n
    a = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    b = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    mm_err = lambda c: float(np.abs(np.asarray(c, dtype=np.float64) - ref).max())
    mm_tol = 1e-6 * n + 1e-6
    for k in ("avx2_packed", "avx2_packed_mt"):
        if perflab.available("matmul", k):
            report("matmul", f"perflab:{k}", f"{n}x{n}", lambda k=k: perflab.matmul(a, b, k),
                   mm_err, 2.0 * n**3, "GFLOP/s", mm_tol)
    report("matmul", "numpy", f"{n}x{n}", lambda: a @ b, mm_err, 2.0 * n**3, "GFLOP/s", mm_tol)
    if torch:
        ta, tb = torch.from_numpy(a), torch.from_numpy(b)
        report("matmul", "torch", f"{n}x{n}", lambda: (ta @ tb).numpy(), mm_err, 2.0 * n**3,
               "GFLOP/s", mm_tol)

    # --- softmax ---
    r, c = args.rows, args.cols
    x = rng.uniform(-10, 10, (r, c)).astype(np.float32)
    sref = softmax_ref(x)
    sm_err = lambda y: float((np.abs(np.asarray(y, dtype=np.float64) - sref) / sref).max())
    for k in ("avx2_3pass", "avx2_3pass_mt"):
        if perflab.available("softmax", k):
            report("softmax", f"perflab:{k}", f"{r}x{c}", lambda k=k: perflab.softmax(x, k),
                   sm_err, 8.0 * r * c, "GB/s", 1e-5)

    def np_softmax():
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    report("softmax", "numpy", f"{r}x{c}", np_softmax, sm_err, 8.0 * r * c, "GB/s", 1e-5)
    if torch:
        tx = torch.from_numpy(x)
        report("softmax", "torch", f"{r}x{c}", lambda: torch.softmax(tx, dim=1).numpy(), sm_err,
               8.0 * r * c, "GB/s", 1e-5)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
