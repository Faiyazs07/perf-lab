#!/usr/bin/env python3
"""Measure a tiled matmul kernel over a grid of tile sizes.

Each (BLOCK_I, BLOCK_K, BLOCK_J) combination is compiled into its own binary,
because the tile sizes are compile-time constants, then run with -k KERNEL (blocked or avx2_blocked).
Prints a CSV sorted fastest first.

Example:
    python3 scripts/tile_sweep.py -n 1024 --i 32 64 128 --k 64 128 256 --j 128 256 512
"""
import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCES = ["kernels/bench_matmul.c", "kernels/matmul.c", "kernels/matmul_avx2.c"]


def build(bi: int, bk: int, bj: int, cc: str, cflags: list[str]) -> Path:
    out = REPO / "bin" / "tiles" / f"bench_{bi}_{bk}_{bj}"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cc, *cflags, f"-DBLOCK_I={bi}", f"-DBLOCK_K={bk}", f"-DBLOCK_J={bj}",
           "-o", str(out), *SOURCES, "-lm"]
    subprocess.run(cmd, cwd=REPO, check=True)
    return out


def gflops(binary: Path, kernel: str, n: int, reps: int) -> float:
    proc = subprocess.run([str(binary), "-n", str(n), "-r", str(reps), "-k", kernel],
                          capture_output=True, text=True, check=True)
    rows = [l for l in proc.stdout.splitlines() if l and not l.startswith("#")]
    header, row = rows[0].split(","), rows[1].split(",")
    return float(row[header.index("gflops")])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", type=int, default=1024)
    ap.add_argument("-r", "--reps", type=int, default=3)
    ap.add_argument("-k", "--kernel", default="avx2_blocked",
                    help="tiled kernel to sweep (default: avx2_blocked)")
    ap.add_argument("--i", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--k", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--j", type=int, nargs="+", default=[128, 256, 512])
    args = ap.parse_args()

    cc = os.environ.get("CC", "gcc")
    cflags = os.environ.get("CFLAGS", "-O2 -march=native").split()
    results = []
    for bi, bk, bj in itertools.product(args.i, args.k, args.j):
        g = gflops(build(bi, bk, bj, cc, cflags), args.kernel, args.n, args.reps)
        print(f"BLOCK_I={bi} BLOCK_K={bk} BLOCK_J={bj}: {g:.3f} GFLOPS", file=sys.stderr)
        results.append((g, bi, bk, bj))

    print(f"# kernel={args.kernel} n={args.n} reps={args.reps} cc={cc} cflags={' '.join(cflags)}")
    print("block_i,block_k,block_j,gflops")
    for g, bi, bk, bj in sorted(results, reverse=True):
        print(f"{bi},{bk},{bj},{g:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
