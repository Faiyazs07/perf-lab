#!/usr/bin/env python3
"""Measure a tiled matmul kernel over a grid of compile-time tile sizes.

Each combination of values is compiled into its own binary, because tile sizes
are preprocessor constants, then run with -k KERNEL. Prints a CSV sorted
fastest first.

Examples:
    # blocked kernels: BLOCK_I / BLOCK_K / BLOCK_J
    python3 scripts/tile_sweep.py -k avx2_blocked --set BLOCK_K=64,128 --set BLOCK_J=256,512
    # packed kernel: MC / KC / NC
    python3 scripts/tile_sweep.py -k avx2_packed --set MC=72,96,144 --set KC=128,256,384
"""
import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCES = ["kernels/bench_matmul.c", "kernels/matmul.c", "kernels/matmul_avx2.c",
           "kernels/threads.c"]

DEFAULT_GRID = {
    "blocked": {"BLOCK_I": [32, 64, 128], "BLOCK_K": [64, 128, 256], "BLOCK_J": [128, 256, 512]},
    "avx2_blocked": {"BLOCK_I": [32, 64, 128], "BLOCK_K": [64, 128, 256], "BLOCK_J": [128, 256, 512]},
    "avx2_packed": {"MC": [48, 96, 144], "KC": [128, 256, 384], "NC": [512, 1024, 2048]},
}


def parse_set(text: str) -> tuple[str, list[int]]:
    name, _, values = text.partition("=")
    if not name or not values:
        raise argparse.ArgumentTypeError(f"expected NAME=v1,v2,..., got {text!r}")
    return name, [int(v) for v in values.split(",")]


def build(defs: dict[str, int], cc: str, cflags: list[str]) -> Path:
    tag = "_".join(f"{k}{v}" for k, v in defs.items())
    out = REPO / "bin" / "tiles" / f"bench_{tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cc, *cflags, *(f"-D{k}={v}" for k, v in defs.items()),
           "-o", str(out), *SOURCES, "-lm", "-lpthread"]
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
    ap.add_argument("-k", "--kernel", default="avx2_packed", choices=sorted(DEFAULT_GRID))
    ap.add_argument("--set", type=parse_set, action="append", default=[],
                    metavar="NAME=v1,v2", help="values to try for one tile macro")
    args = ap.parse_args()

    grid = dict(DEFAULT_GRID[args.kernel])
    grid.update(dict(args.set))
    names = list(grid)

    cc = os.environ.get("CC", "gcc")
    cflags = os.environ.get("CFLAGS", "-O2 -march=native").split()
    results = []
    for values in itertools.product(*(grid[k] for k in names)):
        defs = dict(zip(names, values))
        g = gflops(build(defs, cc, cflags), args.kernel, args.n, args.reps)
        print(" ".join(f"{k}={v}" for k, v in defs.items()) + f": {g:.3f} GFLOPS", file=sys.stderr)
        results.append((g, values))

    print(f"# kernel={args.kernel} n={args.n} reps={args.reps} cc={cc} cflags={' '.join(cflags)}")
    print(",".join(k.lower() for k in names) + ",gflops")
    for g, values in sorted(results, reverse=True):
        print(",".join(map(str, values)) + f",{g:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
