#!/usr/bin/env python3
"""Thread-scaling study for a multithreaded kernel.

Runs bench_matmul with 1..T threads and reports GFLOPS, speedup over one
thread, and parallel efficiency (speedup / threads).

Example:
    python3 scripts/scaling.py -n 2048 --max-threads 4 -o results/scaling.csv
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def gflops(binary: Path, kernel: str, n: int, reps: int, threads: int) -> float:
    proc = subprocess.run(
        [str(binary), "-n", str(n), "-r", str(reps), "-t", str(threads), "-k", kernel],
        capture_output=True, text=True, check=True)
    rows = [l for l in proc.stdout.splitlines() if l and not l.startswith("#")]
    header, row = rows[0].split(","), rows[1].split(",")
    return float(row[header.index("gflops")])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", type=int, default=1024)
    ap.add_argument("-r", "--reps", type=int, default=5)
    ap.add_argument("-k", "--kernel", default="avx2_packed_mt")
    ap.add_argument("--max-threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--bin", type=Path, default=REPO / "bin" / "bench_matmul")
    ap.add_argument("-o", "--out", type=Path)
    args = ap.parse_args()

    lines = [f"# kernel={args.kernel} n={args.n} reps={args.reps} cpus={os.cpu_count()}",
             "threads,gflops,speedup,efficiency"]
    base = None
    for t in range(1, args.max_threads + 1):
        g = gflops(args.bin, args.kernel, args.n, args.reps, t)
        base = base or g
        lines.append(f"{t},{g:.3f},{g / base:.3f},{g / base / t:.3f}")
        print(lines[-1], file=sys.stderr)

    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
