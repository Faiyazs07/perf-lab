#!/usr/bin/env python3
"""Run bench_matmul over several sizes and merge the results into one CSV.

The machine-info comment lines are written once at the top. Exits non-zero
if any run fails (for example, a kernel produced a wrong result).

Example:
    python3 scripts/sweep.py --sizes 128 256 512 1024 --reps 5 -o results/sweep.csv
"""
import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def run(binary: Path, n: int, reps: int, kernels: str | None) -> list[str]:
    cmd = [str(binary), "-n", str(n), "-r", str(reps)]
    if kernels:
        cmd += ["-k", kernels]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} exited with {proc.returncode}")
    return proc.stdout.splitlines()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256, 512])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("-k", "--kernels", help="comma-separated kernel names (default: all)")
    ap.add_argument("--bin", type=Path, default=REPO / "bin" / "bench_matmul")
    ap.add_argument("-o", "--out", type=Path, help="output CSV (default: stdout)")
    args = ap.parse_args()

    if not args.bin.exists():
        raise SystemExit(f"{args.bin} not found; run 'make bin/bench_matmul' first")

    out: list[str] = []
    for i, n in enumerate(args.sizes):
        print(f"n={n} ...", file=sys.stderr)
        lines = run(args.bin, n, args.reps, args.kernels)
        comments = [l for l in lines if l.startswith("#")]
        rows = [l for l in lines if l and not l.startswith("#")]
        if i == 0:
            out += comments + rows[:1]  # header row once
        out += rows[1:]

    text = "\n".join(out) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
