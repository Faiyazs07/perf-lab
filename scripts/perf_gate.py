#!/usr/bin/env python3
"""Performance regression gate: compare every kernel between two builds.

Fails (exit 1) when a kernel in HEAD runs more than --threshold percent more
instructions than the same kernel in BASE. Also times both builds on the same
machine and prints the result as a report, which does not affect the exit code.

Why instructions and not time: on a shared CI runner, two identical binaries
timed side by side differed by up to 12% (AVX2 kernels) and 23% (threaded
kernels), so a 5% line on wall-clock time fails at random. Instruction counts
from Valgrind's callgrind are deterministic (0.003% apart across runs), and
they rose 5.9% for a tile-size change that made avx2_packed 6.7% slower. They
cannot see a slowdown that comes only from cache or memory behaviour, which is
what the timing report is for. See docs/PERF_GATE.md for the measurements.

BASE and HEAD are directories that each contain bin/bench_matmul and
bin/bench_softmax, built with the same compiler and flags, e.g.:

    git worktree add /tmp/base origin/main
    make -C /tmp/base BLAS=0 CFLAGS="-O2 -Wall -Wextra" bin/bench_matmul bin/bench_softmax
    make BLAS=0 CFLAGS="-O2 -Wall -Wextra" bin/bench_matmul bin/bench_softmax
    python3 scripts/perf_gate.py --base /tmp/base --head .
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Bench:
    """One benchmark program and how to run it."""
    binary: str            # path under the build directory
    prefix: str            # C function name is prefix + kernel name
    count_args: list[str]  # problem size for instruction counting (runs under Valgrind)
    time_args: list[str]   # problem size for the timing report


# Thread entry points of the *_mt kernels. Callgrind collects per thread, so
# these must be listed for the worker threads' instructions to be counted.
THREAD_FUNCS = ["rows_worker", "run_rows"]

# Threaded kernels run with a fixed thread count so the work split (and so the
# instruction count) does not depend on how many cores the runner has.
THREADS = "2"

BENCHES = [
    Bench("bin/bench_matmul", "matmul_",
          ["-n", "256", "-r", "1", "-t", THREADS],
          ["-n", "512", "-r", "3", "-t", THREADS]),
    Bench("bin/bench_softmax", "softmax_",
          ["-m", "256", "-n", "1024", "-r", "1", "-t", THREADS],
          ["-m", "2048", "-n", "2048", "-r", "3", "-t", THREADS]),
]


def list_kernels(binary: Path) -> list[str] | None:
    """Kernel names from the 'kernels:' line of the program's usage text, or
    None for a benchmark too old to list them (before the kernel registry)."""
    p = subprocess.run([str(binary), "-h"], capture_output=True, text=True)
    for line in (p.stdout + p.stderr).splitlines():
        if line.startswith("kernels:"):
            return line.split()[1:]
    return None


def parse_callgrind_total(text: str) -> int:
    """Total Ir from a callgrind output file ('totals:' or 'summary:' line)."""
    for key in ("totals:", "summary:"):
        m = re.search(rf"^{key}\s+(\d+)", text, re.M)
        if m:
            return int(m.group(1))
    raise ValueError("no totals line in callgrind output")


def count_instructions(binary: Path, func: str, args: list[str], kernel: str) -> int:
    """Instructions executed inside func (and its threads) for one benchmark run."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "callgrind.out"
        cmd = ["valgrind", "--tool=callgrind", "--collect-atstart=no",
               f"--callgrind-out-file={out}"]
        cmd += [f"--toggle-collect={f}" for f in [func] + THREAD_FUNCS]
        cmd += [str(binary)] + args + ["-k", kernel]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{p.stderr[-2000:]}")
        if "not supported on this CPU" in p.stderr:
            return 0
        return parse_callgrind_total(out.read_text())


def best_times(binary: Path, args: list[str]) -> dict[str, float]:
    p = subprocess.run([str(binary)] + args, capture_output=True, text=True, check=True)
    rows = [l for l in p.stdout.splitlines() if not l.startswith("#")]
    return {r["kernel"]: float(r["best_s"]) for r in csv.DictReader(io.StringIO("\n".join(rows)))}


def time_both(base: Path, head: Path, args: list[str], kernels: list[str],
              rounds: int) -> tuple[dict[str, float], dict[str, float]]:
    """Fastest time per kernel over `rounds` separate runs of each build.

    Runs alternate between the builds in random order, so a slow spell on the
    machine hits both. Separate processes matter: on shared VMs the speed
    varies far more between processes than between repetitions in one.
    """
    args = args + ["-k", ",".join(kernels)]
    best: dict[str, dict[str, float]] = {"base": {}, "head": {}}
    for _ in range(rounds):
        order = [("base", base), ("head", head)]
        random.shuffle(order)
        for name, binary in order:
            for k, t in best_times(binary, args).items():
                best[name][k] = min(t, best[name].get(k, float("inf")))
    return best["base"], best["head"]


def pct(new: float, old: float) -> float:
    return (new / old - 1.0) * 100.0


def judge(base: int, head: int, threshold: float) -> str:
    """'fail', 'ok', or 'skip' (kernel missing or unavailable in one build)."""
    if base <= 0 or head <= 0:
        return "skip"
    # Compared without division so that exactly +threshold% is not lost to rounding.
    return "fail" if head * 100 > base * (100 + threshold) else "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True, help="build directory of the base commit")
    ap.add_argument("--head", type=Path, required=True, help="build directory of the change")
    ap.add_argument("--threshold", type=float, default=5.0,
                    help="largest allowed instruction increase, percent (default 5)")
    ap.add_argument("--timing-rounds", type=int, default=11,
                    help="runs of each build for the timing report; 0 skips it (default 11)")
    ap.add_argument("--summary", type=Path,
                    default=Path(os.environ["GITHUB_STEP_SUMMARY"])
                    if os.environ.get("GITHUB_STEP_SUMMARY") else None,
                    help="also append the report (Markdown) to this file")
    args = ap.parse_args()

    lines = ["## Performance gate", "",
             f"Fails when a kernel runs more than {args.threshold:g}% more instructions "
             "than on the base commit (counted with Valgrind, deterministic).", "",
             "| Kernel | Base instructions | Head instructions | Change | Result |",
             "|---|---:|---:|---:|---|"]
    failed = []
    timing_rows = []
    for b in BENCHES:
        base_bin, head_bin = args.base / b.binary, args.head / b.binary
        if not base_bin.exists():
            lines.append(f"| `{b.binary}` | not built on base | | | skipped |")
            continue
        base_k, head_k = list_kernels(base_bin), list_kernels(head_bin)
        if head_k is None:
            raise RuntimeError(f"{head_bin}: no 'kernels:' line in usage output")
        if base_k is None:
            lines.append(f"| `{b.binary}` | base does not list its kernels (predates them) | | | skipped |")
            continue
        for k in head_k:
            if k not in base_k:
                lines.append(f"| {k} | new kernel | | | skipped |")
                continue
            func = b.prefix + k
            nb = count_instructions(base_bin, func, b.count_args, k)
            nh = count_instructions(head_bin, func, b.count_args, k)
            verdict = judge(nb, nh, args.threshold)
            change = f"{pct(nh, nb):+.2f}%" if verdict != "skip" else ""
            mark = {"ok": "ok", "fail": "**slower**", "skip": "skipped (not run)"}[verdict]
            lines.append(f"| {k} | {nb:,} | {nh:,} | {change} | {mark} |")
            if verdict == "fail":
                failed.append(k)
        common = [k for k in head_k if k in base_k]
        if args.timing_rounds > 0 and common:
            tb, th = time_both(base_bin, head_bin, b.time_args, common, args.timing_rounds)
            for k in common:
                if k in tb and k in th:
                    timing_rows.append(f"| {k} | {tb[k]*1e3:.3f} | {th[k]*1e3:.3f} | "
                                       f"{pct(th[k], tb[k]):+.1f}% |")

    lines.append("")
    if failed:
        lines.append(f"**Failed:** {', '.join(failed)} got more than {args.threshold:g}% "
                     "more expensive. If this is intended, say why in the pull request.")
    else:
        lines.append("**Passed:** no kernel got more than "
                     f"{args.threshold:g}% more expensive.")
    if timing_rows:
        lines += ["", f"### Timing (report only, best of {args.timing_rounds} runs per build)", "",
                  "Same runner, runs interleaved. Between identical builds this varied by up to "
                  "~2% for scalar kernels, ~12% for AVX2 and ~23% for threaded ones, so only "
                  "large or consistent changes here mean something.", "",
                  "| Kernel | Base ms | Head ms | Change |", "|---|---:|---:|---:|"] + timing_rows
    report = "\n".join(lines) + "\n"
    print(report)
    if args.summary:
        with open(args.summary, "a") as f:
            f.write(report)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
