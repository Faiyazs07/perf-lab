#!/usr/bin/env python3
"""Record a benchmark run as a receipt: CSV + commit hash, kept in git.

Builds the benchmark from a clean commit, runs it, and saves the output to
benchmarks/<date>_<commit>_<label>.csv with header lines saying which commit,
when, and with what command. A row is appended to benchmarks/INDEX.md.

By default the current HEAD is measured, and the working tree must have no
uncommitted changes to tracked files. --commit REV measures an older commit
instead: it is checked out into a temporary git worktree and built there with
that commit's own Makefile and sources, so the numbers come from that code.

Examples:
    python3 scripts/record.py --label avx2-packed -- -n 1024 -r 5 -t 1
    python3 scripts/record.py --commit 4cb1497 --label avx2-packed -- -n 1024 -r 5
    python3 scripts/record.py --bench bench/compare.py --label vs-numpy-torch
"""
import argparse
import datetime as dt
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "benchmarks"
INDEX = OUT_DIR / "INDEX.md"
INDEX_HEADER = """# Benchmark receipts

Each row is one saved run. The CSV holds the full output, including the CPU,
compiler, flags and thread count. Runs recorded on the development container
share its hardware with other workloads, so expect about ±15% run-to-run noise.

| Date (UTC) | Commit | Label | Command | Best result | File |
|---|---|---|---|---|---|
"""


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def best_result(csv_text: str) -> str:
    """Highest-throughput row, as 'kernel: value unit' (per op for compare.py)."""
    rows = [l.split(",") for l in csv_text.splitlines() if l and not l.startswith("#")]
    if len(rows) < 2:
        return ""
    header, body = rows[0], rows[1:]
    if {"op", "impl", "throughput", "unit"} <= set(header):
        # bench/compare.py: fastest implementation per operation.
        op, impl, tp, unit = (header.index(c) for c in ("op", "impl", "throughput", "unit"))
        best: dict[str, list[str]] = {}
        for r in body:
            if r[op] not in best or float(r[tp]) > float(best[r[op]][tp]):
                best[r[op]] = r
        return "; ".join(f"{o} {r[impl]}: {float(r[tp]):.1f} {r[unit]}" for o, r in best.items())
    for col, unit in (("gflops", "GFLOP/s"), ("gb_per_s", "GB/s")):
        if col in header:
            i = header.index(col)
            top = max(body, key=lambda r: float(r[i]))
            return f"{top[0]}: {float(top[i]):.1f} {unit}"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--label", required=True, help="short name, e.g. avx2-packed")
    ap.add_argument("--commit", help="measure this commit instead of HEAD")
    ap.add_argument("--bench", default="bench_matmul",
                    help="benchmark binary in bin/, or a Python script such as bench/compare.py "
                         "(then bin/libperflab.so is rebuilt and the script is run with python3)")
    ap.add_argument("--ok-exit", type=int, nargs="*", default=[0], metavar="CODE",
                    help="exit codes that still count as a valid run (default 0), e.g. "
                         "0 1 for scripts/perf_gate.py, which exits 1 when it fails a kernel")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="arguments after -- go to the benchmark")
    a = ap.parse_args()
    bench_args = a.args[1:] if a.args[:1] == ["--"] else a.args

    if a.commit:
        rev = git("rev-parse", "--verify", a.commit + "^{commit}")
    else:
        # Receipts are not code, so earlier unsaved runs in benchmarks/ do not
        # make the tree dirty.
        if git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!benchmarks"):
            raise SystemExit("uncommitted changes to tracked files: commit first so the "
                             "receipt points at the code that was measured")
        rev = git("rev-parse", "HEAD")
    short = rev[:12]

    with tempfile.TemporaryDirectory(prefix="perflab-record-") as tmp:
        src = REPO
        if a.commit:
            src = Path(tmp) / "src"
            git("worktree", "add", "--detach", str(src), rev)
        try:
            # -B: rebuild even if bin/ looks up to date, so the binary matches rev.
            script = a.bench.endswith(".py")
            target = "bin/libperflab.so" if script else f"bin/{a.bench}"
            subprocess.run(["make", "-B", target], cwd=src, check=True, stdout=subprocess.DEVNULL)
            cmd = (["python3", a.bench] if script else [f"./bin/{a.bench}"]) + bench_args
            proc = subprocess.run(cmd, cwd=src, capture_output=True, text=True)
            sys.stderr.write(proc.stderr)
            if proc.returncode not in a.ok_exit:
                raise SystemExit(f"{shlex.join(cmd)} exited with {proc.returncode}; nothing saved")
        finally:
            if a.commit:
                git("worktree", "remove", "--force", str(src))

    now = dt.datetime.now(dt.timezone.utc)
    header = [f"# commit: {rev}",
              f"# subject: {git('log', '-1', '--format=%s', rev)}",
              f"# recorded: {now.isoformat(timespec='seconds')}",
              f"# command: {shlex.join(cmd)}"]
    # Old commits do not print their own '# commit:' line; drop it if present
    # so the file has exactly one, written here.
    body = [l for l in proc.stdout.splitlines() if not l.startswith("# commit:")]
    text = "\n".join(header + body) + "\n"

    OUT_DIR.mkdir(exist_ok=True)
    name = f"{now:%Y-%m-%d}_{short}_{a.label}.csv"
    (OUT_DIR / name).write_text(text)
    if not INDEX.exists():
        INDEX.write_text(INDEX_HEADER)
    with INDEX.open("a") as f:
        f.write(f"| {now:%Y-%m-%d} | `{short}` | {a.label} | `{shlex.join(cmd)}` | "
                f"{best_result(text)} | [{name}]({name}) |\n")
    print(f"saved benchmarks/{name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
