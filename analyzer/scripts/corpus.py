"""Summarise a directory of captured traces as CSV, one row per trace.

    python3 analyzer/scripts/corpus.py traces/ [--receipts benchmarks/]

Reads traces/manifest.json (written by capture.py) for the model, batch and
thread count of each trace, and classifies ops against the machine measured
at that thread count. Prints CSV to stdout so scripts/record.py can save it.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import perftrace
from perftrace.gaps import find_gaps
from perftrace.roofline import classify, machine_from_receipts
from perftrace.summary import op_table

COLUMNS = ["model", "batch", "threads", "ms_per_iter", "ops", "idle_pct", "gaps_over_50us",
           "memory_bound_pct", "top_op", "top_op_self_pct", "top_memory_bound_op"]


def summarize(directory: Path, receipts: Path) -> list[dict]:
    manifest = json.loads((directory / "manifest.json").read_text())
    machines: dict[int, perftrace.roofline.Machine] = {}
    rows = []
    for entry in manifest:
        t = entry["threads"]
        if t not in machines:
            machines[t] = machine_from_receipts(receipts, t)
        trace = perftrace.load(directory / entry["trace"])
        gaps = find_gaps(trace, threshold_us=50)
        bounds = classify(trace, machines[t])
        total = sum(b.op.dur for b in bounds)
        mem_time = Counter()
        for b in bounds:
            if b.memory_bound:
                mem_time[b.op.name] += b.op.dur
        top = op_table(trace)[0]
        rows.append({
            "model": entry["model"], "batch": entry["batch"], "threads": t,
            "ms_per_iter": f"{entry['ms_per_iter']:.2f}", "ops": len(trace.ops),
            "idle_pct": f"{gaps.idle_pct:.1f}", "gaps_over_50us": len(gaps.gaps),
            "memory_bound_pct": f"{100 * sum(mem_time.values()) / total:.1f}" if total else "0.0",
            "top_op": top.name, "top_op_self_pct": f"{top.self_pct:.1f}",
            "top_memory_bound_op": mem_time.most_common(1)[0][0] if mem_time else "",
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("traces", type=Path)
    p.add_argument("--receipts", type=Path, default=Path(__file__).resolve().parents[2] / "benchmarks")
    a = p.parse_args()
    manifest = json.loads((a.traces / "manifest.json").read_text())
    print(f"# traces: {len(manifest)}  torch: {manifest[0].get('torch', '?')}")
    print(",".join(COLUMNS))
    for r in summarize(a.traces, a.receipts):
        print(",".join(str(r[c]) for c in COLUMNS))


if __name__ == "__main__":
    main()
