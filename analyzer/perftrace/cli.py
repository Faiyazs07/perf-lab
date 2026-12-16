"""perftrace: print a text report for one or more PyTorch profiler traces.

    perftrace trace.json [--top 10] [--gap-us 50]
              [--peak-gflops X --bandwidth-gbs Y | --receipts DIR --threads N]
              [--json]

Without a machine description the report skips the roofline section.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import load
from .gaps import find_gaps
from .roofline import Machine, classify, machine_from_receipts
from .summary import op_table


def analyze(path: str, machine: Machine | None, top: int, gap_us: float) -> dict:
    """Everything the report shows, as plain data (also the --json output)."""
    trace = load(path)
    gaps = find_gaps(trace, threshold_us=gap_us)
    result = {
        "trace": path,
        "ops": len(trace.ops),
        "span_us": gaps.span_us,
        "idle_us": gaps.idle_us,
        "idle_pct": gaps.idle_pct,
        "top_ops": [asdict(s) for s in op_table(trace)[:top]],
        "gaps": [asdict(g) for g in gaps.gaps[:top]],
    }
    if machine is not None:
        bounds = classify(trace, machine)
        total = sum(b.op.dur for b in bounds)
        mem = sum(b.op.dur for b in bounds if b.memory_bound)
        result["machine"] = {**asdict(machine), "ridge": machine.ridge}
        result["memory_bound_pct"] = 100 * mem / total if total else 0.0
        result["classified"] = [
            {"name": b.op.name, "ts": b.op.ts, "dur_us": b.op.dur,
             "intensity": b.cost.intensity, "achieved_gflops": b.achieved_gflops,
             "achieved_gbs": b.achieved_gbs, "roof_fraction": b.roof_fraction,
             "memory_bound": b.memory_bound}
            for b in sorted(bounds, key=lambda b: -b.op.dur)[:top]
        ]
    return result


def format_report(r: dict) -> str:
    lines = [f"== {r['trace']}",
             f"{r['ops']} ops over {r['span_us'] / 1e3:.2f} ms; "
             f"idle {r['idle_us'] / 1e3:.2f} ms ({r['idle_pct']:.1f}%) on the main thread", "",
             f"{'op':<36} {'calls':>6} {'self ms':>9} {'self %':>7}"]
    for s in r["top_ops"]:
        lines.append(f"{s['name']:<36} {s['calls']:>6} {s['self_us'] / 1e3:>9.3f} {s['self_pct']:>6.1f}%")
    if r["gaps"]:
        lines += ["", f"{'gap ms':>8}  between"]
        for g in r["gaps"]:
            lines.append(f"{g['dur'] / 1e3:>8.3f}  {g['before']} -> {g['after']}")
    if "machine" in r:
        m = r["machine"]
        lines += ["", f"roofline: peak {m['peak_gflops']:.0f} GFLOP/s, "
                      f"{m['bandwidth_gbs']:.1f} GB/s, ridge {m['ridge']:.1f} FLOP/B; "
                      f"{r['memory_bound_pct']:.1f}% of classified op time is memory-bound",
                  f"{'op':<28} {'ms':>8} {'FLOP/B':>8} {'GFLOP/s':>9} {'GB/s':>7} {'roof':>5}  bound"]
        for c in r["classified"]:
            lines.append(f"{c['name']:<28} {c['dur_us'] / 1e3:>8.3f} {c['intensity']:>8.1f} "
                         f"{c['achieved_gflops']:>9.1f} {c['achieved_gbs']:>7.1f} "
                         f"{100 * c['roof_fraction']:>4.0f}%  "
                         f"{'memory' if c['memory_bound'] else 'compute'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="perftrace", description=__doc__.splitlines()[0])
    p.add_argument("traces", nargs="+")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--gap-us", type=float, default=50.0)
    p.add_argument("--peak-gflops", type=float)
    p.add_argument("--bandwidth-gbs", type=float)
    p.add_argument("--receipts", help="benchmarks/ directory with peak-flops and stream receipts")
    p.add_argument("--threads", type=int, default=1, help="thread count to take from receipts")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    a = p.parse_args(argv)

    if (a.peak_gflops is None) != (a.bandwidth_gbs is None):
        p.error("--peak-gflops and --bandwidth-gbs go together")
    machine = None
    if a.peak_gflops is not None:
        machine = Machine(a.peak_gflops, a.bandwidth_gbs)
    elif a.receipts:
        machine = machine_from_receipts(a.receipts, a.threads)

    results = [analyze(t, machine, a.top, a.gap_us) for t in a.traces]
    if a.json:
        json.dump(results if len(results) > 1 else results[0], sys.stdout, indent=2)
        print()
    else:
        print("\n\n".join(format_report(r) for r in results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
