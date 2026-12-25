#!/usr/bin/env python3
"""Build the data files for the results site (site/) from receipts and traces.

    python3 scripts/build_site.py [--traces traces/]

Writes:
  site/data/results.json      headline numbers, each with the receipt it came from
  site/data/traces/<name>.json  compact operator timelines for the trace viewer

Every number on the site is read here from a file in benchmarks/; nothing is
typed in by hand. Trace files need the captured traces (analyzer/scripts/
capture.py); without --traces the existing site/data/traces/ files are kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks"
OUT = REPO / "site" / "data"
REPO_URL = "https://github.com/Faiyazs07/perf-lab"

sys.path.insert(0, str(REPO / "analyzer"))
import perftrace  # noqa: E402
from perftrace.gaps import find_gaps  # noqa: E402
from perftrace.roofline import classify, machine_from_receipts  # noqa: E402

TRACES = {  # file stem in traces/ -> label shown on the site
    "resnet18_b1_t4": "ResNet-18",
    "mobilenet_v3_small_b1_t4": "MobileNetV3-Small",
    "bert_base_b1_t4": "BERT-base",
    "gpt2_b1_t4": "GPT-2",
}


def receipt(pattern: str) -> tuple[str, dict, list[dict]]:
    """(file name, header fields, rows) of the newest receipt matching pattern."""
    files = sorted(BENCH.glob(pattern))
    if not files:
        raise SystemExit(f"no receipt matching {pattern}")
    path = files[-1]
    text = path.read_text().splitlines()
    header = {}
    for line in text:
        if line.startswith("# ") and ":" in line:
            k, v = line[2:].split(":", 1)
            header[k.strip()] = v.strip()
    rows = list(csv.DictReader(l for l in text if l and not l.startswith("#")))
    return path.name, header, rows


def link(name: str) -> str:
    return f"{REPO_URL}/blob/main/benchmarks/{name}"


def results() -> dict:
    m1_name, m1_head, m1 = receipt("*_matmul-1thread.csv")
    m4_name, _, m4 = receipt("*_matmul-4threads.csv")
    pk_name, _, pk = receipt("*_peak-flops.csv")
    st_name, _, st = receipt("*_stream-bandwidth.csv")
    sm1_name, _, sm1 = receipt("*_softmax-1thread-4096.csv")
    smm_name, _, smm = receipt("*_softmax-mt-512MiB.csv")
    cmp_names, cmps = [], []
    for run in ("run1", "run2"):
        n, _, rows = receipt(f"*_vs-numpy-torch-{run}.csv")
        cmp_names.append(n)
        cmps.append(rows)
    corpus_name, _, corpus = receipt("*_trace-corpus-60.csv")
    gate_name, _, _ = receipt("*_perf-gate-catches-slowdown.csv")
    gate_text = (BENCH / gate_name).read_text()

    gf = {r["kernel"]: float(r["gflops"]) for r in m1 + m4}
    peak1 = max(float(r["gflops"]) for r in pk if r["isa"] == "avx2_fma" and r["threads"] == "1")
    triad4 = max(float(r["gb_per_s"]) for r in st if r["threads"] == "4")
    sm = {r["kernel"]: float(r["gb_per_s"]) for r in sm1}
    smmt = {r["kernel"]: float(r["gb_per_s"]) for r in smm}

    def cmp_tp(rows, op, impl):
        return next(float(r["throughput"]) for r in rows if r["op"] == op and r["impl"] == impl)

    vs_torch = [cmp_tp(r, "softmax", "perflab:avx2_3pass_mt") / cmp_tp(r, "softmax", "torch")
                for r in cmps]
    gate_pct = next(l.split("|")[4].strip() for l in gate_text.splitlines()
                    if l.startswith("| avx2_packed |"))

    by_model: dict[str, list[float]] = {}
    for r in corpus:
        by_model.setdefault(r["model"], []).append(float(r["memory_bound_pct"]))

    ladder = [("naive", "Naive triple loop"), ("ikj", "Loop reorder (i-k-j)"),
              ("blocked", "Cache blocking"), ("avx2_blocked", "AVX2 SIMD + blocking"),
              ("avx2_packed", "Packed 6x16 micro-kernel"), ("avx2_packed_mt", "+ 4 threads"),
              ("openblas", "OpenBLAS, 1 thread"), ("openblas_mt", "OpenBLAS, 4 threads")]
    return {
        "machine": {"cpu": m1_head.get("cpu", ""), "compiler": m1_head.get("compiler", ""),
                    "cpus": m1_head.get("online_cpus", "")},
        "headline": [
            {"value": f"{gf['avx2_packed_mt'] / gf['ikj']:.0f}x",
             "label": f"faster matrix multiply than the reordered loop: "
                      f"{gf['ikj']:.1f} to {gf['avx2_packed_mt']:.0f} GFLOP/s",
             "receipts": [link(m1_name), link(m4_name)]},
            {"value": f"{100 * gf['avx2_packed'] / peak1:.0f}%",
             "label": "of the measured AVX2 peak reached by one core's packed 6x16 kernel",
             "receipts": [link(m1_name), link(pk_name)]},
            {"value": f"{min(vs_torch):.1f}-{max(vs_torch):.1f}x",
             "label": "faster softmax than torch.softmax, from Python, on the same machine",
             "receipts": [link(n) for n in cmp_names]},
            {"value": f"{100 * smmt['avx2_3pass_mt'] / triad4:.0f}%",
             "label": "of measured memory bandwidth reached by multithreaded softmax",
             "receipts": [link(smm_name), link(st_name)]},
            {"value": str(len(corpus)),
             "label": f"PyTorch traces from {len(by_model)} models analyzed for idle time "
                      f"and memory-bound operators",
             "receipts": [link(corpus_name)]},
            {"value": gate_pct,
             "label": "instruction regression caught by the CI gate, which fails any "
                      "kernel more than 5% more expensive",
             "receipts": [link(gate_name)]},
        ],
        "ladder": {"receipts": [link(m1_name), link(m4_name)],
                   "rows": [{"kernel": k, "label": l, "gflops": gf[k],
                             "reference": k.startswith("openblas")} for k, l in ladder]},
        "softmax": {"receipt": link(sm1_name),
                    "rows": [{"kernel": k, "gb_per_s": v} for k, v in sm.items()]},
        "memory_bound": {"receipt": link(corpus_name),
                         "rows": sorted(({"model": m, "min": min(v), "max": max(v),
                                          "median": statistics.median(v)}
                                         for m, v in by_model.items()),
                                        key=lambda r: -r["median"])},
    }


def compact_trace(path: Path, label: str, machine) -> dict:
    trace = perftrace.load(path)
    tid = trace.main_thread()
    ops = sorted((o for o in trace.ops if o.tid == tid), key=lambda o: (o.ts, -o.dur))
    t0 = ops[0].ts
    bounds = {id(b.op): b for b in classify(trace, machine) if b.op.tid == tid}
    names: dict[str, int] = {}
    rows = []
    for o in ops:
        b = bounds.get(id(o))
        cls = 0 if b is None else (2 if b.memory_bound else 1)
        row = [round(o.ts - t0, 1), round(o.dur, 1), o.depth,
               names.setdefault(o.name, len(names)), cls]
        if b is not None:
            row += [round(b.cost.intensity, 2), round(b.achieved_gflops, 2),
                    round(b.achieved_gbs, 2), round(b.roof_fraction, 3)]
        rows.append(row)
    gaps = find_gaps(trace, threshold_us=50, tid=tid)
    return {
        "label": label, "source": path.name, "ops": rows, "names": list(names),
        "gaps": [[round(g.start - t0, 1), round(g.dur, 1)] for g in gaps.gaps],
        "span_us": round(gaps.span_us, 1), "idle_pct": round(gaps.idle_pct, 1),
        "ridge": round(machine.ridge, 2), "peak_gflops": machine.peak_gflops,
        "bandwidth_gbs": machine.bandwidth_gbs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", type=Path, help="directory of captured traces")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = results()
    data["commit"] = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO,
                                    capture_output=True, text=True).stdout.strip()
    if a.traces:
        machine = machine_from_receipts(BENCH, 4)
        (OUT / "traces").mkdir(exist_ok=True)
        for stem, label in TRACES.items():
            t = compact_trace(a.traces / f"{stem}.json", label, machine)
            (OUT / "traces" / f"{stem}.json").write_text(json.dumps(t, separators=(",", ":")))
            print(f"wrote site/data/traces/{stem}.json ({len(t['ops'])} ops)")
    data["traces"] = [{"file": f"data/traces/{s}.json", "label": l} for s, l in TRACES.items()
                      if (OUT / "traces" / f"{s}.json").exists()]
    (OUT / "results.json").write_text(json.dumps(data, indent=1) + "\n")
    print("wrote site/data/results.json")


if __name__ == "__main__":
    main()
