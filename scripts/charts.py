#!/usr/bin/env python3
"""Draw the headline charts (SVG) straight from receipts in benchmarks/.

    python3 scripts/charts.py            # writes docs/img/*.svg

Charts:
  matmul_ladder.svg        GFLOP/s of each matmul optimization step at n=1024,
                           with OpenBLAS as the reference (one receipt pair,
                           same commit and session, so the steps are comparable).
  memory_bound_by_model.svg  share of classified operator time that is
                           memory-bound, per model: range over the 6 captured
                           configurations, dot at the median.

Every number drawn is read from a receipt; the receipt files are named in
the chart footer.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks"

# Reference palette (dataviz skill): text inks, recessive grid, series slot 1,
# and a neutral gray for the reference (OpenBLAS) bars.
STYLE = """
.viz-root { --surface-1:#ffffff; --text-primary:#191919; --text-secondary:#666666;
            --grid:#e5e5e5; --ref:#8c8c8c; --series-1:#257de0; }
@media (prefers-color-scheme: dark) {
  .viz-root { --surface-1:#191919; --text-primary:#efefef; --text-secondary:#9c9c9c;
              --grid:#333333; --ref:#7a7a7a; --series-1:#338ced; } }
text { font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; fill: var(--text-primary); }
.title { font-size: 17px; font-weight: 600; }
.sec { fill: var(--text-secondary); font-size: 12px; }
.lbl { font-size: 13px; }
.val { font-size: 13px; font-weight: 600; }
.grid { stroke: var(--grid); stroke-width: 1; }
.bar { fill: var(--series-1); }
.ref { fill: var(--ref); }
.range { stroke: var(--series-1); stroke-width: 2; stroke-linecap: round; opacity: .45; }
.dot { fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }
"""


def read_receipt(pattern: str) -> tuple[Path, list[dict]]:
    files = sorted(BENCH.glob(pattern))
    if not files:
        raise SystemExit(f"no receipt matching {pattern}")
    path = files[-1]
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
    return path, list(csv.DictReader(lines))


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(width: int, height: int, body: list[str], label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" class="viz-root" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(label)}">\n'
            f'<style>{STYLE}</style>\n'
            f'<rect width="{width}" height="{height}" style="fill:var(--surface-1)"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def bar_end(x0: float, y: float, w: float, h: float, cls: str) -> str:
    """Bar with a 4px rounded data end and a square baseline end."""
    if w < 0.5:
        return ""
    r = min(4.0, w, h / 2)
    return (f'<path class="{cls}" d="M{x0:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} '
            f'v{h - 2 * r:.1f} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"/>')


LADDER = [  # (kernel, step label, reference?)
    ("naive", "Naive triple loop", False),
    ("ikj", "Loop reorder (i-k-j)", False),
    ("blocked", "Cache blocking", False),
    ("avx2_blocked", "AVX2 SIMD + blocking", False),
    ("avx2_packed", "Packed 6x16 micro-kernel", False),
    ("avx2_packed_mt", "+ 4 threads (pthreads)", False),
    ("openblas", "OpenBLAS, 1 thread", True),
    ("openblas_mt", "OpenBLAS, 4 threads", True),
]


def matmul_ladder() -> tuple[str, list[Path]]:
    p1, r1 = read_receipt("*_matmul-1thread.csv")
    p4, r4 = read_receipt("*_matmul-4threads.csv")
    gflops = {r["kernel"]: float(r["gflops"]) for r in r1 + r4}
    ikj = gflops["ikj"]

    W, left, right, top, row = 760, 210, 150, 84, 34
    H = top + row * len(LADDER) + 70
    plot_w = W - left - right
    xmax = 600.0
    sx = lambda v: left + plot_w * v / xmax
    body = [f'<text class="title" x="24" y="32">Matrix multiply, 1024 x 1024 single precision</text>',
            f'<text class="sec" x="24" y="52">GFLOP/s, higher is better. Same commit and session for '
            f'every bar; speedup vs the i-k-j loop.</text>']
    for v in range(0, 601, 100):
        x = sx(v)
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" '
                    f'y2="{top + row * len(LADDER)}"/>')
        body.append(f'<text class="sec" x="{x:.1f}" y="{top + row * len(LADDER) + 18}" '
                    f'text-anchor="middle">{v}</text>')
    for i, (k, label, ref) in enumerate(LADDER):
        y = top + i * row
        g = gflops[k]
        body.append(f'<text class="lbl" x="{left - 12}" y="{y + 18}" text-anchor="end">{esc(label)}</text>')
        body.append(bar_end(sx(0), y + 5, sx(g) - sx(0), row - 12, "ref" if ref else "bar"))
        speed = "  baseline" if k == "ikj" else f"  {g / ikj:.1f}x" if g / ikj < 10 else f"  {g / ikj:.0f}x"
        val = f"{g:.1f}" if g < 100 else f"{g:.0f}"
        body.append(f'<text class="val" x="{sx(g) + 8:.1f}" y="{y + 18}">{val}'
                    f'<tspan class="sec">{speed}</tspan></text>')
    stem = p1.name.rsplit("_", 1)[0]  # date_commit, shared by both receipts
    body.append(f'<text class="sec" x="24" y="{H - 16}">Receipts: benchmarks/{stem}_matmul-'
                f'{{1thread,4threads}}.csv. Xeon @2.1 GHz, 4 vCPUs, gcc 13.3 -O2.</text>')
    return svg(W, H, body, "Matmul GFLOP/s per optimization step"), [p1, p4]


MODEL_NAMES = {
    "resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenet_v3_small": "MobileNetV3-S",
    "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T", "vit_b_16": "ViT-B/16",
    "bert_base": "BERT-base", "distilbert": "DistilBERT", "gpt2": "GPT-2", "t5_small": "T5-small",
}


def memory_bound_by_model() -> tuple[str, list[Path]]:
    path, rows = read_receipt("*_trace-corpus-60.csv")
    by_model: dict[str, list[float]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(float(r["memory_bound_pct"]))
    order = sorted(by_model, key=lambda m: -statistics.median(by_model[m]))

    W, left, right, top, row = 760, 150, 60, 84, 30
    H = top + row * len(order) + 70
    plot_w = W - left - right
    sx = lambda v: left + plot_w * v / 100
    body = ['<text class="title" x="24" y="32">How much model time is memory-bound?</text>',
            '<text class="sec" x="24" y="52">Share of classified PyTorch operator time below the '
            'roofline ridge. Line: range over 6 configs; dot: median.</text>']
    for v in range(0, 101, 20):
        x = sx(v)
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{top + row * len(order)}"/>')
        body.append(f'<text class="sec" x="{x:.1f}" y="{top + row * len(order) + 18}" '
                    f'text-anchor="middle">{v}%</text>')
    for i, m in enumerate(order):
        vals = by_model[m]
        y = top + i * row + row / 2
        lo, hi, med = min(vals), max(vals), statistics.median(vals)
        body.append(f'<text class="lbl" x="{left - 12}" y="{y + 4.5:.1f}" text-anchor="end">'
                    f'{esc(MODEL_NAMES.get(m, m))}</text>')
        body.append(f'<line class="range" x1="{sx(lo):.1f}" y1="{y:.1f}" x2="{sx(hi):.1f}" y2="{y:.1f}"/>')
        body.append(f'<circle class="dot" cx="{sx(med):.1f}" cy="{y:.1f}" r="5"/>')
        tx, anchor = (sx(hi) + 10, "start") if hi < 85 else (sx(lo) - 10, "end")
        body.append(f'<text class="val" x="{tx:.1f}" y="{y + 4.5:.1f}" text-anchor="{anchor}">'
                    f'{med:.0f}%</text>')
    body.append(f'<text class="sec" x="24" y="{H - 16}">Receipt: benchmarks/{path.name}. '
                f'60 traces, batch 1/4/16 x 1/4 threads, torch 2.16 CPU.</text>')
    return svg(W, H, body, "Memory-bound share of operator time per model"), [path]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, default=REPO / "docs" / "img")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("matmul_ladder", matmul_ladder), ("memory_bound_by_model", memory_bound_by_model)):
        text, _ = fn()
        (a.out / f"{name}.svg").write_text(text)
        print(f"wrote {a.out / name}.svg")


if __name__ == "__main__":
    main()
