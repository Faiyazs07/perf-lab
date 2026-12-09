#!/usr/bin/env python3
"""Draw a roofline chart (SVG) from measured ceilings and benchmark results.

Inputs are the CSVs printed by bin/peak, bin/stream and bin/bench_matmul.
Ceilings:
    compute = measured peak FMA GFLOP/s (per ISA)
    memory  = measured triad GB/s x arithmetic intensity
Kernel points are placed at matmul's minimum-traffic arithmetic intensity:
2n^3 flops over 3 n^2 floats moved (read A and B, write C), i.e. n/6 FLOP/byte.
Real kernels move more bytes than that, so this is the best case.

Example:
    ./bin/peak > results/peak.csv
    ./bin/stream > results/stream.csv
    ./bin/bench_matmul -n 1024 -t 1 > results/bench_1t.csv
    python3 scripts/roofline.py --peak results/peak.csv --stream results/stream.csv \\
        --bench results/bench_1t.csv --threads 1 -o results/roofline_1t.svg
"""
import argparse
import csv
import math
import sys
from pathlib import Path

W, H = 640, 400
PAD_L, PAD_R, PAD_T, PAD_B = 64, 170, 48, 56
X_MIN, X_MAX = 0.0625, 1024.0  # FLOP/byte

# Reference palette (dataviz skill): text inks, recessive grid, series slot 1.
STYLE = """
.viz-root { --surface-1:#ffffff; --text-primary:#191919; --text-secondary:#666666;
            --grid:#e5e5e5; --ceiling:#8c8c8c; --series-1:#257de0; }
@media (prefers-color-scheme: dark) {
  .viz-root { --surface-1:#191919; --text-primary:#efefef; --text-secondary:#9c9c9c;
              --grid:#333333; --ceiling:#7a7a7a; --series-1:#338ced; } }
text { font-family: system-ui, sans-serif; fill: var(--text-primary); }
.sec { fill: var(--text-secondary); font-size: 11px; }
.grid { stroke: var(--grid); stroke-width: 1; }
.ceil { stroke: var(--ceiling); stroke-width: 2; fill: none; }
.pt { fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }
"""


def read_rows(path: Path) -> list[dict]:
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
    return list(csv.DictReader(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--peak", type=Path, required=True)
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--threads", choices=["1", "all"], default="1",
                    help="use 1-thread ceilings or all-thread ceilings")
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args()

    def pick(rows, key):  # 1-thread row, or the row with the most threads
        rows = sorted(rows, key=lambda r: int(r["threads"]))
        return rows[0] if args.threads == "1" else rows[-1]

    peak_rows = read_rows(args.peak)
    ceilings = []
    for isa in dict.fromkeys(r["isa"] for r in peak_rows):
        r = pick([p for p in peak_rows if p["isa"] == isa], "threads")
        ceilings.append((isa.replace("_", " "), float(r["gflops"]), int(r["threads"])))
    s = pick(read_rows(args.stream), "threads")
    bw, bw_threads = float(s["gb_per_s"]), int(s["threads"])
    points = [(r["kernel"], int(r["n"]) / 6.0, float(r["gflops"])) for r in read_rows(args.bench)]
    if not points:
        raise SystemExit("no benchmark rows")

    top = max(c[1] for c in ceilings)
    y_min = 10 ** math.floor(math.log10(min(bw * X_MIN, min(p[2] for p in points)) * 0.8))
    y_max = 10 ** math.ceil(math.log10(top * 1.2))

    def sx(x): return PAD_L + (math.log10(x) - math.log10(X_MIN)) / (math.log10(X_MAX) - math.log10(X_MIN)) * (W - PAD_L - PAD_R)
    def sy(y): return H - PAD_B - (math.log10(y) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min)) * (H - PAD_T - PAD_B)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" class="viz-root" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
           f"<style>{STYLE}</style>", f'<rect width="{W}" height="{H}" fill="var(--surface-1)"/>']
    who = "1 thread" if args.threads == "1" else f"{bw_threads} threads"
    out.append(f'<text x="{PAD_L}" y="22" font-size="15" font-weight="600">Matmul roofline, {who}</text>')
    out.append(f'<text x="{PAD_L}" y="38" class="sec">Points at minimum-traffic intensity n/6 FLOP/byte; '
               f'ceilings measured by bin/peak and bin/stream</text>')

    # Grid and axes (powers of ten / two).
    y = y_min
    while y <= y_max * 1.001:
        out.append(f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{sy(y):.1f}" y2="{sy(y):.1f}"/>')
        out.append(f'<text class="sec" x="{PAD_L - 6}" y="{sy(y) + 4:.1f}" text-anchor="end">{y:g}</text>')
        y *= 10
    x = X_MIN
    while x <= X_MAX:
        out.append(f'<line class="grid" x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{PAD_T}" y2="{H - PAD_B}"/>')
        out.append(f'<text class="sec" x="{sx(x):.1f}" y="{H - PAD_B + 16}" text-anchor="middle">{x:g}</text>')
        x *= 4
    out.append(f'<text class="sec" x="{(PAD_L + W - PAD_R) / 2}" y="{H - 14}" text-anchor="middle">'
               f'Arithmetic intensity (FLOP/byte, log)</text>')
    out.append(f'<text class="sec" transform="translate(16 {(PAD_T + H - PAD_B) / 2}) rotate(-90)" '
               f'text-anchor="middle">GFLOP/s (log)</text>')

    # Ceilings: memory slope until it meets each compute roof.
    for name, g, _ in sorted(ceilings, key=lambda c: c[1]):
        ridge = g / bw
        x0 = X_MIN
        pts = [(x0, bw * x0), (ridge, g), (X_MAX, g)] if ridge > X_MIN else [(X_MIN, g), (X_MAX, g)]
        d = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in pts)
        out.append(f'<polyline class="ceil" points="{d}"/>')
        out.append(f'<text class="sec" x="{W - PAD_R + 6}" y="{sy(g) + 4:.1f}">{name} peak {g:.0f}</text>')
    out.append(f'<text class="sec" transform="translate({sx(X_MIN * 2):.1f} {sy(bw * X_MIN * 2) - 6:.1f}) '
               f'rotate({-math.degrees(math.atan2(sy(bw * X_MIN) - sy(bw * X_MIN * 4), sx(X_MIN * 4) - sx(X_MIN))):.1f})">'
               f'memory {bw:.1f} GB/s</text>')

    # Kernel points, labeled directly; labels are nudged apart vertically.
    placed: list[float] = []
    for name, ai, g in sorted(points, key=lambda p: -p[2]):
        cx, cy = sx(ai), sy(g)
        out.append(f'<circle class="pt" cx="{cx:.1f}" cy="{cy:.1f}" r="5"><title>{name}: {g:.1f} GFLOP/s</title></circle>')
        ly = cy + 4
        while any(abs(ly - p) < 13 for p in placed):
            ly += 13
        placed.append(ly)
        # Left of the point: the right margin holds the ceiling labels.
        out.append(f'<text x="{cx - 9:.1f}" y="{ly:.1f}" font-size="11" text-anchor="end">{name} {g:.1f}</text>')
    out.append("</svg>")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
