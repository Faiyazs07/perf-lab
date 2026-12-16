"""Classify operators as memory- or compute-bound against a machine roofline.

The machine is two numbers: peak FLOP/s and memory bandwidth. Their ratio is
the ridge point; an op whose arithmetic intensity (FLOP/byte) is below it
cannot reach peak even with perfect code, because memory can't feed it.

Only the outermost op with a cost estimate is classified in each call
stack (aten::conv2d, not also its convolution/_convolution/mkldnn children),
so FLOPs are not counted several times. Its wall time is its inclusive
duration.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .cost import Cost, estimate
from .trace import Op, Trace


@dataclass(frozen=True)
class Machine:
    peak_gflops: float
    bandwidth_gbs: float

    @property
    def ridge(self) -> float:
        """Arithmetic intensity (FLOP/byte) where the two roofs meet."""
        return self.peak_gflops / self.bandwidth_gbs

    def roof(self, intensity: float) -> float:
        """Attainable GFLOP/s at the given intensity."""
        return min(self.peak_gflops, self.bandwidth_gbs * intensity)


def _receipt_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def machine_from_receipts(directory: str | Path, threads: int) -> Machine:
    """Build a Machine from the newest peak-flops and stream-bandwidth receipts.

    Uses the best ISA the probe measured (PyTorch's oneDNN kernels use
    AVX-512 where present) at the given thread count.
    """
    directory = Path(directory)

    def newest(pattern: str) -> Path:
        files = sorted(directory.glob(pattern))
        if not files:
            raise FileNotFoundError(f"no {pattern} receipt in {directory}")
        return files[-1]

    peak = [r for r in _receipt_rows(newest("*_peak-flops.csv")) if int(r["threads"]) == threads]
    bw = [r for r in _receipt_rows(newest("*_stream-bandwidth.csv")) if int(r["threads"]) == threads]
    if not peak or not bw:
        raise ValueError(f"receipts have no measurement for {threads} thread(s)")
    return Machine(max(float(r["gflops"]) for r in peak), max(float(r["gb_per_s"]) for r in bw))


@dataclass
class OpBound:
    op: Op
    cost: Cost
    attainable_gflops: float
    memory_bound: bool

    @property
    def achieved_gflops(self) -> float:
        return self.cost.flops / (self.op.dur * 1e3) if self.op.dur > 0 else 0.0

    @property
    def achieved_gbs(self) -> float:
        return self.cost.bytes / (self.op.dur * 1e3) if self.op.dur > 0 else 0.0

    @property
    def roof_fraction(self) -> float:
        """Achieved over attainable: how close the op came to its roof."""
        return self.achieved_gflops / self.attainable_gflops if self.attainable_gflops else 0.0


def classify(trace: Trace, machine: Machine) -> list[OpBound]:
    """One OpBound per outermost estimable op, in trace order."""
    out: list[OpBound] = []

    def visit(op: Op) -> None:
        cost = estimate(op)
        if cost is not None and cost.bytes > 0:
            out.append(OpBound(op, cost, machine.roof(cost.intensity),
                               cost.intensity < machine.ridge))
            return  # children are the same work, already counted
        for child in op.children:
            visit(child)

    for root in sorted(trace.roots, key=lambda o: o.ts):
        visit(root)
    return out
