"""Idle gaps: time on the main thread when no operator is running.

In eager PyTorch every operator is launched from Python, so time between
top-level operators is spent in the Python model code, the dispatcher, or
outside the model (data loading, logging). Long or frequent gaps mean the
CPU kernels are not the bottleneck.
"""
from __future__ import annotations

from dataclasses import dataclass

from .trace import Trace


@dataclass
class Gap:
    start: float  # microseconds
    dur: float
    before: str  # top-level op that ended just before the gap
    after: str  # top-level op that starts after it


@dataclass
class GapReport:
    span_us: float  # first top-level op start to last top-level op end
    busy_us: float  # time covered by at least one top-level op
    gaps: list[Gap]  # gaps at or above the threshold, longest first
    threshold_us: float

    @property
    def idle_us(self) -> float:
        return self.span_us - self.busy_us

    @property
    def idle_pct(self) -> float:
        return 100.0 * self.idle_us / self.span_us if self.span_us else 0.0


def _outermost_ops(ops):
    """Look through user annotations (ProfilerStep#N, record_function) to
    the outermost real operators; an annotation is not busy time itself."""
    out = []
    for op in ops:
        if op.cat == "user_annotation":
            out.extend(_outermost_ops(op.children))
        else:
            out.append(op)
    return out


def find_gaps(trace: Trace, threshold_us: float = 50.0, tid: int | str | None = None) -> GapReport:
    """Gaps between top-level ops on one thread (default: the main thread).

    All idle time counts toward idle_pct; only gaps of at least threshold_us
    are listed individually.
    """
    tid = trace.main_thread() if tid is None else tid
    roots = sorted(_outermost_ops([o for o in trace.roots if o.tid == tid]), key=lambda o: o.ts)
    if not roots:
        raise ValueError(f"no operators on thread {tid!r}")
    gaps: list[Gap] = []
    busy = 0.0
    cur_end, cur_name = roots[0].end, roots[0].name
    busy_start = roots[0].ts
    for op in roots[1:]:
        if op.ts > cur_end:
            busy += cur_end - busy_start
            if op.ts - cur_end >= threshold_us:
                gaps.append(Gap(cur_end, op.ts - cur_end, cur_name, op.name))
            busy_start = op.ts
        if op.end >= cur_end:
            cur_end, cur_name = op.end, op.name
    busy += cur_end - busy_start
    span = cur_end - roots[0].ts
    gaps.sort(key=lambda g: g.dur, reverse=True)
    return GapReport(span_us=span, busy_us=busy, gaps=gaps, threshold_us=threshold_us)
