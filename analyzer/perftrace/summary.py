"""Per-operator time totals."""
from __future__ import annotations

from dataclasses import dataclass

from .trace import Trace


@dataclass
class OpStats:
    name: str
    calls: int
    total_us: float  # inclusive time; nested calls of the same op count once
    self_us: float
    self_pct: float  # share of all operator self time


def op_table(trace: Trace) -> list[OpStats]:
    """One row per operator name, sorted by self time, largest first.

    Inclusive time skips calls nested inside a call of the same name, so a
    recursive op is not counted twice.
    """
    rows: dict[str, OpStats] = {}
    for op in trace.ops:
        r = rows.setdefault(op.name, OpStats(op.name, 0, 0.0, 0.0, 0.0))
        r.calls += 1
        r.self_us += op.self_time
        p = op.parent
        while p is not None and p.name != op.name:
            p = p.parent
        if p is None:
            r.total_us += op.dur
    all_self = sum(r.self_us for r in rows.values()) or 1.0
    for r in rows.values():
        r.self_pct = 100.0 * r.self_us / all_self
    return sorted(rows.values(), key=lambda r: r.self_us, reverse=True)
