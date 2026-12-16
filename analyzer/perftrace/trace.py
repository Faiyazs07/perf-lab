"""Load a PyTorch profiler Chrome trace and rebuild the operator call tree.

torch.profiler exports one complete ("ph": "X") event per operator call, with
start time `ts` and duration `dur` in microseconds. Nested calls are not
linked explicitly: aten::conv2d calls aten::convolution, which calls
aten::_convolution, and so on, and each appears as its own event whose time
range lies inside its caller's. The tree is rebuilt from that containment,
per thread.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Events that describe operators; others (process names, profiler spans,
# instant markers) are ignored. GPU traces use other categories too, which
# this CPU-only tool does not handle.
OP_CATEGORIES = {"cpu_op", "user_annotation"}


@dataclass
class Op:
    name: str
    ts: float  # start, microseconds
    dur: float  # microseconds
    tid: int | str
    args: dict[str, Any] = field(default_factory=dict)
    cat: str = "cpu_op"
    parent: Op | None = field(default=None, repr=False)
    children: list[Op] = field(default_factory=list, repr=False)

    @property
    def end(self) -> float:
        return self.ts + self.dur

    @property
    def self_time(self) -> float:
        """Time not spent in child operators (never negative)."""
        return max(0.0, self.dur - sum(c.dur for c in self.children))

    @property
    def depth(self) -> int:
        d, p = 0, self.parent
        while p is not None:
            d, p = d + 1, p.parent
        return d

    @property
    def input_dims(self) -> list[list[int]]:
        return self.args.get("Input Dims", [])

    @property
    def input_types(self) -> list[str]:
        return self.args.get("Input type", [])


@dataclass
class Trace:
    ops: list[Op]  # every operator, sorted by (tid, ts)
    path: str = ""

    @property
    def roots(self) -> list[Op]:
        """Top-level operators (no caller), sorted by start time."""
        return sorted((o for o in self.ops if o.parent is None), key=lambda o: o.ts)

    def threads(self) -> list[int | str]:
        return sorted({o.tid for o in self.ops}, key=str)

    def main_thread(self) -> int | str:
        """The thread with the most top-level operator time."""
        busy: dict[int | str, float] = {}
        for o in self.roots:
            busy[o.tid] = busy.get(o.tid, 0.0) + o.dur
        if not busy:
            raise ValueError("trace has no operators")
        return max(busy, key=busy.get)


def _build_tree(ops: list[Op]) -> None:
    """Link each op to the innermost op on its thread that contains it.

    Ops are sorted by start time with longer ops first on ties, so a caller
    always precedes its callees; a stack holds the chain of open callers.
    Timestamps are floats with sub-microsecond parts, so a child may end a
    hair after its parent; a small tolerance absorbs that.
    """
    eps = 1e-3  # microseconds
    stack: list[Op] = []
    for op in ops:
        while stack and op.ts >= stack[-1].end - eps:
            stack.pop()
        if stack and op.end <= stack[-1].end + eps:
            op.parent = stack[-1]
            stack[-1].children.append(op)
        stack.append(op)


def from_events(events: list[dict[str, Any]], path: str = "") -> Trace:
    ops = [
        Op(name=e["name"], ts=float(e["ts"]), dur=float(e.get("dur", 0.0)), tid=e.get("tid", 0),
           args=e.get("args", {}) or {}, cat=e.get("cat", ""))
        for e in events
        if e.get("ph") == "X" and e.get("cat") in OP_CATEGORIES
    ]
    ops.sort(key=lambda o: (str(o.tid), o.ts, -o.dur))
    by_thread: dict[int | str, list[Op]] = {}
    for o in ops:
        by_thread.setdefault(o.tid, []).append(o)
    for thread_ops in by_thread.values():
        _build_tree(thread_ops)
    return Trace(ops=ops, path=path)


def load(path: str | Path) -> Trace:
    """Load a trace written by torch.profiler's export_chrome_trace."""
    data = json.loads(Path(path).read_text())
    events = data["traceEvents"] if isinstance(data, dict) else data
    return from_events(events, str(path))
