"""Call-tree reconstruction on small hand-written traces with known answers."""
import pytest

from perftrace.trace import from_events


def ev(name, ts, dur, tid=1, cat="cpu_op", **args):
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "tid": tid, "pid": 1,
            "args": args}


def test_nesting_and_self_time():
    t = from_events([
        ev("aten::conv2d", 0, 100),
        ev("aten::convolution", 1, 98),
        ev("aten::mkldnn_convolution", 2, 90),
        ev("aten::empty", 3, 5),
        ev("aten::relu", 110, 20),
    ])
    conv, convolution, mkl, empty, relu = sorted(t.ops, key=lambda o: o.ts)
    assert [o.name for o in t.roots] == ["aten::conv2d", "aten::relu"]
    assert convolution.parent is conv and mkl.parent is convolution and empty.parent is mkl
    assert relu.parent is None
    assert conv.self_time == pytest.approx(2)
    assert mkl.self_time == pytest.approx(85)
    assert mkl.depth == 2


def test_siblings_are_not_nested():
    t = from_events([ev("a", 0, 100), ev("b", 10, 20), ev("c", 40, 20)])
    a = t.ops[0]
    assert [c.name for c in a.children] == ["b", "c"]
    assert a.self_time == pytest.approx(60)


def test_threads_are_separate_and_main_thread_is_busiest():
    t = from_events([ev("x", 0, 100, tid=1), ev("y", 10, 10, tid=2), ev("z", 50, 500, tid=2)])
    assert all(o.parent is None for o in t.ops)
    assert t.main_thread() == 2


def test_float_rounding_at_the_edges():
    # A child that ends 0.0004 us after its parent still nests.
    t = from_events([ev("p", 0.0, 10.0), ev("c", 5.0, 5.0004)])
    assert t.ops[1].parent is t.ops[0]


def test_non_operator_events_are_ignored():
    t = from_events([
        {"ph": "M", "name": "process_name", "pid": 1, "tid": 0, "args": {"name": "x"}},
        {"ph": "X", "cat": "Trace", "name": "PyTorch Profiler (0)", "ts": 0, "dur": 1000, "tid": "s"},
        {"ph": "i", "name": "marker", "ts": 5, "tid": 1},
        ev("aten::add", 1, 2),
    ])
    assert [o.name for o in t.ops] == ["aten::add"]


def test_empty_trace_has_no_main_thread():
    with pytest.raises(ValueError):
        from_events([]).main_thread()
