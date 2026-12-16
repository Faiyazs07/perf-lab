import pytest

import perftrace
from perftrace.summary import op_table
from perftrace.trace import from_events
from test_trace import ev


def test_totals_self_and_percent():
    t = from_events([
        ev("aten::linear", 0, 100),
        ev("aten::addmm", 10, 80),
        ev("aten::linear", 200, 50),
        ev("aten::relu", 300, 50),
    ])
    rows = {r.name: r for r in op_table(t)}
    assert rows["aten::linear"].calls == 2
    assert rows["aten::linear"].total_us == pytest.approx(150)
    assert rows["aten::linear"].self_us == pytest.approx(70)
    assert rows["aten::addmm"].self_us == pytest.approx(80)
    assert sum(r.self_pct for r in rows.values()) == pytest.approx(100)
    assert [r.name for r in op_table(t)][0] == "aten::addmm"


def test_recursive_calls_are_not_double_counted():
    t = from_events([ev("f", 0, 100), ev("f", 10, 50)])
    (row,) = op_table(t)
    assert row.calls == 2 and row.total_us == pytest.approx(100) and row.self_us == pytest.approx(100)


def test_real_trace_self_time_matches_roots():
    t = perftrace.load("tests/fixtures/tiny_cnn.json")
    rows = op_table(t)
    assert sum(r.self_us for r in rows) == pytest.approx(sum(o.dur for o in t.roots))
