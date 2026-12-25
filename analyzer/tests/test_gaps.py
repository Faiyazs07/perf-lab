import pytest

import perftrace
from perftrace.gaps import find_gaps
from perftrace.trace import from_events
from test_trace import ev


def test_gaps_listed_longest_first_and_idle_fraction():
    t = from_events([
        ev("a", 0, 100),
        ev("b", 300, 100),   # 200 us gap after a
        ev("c", 410, 50),    # 10 us gap: counted as idle, not listed
        ev("d", 1000, 100),  # 540 us gap after c
    ])
    r = find_gaps(t, threshold_us=50)
    assert [(g.before, g.after, g.dur) for g in r.gaps] == [("c", "d", 540), ("a", "b", 200)]
    assert r.span_us == pytest.approx(1100)
    assert r.busy_us == pytest.approx(350)
    assert r.idle_pct == pytest.approx(100 * 750 / 1100)


def test_nested_ops_do_not_create_gaps():
    t = from_events([ev("outer", 0, 100), ev("inner", 10, 10), ev("inner", 80, 10), ev("next", 100, 10)])
    r = find_gaps(t, threshold_us=1)
    assert r.gaps == [] and r.idle_us == pytest.approx(0)


def test_overlapping_top_level_ops_on_one_thread():
    # Can happen with ops recorded from callbacks; the union is busy time.
    t = from_events([ev("a", 0, 100), ev("b", 50, 100)])
    t.ops[1].parent = None
    t.ops[0].children.clear()
    r = find_gaps(t, threshold_us=1)
    assert r.busy_us == pytest.approx(150) and r.gaps == []


def test_only_the_chosen_thread():
    t = from_events([ev("a", 0, 1000, tid=1), ev("x", 0, 10, tid=2), ev("y", 500, 10, tid=2)])
    assert find_gaps(t).gaps == []
    assert find_gaps(t, tid=2).gaps[0].dur == pytest.approx(490)


def test_real_trace_busy_plus_idle_is_span():
    r = find_gaps(perftrace.load("tests/fixtures/tiny_cnn.json"), threshold_us=0)
    assert r.busy_us + r.idle_us == pytest.approx(r.span_us)
    assert sum(g.dur for g in r.gaps) == pytest.approx(r.idle_us)


def test_unknown_thread():
    with pytest.raises(ValueError):
        find_gaps(from_events([ev("a", 0, 1)]), tid=99)


def test_annotation_wrapper_does_not_hide_gaps():
    # ProfilerStep#0 wraps two 10 us ops with a 70 us gap between them.
    t = from_events([ev("ProfilerStep#0", 0, 100, cat="user_annotation"),
                     ev("aten::a", 5, 10), ev("aten::b", 85, 10)])
    r = find_gaps(t, threshold_us=50)
    assert r.busy_us == 20 and len(r.gaps) == 1
    assert r.gaps[0].dur == 70 and (r.gaps[0].before, r.gaps[0].after) == ("aten::a", "aten::b")
