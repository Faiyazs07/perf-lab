"""Invariants that must hold on a real torch.profiler trace."""
from pathlib import Path

import pytest

import perftrace

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_cnn.json"


@pytest.fixture(scope="module")
def trace():
    return perftrace.load(FIXTURE)


def test_top_level_ops_match_the_model(trace):
    # tests/fixtures/make_fixtures.py: conv, relu, conv, relu, flatten, linear
    assert [o.name for o in trace.roots] == [
        "aten::conv2d", "aten::relu", "aten::conv2d", "aten::relu", "aten::flatten", "aten::linear"]


def test_children_lie_inside_parents(trace):
    for op in trace.ops:
        if op.parent is not None:
            assert op.parent.ts - 1e-3 <= op.ts and op.end <= op.parent.end + 1e-3
            assert op.tid == op.parent.tid


def test_self_times_add_up_to_top_level_time(trace):
    total_self = sum(o.self_time for o in trace.ops)
    total_roots = sum(o.dur for o in trace.roots)
    assert total_self == pytest.approx(total_roots, rel=1e-9)


def test_shapes_are_recorded(trace):
    conv = trace.roots[0]
    assert conv.input_dims[0] == [1, 3, 16, 16]
    assert conv.input_dims[1] == [8, 3, 3, 3]
    assert conv.input_types[0] == "float"
