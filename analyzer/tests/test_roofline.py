import textwrap

import pytest

import perftrace
from perftrace.roofline import Machine, classify, machine_from_receipts
from perftrace.trace import from_events
from test_trace import ev

M = Machine(peak_gflops=100.0, bandwidth_gbs=10.0)  # ridge = 10 FLOP/byte


def mm(n, ts, dur, tid=1):
    return ev("aten::mm", ts, dur, tid, **{"Input Dims": [[n, n], [n, n]],
                                             "Input type": ["float", "float"]})


def test_ridge_and_roof():
    assert M.ridge == 10
    assert M.roof(1) == 10 and M.roof(50) == 100


def test_classifies_big_matmul_compute_bound_and_relu_memory_bound():
    relu = ev("aten::relu", 300, 10, **{"Input Dims": [[1000]], "Input type": ["float"]})
    t = from_events([mm(512, 0, 100), relu])
    big, small = classify(t, M)
    assert not big.memory_bound and small.memory_bound
    # Intensity of a 512 matmul is 512/6 > ridge, so the roof is the peak.
    assert big.attainable_gflops == 100
    assert small.attainable_gflops == pytest.approx(10 / 8)
    assert small.achieved_gbs == pytest.approx(8000 / 10e3)


def test_nested_ops_counted_once():
    outer = ev("aten::matmul", 0, 100, **{"Input Dims": [[64, 64], [64, 64]],
                                             "Input type": ["float", "float"]})
    t = from_events([outer, mm(64, 10, 80)])
    (only,) = classify(t, M)
    assert only.op.name == "aten::matmul"


def test_unestimated_parent_descends_to_children():
    parent = ev("my_block", 0, 200)
    t = from_events([parent, mm(64, 10, 80), mm(64, 100, 80)])
    assert [b.op.name for b in classify(t, M)] == ["aten::mm", "aten::mm"]


def test_machine_from_receipts(tmp_path):
    (tmp_path / "2026-01-01_x_peak-flops.csv").write_text(textwrap.dedent("""\
        # commit: abc
        isa,threads,gflops
        avx2_fma,1,90
        avx512_fma,1,170
        avx512_fma,4,650
        """))
    (tmp_path / "2026-01-01_x_stream-bandwidth.csv").write_text(
        "# commit: abc\ntest,threads,mib_per_array,gb_per_s\ntriad,1,1024,11\ntriad,4,1024,38\n")
    assert machine_from_receipts(tmp_path, 4) == Machine(650, 38)
    assert machine_from_receipts(tmp_path, 1) == Machine(170, 11)
    with pytest.raises(ValueError):
        machine_from_receipts(tmp_path, 2)


def test_real_receipts_load():
    m = machine_from_receipts("../benchmarks", 4)
    assert m.peak_gflops > m.bandwidth_gbs > 0
