import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import perf_gate  # noqa: E402


def test_parse_totals_line():
    text = "version: 1\nevents: Ir\nfn=main\n10 5\ntotals: 10487674\n"
    assert perf_gate.parse_callgrind_total(text) == 10487674


def test_parse_summary_line():
    assert perf_gate.parse_callgrind_total("events: Ir\nsummary: 42\n") == 42


def test_judge_threshold_is_exclusive():
    assert perf_gate.judge(1000, 1050, 5.0) == "ok"     # exactly 5%: allowed
    assert perf_gate.judge(1000, 1051, 5.0) == "fail"
    assert perf_gate.judge(1000, 900, 5.0) == "ok"      # faster is fine


def test_judge_skips_missing_counts():
    assert perf_gate.judge(0, 1000, 5.0) == "skip"
    assert perf_gate.judge(1000, 0, 5.0) == "skip"


def test_list_kernels_none_for_benchmark_without_kernel_list(tmp_path):
    old = tmp_path / "old_bench"
    old.write_text("#!/bin/sh\necho 'usage: bench_matmul N REPS'\n")
    old.chmod(0o755)
    new = tmp_path / "new_bench"
    new.write_text("#!/bin/sh\necho 'usage: bench'\necho 'kernels: naive ikj'\n")
    new.chmod(0o755)
    assert perf_gate.list_kernels(old) is None
    assert perf_gate.list_kernels(new) == ["naive", "ikj"]
