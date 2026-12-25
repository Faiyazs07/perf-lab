import json

from perftrace.cli import main

FIXTURE = "tests/fixtures/tiny_cnn.json"


def test_text_report_without_machine(capsys):
    assert main([FIXTURE, "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "aten::" in out and "idle" in out and "roofline" not in out


def test_json_report_with_machine(capsys):
    assert main([FIXTURE, "--json", "--peak-gflops", "100", "--bandwidth-gbs", "10"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["machine"]["ridge"] == 10
    assert 0 <= r["memory_bound_pct"] <= 100
    assert r["classified"] and all("intensity" in c for c in r["classified"])


def test_receipts_option(capsys):
    assert main([FIXTURE, "--receipts", "../benchmarks", "--threads", "4"]) == 0
    assert "ridge" in capsys.readouterr().out


def test_peak_without_bandwidth_is_an_error(capsys):
    import pytest
    with pytest.raises(SystemExit):
        main([FIXTURE, "--peak-gflops", "100"])
