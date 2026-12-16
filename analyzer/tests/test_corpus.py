import importlib.util
import json
import shutil
from pathlib import Path

spec = importlib.util.spec_from_file_location("corpus", Path(__file__).parents[1] / "scripts/corpus.py")
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)


def test_summarize_fixture(tmp_path):
    shutil.copy("tests/fixtures/tiny_cnn.json", tmp_path / "tiny.json")
    (tmp_path / "manifest.json").write_text(json.dumps([
        {"model": "tiny", "batch": 1, "threads": 4, "ms_per_iter": 0.3, "trace": "tiny.json"}]))
    (row,) = corpus.summarize(tmp_path, Path("../benchmarks"))
    assert set(row) == set(corpus.COLUMNS)
    assert row["model"] == "tiny" and row["ops"] == 40
    assert 0 <= float(row["memory_bound_pct"]) <= 100
