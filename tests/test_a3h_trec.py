"""A3 TREC writer/validator: unique docs, ranks 1..k, scores non-increasing (official-scorer consistency)."""
import pytest

from src.a3 import metrics


def _rows(path):
    return [line.split() for line in open(path, encoding="utf-8") if line.strip()]


def test_write_run_dedups_and_ranks(tmp_path):
    p = tmp_path / "r.trec"
    run = {"q1": [("a", 3.0), ("b", 2.0), ("a", 1.5), ("c", 1.0)], "q2": [("x", 0.0)]}
    info = metrics.write_run(p, run, run_id="t", k=100, expected_qids={"q1", "q2"})
    rows = _rows(p)
    q1 = [r for r in rows if r[0] == "q1"]
    assert [r[2] for r in q1] == ["a", "b", "c"]
    assert [int(r[3]) for r in q1] == [1, 2, 3]
    assert all(len(r) == 6 for r in rows)
    assert info == {"n_queries": 2, "n_rows": 4}


def test_write_run_truncates_to_k(tmp_path):
    p = tmp_path / "r.trec"
    metrics.write_run(p, {"q": [(f"d{i}", 100 - i) for i in range(150)]}, run_id="t", k=100)
    assert len(_rows(p)) == 100


@pytest.mark.parametrize("body,msg", [
    ("q Q0 a 1 2.0 t\nq Q0 a 2 1.0 t\n", "duplicate"),
    ("q Q0 a 1 2.0 t\nq Q0 b 3 1.0 t\n", "ranks"),
    ("q Q0 a 1 1.0 t\nq Q0 b 2 2.0 t\n", "scores increase"),
    ("q Q0 a 1 1.0\n", "6 columns"),
])
def test_validator_rejects_bad_runs(tmp_path, body, msg):
    p = tmp_path / "bad.trec"
    p.write_text(body, encoding="utf-8")
    with pytest.raises(metrics.TrecValidationError, match=msg):
        metrics.validate_trec(p)


def test_validator_rejects_unexpected_queries(tmp_path):
    p = tmp_path / "r.trec"
    p.write_text("q9 Q0 a 1 1.0 t\n", encoding="utf-8")
    with pytest.raises(metrics.TrecValidationError, match="unexpected"):
        metrics.validate_trec(p, expected_qids={"q1"})
