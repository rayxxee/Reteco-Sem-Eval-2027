"""
tests/test_eval_utils.py
Unit tests for eval_utils.py with hand-computed nDCG@10, aggregation, and validation.
"""
import math
import tempfile
from pathlib import Path
import pytest

from src.a2.eval_utils import (
    evaluate_run_per_query,
    aggregate_scores,
    write_trec_run,
    read_trec_run,
    validate_run_file,
)


def test_hand_computed_ndcg10():
    """
    Test case specified by user:
    - Exactly 3 gold documents: doc_gold1, doc_gold2, doc_gold3.
    - Ranking has:
        Rank 1: doc_gold1
        Rank 2: doc_gold2
        Rank 3..10: irrelevant docs
        Rank 11: doc_gold3 (outside top 10)
    
    Hand Calculation:
      DCG@10 = 1/log2(2) + 1/log2(3) = 1.0 + 0.63092975 = 1.63092975
      IDCG@10 = 1/log2(2) + 1/log2(3) + 1/log2(4) = 1.0 + 0.63092975 + 0.5 = 2.13092975
      nDCG@10 = 1.63092975 / 2.13092975 = 0.7653606...
      MAP@10 = (1/1 + 2/2) / 3 = 2/3 = 0.66667
      Recall@10 = 2 / 3 = 0.66667
      MRR = 1.0
    """
    qrels = {
        "q1": {"doc_gold1", "doc_gold2", "doc_gold3"}
    }
    ranked_docs = [
        ("doc_gold1", 10.0),   # Rank 1
        ("doc_gold2", 9.0),    # Rank 2
        ("doc_irr3", 8.0),     # Rank 3
        ("doc_irr4", 7.0),     # Rank 4
        ("doc_irr5", 6.0),     # Rank 5
        ("doc_irr6", 5.0),     # Rank 6
        ("doc_irr7", 4.0),     # Rank 7
        ("doc_irr8", 3.0),     # Rank 8
        ("doc_irr9", 2.0),     # Rank 9
        ("doc_irr10", 1.0),    # Rank 10
        ("doc_gold3", 0.5),    # Rank 11 (outside top 10)
        ("doc_irr12", 0.1),    # Rank 12
    ]
    run = {"q1": ranked_docs}

    results = evaluate_run_per_query(run, qrels)
    q1_res = results["q1"]

    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    expected_ndcg = expected_dcg / expected_idcg

    assert abs(q1_res["ndcg_cut_10"] - expected_ndcg) < 1e-4
    assert abs(q1_res["map_cut_10"] - (2.0 / 3.0)) < 1e-4
    assert abs(q1_res["recall_10"] - (2.0 / 3.0)) < 1e-4
    assert abs(q1_res["recip_rank"] - 1.0) < 1e-4


def test_aggregate_scores():
    domain_scores = {
        "quant": {
            "q1": {"ndcg_cut_10": 0.2, "map_cut_10": 0.1, "recall_10": 0.5, "recip_rank": 0.5},
            "q2": {"ndcg_cut_10": 0.4, "map_cut_10": 0.3, "recall_10": 0.5, "recip_rank": 1.0},
        },
        "law": {
            "q3": {"ndcg_cut_10": 0.6, "map_cut_10": 0.5, "recall_10": 0.8, "recip_rank": 1.0},
        }
    }
    agg = aggregate_scores(domain_scores)
    
    # quant mean ndcg = (0.2 + 0.4) / 2 = 0.3
    assert abs(agg["per_domain"]["quant"]["ndcg_cut_10"] - 0.3) < 1e-5
    # law mean ndcg = 0.6
    assert abs(agg["per_domain"]["law"]["ndcg_cut_10"] - 0.6) < 1e-5
    # macro mean = (0.3 + 0.6) / 2 = 0.45
    assert abs(agg["macro"]["ndcg_cut_10"] - 0.45) < 1e-5


def test_trec_run_io_and_validation():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_file = Path(tmpdir) / "test.run"
        sample_run = {
            "q1": [("d1", 5.0), ("d2", 4.0), ("d3", 3.0)],
            "q2": [("d4", 2.0), ("d5", 1.0)],
        }
        write_trec_run(run_file, sample_run, run_id="unit_test_run")
        
        # Verify read
        loaded = read_trec_run(run_file)
        assert len(loaded) == 2
        assert len(loaded["q1"]) == 3
        assert loaded["q1"][0] == ("d1", 5.0)

        # Validate valid run
        val_res = validate_run_file(run_file, expected_qids={"q1", "q2"}, valid_doc_ids={"d1", "d2", "d3", "d4", "d5"})
        assert val_res["is_valid"] is True
        assert len(val_res["errors"]) == 0

        # Validate duplicate detection
        bad_run_file = Path(tmpdir) / "bad.run"
        with open(bad_run_file, "w") as f:
            f.write("q1\tQ0\td1\t1\t5.0\ttest\n")
            f.write("q1\tQ0\td1\t2\t4.0\ttest\n")  # duplicate
        bad_val = validate_run_file(bad_run_file, expected_qids={"q1"})
        assert bad_val["is_valid"] is False
        assert any("Duplicate" in e for e in bad_val["errors"])

        # Validate missing query detection
        missing_val = validate_run_file(run_file, expected_qids={"q1", "q2", "q_missing"})
        assert missing_val["is_valid"] is False
        assert any("Missing" in e for e in missing_val["errors"])


def test_zero_score_does_not_outrank_positive_scores():
    """Zero-score items must never be promoted above positive-score items."""
    qrels = {"q1": {"doc_gold"}}
    run = {
        "q1": [
            ("doc_gold", 5.0),
            ("doc_irr_zero", 0.0),
        ]
    }
    results = evaluate_run_per_query(run, qrels)
    assert results["q1"]["ndcg_cut_10"] == pytest.approx(1.0, abs=1e-5)
