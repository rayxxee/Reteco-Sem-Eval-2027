"""Final-deliverable checks: frozen scoring reproduces the dev run; paper/slides/README consistency."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
needs_pool = pytest.mark.skipif(not (ROOT / "data/processed/a2/features_dev.parquet").exists()
                                or not (ROOT / "data/processed/a3h/ce/ce_scores.parquet").exists(),
                                reason="local dev pool / cached cross-encoder scores not present")


@needs_pool
def test_predict_final_reproduces_dev_run():
    from src.a3 import predict_final
    predict_final.check_dev()   # raises AssertionError on any top-10 or score difference


def test_frozen_config_is_c5():
    from src.a3.predict_final import frozen_config
    assert frozen_config() == {"alpha": 0.3, "ce_model": "minilm"}


@pytest.mark.parametrize("check", ["refs", "numbers", "authors", "strings", "testset", "todo", "figures", "readme"])
def test_consistency(check):
    from src.a3 import consistency_check as cc
    cc.FAIL.clear()
    getattr(cc, f"check_{check}")()
    assert not cc.FAIL, "\n".join(cc.FAIL)
