"""
tests/test_features_a2.py
Tests for feature definitions, leakage guards, column naming integrity, and temporal ranges.
"""
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

from src.a2.features_a2 import (
    FEATURE_COLUMNS,
    extract_year_range,
    extract_years,
)


def test_no_leakage_in_feature_names():
    """
    Test explicitly required by user:
    Fails if any feature column name contains 'label' or 'gold'.
    """
    for col in FEATURE_COLUMNS:
        assert "label" not in col.lower(), f"Leakage violation: feature name '{col}' contains 'label'!"
        assert "gold" not in col.lower(), f"Leakage violation: feature name '{col}' contains 'gold'!"


def test_feature_columns_count():
    """Assert exactly 27 feature columns defined."""
    assert len(FEATURE_COLUMNS) == 27, f"Expected 27 features, got {len(FEATURE_COLUMNS)}"
    # Check uniqueness
    assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS), "Duplicate feature column names found!"


def test_year_range_extraction():
    """Test year range extraction patterns."""
    cases = [
        ("What were the labor laws between 2010 and 2015 in California?", True, 2010, 2015),
        ("Tax rates from 1998 to 2004 under federal statute", True, 1998, 2004),
        ("Historical trend for 2012-2018 portfolio returns", True, 2012, 2018),
        ("General question without any date range", False, None, None),
    ]
    for text, expected_has, exp_min, exp_max in cases:
        has_r, r_min, r_max = extract_year_range(text)
        assert has_r == expected_has
        assert r_min == exp_min
        assert r_max == exp_max


def test_extracted_feature_matrices_integrity():
    """Verify saved parquet feature files if they exist."""
    train_path = Path("data/processed/a2/features_train.parquet")
    dev_path = Path("data/processed/a2/features_dev.parquet")

    if train_path.exists():
        df_train = pd.read_parquet(train_path)
        feature_cols = [c for c in df_train.columns if c not in ["domain", "query_id", "doc_id", "label"]]
        for col in feature_cols:
            assert "label" not in col.lower()
            assert "gold" not in col.lower()
            assert not df_train[col].isna().any(), f"NaN found in feature {col}"
            assert not np.isinf(df_train[col]).any(), f"Inf found in feature {col}"
        assert set(df_train["label"].unique()).issubset({0, 1})

    if dev_path.exists():
        df_dev = pd.read_parquet(dev_path)
        feature_cols = [c for c in df_dev.columns if c not in ["domain", "query_id", "doc_id", "label"]]
        for col in feature_cols:
            assert "label" not in col.lower()
            assert "gold" not in col.lower()
            assert not df_dev[col].isna().any(), f"NaN found in feature {col}"
            assert not np.isinf(df_dev[col]).any(), f"Inf found in feature {col}"
        assert set(df_dev["label"].unique()).issubset({0, 1})
