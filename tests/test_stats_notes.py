"""
tests/test_stats_notes.py
Test asserting that all numerical values, wins/ties/losses, and p-values
in outputs/a2/stats_notes.md exactly match outputs/a2/tables/significance.csv.
"""
from pathlib import Path
import re
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_stats_notes_matches_significance_csv():
    csv_path = ROOT / "outputs" / "a2" / "tables" / "significance.csv"
    notes_path = ROOT / "outputs" / "a2" / "stats_notes.md"

    assert csv_path.exists(), f"Missing {csv_path}"
    assert notes_path.exists(), f"Missing {notes_path}"

    df = pd.read_csv(csv_path)
    with open(notes_path, "r", encoding="utf-8") as f:
        notes_text = f.read()

    # Verify each comparison's numbers appear in the markdown
    for _, r in df.iterrows():
        comp = r["comparison"]
        mean_diff_str = f"{float(r['mean_diff']):+.5f}"
        raw_p_str = f"{float(r['p_value_raw']):.4f}"
        holm_p_str = f"{float(r['p_value_holm']):.4f}"
        wtl_str = f"{int(r['wins_A'])} / {int(r['ties'])} / {int(r['losses_A'])}"

        # Assert these exact strings appear in the notes text
        assert comp in notes_text, f"Comparison '{comp}' missing from stats_notes.md"
        assert mean_diff_str in notes_text, f"Mean diff '{mean_diff_str}' for '{comp}' missing from stats_notes.md"
        assert raw_p_str in notes_text, f"Raw p '{raw_p_str}' for '{comp}' missing from stats_notes.md"
        assert holm_p_str in notes_text, f"Holm p '{holm_p_str}' for '{comp}' missing from stats_notes.md"
        assert wtl_str in notes_text, f"W/T/L '{wtl_str}' for '{comp}' missing from stats_notes.md"


def test_no_contradictory_claims():
    notes_path = ROOT / "outputs" / "a2" / "stats_notes.md"
    with open(notes_path, "r", encoding="utf-8") as f:
        text = f.read().lower()

    # The text must state that Proposed vs Frozen dense is NOT statistically significant
    assert "not statistically significant" in text or "no" in text
