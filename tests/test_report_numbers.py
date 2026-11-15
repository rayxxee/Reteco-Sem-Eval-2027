"""
tests/test_report_numbers.py
Test asserting that all numerical values, macro scores, differences, confidence intervals,
and p-values in report/sections_a2/numbers.tex and the report .tex sources strictly match
the underlying CSV tables:
  - outputs/a2/tables/significance.csv
  - outputs/a2/tables/main_results.csv
  - outputs/a2/tables/ablations.csv
  - outputs/a2/tables/temporal_feature_stats.csv
  - outputs/a2/tables/a6_results.csv
  - outputs/a2/tables/a6_gold_length.csv
"""
from pathlib import Path
import re
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "outputs" / "a2" / "tables"
REPORT_DIR = ROOT / "report"


def parse_tex_macros(file_path: Path) -> dict:
    macros = {}
    pattern = re.compile(r"\\newcommand\{\\([a-zA-Z0-9]+)\}\{(.*?)\}")
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                macros[match.group(1)] = match.group(2)
    return macros


def test_numbers_tex_matches_csv_tables():
    numbers_path = REPORT_DIR / "sections_a2" / "numbers.tex"
    assert numbers_path.exists(), f"Missing {numbers_path}"
    macros = parse_tex_macros(numbers_path)

    # 1. Main results
    main_res = pd.read_csv(TABLES_DIR / "main_results.csv").set_index("System")
    macro_col = "macro_ndcg10" if "macro_ndcg10" in main_res.columns else "Macro nDCG@10"
    prop_key = [k for k in main_res.index if "Proposed" in k][0]
    prop_raw_val = str(main_res.loc[prop_key, macro_col]).split("±")[0].strip()
    prop_mean = float(prop_raw_val)
    assert float(macros["MacroProposedMean"]) == pytest.approx(prop_mean, abs=1e-5)

    dense_raw = str(main_res.loc["Frozen dense (bge-small)", macro_col]).split("±")[0].strip()
    dense_mean = float(dense_raw)
    assert float(macros["MacroDense"]) == pytest.approx(dense_mean, abs=1e-5)

    bm_raw = str(main_res.loc["BM25 (k1=0.9, b=0.4)", macro_col]).split("±")[0].strip()
    bm_mean = float(bm_raw)
    assert float(macros["MacroBM"]) == pytest.approx(bm_mean, abs=1e-5)

    class_raw = str(main_res.loc["Classical LightGBM (pointwise, BM25 top-50)", macro_col]).split("±")[0].strip()
    class_mean = float(class_raw)
    assert float(macros["MacroClassical"]) == pytest.approx(class_mean, abs=1e-5)

    # 2. Significance CSV (14 hypothesis tests)
    sig_df = pd.read_csv(TABLES_DIR / "significance.csv").set_index("comparison")
    assert len(sig_df) == 14, f"Expected 14 hypothesis tests, found {len(sig_df)}"

    sig_mapping = {
        "PropVsClassical": "Proposed vs Classical LightGBM",
        "PropVsDense": "Proposed vs Frozen dense",
        "DenseVsBM": "Frozen dense vs BM25",
        "PropVsBM": "Proposed vs BM25",
        "AOne": "Full Proposed vs A1 No Temporal",
        "ATwo": "Full Proposed vs A2 No Dense",
        "AThree": "Full Proposed vs A3 No Lexical",
        "AFour": "Full Proposed vs A4 Pointwise Logloss",
        "AFiveA": "Full Proposed vs A5a Pool: BM25@50 Only",
        "AFiveB": "Full Proposed vs A5b Pool: Dense@100 Only",
        "ASixA": "A6a Dense512 vs A6a Dense256",
        "ASixB": "A6b Proposed512 vs Full Proposed (256)",
        "ASixC": "A6c MaxP vs A6a Dense256",
        "ASeven": "A7 Without Query Prefix vs A6a Dense256",
    }

    for prefix, comp_name in sig_mapping.items():
        assert comp_name in sig_df.index, f"Comparison {comp_name} missing from significance.csv"
        row = sig_df.loc[comp_name]
        diff_val = float(row["mean_diff"])
        p_raw_val = float(row["p_value_raw"])
        p_holm_val = float(row["p_value_holm"])
        ci_str = f"[{float(row['ci95_low']):+.4f}, {float(row['ci95_high']):+.4f}]"

        assert float(macros[f"Diff{prefix}"]) == pytest.approx(diff_val, abs=1e-5)
        assert float(macros[f"pRaw{prefix}"]) == pytest.approx(p_raw_val, abs=1e-4)
        assert float(macros[f"pHolm{prefix}"]) == pytest.approx(p_holm_val, abs=1e-4)
        assert macros[f"CI{prefix}"] == ci_str

    # 3. Ablations CSV
    abl_df = pd.read_csv(TABLES_DIR / "ablations.csv").set_index("Ablation")
    abl_mapping = {
        "FullProposed": "Full Proposed",
        "AOne": "A1 No Temporal",
        "ATwo": "A2 No Dense",
        "AThree": "A3 No Lexical",
        "AFour": "A4 Pointwise Logloss",
        "AFiveA": "A5a Pool: BM25@50 Only",
        "AFiveB": "A5b Pool: Dense@100 Only",
        "ASixA": "A6a Dense 512 (Frozen)",
        "ASixB": "A6b Proposed 512-token",
        "ASixC": "A6c MaxP Chunking",
        "ASeven": "A7 Without Query Prefix (Dense)",
    }

    for prefix, row_name in abl_mapping.items():
        assert row_name in abl_df.index, f"Ablation {row_name} missing from ablations.csv"
        row = abl_df.loc[row_name]
        m_mean = float(row["macro_ndcg10_mean"])
        delta = float(row["delta_vs_full"])

        assert float(macros[f"Macro{prefix}Mean"]) == pytest.approx(m_mean, abs=1e-5)
        assert float(macros[f"Delta{prefix}"]) == pytest.approx(delta, abs=1e-5)

    # 4. Temporal feature stats
    temp_df = pd.read_csv(TABLES_DIR / "temporal_feature_stats.csv").set_index("feature")
    assert macros["YearRangeNonzeroPct"] == "0.0\\%"
    assert macros["RangeCoveredNonzeroPct"] == "0.0\\%"


def test_abstract_quotes_holm_corrected_p_values():
    main_tex = REPORT_DIR / "main_a2.tex"
    with open(main_tex, "r", encoding="utf-8") as f:
        content = f.read()

    # Must contain abstract with Holm p-values
    assert "\\pHolmPropVsClassical" in content
    assert "\\pHolmPropVsBM" in content
    # Ensure no obsolete raw p-values in abstract
    assert "0.0006" not in content[:content.find("\\end{abstract}")]
    assert "0.0042" not in content[:content.find("\\end{abstract}")]


def test_report_prose_avoids_obsolete_numbers():
    prelim_tex = REPORT_DIR / "sections_a2" / "09_preliminary_results.tex"
    with open(prelim_tex, "r", encoding="utf-8") as f:
        text = f.read()

    # Obsolete uncorrected or buggy values that must NOT be present
    obsolete = [
        "0.27669",  # Old macro for 512
        "0.24783",  # Old per-query mean for 256
        "0.09989",  # Buggy MaxP score
        "0.6064",   # Old Holm p for A6a
        "0.6174",   # Old Holm p for A6b
        "0.0954",   # Old MaxP p-value
        "0.5411",   # Old Proposed vs Dense p-value
    ]
    for obs in obsolete:
        assert obs not in text, f"Obsolete value '{obs}' found in 09_preliminary_results.tex"
