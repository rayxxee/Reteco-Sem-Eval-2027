"""
src/a2/feature_stats.py
Computes and reports:
1. True gain vs split counts for all 27 features from LightGBM Booster.
2. Fraction of train and dev candidate pairs where each temporal feature is non-zero.
3. Query-level counts of explicit 4-digit years and year ranges in train and dev splits.
Saves to outputs/a2/tables/temporal_feature_stats.csv.
"""
import re
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent

YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
RANGE_RES = [
    re.compile(r"\bbetween\s+(1[0-9]{3}|20[0-9]{2})\s+and\s+(1[0-9]{3}|20[0-9]{2})\b", re.I),
    re.compile(r"\bfrom\s+(1[0-9]{3}|20[0-9]{2})\s+to\s+(1[0-9]{3}|20[0-9]{2})\b", re.I),
    re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\s*[-–—]\s*(1[0-9]{3}|20[0-9]{2})\b")
]

TEMPORAL_COLS = [
    "year_overlap", "year_overlap_frac", "has_year_query", "has_year_doc",
    "min_year_distance", "mean_year_distance", "query_year_coverage",
    "doc_year_count", "doc_year_span", "has_year_range_query", "range_covered"
]


def main():
    train_df = pd.read_parquet(ROOT / "data/processed/a2/features_train.parquet")
    dev_df = pd.read_parquet(ROOT / "data/processed/a2/features_dev.parquet")

    rows = []
    for col in TEMPORAL_COLS:
        tr_nz = float((train_df[col] != 0).mean())
        dv_nz = float((dev_df[col] != 0).mean())
        rows.append({
            "feature": col,
            "train_nonzero_pct": round(tr_nz * 100, 2),
            "dev_nonzero_pct": round(dv_nz * 100, 2),
        })

    df_stats = pd.DataFrame(rows)
    out_path = ROOT / "outputs/a2/tables/temporal_feature_stats.csv"
    df_stats.to_csv(out_path, index=False)
    print(f"Saved temporal feature stats to {out_path}")
    print(df_stats.to_string(index=False))

    # Query counts
    for split in ["train", "dev"]:
        q_texts = []
        for d in ["quant", "law", "workplace"]:
            p = ROOT / f"data/raw/track1_tempo/{d}/examples_{split}.jsonl"
            with open(p, "r", encoding="utf-8") as f:
                for l in f:
                    if l.strip():
                        q_texts.append(json.loads(l)["query"])
        with_yr = sum(1 for q in q_texts if YEAR_RE.search(q))
        with_rng = sum(1 for q in q_texts if any(r.search(q) for r in RANGE_RES))
        print(f"\n{split.upper()} Queries (N={len(q_texts)}):")
        print(f"  Explicit 4-digit year: {with_yr} / {len(q_texts)} ({with_yr/len(q_texts)*100:.1f}%)")
        print(f"  Explicit year range:   {with_rng} / {len(q_texts)} ({with_rng/len(q_texts)*100:.1f}%)")


if __name__ == "__main__":
    main()
