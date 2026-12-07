"""
src/a3/comparison_a3h.py
Phase 6: comparison with official baselines and related work. Every external number below was read
from its source on 2026-12-08 (no number is quoted from memory):
  - RETECO official BM25, data v1.1, per-domain dev/train: starter_kit/starter_kit/BASELINE_RESULTS.md
  - TEMPO paper (Abdallah et al., arXiv:2601.09523 v1), Table 3, nDCG@10 x100, fetched from arxiv.org

Comparability classes: direct (same domains, split, metric, qrels/data version) | approximate | non-comparable.

    python -m src.a3.comparison_a3h -> outputs/a3/hybrid/results/external_comparison.csv
"""
from __future__ import annotations

import pandas as pd

from src.a3.core import ROOT

OUT = ROOT / "outputs" / "a3" / "hybrid" / "results"

TEMPO_T3 = {  # system: (quant, law, workplace), nDCG@10 x 100, TEMPO Table 3
    "BM25": (2.5, 12.7, 6.2), "BGE": (11.7, 31.9, 27.2), "Contriever": (11.1, 28.1, 23.9),
    "DiVeR": (27.2, 40.4, 42.6), "E5": (13.8, 34.0, 32.9), "GritLM": (21.6, 38.3, 30.8),
    "Inst-L": (14.6, 37.3, 36.2), "Qwen": (12.7, 32.0, 30.3), "Rader": (27.8, 33.5, 36.6),
    "ReasonIR": (19.5, 37.9, 30.0), "SBERT": (15.7, 33.8, 34.6), "SFR": (16.8, 40.8, 31.6),
}
OFFICIAL_BM25_V11 = {"dev": (0.0237, 0.0574, 0.0230), "train": (0.0255, 0.0946, 0.0798)}  # quant, law, workplace


def main():
    rows = []
    for split, (q, l, w) in OFFICIAL_BM25_V11.items():
        rows.append({"source": "RETECO starter kit BASELINE_RESULTS.md (official BM25, Lucene, k1=0.9 b=0.4)",
                     "system": "Official BM25", "split": split, "quant": q, "law": l, "workplace": w,
                     "macro3": (q + l + w) / 3,
                     "comparability": "direct" if split == "dev" else "direct (train split; our train-CV is a different protocol)",
                     "note": "data v1.1, same domains and qrels; macro over our 3 domains computed here"})
    for sysn, (q, l, w) in TEMPO_T3.items():
        rows.append({"source": "TEMPO (arXiv:2601.09523v1) Table 3", "system": sysn, "split": "not stated (all queries)",
                     "quant": q / 100, "law": l / 100, "workplace": w / 100, "macro3": (q + l + w) / 300,
                     "comparability": "approximate",
                     "note": "same domains and metric; TEMPO v1.0 corpus (before the v1.1 deduplication), all 34/35/36 "
                             "queries (ours: 32 dev queries), model sizes / variants as in the paper"})
    rows.append({"source": "TEMPO Table 3 (other 10 domains), BRIGHT, ReasonIR, TimeQA, RECOR", "system": "various",
                 "split": "", "quant": None, "law": None, "workplace": None, "macro3": None,
                 "comparability": "non-comparable", "note": "different domains, tasks or corpora"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "external_comparison.csv", index=False)
    print(df[["system", "split", "quant", "law", "workplace", "macro3", "comparability"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
