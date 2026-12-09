"""
src/a3/phase0_dataset_stats.py
Phase 0: recompute dataset statistics with ONE documented tokenizer (resolves A3 inconsistency 5).

Canonical tokenizer (same as the official starter kit, starter_kit/bm25.py):
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
applied to the raw text (HTML tags are NOT stripped, exactly as the official BM25 sees it).
Whitespace token counts (text.split()) are reported alongside only to explain older numbers.

Scope: full corpus (not a sample), train and dev queries reported separately and pooled.
Jaccard: token-SET Jaccard between query and each gold doc, and between query and 50 random
non-gold docs per query (numpy RandomState(42)); medians over (query, doc) pairs.
Years: A2's regex r"\\b(1[0-9]{3}|20[0-9]{2})\\b" (src/a2/features_a2.py:31).
Optional: BGE subword lengths of gold docs (needs the `tokenizers` package and the
BAAI/bge-small-en-v1.5 tokenizer.json); skipped with a note if unavailable.

Writes outputs/a3/phase0/dataset_stats.csv and dataset_stats.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.data_utils import load_corpus, load_qrels, load_queries_1a  # noqa: E402

DOMAINS = ["quant", "law", "workplace"]
DATA = ROOT / "data" / "raw" / "track1_tempo"
OUT = ROOT / "outputs" / "a3" / "phase0"
TOK = re.compile(r"[A-Za-z0-9]+")
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
RANGE = [
    re.compile(r"\bbetween\s+(1[0-9]{3}|20[0-9]{2})\s+and\s+(1[0-9]{3}|20[0-9]{2})\b", re.I),
    re.compile(r"\bfrom\s+(1[0-9]{3}|20[0-9]{2})\s+to\s+(1[0-9]{3}|20[0-9]{2})\b", re.I),
    re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\s*[-–—]\s*(1[0-9]{3}|20[0-9]{2})\b"),
]
N_RANDOM = 50


def toks(t: str) -> list[str]:
    return TOK.findall((t or "").lower())


def jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def load_bge_tokenizer():
    try:
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("BAAI/bge-small-en-v1.5", "tokenizer.json")
        return Tokenizer.from_file(p)
    except Exception as e:  # noqa: BLE001
        print(f"[note] BGE tokenizer unavailable ({type(e).__name__}); subword column skipped")
        return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)
    bge = load_bge_tokenizer()
    rows, extra = [], {}
    for d in DOMAINS:
        ids, texts = load_corpus(DATA / d)
        id2i = {x: i for i, x in enumerate(ids)}
        dtok = [toks(t) for t in texts]
        dlen = np.array([len(t) for t in dtok])
        dws = np.array([len((t or "").split()) for t in texts])
        row = {"domain": d, "corpus_docs": len(ids),
               "doc_len_median_alnum": float(np.median(dlen)), "doc_len_mean_alnum": round(float(dlen.mean()), 1),
               "doc_len_max_alnum": int(dlen.max()), "doc_len_median_ws": float(np.median(dws)),
               "doc_len_max_ws": int(dws.max())}
        for split in ["train", "dev", "all"]:
            splits = ["train", "dev"] if split == "all" else [split]
            qs = [q for s in splits for q in load_queries_1a(DATA / d, s)]
            qrels = {}
            for s in splits:
                qrels.update(load_qrels(DATA / d, s))
            ql = [len(toks(q["query"])) for q in qs]
            qws = [len(q["query"].split()) for q in qs]
            ng = [len(qrels.get(q["id"], ())) for q in qs]
            jg, jr = [], []
            for q in qs:
                qs_set = set(toks(q["query"]))
                gold = qrels.get(q["id"], set())
                for g in gold:
                    if g in id2i:
                        jg.append(jacc(qs_set, set(dtok[id2i[g]])))
                cand = rng.choice(len(ids), size=N_RANDOM + len(gold), replace=False)
                cand = [c for c in cand if ids[c] not in gold][:N_RANDOM]
                jr.extend(jacc(qs_set, set(dtok[c])) for c in cand)
            yr = [bool(YEAR.search(q["query"])) for q in qs]
            rg = [any(r.search(q["query"]) for r in RANGE) for q in qs]
            row.update({
                f"{split}_queries": len(qs),
                f"{split}_query_len_median_alnum": float(np.median(ql)),
                f"{split}_query_len_median_ws": float(np.median(qws)),
                f"{split}_gold_per_query_median": float(np.median(ng)),
                f"{split}_gold_per_query_min": int(min(ng)), f"{split}_gold_per_query_max": int(max(ng)),
                f"{split}_jaccard_gold_median": round(float(np.median(jg)), 4),
                f"{split}_jaccard_random_median": round(float(np.median(jr)), 4),
                f"{split}_queries_with_year": int(sum(yr)),
                f"{split}_queries_with_year_range": int(sum(rg)),
            })
            if bge is not None and split == "dev":
                gl = [len(bge.encode(texts[id2i[g]]).ids) for q in qs for g in qrels.get(q["id"], ()) if g in id2i]
                row["dev_gold_docs"] = len(gl)
                row["dev_gold_gt256_subwords"] = int(sum(x > 256 for x in gl))
                row["dev_gold_gt512_subwords"] = int(sum(x > 512 for x in gl))
        rows.append(row)
        print(f"[ok] {d}")
    df = pd.DataFrame(rows)
    # pooled year coverage (the A2 21.5% / 28.4% claims)
    for s in ["train", "dev"]:
        n = df[f"{s}_queries"].sum()
        y = df[f"{s}_queries_with_year"].sum()
        extra[f"{s}_year_coverage"] = {"with_year": int(y), "n": int(n), "pct": round(100 * y / n, 1)}
    extra["tokenizer"] = "re.findall(r'[A-Za-z0-9]+', text.lower()) on raw text (starter_kit/bm25.py)"
    extra["jaccard_random_docs_per_query"] = N_RANDOM
    extra["rng"] = "numpy.random.RandomState(42), domains processed in order quant, law, workplace"
    df.to_csv(OUT / "dataset_stats.csv", index=False)
    (OUT / "dataset_stats.json").write_text(json.dumps(extra, indent=2))
    print(df.T.to_string())
    print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()
