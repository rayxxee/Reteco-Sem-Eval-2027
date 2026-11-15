"""
src/a2/features_a2.py
Feature extraction for Assignment 2 proposed system.
Reuses the 13 features from Assignment 1 and adds dense ranking, score normalization,
rank fusion, and advanced temporal reasoning features.
Strict leakage guard: all IDF/corpus statistics fit strictly on corpus documents only.
"""
import sys
import os
import re
import math
import gc
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any, Optional

import yaml
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_queries_1a, load_qrels

# ── Regex Parsers ─────────────────────────────────────────────────────────────

_TOKEN_REGEX = re.compile(r"[A-Za-z0-9]+")
_YEAR_REGEX = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")

_RANGE_PATTERNS = [
    re.compile(r"\bbetween\s+(1[0-9]{3}|20[0-9]{2})\s+and\s+(1[0-9]{3}|20[0-9]{2})\b", re.IGNORECASE),
    re.compile(r"\bfrom\s+(1[0-9]{3}|20[0-9]{2})\s+to\s+(1[0-9]{3}|20[0-9]{2})\b", re.IGNORECASE),
    re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\s*[-–—]\s*(1[0-9]{3}|20[0-9]{2})\b"),
]


def tokenize(text: str) -> List[str]:
    return _TOKEN_REGEX.findall((text or "").lower())


def tokenize_set(text: str) -> Set[str]:
    return set(tokenize(text))


def extract_years(text: str) -> Set[int]:
    """Extract unique 4-digit years in range 1000–2099."""
    if not text:
        return set()
    return {int(m) for m in _YEAR_REGEX.findall(text)}


def extract_year_range(text: str) -> Tuple[bool, Optional[int], Optional[int]]:
    """Detect if text contains a year range expression ('between X and Y', 'from X to Y', 'X-Y')."""
    if not text:
        return False, None, None
    for pattern in _RANGE_PATTERNS:
        match = pattern.search(text)
        if match:
            y1, y2 = int(match.group(1)), int(match.group(2))
            return True, min(y1, y2), max(y1, y2)
    return False, None, None


# ── Feature Names Definition ──────────────────────────────────────────────────

FEATURE_COLUMNS = [
    # 13 Classical Features (from src/features.py)
    "bm25_score",
    "bm25_norm",
    "tfidf_cosine",
    "reciprocal_rank",
    "jaccard_overlap",
    "len_query",
    "len_doc",
    "log_len_doc",
    "len_ratio",
    "has_year_query",
    "has_year_doc",
    "year_overlap",
    "year_overlap_frac",
    # Dense & Rank Fusion Features
    "dense_score",
    "dense_rank",
    "dense_score_norm",
    "bm25_rank",
    "in_bm25",
    "in_dense",
    "rank_fusion",
    # Advanced Temporal Features
    "min_year_distance",
    "mean_year_distance",
    "query_year_coverage",
    "doc_year_count",
    "doc_year_span",
    "has_year_range_query",
    "range_covered",
]


class CorpusTFIDF:
    """
    Fits TF-IDF on corpus documents only (leakage-free).
    Transforms candidate docs and queries on demand.
    """
    def __init__(self, corpus_texts: List[str], max_features: int = 15000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.vectorizer.fit(corpus_texts)

    def compute_query_doc_cosines(
        self,
        query_text: str,
        cand_doc_ids: List[str],
        doc_texts_map: Dict[str, str],
    ) -> Dict[str, float]:
        q_vec = self.vectorizer.transform([query_text])
        docs = [doc_texts_map.get(d, "") for d in cand_doc_ids]
        d_mat = self.vectorizer.transform(docs)
        sims = cosine_similarity(q_vec, d_mat)[0]
        return {d: float(sims[i]) for i, d in enumerate(cand_doc_ids)}


def extract_features_for_candidates(
    candidates_df: pd.DataFrame,
    domain_corpus_map: Dict[str, Dict[str, str]],
    domain_tfidf_map: Dict[str, CorpusTFIDF],
    domain_queries_map: Dict[str, Dict[str, str]],
) -> pd.DataFrame:
    """
    Compute 27 feature columns for all rows in candidates_df without label leakage.
    """
    out_rows = []

    # Process grouped by (domain, query_id)
    grouped = candidates_df.groupby(["domain", "query_id"], sort=False)
    total_groups = len(grouped)

    for group_idx, ((domain, qid), group) in enumerate(grouped, start=1):
        q_text = domain_queries_map[domain].get(qid, "")
        q_tokens = tokenize(q_text)
        q_tok_set = set(q_tokens)
        q_len = len(q_tokens)
        q_years = extract_years(q_text)
        has_yr_q = 1.0 if len(q_years) > 0 else 0.0

        has_range_q, r_min, r_max = extract_year_range(q_text)
        has_range_q_val = 1.0 if has_range_q else 0.0

        # Query pool candidate IDs
        cand_doc_ids = group["doc_id"].tolist()
        doc_texts_map = domain_corpus_map[domain]

        # TF-IDF cosines for candidates
        tfidf_cosines = domain_tfidf_map[domain].compute_query_doc_cosines(q_text, cand_doc_ids, doc_texts_map)

        # Min-max normalization for dense and bm25 within query pool
        d_scores = group["dense_score"].values
        b_scores = group["bm25_score"].values

        min_d, max_d = np.min(d_scores), np.max(d_scores)
        dense_norm_denom = (max_d - min_d) if (max_d - min_d) > 1e-6 else 1.0
        max_b = np.max(b_scores) if np.max(b_scores) > 1e-6 else 1.0

        for row_idx, row in group.iterrows():
            doc_id = row["doc_id"]
            d_text = doc_texts_map.get(doc_id, "")
            d_tokens = tokenize(d_text)
            d_tok_set = set(d_tokens)
            d_len = len(d_tokens)
            d_years = extract_years(d_text)

            # Classical 13
            bm25_s = float(row["bm25_score"])
            bm25_r = int(row["bm25_rank"])
            dense_s = float(row["dense_score"])
            dense_r = int(row["dense_rank"])
            in_b = int(row["in_bm25"])
            in_d = int(row["in_dense"])

            bm25_norm = bm25_s / max_b
            dense_norm = (dense_s - min_d) / dense_norm_denom
            recip_rank = 1.0 / bm25_r

            inter = len(q_tok_set & d_tok_set)
            union = len(q_tok_set | d_tok_set)
            jaccard = inter / union if union > 0 else 0.0

            log_len_d = math.log1p(d_len)
            len_ratio = d_len / (q_len + 1.0)

            has_yr_d = 1.0 if len(d_years) > 0 else 0.0
            yr_overlap = float(len(q_years & d_years))
            yr_overlap_frac = yr_overlap / (len(q_years) + 1e-6) if q_years else 0.0

            # Rank fusion
            rank_fusion = (1.0 / (60 + bm25_r)) + (1.0 / (60 + dense_r))

            # Advanced Temporal Features
            if q_years and d_years:
                distances = [abs(qy - dy) for qy in q_years for dy in d_years]
                min_yr_dist = float(min(distances))
                mean_yr_dist = float(np.mean(distances))
            else:
                min_yr_dist = 100.0
                mean_yr_dist = 100.0

            q_yr_cov = yr_overlap / len(q_years) if q_years else 0.0
            doc_yr_cnt = float(len(d_years))
            doc_yr_span = float(max(d_years) - min(d_years)) if len(d_years) >= 2 else 0.0

            range_covered = 0.0
            if has_range_q and d_years:
                if any(r_min <= dy <= r_max for dy in d_years):
                    range_covered = 1.0

            out_rows.append({
                "domain": domain,
                "query_id": qid,
                "doc_id": doc_id,
                "label": int(row["label"]),
                # 13 Classical
                "bm25_score": bm25_s,
                "bm25_norm": bm25_norm,
                "tfidf_cosine": tfidf_cosines.get(doc_id, 0.0),
                "reciprocal_rank": recip_rank,
                "jaccard_overlap": jaccard,
                "len_query": float(q_len),
                "len_doc": float(d_len),
                "log_len_doc": log_len_d,
                "len_ratio": len_ratio,
                "has_year_query": has_yr_q,
                "has_year_doc": has_yr_d,
                "year_overlap": yr_overlap,
                "year_overlap_frac": yr_overlap_frac,
                # Dense & Fusion
                "dense_score": dense_s,
                "dense_rank": float(dense_r),
                "dense_score_norm": dense_norm,
                "bm25_rank": float(bm25_r),
                "in_bm25": float(in_b),
                "in_dense": float(in_d),
                "rank_fusion": rank_fusion,
                # Advanced Temporal
                "min_year_distance": min_yr_dist,
                "mean_year_distance": mean_yr_dist,
                "query_year_coverage": q_yr_cov,
                "doc_year_count": doc_yr_cnt,
                "doc_year_span": doc_yr_span,
                "has_year_range_query": has_range_q_val,
                "range_covered": range_covered,
            })

    return pd.DataFrame(out_rows)


def build_and_save_features(config_path: str = "configs/base.yaml") -> Tuple[pd.DataFrame, pd.DataFrame]:
    cfg = yaml.safe_load(open(ROOT / config_path, "r", encoding="utf-8"))
    domains = cfg.get("domains", ["quant", "law", "workplace"])
    paths = cfg.get("paths", {})
    data_root = ROOT / paths.get("data_root", "data/raw/track1_tempo")
    proc_dir = ROOT / "data" / "processed" / "a2"

    print("=" * 80)
    print("EXTRACTING 27 CANDIDATE FEATURES (Zero Data Leakage Guard)")
    print("=" * 80)

    # 1. Load candidates parquet files
    cand_train = pd.read_parquet(proc_dir / "candidates_train.parquet")
    cand_dev = pd.read_parquet(proc_dir / "candidates_dev.parquet")

    # 2. Preload corpus & fit TF-IDF strictly on corpus documents only
    domain_corpus_map = {}
    domain_tfidf_map = {}
    domain_queries_map = {}

    for domain in domains:
        print(f"Loading corpus and fitting TF-IDF on {domain.upper()} corpus...")
        d_dir = data_root / domain
        doc_ids, doc_texts = load_corpus(d_dir)

        # Store only needed candidate document texts to optimize memory
        cand_docs_needed = set(cand_train[cand_train["domain"] == domain]["doc_id"]) | \
                           set(cand_dev[cand_dev["domain"] == domain]["doc_id"])
        
        doc_texts_map = {}
        for d_id, text in zip(doc_ids, doc_texts):
            if d_id in cand_docs_needed:
                doc_texts_map[d_id] = text

        domain_corpus_map[domain] = doc_texts_map

        # Fit TF-IDF on full corpus text (Rule 3)
        tfidf = CorpusTFIDF(doc_texts, max_features=15000)
        domain_tfidf_map[domain] = tfidf

        # Load queries
        q_dict = {}
        for q in load_queries_1a(d_dir, "train") + load_queries_1a(d_dir, "dev"):
            q_dict[q["id"]] = q["query"]
        domain_queries_map[domain] = q_dict

        del doc_ids, doc_texts
        gc.collect()

    # 3. Extract features for train split
    print("\nExtracting features for TRAIN split...")
    feat_train = extract_features_for_candidates(cand_train, domain_corpus_map, domain_tfidf_map, domain_queries_map)
    out_train_path = proc_dir / "features_train.parquet"
    feat_train.to_parquet(out_train_path, index=False)
    print(f"  Saved TRAIN feature matrix {feat_train.shape} to {out_train_path}")

    # 4. Extract features for dev split
    print("Extracting features for DEV split...")
    feat_dev = extract_features_for_candidates(cand_dev, domain_corpus_map, domain_tfidf_map, domain_queries_map)
    out_dev_path = proc_dir / "features_dev.parquet"
    feat_dev.to_parquet(out_dev_path, index=False)
    print(f"  Saved DEV feature matrix {feat_dev.shape} to {out_dev_path}")

    # Summary Statistics
    print("\n" + "=" * 80)
    print("FEATURE EXTRACTION SUMMARY & LABEL DISTRIBUTION")
    print("=" * 80)
    for name, df in [("Train", feat_train), ("Dev", feat_dev)]:
        n_pos = int((df["label"] == 1).sum())
        n_tot = len(df)
        pct_pos = n_pos / n_tot * 100.0 if n_tot > 0 else 0.0
        print(f"  {name} Split: {n_tot:,} candidate pairs | Positives: {n_pos:,} ({pct_pos:.2f}%) | Negatives: {n_tot - n_pos:,}")

    return feat_train, feat_dev


if __name__ == "__main__":
    build_and_save_features()
