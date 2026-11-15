"""
src/a2/feature_extractor.py
Memory-efficient feature extraction pipeline for candidate pairs.
Fits TF-IDF on corpus only (Rule 3). Transforms only candidate subset.
"""
import re
import math
import gc
from typing import Dict, List, Tuple, Any, Set

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .temporal_utils import compute_temporal_features


_TOKEN_REGEX = re.compile(r"[A-Za-z0-9]+")


def tokenize_to_set(text: str) -> set[str]:
    if not text:
        return set()
    return set(_TOKEN_REGEX.findall(text.lower()))


def tokenize_to_list(text: str) -> list[str]:
    if not text:
        return []
    return _TOKEN_REGEX.findall(text.lower())


FEATURE_NAMES = [
    # Dense retrieval signals
    "dense_score",
    "dense_rank_recip",
    # BM25 signals
    "bm25_score",
    "bm25_score_norm",
    "bm25_rank_recip",
    "is_in_both_sources",
    # Corpus-fitted TF-IDF signal
    "tfidf_cosine",
    # Lexical overlap signals
    "token_overlap_jaccard",
    "token_overlap_count",
    "token_overlap_q_frac",
    # Document length / structural signals
    "doc_len_log",
    "query_len_log",
    "len_ratio",
    # Temporal signals
    "year_overlap_count",
    "year_overlap_frac",
    "min_year_gap",
    "temporal_exp_decay",
    "has_query_year",
    "has_doc_year",
    "has_query_date",
    "has_doc_date",
    "has_query_cue",
    "has_doc_cue",
    "both_have_cue",
]


class FeatureExtractor:
    """
    Extracts numerical feature vectors for query-document candidate pairs with minimal memory footprint.
    """

    def __init__(self, corpus_texts: List[str]):
        """
        Fit TF-IDF vocabulary and IDF weights strictly on the domain corpus (Rule 3).
        """
        self.tfidf = TfidfVectorizer(
            max_features=10000,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.tfidf.fit(corpus_texts)

    def extract_features_for_candidates(
        self,
        queries: List[Dict[str, Any]],
        candidate_pools: Dict[str, List[Dict[str, Any]]],
        candidate_doc_texts: Dict[str, str],
        qrels: Dict[str, Set[str]] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray, List[int], List[Tuple[str, str]]]:
        """
        Build feature DataFrame X, binary labels y, query group boundaries, and (qid, doc_id) pairs.
        """
        # Pre-tokenize only candidate documents
        cand_tokens = {doc_id: tokenize_to_set(text) for doc_id, text in candidate_doc_texts.items()}

        # Pre-transform candidate documents with fitted TF-IDF
        cand_id_list = list(candidate_doc_texts.keys())
        cand_idx_map = {doc_id: i for i, doc_id in enumerate(cand_id_list)}
        cand_tfidf_matrix = self.tfidf.transform([candidate_doc_texts[d] for d in cand_id_list])

        # Pre-transform queries
        query_texts = [q["query"] for q in queries]
        query_tfidf_matrix = self.tfidf.transform(query_texts)

        X_rows = []
        y_rows = []
        groups = []
        pairs = []

        for q_idx, q_item in enumerate(queries):
            qid = q_item["id"]
            q_text = q_item["query"]
            q_tokens = tokenize_to_set(q_text)
            q_len = len(tokenize_to_list(q_text))
            q_tfidf_vec = query_tfidf_matrix[q_idx]

            candidates = candidate_pools.get(qid, [])
            if not candidates:
                continue

            max_bm25 = max([c["bm25_score"] for c in candidates] + [1e-6])
            relevant_docs = qrels.get(qid, set()) if qrels else set()

            group_count = 0
            for c in candidates:
                doc_id = c["doc_id"]
                if doc_id not in cand_idx_map:
                    continue

                d_idx = cand_idx_map[doc_id]
                d_text = candidate_doc_texts[doc_id]
                d_tokens = cand_tokens[doc_id]
                d_len = len(d_tokens)

                # TF-IDF cosine similarity
                d_tfidf_vec = cand_tfidf_matrix[d_idx]
                tfidf_sim = float(cosine_similarity(q_tfidf_vec, d_tfidf_vec)[0, 0])

                # Token overlap
                inter = len(q_tokens & d_tokens)
                union = len(q_tokens | d_tokens)
                jaccard = inter / union if union > 0 else 0.0
                q_frac = inter / len(q_tokens) if q_tokens else 0.0

                # Temporal features
                temp_feats = compute_temporal_features(q_text, d_text)

                # Ranks
                d_rank = c.get("dense_rank", 999)
                b_rank = c.get("bm25_rank", 999)
                dense_rank_recip = 1.0 / d_rank if d_rank < 999 else 0.0
                bm25_rank_recip = 1.0 / b_rank if b_rank < 999 else 0.0
                is_in_both = 1.0 if (d_rank < 999 and b_rank < 999) else 0.0

                row = [
                    float(c.get("dense_score", 0.0)),
                    float(dense_rank_recip),
                    float(c.get("bm25_score", 0.0)),
                    float(c.get("bm25_score", 0.0) / max_bm25),
                    float(bm25_rank_recip),
                    float(is_in_both),
                    float(tfidf_sim),
                    float(jaccard),
                    float(inter),
                    float(q_frac),
                    float(math.log(1.0 + d_len)),
                    float(math.log(1.0 + q_len)),
                    float(d_len / (q_len + 1.0)),
                    temp_feats["year_overlap_count"],
                    temp_feats["year_overlap_frac"],
                    temp_feats["min_year_gap"],
                    temp_feats["temporal_exp_decay"],
                    temp_feats["has_query_year"],
                    temp_feats["has_doc_year"],
                    temp_feats["has_query_date"],
                    temp_feats["has_doc_date"],
                    temp_feats["has_query_cue"],
                    temp_feats["has_doc_cue"],
                    temp_feats["both_have_cue"],
                ]

                X_rows.append(row)
                label = 1 if doc_id in relevant_docs else 0
                y_rows.append(label)
                pairs.append((qid, doc_id))
                group_count += 1

            if group_count > 0:
                groups.append(group_count)

        df_X = pd.DataFrame(X_rows, columns=FEATURE_NAMES)
        arr_y = np.array(y_rows, dtype=np.int32) if y_rows else np.empty((0,), dtype=np.int32)
        return df_X, arr_y, groups, pairs
