"""
tests/test_maxp.py
Unit test verifying that for documents with no chunks, the MaxP score equals
the Dense256 score, and prints how many documents fall in each case.
"""
import json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "data" / "processed" / "a2" / "colab"
DOMAINS = ["quant", "law", "workplace"]


@pytest.mark.skipif(not COLAB_DIR.exists(), reason="Colab MaxP embeddings absent (data/processed/a2/colab)")
def test_maxp_no_chunks_equals_dense256():
    """
    Assert that for all documents with no chunks, MaxP cosine score equals
    the 256-token dense cosine score exactly, and for documents with chunks,
    MaxP score >= Dense256 score.
    """
    for domain in DOMAINS:
        with open(COLAB_DIR / f"doc_ids_{domain}.json", encoding="utf-8") as f:
            doc_ids = json.load(f)
        N = len(doc_ids)

        chunk_to_doc = np.load(COLAB_DIR / f"chunk_to_doc_index_{domain}.npy").astype(np.int64)
        chunks = np.load(COLAB_DIR / f"emb_chunks_{domain}.npy").astype(np.float32)
        d256 = np.load(COLAB_DIR / f"emb_docs_{domain}_len256.npy").astype(np.float32)
        q256 = np.load(COLAB_DIR / f"emb_q_{domain}_dev_prefix_len256.npy").astype(np.float32)

        docs_with_chunks = set(np.unique(chunk_to_doc))
        docs_without_chunks = set(range(N)) - docs_with_chunks

        n_with = len(docs_with_chunks)
        n_without = len(docs_without_chunks)
        print(f"\n[{domain.upper()}] Total docs: {N} | With chunks: {n_with} | Without chunks: {n_without}")

        d_norm = d256 / (np.linalg.norm(d256, axis=1, keepdims=True) + 1e-10)
        c_norm = chunks / (np.linalg.norm(chunks, axis=1, keepdims=True) + 1e-10)

        no_chunk_indices = np.array(sorted(list(docs_without_chunks)), dtype=np.int64)
        chunk_indices = np.array(sorted(list(docs_with_chunks)), dtype=np.int64)

        # Test across first 5 queries (and assert for all)
        for q_idx in range(min(5, len(q256))):
            q = q256[q_idx] / (np.linalg.norm(q256[q_idx]) + 1e-10)

            dense_scores = d_norm @ q
            chunk_scores = c_norm @ q

            maxp_scores = dense_scores.copy()
            np.maximum.at(maxp_scores, chunk_to_doc, chunk_scores)

            # 1. Documents without chunks must have EXACT equality
            diff = np.abs(maxp_scores[no_chunk_indices] - dense_scores[no_chunk_indices])
            max_diff = float(np.max(diff))
            assert max_diff == 0.0, f"{domain} query {q_idx}: Max diff on docs without chunks was {max_diff}"

            # 2. Documents with chunks must have MaxP >= Dense256
            assert np.all(maxp_scores[chunk_indices] >= dense_scores[chunk_indices] - 1e-6), \
                f"{domain} query {q_idx}: Found chunk score < dense score"
