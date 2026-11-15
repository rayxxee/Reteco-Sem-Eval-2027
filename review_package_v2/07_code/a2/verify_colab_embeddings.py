"""
src/a2/verify_colab_embeddings.py
Verify that Colab-produced embeddings match local corpus ordering and cached 256-token embeddings.
Stops with exit code 1 if mean cosine similarity < 0.99 (materiality threshold).
"""
import sys
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_queries_1a

COLAB_DIR = ROOT / "data" / "processed" / "a2" / "colab"
LOCAL_EMBED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw" / "track1_tempo"

DOMAINS = ["quant", "law", "workplace"]
SPLITS = ["train", "dev"]

PASS_MSGS = []
FAIL_MSGS = []


def cosine_sim_rows(A: np.ndarray, B: np.ndarray, batch_size: int = 2000) -> np.ndarray:
    """Per-row cosine similarity between two (N, D) float32 arrays."""
    sims = []
    N = A.shape[0]
    for i in range(0, N, batch_size):
        a = A[i:i+batch_size].astype(np.float32)
        b = B[i:i+batch_size].astype(np.float32)
        norm_a = np.linalg.norm(a, axis=1, keepdims=True) + 1e-10
        norm_b = np.linalg.norm(b, axis=1, keepdims=True) + 1e-10
        sims.append(np.sum((a / norm_a) * (b / norm_b), axis=1))
    return np.concatenate(sims)


def check(condition: bool, msg: str):
    if condition:
        PASS_MSGS.append(f"  PASS  {msg}")
    else:
        FAIL_MSGS.append(f"  FAIL  {msg}")
    return condition


def main():
    halt = False

    for domain in DOMAINS:
        print(f"\n{'='*60}")
        print(f"DOMAIN: {domain.upper()}")
        print(f"{'='*60}")

        # ── 1. Doc ID ordering ───────────────────────────────────────
        colab_doc_ids_path = COLAB_DIR / f"doc_ids_{domain}.json"
        with open(colab_doc_ids_path, "r", encoding="utf-8") as f:
            colab_doc_ids = json.load(f)

        # Load corpus doc ordering from raw documents.jsonl
        corpus_doc_ids, _ = load_corpus(RAW_DIR / domain)
        corpus_doc_ids = [str(d) for d in corpus_doc_ids]
        colab_doc_ids = [str(d) for d in colab_doc_ids]

        ids_match = colab_doc_ids == corpus_doc_ids
        check(ids_match, f"{domain}: doc_ids_*.json matches corpus documents.jsonl order ({len(colab_doc_ids)} docs)")
        if not ids_match:
            # Report first mismatch
            for i, (c, l) in enumerate(zip(colab_doc_ids, corpus_doc_ids)):
                if c != l:
                    print(f"    First mismatch at index {i}: colab={c!r}, local={l!r}")
                    break
            if len(colab_doc_ids) != len(corpus_doc_ids):
                print(f"    Length mismatch: colab={len(colab_doc_ids)}, local={len(corpus_doc_ids)}")

        N = len(corpus_doc_ids)

        # ── 2. Shape and L2 norms of Colab len256 embeddings ─────────
        emb_colab256_path = COLAB_DIR / f"emb_docs_{domain}_len256.npy"
        emb_colab256 = np.load(emb_colab256_path)  # float16
        print(f"  Colab len256 shape: {emb_colab256.shape}, dtype: {emb_colab256.dtype}")
        check(emb_colab256.shape == (N, 384),
              f"{domain}: colab len256 shape {emb_colab256.shape} == ({N}, 384)")

        # L2 norms (after converting to float32)
        emb_colab256_f32 = emb_colab256.astype(np.float32)
        norms = np.linalg.norm(emb_colab256_f32, axis=1)
        norm_ok = bool(np.abs(norms - 1.0).max() < 0.01)
        check(norm_ok, f"{domain}: colab len256 L2 norms ≈ 1.0 (max dev={np.abs(norms-1.0).max():.4f})")

        # ── 3. Compare against local cached 256-token embeddings ──────
        local_emb_path = LOCAL_EMBED_DIR / f"{domain}_corpus_embeddings.npy"
        if not local_emb_path.exists():
            check(False, f"{domain}: local cached embedding NOT FOUND at {local_emb_path}")
        else:
            emb_local = np.load(local_emb_path)  # float32
            print(f"  Local cached shape: {emb_local.shape}, dtype: {emb_local.dtype}")
            check(emb_local.shape == emb_colab256_f32.shape,
                  f"{domain}: local shape {emb_local.shape} matches colab len256 shape")

            if emb_local.shape == emb_colab256_f32.shape:
                # Subsample for speed: use all if N <= 10000, else stride
                stride = max(1, N // 5000)
                idx = list(range(0, N, stride))
                sims = cosine_sim_rows(emb_colab256_f32[idx], emb_local[idx])
                mean_cos = float(np.mean(sims))
                min_cos = float(np.min(sims))
                print(f"  Cosine similarity vs local (sample {len(idx)}/{N}): mean={mean_cos:.5f}, min={min_cos:.5f}")
                check(mean_cos >= 0.99,
                      f"{domain}: mean cosine ≥ 0.99 (got {mean_cos:.5f})")
                if mean_cos < 0.99:
                    halt = True
                    print(f"  *** HALT: mean cosine {mean_cos:.5f} < 0.99 for {domain} — embeddings differ materially! ***")

        # ── 4. Colab len512 shape check ───────────────────────────────
        emb_colab512_path = COLAB_DIR / f"emb_docs_{domain}_len512.npy"
        emb_colab512 = np.load(emb_colab512_path)
        check(emb_colab512.shape == (N, 384),
              f"{domain}: colab len512 shape {emb_colab512.shape} == ({N}, 384)")
        norms512 = np.linalg.norm(emb_colab512.astype(np.float32), axis=1)
        check(bool(np.abs(norms512 - 1.0).max() < 0.01),
              f"{domain}: colab len512 L2 norms ≈ 1.0 (max dev={np.abs(norms512-1.0).max():.4f})")
        del emb_colab512

        # ── 5. Chunk embeddings shape ─────────────────────────────────
        chunks_path = COLAB_DIR / f"emb_chunks_{domain}.npy"
        c2d_path = COLAB_DIR / f"chunk_to_doc_index_{domain}.npy"
        chunks = np.load(chunks_path)
        c2d = np.load(c2d_path)
        print(f"  Chunk emb shape: {chunks.shape}, c2d shape: {c2d.shape}")
        check(chunks.shape[1] == 384, f"{domain}: chunk embeddings have 384 dims")
        check(len(c2d) == chunks.shape[0],
              f"{domain}: chunk_to_doc_index length matches chunk count ({len(c2d)} == {chunks.shape[0]})")
        check(int(c2d.max()) < N,
              f"{domain}: max chunk doc index {c2d.max()} < N={N}")
        del chunks, c2d

        # ── 6. Query ID ordering for each split ───────────────────────
        for split in SPLITS:
            qid_path = COLAB_DIR / f"query_ids_{domain}_{split}.json"
            with open(qid_path, "r", encoding="utf-8") as f:
                colab_qids = [str(q) for q in json.load(f)]

            raw_queries = load_queries_1a(RAW_DIR / domain, split)
            local_qids = [str(q["id"]) for q in raw_queries]

            ids_match_q = colab_qids == local_qids
            check(ids_match_q,
                  f"{domain}/{split}: query_ids match examples_{split}.jsonl order ({len(colab_qids)} queries)")
            if not ids_match_q:
                for i, (c, l) in enumerate(zip(colab_qids, local_qids)):
                    if c != l:
                        print(f"    First query mismatch at index {i}: colab={c!r}, local={l!r}")
                        break

            # Check that prefix query emb shape matches query count
            for length in [256, 512]:
                for prefix in ["prefix", "noprefix"]:
                    qemb_path = COLAB_DIR / f"emb_q_{domain}_{split}_{prefix}_len{length}.npy"
                    if qemb_path.exists():
                        qemb = np.load(qemb_path)
                        check(qemb.shape == (len(colab_qids), 384),
                              f"{domain}/{split}/{prefix}/len{length}: query emb shape {qemb.shape} == ({len(colab_qids)}, 384)")
                    else:
                        check(False, f"{domain}/{split}/{prefix}/len{length}: file NOT FOUND")

        del emb_colab256, emb_colab256_f32, emb_local
        import gc; gc.collect()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("VERIFICATION SUMMARY")
    print(f"{'='*60}")
    all_checks = PASS_MSGS + FAIL_MSGS
    for m in all_checks:
        print(m)

    n_pass = len(PASS_MSGS)
    n_fail = len(FAIL_MSGS)
    print(f"\n  Total: {n_pass + n_fail} checks | PASS: {n_pass} | FAIL: {n_fail}")

    if halt:
        print("\n  *** STOPPING: mean cosine < 0.99 — please investigate embedding mismatch ***")
        sys.exit(1)

    if n_fail > 0:
        print(f"\n  WARNING: {n_fail} check(s) failed — review before proceeding")
        sys.exit(1)
    else:
        print("\n  ALL CHECKS PASSED — safe to proceed with A6 ablations")
        sys.exit(0)


if __name__ == "__main__":
    main()
