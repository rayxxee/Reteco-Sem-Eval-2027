#!/usr/bin/env python3
"""
colab/a3_finetune_bge.py
Standalone script (mirrored cell-for-cell in colab/a3_finetune_bge.ipynb) to
fine-tune BAAI/bge-small-en-v1.5 on TRAIN queries only with MultipleNegativesRankingLoss
on a Colab GPU.

Variants:
  - hard_neg  : mined hard negatives (high BM25/dense similarity + year conflict |y_d - y_q| > 2)
  - random_neg: control run with uniformly sampled random non-gold negatives
Seeds: [42, 43, 44]

STRICT ZERO-LEAKAGE GUARD:
  - qrels_dev.txt is NEVER read anywhere in this script.
  - examples_dev.jsonl is loaded ONLY in the final frozen encoding step after
    all training checkpoints are saved.
"""
import gc
import json
import os
import random
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import InputExample, SentenceTransformer, losses
from sklearn.feature_extraction.text import CountVectorizer
from torch.utils.data import DataLoader

DOMAINS = ["quant", "law", "workplace"]
SEEDS = [42, 43, 44]
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_SEQ_LEN = 512
EPOCHS = 3
BATCH_SIZE = 16
LR = 2e-5
NUM_HARD_NEG_PER_POS = 1  # (anchor, positive, hard_negative) triplet for MNRL

HTML_TAG_RE = re.compile(r"<[^>]+>")
YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")


def strip_html(text: str) -> str:
    return " ".join(HTML_TAG_RE.sub(" ", text or "").split())


def extract_years(text: str) -> Set[int]:
    return {int(y) for y in YEAR_RE.findall(strip_html(text))}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_qrels_train_only(domain_dir: Path) -> Dict[str, Set[str]]:
    qrels_path = domain_dir / "qrels_train.txt"
    assert "dev" not in qrels_path.name, "LEAKAGE GUARD: dev qrels must never be loaded!"
    qrels: Dict[str, Set[str]] = {}
    with open(qrels_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            qid, _, docid, rel = ln.split()
            if int(rel) > 0:
                qrels.setdefault(qid, set()).add(docid)
    return qrels


def mine_train_triplets(data_root: Path) -> Tuple[List[dict], List[dict], dict]:
    """
    Build (query_text, pos_text, hard_neg_text) and random control triplets
    from TRAIN split only.
    """
    assert torch.cuda.is_available(), "CUDA GPU required for fine-tuning + encoding."
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    frozen_model = SentenceTransformer(MODEL_NAME, device="cuda")
    frozen_model.max_seq_length = MAX_SEQ_LEN

    hard_records: List[dict] = []
    rand_records: List[dict] = []
    stats = {"temporal_conflict_negs": 0, "semantic_fallback_negs": 0, "total_pos_pairs": 0}

    rng = random.Random(42)

    for dom in DOMAINS:
        d_dir = data_root / "track1_tempo" / dom
        docs_raw = load_jsonl(d_dir / "documents.jsonl")
        doc_ids = [d["id"] for d in docs_raw]
        doc_texts = [d["content"] for d in docs_raw]
        doc_id_to_idx = {did: i for i, did in enumerate(doc_ids)}
        doc_years = [extract_years(t) for t in doc_texts]

        train_queries = load_jsonl(d_dir / "examples_train.jsonl")
        train_qrels = load_qrels_train_only(d_dir)

        # 1. BM25-Clean scores for TRAIN queries
        cv = CountVectorizer(token_pattern=r"[A-Za-z0-9]+", lowercase=True, stop_words="english")
        X = cv.fit_transform([strip_html(t) for t in doc_texts]).tocsr().astype(np.float32)
        N = X.shape[0]
        dl = np.asarray(X.sum(axis=1)).ravel()
        avgdl = float(dl.mean()) if N else 1.0
        df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float64)
        idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5))
        X_bm = X.copy().tocoo()
        denom = X_bm.data + 1.2 * (1.0 - 0.75 + 0.75 * dl[X_bm.row] / avgdl)
        X_bm.data = ((X_bm.data * 2.2) / denom * idf[X_bm.col]).astype(np.float32)
        Q_mat = cv.transform([strip_html(q["query"]) for q in train_queries]).tocsr().astype(np.float32)
        bm25_scores = (Q_mat @ X_bm.tocsr().T).toarray()

        # 2. Frozen Dense-512 embeddings for mining
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            d_embs = frozen_model.encode(
                doc_texts, batch_size=1024, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float16)
            q_embs = frozen_model.encode(
                [QUERY_PREFIX + q["query"] for q in train_queries],
                batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float32)
        torch.cuda.synchronize()
        dense_scores = q_embs @ d_embs.astype(np.float32).T

        for qi, q_rec in enumerate(train_queries):
            qid = q_rec["id"]
            q_text = QUERY_PREFIX + q_rec["query"]
            q_years = extract_years(q_rec["query"])
            gold_set = train_qrels.get(qid, set())
            if not gold_set:
                continue

            # Candidate pool: union of top-100 Dense-512 and top-100 BM25-Clean
            top_d = np.argpartition(dense_scores[qi], -100)[-100:]
            top_b = np.argpartition(bm25_scores[qi], -100)[-100:]
            cand_indices = [int(idx) for idx in (set(top_d.tolist()) | set(top_b.tolist())) if doc_ids[idx] not in gold_set]
            # Rank candidates by dense_norm + bm25_norm
            d_vals = dense_scores[qi, cand_indices]
            b_vals = bm25_scores[qi, cand_indices]
            d_norm = (d_vals - d_vals.min()) / (d_vals.max() - d_vals.min() + 1e-6)
            b_norm = b_vals / (b_vals.max() + 1e-6)
            combined = 0.7 * d_norm + 0.3 * b_norm
            ranked_cands = [idx for _, idx in sorted(zip(combined, cand_indices), reverse=True)]

            temporal_negs = []
            if q_years:
                for idx in ranked_cands:
                    dy = doc_years[idx]
                    if dy and min(abs(yd - yq) for yd in dy for yq in q_years) > 2:
                        temporal_negs.append(idx)

            for gid in sorted(gold_set):
                if gid not in doc_id_to_idx:
                    continue
                pos_text = doc_texts[doc_id_to_idx[gid]]
                stats["total_pos_pairs"] += 1

                if temporal_negs:
                    neg_idx = temporal_negs[stats["total_pos_pairs"] % len(temporal_negs)]
                    stats["temporal_conflict_negs"] += 1
                else:
                    neg_idx = ranked_cands[stats["total_pos_pairs"] % min(10, len(ranked_cands))]
                    stats["semantic_fallback_negs"] += 1

                # Random negative control
                while True:
                    rand_idx = rng.randrange(len(doc_ids))
                    if doc_ids[rand_idx] not in gold_set:
                        break

                hard_records.append({"query": q_text, "pos": pos_text, "neg": doc_texts[neg_idx]})
                rand_records.append({"query": q_text, "pos": pos_text, "neg": doc_texts[rand_idx]})

        del d_embs, X, X_bm
        gc.collect()
        torch.cuda.empty_cache()

    del frozen_model
    gc.collect()
    torch.cuda.empty_cache()
    return hard_records, rand_records, stats


def train_and_encode(
    variant: str,
    seed: int,
    records: List[dict],
    data_root: Path,
    out_root: Path,
) -> None:
    set_seed(seed)
    run_tag = f"{variant}_seed{seed}"
    ckpt_dir = out_root / "models" / run_tag
    emb_dir = out_root / "colab" / run_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Training {run_tag} ({len(records)} triplets, epochs={EPOCHS}) ===")
    model = SentenceTransformer(MODEL_NAME, device="cuda")
    model.max_seq_length = MAX_SEQ_LEN

    examples = [InputExample(texts=[r["query"], r["pos"], r["neg"]]) for r in records]
    loader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE, drop_last=False)
    loss_fn = losses.MultipleNegativesRankingLoss(model=model)
    warmup = max(1, int(len(loader) * EPOCHS * 0.1))

    model.fit(
        train_objectives=[(loader, loss_fn)],
        epochs=EPOCHS,
        warmup_steps=warmup,
        optimizer_params={"lr": LR},
        use_amp=True,
        show_progress_bar=True,
    )
    model.save(str(ckpt_dir))

    # Encode corpus docs + train & dev queries in exact A2 colab layout
    # NOTE: qrels_dev.txt is NEVER accessed!
    for dom in DOMAINS:
        d_dir = data_root / "track1_tempo" / dom
        docs_raw = load_jsonl(d_dir / "documents.jsonl")
        doc_ids = [d["id"] for d in docs_raw]
        doc_texts = [d["content"] for d in docs_raw]

        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            d_embs = model.encode(
                doc_texts, batch_size=1024, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float16)
        torch.cuda.synchronize()
        np.save(emb_dir / f"emb_docs_{dom}_len512.npy", d_embs)
        (emb_dir / f"doc_ids_{dom}.json").write_text(json.dumps(doc_ids), encoding="utf-8")

        for split in ["train", "dev"]:
            q_recs = load_jsonl(d_dir / f"examples_{split}.jsonl")
            q_ids = [q["id"] for q in q_recs]
            q_texts = [QUERY_PREFIX + q["query"] for q in q_recs]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                q_embs = model.encode(
                    q_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
                ).astype(np.float16)
            torch.cuda.synchronize()
            np.save(emb_dir / f"emb_q_{dom}_{split}_prefix_len512.npy", q_embs)
            (emb_dir / f"query_ids_{dom}_{split}.json").write_text(json.dumps(q_ids), encoding="utf-8")

        del d_embs
        gc.collect()

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    work_dir = Path("/content/a3_finetune_work")
    data_root = work_dir / "raw"
    out_root = work_dir / "outputs"
    work_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        "DataScience-UIBK/RETECO-SemEval2027",
        repo_type="dataset",
        local_dir=str(data_root),
        allow_patterns=[f"track1_tempo/{d}/*" for d in DOMAINS],
    )

    hard_recs, rand_recs, mining_stats = mine_train_triplets(data_root)
    print("Mining stats (TRAIN only):", mining_stats)

    for seed in SEEDS:
        train_and_encode("hard_neg", seed, hard_recs, data_root, out_root)
        train_and_encode("random_neg", seed, rand_recs, data_root, out_root)

    meta = {
        "model_name": MODEL_NAME,
        "max_seq_len": MAX_SEQ_LEN,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "seeds": SEEDS,
        "domains": DOMAINS,
        "mining_stats": mining_stats,
        "gpu": torch.cuda.get_device_name(0),
    }
    (out_root / "colab" / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    zip_path = Path("/content/a3_finetuned_embeddings.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted((out_root / "colab").rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(out_root / "colab"))
    print(f"Created {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
