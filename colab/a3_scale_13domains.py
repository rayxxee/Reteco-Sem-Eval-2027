#!/usr/bin/env python3
"""
colab/a3_scale_13domains.py
Prompt 7: Scales Dense-512 (BAAI/bge-small-en-v1.5) and the top 2 cross-encoders
(cross-encoder/ms-marco-MiniLM-L-6-v2 and BAAI/bge-reranker-base, top-k in {20, 30})
across ALL 13 RETECO Track-1 domains on Colab GPU.

Streams domain-by-domain to keep GPU/host RAM low, writes standard 6-column TREC
run files into /content/a3_13d_runs/, records per-domain timing, and bundles into
/content/a3_13domains_runs.zip.
"""
import gc
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder, SentenceTransformer

DOMAINS_TO_RUN = [
    "iota", "cardano", "monero", "bitcoin", "economics",
    "travel", "genealogy", "politics", "hsm", "history",
]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
HTML_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(text: str, max_chars: int = 4000) -> str:
    return " ".join(HTML_TAG_RE.sub(" ", text or "").split())[:max_chars]


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_trec_run(path: Path, run: Dict[str, List[Tuple[str, float]]], run_id: str, top_k: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(run.keys()):
            for rank, (did, sc) in enumerate(run[qid][:top_k], start=1):
                f.write(f"{qid}\tQ0\t{did}\t{rank}\t{sc:.6f}\t{run_id}\n")


def rerank_top30_and_derive_top20(
    dense_run: Dict[str, List[Tuple[str, float]]],
    q_texts: Dict[str, str],
    d_texts: Dict[str, str],
    ce_model: CrossEncoder,
    batch_size: int,
    amp_dtype: torch.dtype,
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, List[Tuple[str, float]]]]:
    """Score Dense-512 top-30 once per query and derive both k=30 and k=20 reranked runs."""
    pairs = []
    pair_meta = []
    for qid in sorted(dense_run.keys()):
        qt = clean_text(q_texts[qid])
        for rank_idx, (did, _) in enumerate(dense_run[qid][:30]):
            pairs.append((qt, clean_text(d_texts[did])))
            pair_meta.append((qid, did, rank_idx))

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        scores = ce_model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    scores = np.asarray(scores, dtype=np.float32).ravel()

    by_q_30: Dict[str, List[Tuple[str, float]]] = {}
    by_q_20: Dict[str, List[Tuple[str, float]]] = {}
    for (qid, did, rank_idx), sc in zip(pair_meta, scores):
        by_q_30.setdefault(qid, []).append((did, float(sc)))
        if rank_idx < 20:
            by_q_20.setdefault(qid, []).append((did, float(sc)))

    out_30: Dict[str, List[Tuple[str, float]]] = {}
    out_20: Dict[str, List[Tuple[str, float]]] = {}
    for qid in sorted(dense_run.keys()):
        top30 = sorted(by_q_30.get(qid, []), key=lambda x: (-x[1], x[0]))
        min30 = min((s for _, s in top30), default=0.0)
        rest30 = [(did, min30 - 1.0 - 0.001 * idx) for idx, (did, _) in enumerate(dense_run[qid][30:], start=1)]
        out_30[qid] = (top30 + rest30)[:100]

        top20 = sorted(by_q_20.get(qid, []), key=lambda x: (-x[1], x[0]))
        min20 = min((s for _, s in top20), default=0.0)
        rest20 = [(did, min20 - 1.0 - 0.001 * idx) for idx, (did, _) in enumerate(dense_run[qid][20:], start=1)]
        out_20[qid] = (top20 + rest20)[:100]
    return out_30, out_20


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    dev_name = torch.cuda.get_device_name(0)
    if vram_gb >= 30:
        enc_bs, ce_mini_bs, ce_bge_bs = 1024, 256, 256
        use_bf16 = torch.cuda.is_bf16_supported()
    elif vram_gb >= 20:
        enc_bs, ce_mini_bs, ce_bge_bs = 512, 128, 128
        use_bf16 = torch.cuda.is_bf16_supported()
    else:
        enc_bs, ce_mini_bs, ce_bge_bs = 256, 128, 64
        use_bf16 = False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU: {dev_name} ({vram_gb:.1f} GB) | enc_bs={enc_bs} ce=({ce_mini_bs},{ce_bge_bs}) dtype={amp_dtype}", flush=True)

    work_dir = Path("/content/a3_13d_work")
    data_root = work_dir / "raw"
    runs_dir = Path("/content/a3_13d_runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path("/content/a3_13domains_runs.zip")

    allow_patterns = (
        [f"track1_tempo/{d}/documents.jsonl" for d in DOMAINS_TO_RUN]
        + [f"track1_tempo/{d}/examples_dev.jsonl" for d in DOMAINS_TO_RUN]
    )
    snapshot_download(
        "DataScience-UIBK/RETECO-SemEval2027",
        repo_type="dataset",
        local_dir=str(data_root),
        allow_patterns=allow_patterns,
    )

    bi_encoder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    bi_encoder.max_seq_length = 512
    ce_minilm = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512, device="cuda")
    ce_bge = CrossEncoder("BAAI/bge-reranker-base", max_length=512, device="cuda")
    if use_bf16:
        bi_encoder = bi_encoder.bfloat16()
    else:
        bi_encoder = bi_encoder.half()

    timings = []
    for dom in DOMAINS_TO_RUN:
        t0 = time.perf_counter()
        d_dir = data_root / "track1_tempo" / dom
        docs_raw = load_jsonl(d_dir / "documents.jsonl")
        doc_ids = [d["id"] for d in docs_raw]
        doc_texts = [d["content"] for d in docs_raw]
        doc_map = dict(zip(doc_ids, doc_texts))

        q_recs = load_jsonl(d_dir / "examples_dev.jsonl")
        q_ids = [q["id"] for q in q_recs]
        q_map = {q["id"]: q["query"] for q in q_recs}

        t_enc0 = time.perf_counter()
        chunks = []
        chunk_sz = 25000
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
            for start in range(0, len(doc_texts), chunk_sz):
                part = bi_encoder.encode(
                    doc_texts[start:start + chunk_sz],
                    batch_size=enc_bs,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float16)
                chunks.append(part)
                if len(doc_texts) > chunk_sz:
                    print(f"    [{dom}] encoded {min(start + chunk_sz, len(doc_texts)):,}/{len(doc_texts):,} ({time.perf_counter() - t_enc0:.1f}s)", flush=True)
            d_embs = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
            q_embs = bi_encoder.encode(
                [QUERY_PREFIX + q["query"] for q in q_recs],
                batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float32)
        torch.cuda.synchronize()
        t_enc = time.perf_counter() - t_enc0

        sims = q_embs @ d_embs.astype(np.float32).T
        dense_run: Dict[str, List[Tuple[str, float]]] = {}
        for qi, qid in enumerate(q_ids):
            sc = sims[qi]
            k100 = min(100, len(doc_ids))
            top_idx = np.argpartition(sc, -k100)[-k100:]
            pairs = sorted([(doc_ids[j], float(sc[j])) for j in top_idx], key=lambda x: (-x[1], x[0]))
            dense_run[qid] = pairs

        write_trec_run(runs_dir / f"dense512_{dom}_dev.run", dense_run, f"dense512_{dom}", top_k=100)

        t_ce0 = time.perf_counter()
        r_mini_30, r_mini_20 = rerank_top30_and_derive_top20(dense_run, q_map, doc_map, ce_minilm, batch_size=ce_mini_bs, amp_dtype=amp_dtype)
        r_bge_30, r_bge_20 = rerank_top30_and_derive_top20(dense_run, q_map, doc_map, ce_bge, batch_size=ce_bge_bs, amp_dtype=amp_dtype)
        torch.cuda.synchronize()
        t_ce = time.perf_counter() - t_ce0

        write_trec_run(runs_dir / f"ce_minilm_k30_{dom}_dev.run", r_mini_30, f"ce_minilm_k30_{dom}", top_k=100)
        write_trec_run(runs_dir / f"ce_minilm_k20_{dom}_dev.run", r_mini_20, f"ce_minilm_k20_{dom}", top_k=100)
        write_trec_run(runs_dir / f"ce_bge_k30_{dom}_dev.run", r_bge_30, f"ce_bge_k30_{dom}", top_k=100)
        write_trec_run(runs_dir / f"ce_bge_k20_{dom}_dev.run", r_bge_20, f"ce_bge_k20_{dom}", top_k=100)

        tot = time.perf_counter() - t0
        rec = {
            "domain": dom,
            "n_docs": len(doc_ids),
            "n_dev_queries": len(q_ids),
            "encode_sec": round(t_enc, 2),
            "ce_sec": round(t_ce, 2),
            "total_sec": round(tot, 2),
        }
        timings.append(rec)
        print(f"  [{dom:<10}] docs={len(doc_ids):>7,} q={len(q_ids):>3} | enc={t_enc:.1f}s ce={t_ce:.1f}s total={tot:.1f}s", flush=True)

        (runs_dir / "timing_13domains.json").write_text(
            json.dumps({"gpu": dev_name, "domains": timings}, indent=2), encoding="utf-8"
        )
        tmp_zip = zip_path.with_suffix(".tmp.zip")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(runs_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=p.name)
        tmp_zip.replace(zip_path)

        del chunks, d_embs, sims, docs_raw, doc_texts, doc_map
        gc.collect()
        torch.cuda.empty_cache()

    print(f"Finished {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
