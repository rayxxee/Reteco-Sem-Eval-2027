"""
src/a3/error_analysis_a3h.py
Automatic error categories (outputs/a3/hybrid/error_taxonomy.md, fixed at e042a7f before any example was seen).

    python -m src.a3.error_analysis_a3h

Outputs (outputs/a3/hybrid/errors/):
  error_labels.csv        system, query_id, domain, ndcg10, fails, labels... (S5: label holds in >=3/5 seeds)
  error_counts.csv        category x domain x system counts
  cooccurrence.csv        label co-occurrence (Proposed (final))
  error_thresholds.json   E-VOCAB threshold (train median), other constants
  regressions.csv         queries where S5 < Dense and where Proposed < Dense, with explanations
  manual_packet.md        trimmed texts of Proposed (final) failures for the manual labels (E-MULTIHOP, E-ANNOT)
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.a2.features_a2 import FEATURE_COLUMNS, CorpusTFIDF
from src.a2.temporal_utils import extract_year_set
from src.a3 import candidates as C
from src.a3 import metrics
from src.a3.core import DATA, DOMAINS, ROOT, SEEDS
from src.a3.dev_eval import load_dev_pool, load_train_pool, read_runs
from src.data_utils import load_corpus, load_queries_1a

OUT = ROOT / "outputs" / "a3" / "hybrid" / "errors"
NOTATION = re.compile(r"\$[^$]+\$|\\(frac|sum|int|sqrt|mathbb|mathrm|sigma|alpha|beta|gamma|delta|mu|left|right|"
                      r"partial|cdot|times|le|ge)\b|\^\{|_\{")
TOK = re.compile(r"[A-Za-z0-9]+")
DUP_COS, TRUNC_SUBWORDS = 0.9, 256
AUTO = ["E-RECALL", "E-RANK", "E-RANK-demoted", "E-NOTATION", "E-VOCAB", "E-TRUNC", "E-TEMPORAL", "E-DUP"]


def toks(t):
    return set(TOK.findall((t or "").lower()))


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def load_texts():
    q, d = {}, {}
    for dom in DOMAINS:
        for split in ("train", "dev"):
            for x in load_queries_1a(DATA / dom, split):
                q[str(x["id"])] = x["query"]
        ids, texts = load_corpus(DATA / dom)
        for i, t in zip(ids, texts):
            d[str(i)] = t
    return q, d


def bge_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    return Tokenizer.from_file(hf_hub_download("BAAI/bge-small-en-v1.5", "tokenizer.json"))


def system_runs():
    R = ROOT / "outputs"
    runs = {"Dense256": {None: read_runs([R / f"runs/dense_{d}_dev.trec" for d in DOMAINS])},
            "S5": {s: read_runs([R / f"a2/runs/proposed_seed{s}.run"]) for s in SEEDS},
            "Proposed (final)": {None: metrics.read_trec_run(R / "a3/dev/runs/proposed_final.trec")}}
    return runs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qtext, dtext = load_texts()
    tr_qrels, dv_qrels = metrics.load_qrels_split("train"), metrics.load_qrels_split("dev")
    # E-VOCAB threshold: median query-gold Jaccard over all TRAIN (query, gold) pairs
    tr_j = [jacc(toks(qtext[q]), toks(dtext[g])) for dq in tr_qrels.values() for q, gs in dq.items() for g in gs]
    vocab_thr = float(np.median(tr_j))
    tok = bge_tokenizer()
    dv = load_dev_pool()
    pool_sets = {q: set(g.doc_id) for q, g in dv.groupby("query_id")}
    dense_top100 = {q: set(g.doc_id) for q, g in dv[dv.in_dense == 1].groupby("query_id")}
    runs = system_runs()
    dense_top10 = {q: [d for d, _ in v[:10]] for q, v in runs["Dense256"][None].items()}
    tfidf = {dom: CorpusTFIDF([t for i, t in dtext.items() if i.startswith(dom + "/")]) for dom in DOMAINS}
    json.dump({"E-VOCAB_train_median_jaccard": vocab_thr, "n_train_pairs": len(tr_j), "E-DUP_cosine": DUP_COS,
               "E-TRUNC_subwords": TRUNC_SUBWORDS, "tokenizer": "BAAI/bge-small-en-v1.5 (no special tokens)",
               "year_regex": "A2 temporal_utils._YEAR_REGEX (1000-2029)"},
              open(OUT / "error_thresholds.json", "w"), indent=2)

    gold_len = {}
    rows = []
    for dom, qr in dv_qrels.items():
        for q, golds in qr.items():
            qt = qtext[q]
            qyears = extract_year_set(qt)
            max_j = max(jacc(toks(qt), toks(dtext[g])) for g in golds)
            for g in golds:
                if g not in gold_len:
                    gold_len[g] = len(tok.encode(dtext[g], add_special_tokens=False).ids)
            for sysname, seeds in runs.items():
                per_seed = []
                for s, run in seeds.items():
                    ranked = [d for d, _ in run.get(q, [])]
                    top10 = ranked[:10]
                    cand = dense_top100.get(q, set()) if sysname == "Dense256" else pool_sets.get(q, set())
                    in_cand = [g for g in golds if g in cand]
                    hit = any(g in top10 for g in golds)
                    lab = {k: False for k in AUTO}
                    if not hit:
                        lab["E-RECALL"] = not in_cand
                        lab["E-RANK"] = bool(in_cand)
                        lab["E-RANK-demoted"] = bool(in_cand) and sysname != "Dense256" and \
                            any(g in dense_top10.get(q, []) for g in golds)
                        lab["E-NOTATION"] = bool(NOTATION.search(qt))
                        lab["E-VOCAB"] = max_j < vocab_thr
                        lab["E-TRUNC"] = any(gold_len[g] > TRUNC_SUBWORDS and g not in dense_top10.get(q, []) for g in golds)
                        fps = [d for d in ranked if d not in golds]
                        if qyears and fps:
                            fy = extract_year_set(dtext.get(fps[0], ""))
                            lab["E-TEMPORAL"] = bool(fy) and all(min(abs(y - z) for z in qyears) > 1 for y in fy)
                        fp10 = [d for d in top10 if d not in golds]
                        if fp10:
                            M = tfidf[dom].vectorizer.transform([dtext[d] for d in fp10])
                            G = tfidf[dom].vectorizer.transform([dtext[g] for g in golds])
                            lab["E-DUP"] = bool((M @ G.T).toarray().max() > DUP_COS)
                    per_seed.append({"fails": not hit, **lab})
                ps = pd.DataFrame(per_seed)
                agg = (ps.sum() >= 3) if len(ps) > 1 else ps.iloc[0].astype(bool)
                rows.append({"system": sysname, "query_id": q, "domain": dom, "has_year": bool(qyears),
                             "max_query_gold_jaccard": max_j, "max_gold_subwords": max(gold_len[g] for g in golds),
                             "n_gold": len(golds), **{k: bool(agg[k]) for k in ["fails"] + AUTO}})
    lab = pd.DataFrame(rows)
    pq = pd.read_csv(ROOT / "outputs/a3/dev/per_query.csv", dtype={"query_id": str})
    nd = pq[pq.system.isin(["Dense256", "S5", "proposed_final"])].groupby(["system", "query_id"]).ndcg10.mean()
    nd = nd.rename(index={"proposed_final": "Proposed (final)"})
    lab["ndcg10"] = [nd.get((s, q), np.nan) for s, q in zip(lab.system, lab.query_id)]
    lab.to_csv(OUT / "error_labels.csv", index=False)

    cnt = []
    for (s, dom), g in lab.groupby(["system", "domain"]):
        cnt.append({"system": s, "domain": dom, "n_queries": len(g), "fails": int(g.fails.sum()),
                    **{k: int(g[k].sum()) for k in AUTO}})
    for s, g in lab.groupby("system"):
        cnt.append({"system": s, "domain": "all", "n_queries": len(g), "fails": int(g.fails.sum()),
                    **{k: int(g[k].sum()) for k in AUTO}})
    pd.DataFrame(cnt).to_csv(OUT / "error_counts.csv", index=False)
    pf = lab[(lab.system == "Proposed (final)") & lab.fails]
    co = pd.DataFrame({a: [int((pf[a] & pf[b]).sum()) for b in AUTO] for a in AUTO}, index=AUTO)
    co.to_csv(OUT / "cooccurrence.csv")
    regressions(qtext, dtext, dv, runs)
    manual_packet(pf, qtext, dtext, dv_qrels, runs)
    print(pd.DataFrame(cnt).to_string(index=False))


def regressions(qtext, dtext, dv, runs):
    """S5 < Dense: TreeSHAP of gold vs top FP (seed-averaged). Proposed < Dense: exact dense/CE decomposition."""
    import lightgbm as lgb  # noqa: F401
    from src.a3 import cv_corrected as cv
    pq = pd.read_csv(ROOT / "outputs/a3/dev/per_query.csv", dtype={"query_id": str})
    m = pq[pq.system.isin(["Dense256", "S5", "proposed_final"])].groupby(["system", "query_id"]).ndcg10.mean().unstack(0)
    dvq = metrics.load_qrels_split("dev")
    gold = {q: gs for d in dvq.values() for q, gs in d.items()}
    tr = load_train_pool(with_ce=False)
    models = [C._system({"n_estimators": 50, "num_leaves": 31, "max_negatives": 50}).fit(tr, seed=s, fold=0) for s in SEEDS]
    rows = []
    for q in m.index[m.S5 < m.Dense256]:
        sub = dv[dv.query_id == q]
        X = sub[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        contrib = np.mean([mm.model.booster_.predict(X, pred_contrib=True) for mm in models], axis=0)
        score = contrib.sum(axis=1)
        sub = sub.assign(score=score)
        gi = [i for i, d in enumerate(sub.doc_id) if d in gold[q]]
        if not gi:
            continue
        g = max(gi, key=lambda i: score[i])                   # best-scored gold
        fp = max([i for i in range(len(sub)) if i not in gi], key=lambda i: score[i])
        diff = contrib[g, :-1] - contrib[fp, :-1]
        top = np.argsort(diff)[:3]
        rows.append({"type": "S5<Dense", "query_id": q, "dense_ndcg": m.Dense256[q], "s5_ndcg": m.S5[q],
                     "gold_rank_dense": int(sub.dense_rank.iloc[g]),
                     "gold_rank_s5": int((score > score[g]).sum() + 1),
                     "top_features_pushing_gold_down": "; ".join(f"{FEATURE_COLUMNS[i]} ({diff[i]:+.3f})" for i in top)})
    for q in m.index[m.proposed_final < m.Dense256]:
        sub = dv[dv.query_id == q]
        dn = sub.dense_score_norm.to_numpy()
        cn = C.qnorm(sub, sub.ce_minilm.to_numpy())
        score = 0.3 * dn + 0.7 * cn
        gi = [i for i, d in enumerate(sub.doc_id) if d in gold[q]]
        if not gi:
            continue
        g = max(gi, key=lambda i: score[i])
        fp = max([i for i in range(len(sub)) if i not in gi], key=lambda i: score[i])
        rows.append({"type": "Proposed<Dense", "query_id": q, "dense_ndcg": m.Dense256[q], "p_ndcg": m.proposed_final[q],
                     "gold_rank_dense": int(sub.dense_rank.iloc[g]), "gold_rank_p": int((score > score[g]).sum() + 1),
                     "dense_term_gold_minus_fp": 0.3 * (dn[g] - dn[fp]), "ce_term_gold_minus_fp": 0.7 * (cn[g] - cn[fp])})
    pd.DataFrame(rows).to_csv(OUT / "regressions.csv", index=False)


def manual_packet(pf, qtext, dtext, qrels, runs, n_chars=900):
    gold = {q: gs for d in qrels.values() for q, gs in d.items()}
    run = runs["Proposed (final)"][None]
    md = ["# Manual-label packet: Proposed (final) failures (nDCG@10 = 0)", "",
          "For E-MULTIHOP and E-ANNOT (criteria: `outputs/a3/hybrid/error_taxonomy.md`). Texts are trimmed. "
          "Source: RETECO / Stack Exchange (CC BY-SA).", ""]
    trim = lambda t: " ".join((t or "").split())[:n_chars]  # noqa: E731
    for _, r in pf.iterrows():
        q = r.query_id
        md += [f"## {q} ({r.domain})", "", f"**Query:** {trim(qtext[q])}", ""]
        for g in sorted(gold[q]):
            md += [f"**Gold {g}:** {trim(dtext[g])}", ""]
        fps = [d for d, _ in run.get(q, []) if d not in gold[q]][:3]
        for i, d in enumerate(fps, 1):
            md += [f"**FP{i} {d}:** {trim(dtext[d])}", ""]
    (OUT / "manual_packet.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
