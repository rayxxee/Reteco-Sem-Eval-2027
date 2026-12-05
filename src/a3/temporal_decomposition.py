"""
src/a3/temporal_decomposition.py
Rule-based + spaCy DATE temporal query parsing (Prompt 5 / Planned Extension 2).
Extracts years, ranges, before/after/during/decade constraints, and relative
expressions; evaluates (i) soft boost (direct + LambdaRank feature) and
(ii) hard filter variants on constrained queries and all queries separately.

Outputs:
  data/processed/a3/temporal_parse_features_{train,dev}.parquet
  outputs/a3/temporal_coverage.md
  outputs/a3/tables/temporal_decomposition.csv
  outputs/a3/runs/temp_*.run
  outputs/a3/logs/temp_*.json
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import spacy
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a
from src.a2.eval_utils import validate_run_file, write_trec_run
from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import downsample_negatives_per_query, evaluate_predictions_to_run
from src.a3.experiment_logger import evaluate_run_a3, log_experiment_run
from src.a3.first_stage_fusion import (
    add_query_norm_and_z,
    build_train_qrels,
    load_yaml,
    minmax_per_query,
    prepare_lgbm_sorted,
    score_subset_macro_ndcg,
)

DOMAINS = ["quant", "law", "workplace"]
HTML_TAG_RE = re.compile(r"<[^>]+>")
YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")

RANGE_PATTERNS = [
    re.compile(r"\bbetween\s+(1[0-9]{3}|20[0-2][0-9])\s+and\s+(1[0-9]{3}|20[0-2][0-9])\b", re.I),
    re.compile(r"\bfrom\s+(1[0-9]{3}|20[0-2][0-9])\s+(?:to|through|until|till)\s+(1[0-9]{3}|20[0-2][0-9])\b", re.I),
    re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\s*(?:[-–—]|to|through)\s*(1[0-9]{3}|20[0-2][0-9])\b", re.I),
]
BEFORE_RE = re.compile(r"\b(?:before|prior to|until|up to|earlier than|pre[-\s]?)(1[0-9]{3}|20[0-2][0-9])\b", re.I)
AFTER_RE = re.compile(r"\b(?:after|since|following|starting(?:\s+in)?|post[-\s]?)(1[0-9]{3}|20[0-2][0-9])\b", re.I)
DURING_RE = re.compile(r"\b(?:during|in|for|as of|effective)\s+(?:the\s+year\s+)?(1[0-9]{3}|20[0-2][0-9])\b", re.I)
DECADE_RE = re.compile(r"\b(1[89][0-9]0|20[0-2]0)s\b", re.I)
RELATIVE_RE = re.compile(
    r"\b(?:last\s+(?:year|month|week|\d+\s+years?)|past\s+\d+\s+(?:years?|months?)|"
    r"previous\s+(?:year|month|quarter|period|version|law|rule)|"
    r"recently|recent\s+years?|currently|nowadays|today|modern|legacy|historical|"
    r"amendment|repealed|effective\s+date|expiration|expired|deadline|holding\s+period|"
    r"time\s+period|before\s+the|after\s+the|during\s+the)\b",
    re.I,
)
MONTH_YEAR_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
    re.I,
)
DATE_FILTER_NOISE_RE = re.compile(
    r"(?:year|month|day|week|decade|century|quarter|fiscal|annual|daily|weekly|monthly|"
    r"yesterday|today|tomorrow|recent|ago|last|next|past|current|prior|since|before|after|"
    r"during|until|1[0-9]{3}|20[0-2][0-9]|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
    re.I,
)


def clean_html(text: str) -> str:
    return " ".join(HTML_TAG_RE.sub(" ", text or "").split())


def parse_temporal_query(query_text: str, nlp) -> dict:
    """Parse explicit ranges, before/after/during bounds, decades, relative cues, and spaCy DATEs."""
    text = clean_html(query_text)
    doc = nlp(text)
    spacy_dates = [
        ent.text.strip()
        for ent in doc.ents
        if ent.label_ == "DATE" and DATE_FILTER_NOISE_RE.search(ent.text)
    ]

    explicit_years = sorted({int(y) for y in YEAR_RE.findall(text)})
    rel_matches = RELATIVE_RE.findall(text)

    # 1. Explicit range
    for pat in RANGE_PATTERNS:
        m = pat.search(text)
        if m:
            y1, y2 = int(m.group(1)), int(m.group(2))
            return {
                "constraint_type": "range",
                "has_any_constraint": True,
                "has_hard_year_bound": True,
                "year_min": min(y1, y2),
                "year_max": max(y1, y2),
                "explicit_years": explicit_years,
                "spacy_dates": spacy_dates,
                "relative_cues": rel_matches,
            }

    # 2. Before / After combined or single
    mb = BEFORE_RE.search(text)
    ma = AFTER_RE.search(text)
    if mb and ma:
        ya, yb = int(ma.group(1)), int(mb.group(1))
        ymin, ymax = min(ya, yb), max(ya, yb)
        return {
            "constraint_type": "before_after",
            "has_any_constraint": True,
            "has_hard_year_bound": True,
            "year_min": ymin,
            "year_max": ymax,
            "explicit_years": explicit_years,
            "spacy_dates": spacy_dates,
            "relative_cues": rel_matches,
        }
    if mb:
        return {
            "constraint_type": "before",
            "has_any_constraint": True,
            "has_hard_year_bound": True,
            "year_min": 1000,
            "year_max": int(mb.group(1)),
            "explicit_years": explicit_years,
            "spacy_dates": spacy_dates,
            "relative_cues": rel_matches,
        }
    if ma:
        return {
            "constraint_type": "after",
            "has_any_constraint": True,
            "has_hard_year_bound": True,
            "year_min": int(ma.group(1)),
            "year_max": 2030,
            "explicit_years": explicit_years,
            "spacy_dates": spacy_dates,
            "relative_cues": rel_matches,
        }

    # 3. During / exact year
    md = DURING_RE.search(text)
    if md:
        y = int(md.group(1))
        return {
            "constraint_type": "during",
            "has_any_constraint": True,
            "has_hard_year_bound": True,
            "year_min": y,
            "year_max": y,
            "explicit_years": explicit_years,
            "spacy_dates": spacy_dates,
            "relative_cues": rel_matches,
        }

    # 4. Decade
    mdec = DECADE_RE.search(text)
    if mdec:
        y = int(mdec.group(1))
        return {
            "constraint_type": "decade",
            "has_any_constraint": True,
            "has_hard_year_bound": True,
            "year_min": y,
            "year_max": y + 9,
            "explicit_years": explicit_years,
            "spacy_dates": spacy_dates,
            "relative_cues": rel_matches,
        }

    # 5. Standalone explicit 4-digit year(s)
    if explicit_years:
        return {
            "constraint_type": "explicit_year",
            "has_any_constraint": True,
            "has_hard_year_bound": True,
            "year_min": min(explicit_years),
            "year_max": max(explicit_years),
            "explicit_years": explicit_years,
            "spacy_dates": spacy_dates,
            "relative_cues": rel_matches,
        }

    # 6. Relative expression or spaCy DATE entity (without explicit year)
    if rel_matches or spacy_dates or MONTH_YEAR_RE.search(text):
        ctype = "relative_spacy" if spacy_dates else "relative"
        return {
            "constraint_type": ctype,
            "has_any_constraint": True,
            "has_hard_year_bound": False,
            "year_min": None,
            "year_max": None,
            "explicit_years": [],
            "spacy_dates": spacy_dates,
            "relative_cues": rel_matches,
        }

    return {
        "constraint_type": "none",
        "has_any_constraint": False,
        "has_hard_year_bound": False,
        "year_min": None,
        "year_max": None,
        "explicit_years": [],
        "spacy_dates": [],
        "relative_cues": [],
    }


def compute_pair_temporal_features(
    df: pd.DataFrame,
    parsed_queries: Dict[str, dict],
    doc_years_map: Dict[str, Set[int]],
    tolerance: int = 0,
) -> pd.DataFrame:
    """Compute parsed-constraint alignment features for candidate pairs."""
    n = len(df)
    tp_has_constraint = np.zeros(n, dtype=np.float32)
    tp_has_year_bound = np.zeros(n, dtype=np.float32)
    tp_satisfies_bound = np.zeros(n, dtype=np.float32)
    tp_violation_dist = np.zeros(n, dtype=np.float32)
    tp_soft_boost = np.zeros(n, dtype=np.float32)

    for i, (qid, did) in enumerate(zip(df["query_id"], df["doc_id"])):
        pq = parsed_queries[str(qid)]
        tp_has_constraint[i] = 1.0 if pq["has_any_constraint"] else 0.0
        if not pq["has_hard_year_bound"]:
            continue

        tp_has_year_bound[i] = 1.0
        ymin = pq["year_min"] - tolerance
        ymax = pq["year_max"] + tolerance
        dy = doc_years_map.get(str(did), set())
        if not dy:
            tp_satisfies_bound[i] = 0.0
            tp_violation_dist[i] = 0.0
            tp_soft_boost[i] = 0.0
            continue

        in_range = any(ymin <= y <= ymax for y in dy)
        if in_range:
            tp_satisfies_bound[i] = 1.0
            tp_violation_dist[i] = 0.0
            tp_soft_boost[i] = 1.0
        else:
            dists = [0 if ymin <= y <= ymax else min(abs(y - ymin), abs(y - ymax)) for y in dy]
            min_d = float(min(dists))
            tp_satisfies_bound[i] = -1.0
            tp_violation_dist[i] = min(min_d, 50.0)
            tp_soft_boost[i] = math.exp(-min_d / 5.0) if min_d <= 5.0 else -0.5

    out = df[["domain", "query_id", "doc_id"]].copy()
    out["tp_has_constraint"] = tp_has_constraint
    out["tp_has_year_bound"] = tp_has_year_bound
    out["tp_satisfies_bound"] = tp_satisfies_bound
    out["tp_violation_dist"] = tp_violation_dist
    out["tp_soft_boost"] = tp_soft_boost
    return out


def eval_subset_metrics(
    run: Dict[str, List[Tuple[str, float]]],
    qrels_by_dom: Dict[str, dict],
    subset_qids: Optional[Set[str]] = None,
) -> dict:
    """Evaluate run on all queries or a filtered query subset with domain-macro aggregation."""
    if subset_qids is None:
        _, agg = evaluate_run_a3(run, qrels_by_dom)
        n_q = sum(len(v) for v in qrels_by_dom.values())
        agg["n_queries"] = n_q
        return agg

    filtered_qrels = {}
    for dom, qdict in qrels_by_dom.items():
        sub = {q: g for q, g in qdict.items() if q in subset_qids}
        if sub:
            filtered_qrels[dom] = sub
    _, agg = evaluate_run_a3(run, filtered_qrels)
    agg["n_queries"] = sum(len(v) for v in filtered_qrels.values())
    return agg


def main() -> None:
    t0 = time.perf_counter()
    base_cfg = load_yaml(ROOT / "configs" / "a3" / "base.yaml")
    stage1_cfg = load_yaml(ROOT / "configs" / "a3" / "proposed_a3_stage1.yaml")
    data_root = ROOT / base_cfg["paths"]["data_root"]
    proc_dir = ROOT / base_cfg["paths"]["processed_dir"]
    run_dir = ROOT / base_cfg["paths"]["run_dir"]
    table_dir = ROOT / base_cfg["paths"]["table_dir"]
    cfg_path = ROOT / "configs" / "a3" / "base.yaml"

    nlp = spacy.load("en_core_web_sm")

    # 1. Parse all train and dev queries and compute coverage
    parsed_queries: Dict[str, dict] = {}
    cov_records = []
    doc_years_map: Dict[str, Set[int]] = {}
    dev_qrels: Dict[str, dict] = {}
    all_valid_docs: set = set()

    feat_tr = pd.read_parquet(proc_dir / "features_clean512_train.parquet")
    feat_dv = pd.read_parquet(proc_dir / "features_clean512_dev.parquet")
    tr_d100 = add_query_norm_and_z(feat_tr[feat_tr["in_dense"] == 1].reset_index(drop=True))
    dv_d100 = add_query_norm_and_z(feat_dv[feat_dv["in_dense"] == 1].reset_index(drop=True))
    needed_docs = set(tr_d100["doc_id"]) | set(dv_d100["doc_id"])

    for dom in DOMAINS:
        d_dir = data_root / dom
        dev_qrels[dom] = load_qrels(d_dir, "dev")
        doc_ids, doc_texts = load_corpus(d_dir)
        all_valid_docs.update(doc_ids)
        for did, txt in zip(doc_ids, doc_texts):
            if did in needed_docs:
                doc_years_map[did] = {int(y) for y in YEAR_RE.findall(clean_html(txt))}

        for split in ["train", "dev"]:
            qs = load_queries_1a(d_dir, split)
            n_any = 0
            n_hard = 0
            type_counts: Dict[str, int] = {}
            for q in qs:
                pq = parse_temporal_query(q["query"], nlp)
                parsed_queries[str(q["id"])] = pq
                n_any += int(pq["has_any_constraint"])
                n_hard += int(pq["has_hard_year_bound"])
                type_counts[pq["constraint_type"]] = type_counts.get(pq["constraint_type"], 0) + 1
            cov_records.append({
                "split": split,
                "domain": dom,
                "n_queries": len(qs),
                "n_any_constraint": n_any,
                "pct_any_constraint": n_any / len(qs) * 100.0,
                "n_hard_bound": n_hard,
                "pct_hard_bound": n_hard / len(qs) * 100.0,
                "types": type_counts,
            })

    # Write coverage markdown report
    cov_lines = [
        "# Temporal Query Decomposition Coverage (Regex + spaCy `en_core_web_sm`)",
        "",
        "| Split | Domain | Queries | Any Parseable Constraint | Hard Year Bound (range/before/after/during/year) | Breakdown |",
        "|---|---|---:|---:|---:|---|",
    ]
    for split in ["train", "dev"]:
        sub = [r for r in cov_records if r["split"] == split]
        for r in sub:
            cov_lines.append(
                f"| {split} | {r['domain']} | {r['n_queries']} | "
                f"{r['n_any_constraint']}/{r['n_queries']} ({r['pct_any_constraint']:.1f}%) | "
                f"{r['n_hard_bound']}/{r['n_queries']} ({r['pct_hard_bound']:.1f}%) | `{r['types']}` |"
            )
        tot_q = sum(r["n_queries"] for r in sub)
        tot_any = sum(r["n_any_constraint"] for r in sub)
        tot_hard = sum(r["n_hard_bound"] for r in sub)
        cov_lines.append(
            f"| **{split}** | **Total** | **{tot_q}** | "
            f"**{tot_any}/{tot_q} ({tot_any/tot_q*100:.1f}%)** | "
            f"**{tot_hard}/{tot_q} ({tot_hard/tot_q*100:.1f}%)** | — |"
        )
    cov_md = ROOT / "outputs" / "a3" / "temporal_coverage.md"
    cov_md.write_text("\n".join(cov_lines) + "\n", encoding="utf-8")
    print(f"Wrote {cov_md}")

    # 2. Compute and save candidate-level temporal features
    tp_tr = compute_pair_temporal_features(tr_d100, parsed_queries, doc_years_map, tolerance=0)
    tp_dv = compute_pair_temporal_features(dv_d100, parsed_queries, doc_years_map, tolerance=0)
    tp_dv_tol2 = compute_pair_temporal_features(dv_d100, parsed_queries, doc_years_map, tolerance=2)
    tp_tr.to_parquet(proc_dir / "temporal_parse_features_train.parquet", index=False)
    tp_dv.to_parquet(proc_dir / "temporal_parse_features_dev.parquet", index=False)

    tp_cols = ["tp_has_constraint", "tp_has_year_bound", "tp_satisfies_bound", "tp_violation_dist", "tp_soft_boost"]
    tr_merged = tr_d100.merge(tp_tr, on=["domain", "query_id", "doc_id"], how="left")
    dv_merged = dv_d100.merge(tp_dv, on=["domain", "query_id", "doc_id"], how="left")

    dev_qids_all = set().union(*(set(dev_qrels[d].keys()) for d in DOMAINS))
    dev_qids_any = {q for q in dev_qids_all if parsed_queries[q]["has_any_constraint"]}
    dev_qids_hard = {q for q in dev_qids_all if parsed_queries[q]["has_hard_year_bound"]}
    dev_qids_uncon = dev_qids_all - dev_qids_any

    subsets = [
        ("all_queries", None),
        ("constrained_any", dev_qids_any),
        ("hard_year_bound", dev_qids_hard),
        ("unconstrained", dev_qids_uncon),
    ]

    # Reference Dense-512 scores per subset
    dense_run = evaluate_predictions_to_run(dv_merged, dv_merged["dense_score"].values, top_k=100)
    dense_ref = {sname: eval_subset_metrics(dense_run, dev_qrels, sq) for sname, sq in subsets}

    table_rows = []

    def record_deterministic(variant_id: str, label: str, scores: np.ndarray, extra: Optional[dict] = None) -> None:
        run = evaluate_predictions_to_run(dv_merged, scores, top_k=100)
        rf = run_dir / f"{variant_id}_dev.run"
        write_trec_run(rf, run, run_id=variant_id, top_k=100)
        val = validate_run_file(rf, expected_qids=dev_qids_all, valid_doc_ids=all_valid_docs)
        assert val["is_valid"], f"Invalid temporal run {rf}: {val['errors']}"

        _, full_agg = evaluate_run_a3(run, dev_qrels)
        log_experiment_run(
            log_id=f"{variant_id}_dev",
            system_name=label,
            config_path=cfg_path,
            seed="deterministic",
            train_wall_seconds=0.0,
            infer_wall_seconds=0.0,
            metrics=full_agg,
            run_files=[rf],
            extra=extra or {},
        )

        for sname, sq in subsets:
            agg = eval_subset_metrics(run, dev_qrels, sq)
            ref_m = dense_ref[sname]["macro"]["ndcg_cut_10"]
            m_val = agg["macro"]["ndcg_cut_10"]
            table_rows.append({
                "variant": label,
                "subset": sname,
                "n_queries": agg["n_queries"],
                "quant_ndcg10": f"{agg['per_domain'].get('quant', {}).get('ndcg_cut_10', 0.0):.4f}" if "quant" in agg["per_domain"] else "N/A",
                "law_ndcg10": f"{agg['per_domain'].get('law', {}).get('ndcg_cut_10', 0.0):.4f}" if "law" in agg["per_domain"] else "N/A",
                "workplace_ndcg10": f"{agg['per_domain'].get('workplace', {}).get('ndcg_cut_10', 0.0):.4f}" if "workplace" in agg["per_domain"] else "N/A",
                "macro_ndcg10": f"{m_val:.4f}",
                "macro_std": "0.0000",
                "recall_10": f"{agg['macro']['recall_10']:.4f}",
                "recall_100": f"{agg['macro']['recall_100']:.4f}",
                "map_10": f"{agg['macro']['map_cut_10']:.4f}",
                "mrr": f"{agg['macro']['recip_rank']:.4f}",
                "delta_vs_dense512": f"{m_val - ref_m:+.4f}",
            })

    # Record Dense-512 reference rows
    for sname, sq in subsets:
        agg = dense_ref[sname]
        table_rows.append({
            "variant": "Dense-512 (Reference)",
            "subset": sname,
            "n_queries": agg["n_queries"],
            "quant_ndcg10": f"{agg['per_domain'].get('quant', {}).get('ndcg_cut_10', 0.0):.4f}" if "quant" in agg["per_domain"] else "N/A",
            "law_ndcg10": f"{agg['per_domain'].get('law', {}).get('ndcg_cut_10', 0.0):.4f}" if "law" in agg["per_domain"] else "N/A",
            "workplace_ndcg10": f"{agg['per_domain'].get('workplace', {}).get('ndcg_cut_10', 0.0):.4f}" if "workplace" in agg["per_domain"] else "N/A",
            "macro_ndcg10": f"{agg['macro']['ndcg_cut_10']:.4f}",
            "macro_std": "0.0000",
            "recall_10": f"{agg['macro']['recall_10']:.4f}",
            "recall_100": f"{agg['macro']['recall_100']:.4f}",
            "map_10": f"{agg['macro']['map_cut_10']:.4f}",
            "mrr": f"{agg['macro']['recip_rank']:.4f}",
            "delta_vs_dense512": "+0.0000",
        })

    # (i-a) Direct Soft Boost on Dense-512 (beta tuned on 5-fold train CV)
    train_qrels = build_train_qrels(tr_merged)
    unique_q = tr_merged[["domain", "query_id"]].drop_duplicates().sort_values(["domain", "query_id"]).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    best_beta, best_cv = 0.0, -1.0
    for beta in [0.0, 0.02, 0.05, 0.1, 0.2, 0.3]:
        f_sc = []
        for _, va_idx in sgkf.split(unique_q, unique_q["domain"], groups=unique_q["query_id"]):
            va_q = set(unique_q.iloc[va_idx]["query_id"])
            f_va = tr_merged[tr_merged["query_id"].isin(va_q)]
            sc = f_va["dense_score_norm"].values + beta * f_va["tp_soft_boost"].values
            f_sc.append(score_subset_macro_ndcg(f_va, sc, train_qrels))
        m_sc = float(np.mean(f_sc))
        if m_sc > best_cv + 1e-6:
            best_cv = m_sc
            best_beta = float(beta)

    soft_scores = dv_merged["dense_score_norm"].values + best_beta * dv_merged["tp_soft_boost"].values
    record_deterministic(
        "temp_dense512_soft_boost",
        f"Dense-512 + Soft Boost (beta={best_beta})",
        soft_scores,
        extra={"beta": best_beta, "cv_ndcg10": round(best_cv, 5)},
    )

    # (ii-a) Hard Filter: Demote violating docs (tolerance=0)
    sat0 = dv_merged["tp_satisfies_bound"].values
    dnorm = dv_merged["dense_score_norm"].values
    hard_demote0 = np.where(sat0 < 0, dnorm - 10.0, dnorm)
    record_deterministic("temp_dense512_hard_demote_tol0", "Dense-512 + Hard Filter (demote violators, tol=0)", hard_demote0)

    # (ii-b) Hard Filter: Demote violating docs (tolerance=+-2 yrs)
    sat2 = tp_dv_tol2["tp_satisfies_bound"].values
    hard_demote2 = np.where(sat2 < 0, dnorm - 10.0, dnorm)
    record_deterministic("temp_dense512_hard_demote_tol2", "Dense-512 + Hard Filter (demote violators, tol=2)", hard_demote2)

    # (ii-c) Strict Hard Filter: Promote exact year-bound matches above others
    hard_strict = np.where(sat0 > 0, dnorm + 10.0, np.where(sat0 < 0, dnorm - 10.0, dnorm))
    record_deterministic("temp_dense512_hard_strict", "Dense-512 + Hard Filter (strict match priority)", hard_strict)

    # (i-b) Soft Boost Features inside LambdaRank (Proposed-A3 + tp_* and Residual + tp_*)
    seeds = base_cfg["seeds"]
    feats_ext = FEATURE_COLUMNS + tp_cols
    dv_sorted = dv_merged.sort_values(by=["domain", "query_id", "doc_id"]).reset_index(drop=True)
    X_dev = dv_sorted[feats_ext].values.astype(np.float32)

    stage1_params = stage1_cfg["spec"]["params"]
    base_rp = stage1_params["base_ranker_params"]
    alpha = float(stage1_params["alpha"])

    for sys_id, label, is_residual in [
        ("temp_proposed_a3_tp_feats", "Proposed-A3 + Temporal Parse Feats (5 seeds)", False),
        ("temp_residual_dense512_tp_feats", "Residual Dense-512 + Temporal Parse Feats (5 seeds)", True),
    ]:
        seed_runs = []
        for seed in seeds:
            t_tr0 = time.perf_counter()
            tr_down = downsample_negatives_per_query(tr_merged, max_negatives=50, seed=seed)
            X_tr, y_tr, g_tr, df_tr_s = prepare_lgbm_sorted(tr_down, feats_ext)
            if is_residual:
                init_tr = 0.5 * df_tr_s["dense_score_z"].values.astype(np.float64)
                init_dev = 0.5 * dv_sorted["dense_score_z"].values.astype(np.float64)
                ranker = lgb.LGBMRanker(
                    objective="lambdarank", n_estimators=80, num_leaves=7,
                    min_child_samples=15, learning_rate=0.03, reg_lambda=20.0,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                    random_state=seed, n_jobs=4, verbose=-1,
                )
                ranker.fit(X_tr, y_tr, group=g_tr, init_score=init_tr)
            else:
                ranker = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=int(base_rp["n_estimators"]),
                    num_leaves=int(base_rp["num_leaves"]),
                    min_child_samples=int(base_rp["min_child_samples"]),
                    learning_rate=float(base_rp["learning_rate"]),
                    subsample=float(base_rp["subsample"]),
                    subsample_freq=1,
                    colsample_bytree=float(base_rp["colsample_bytree"]),
                    random_state=seed, n_jobs=4, verbose=-1,
                )
                ranker.fit(X_tr, y_tr, group=g_tr)
            t_tr = time.perf_counter() - t_tr0

            t_inf0 = time.perf_counter()
            raw = ranker.predict(X_dev)
            if is_residual:
                dev_sc = init_dev + raw
            else:
                dev_sc = alpha * dv_sorted["dense_score_norm"].values + (1.0 - alpha) * minmax_per_query(dv_sorted, raw)
            t_inf = time.perf_counter() - t_inf0

            run = evaluate_predictions_to_run(dv_sorted, dev_sc, top_k=100)
            rf = run_dir / f"{sys_id}_seed{seed}.run"
            write_trec_run(rf, run, run_id=f"{sys_id}_seed{seed}", top_k=100)
            val = validate_run_file(rf, expected_qids=dev_qids_all, valid_doc_ids=all_valid_docs)
            assert val["is_valid"], f"Invalid run {rf}: {val['errors']}"

            _, full_agg = evaluate_run_a3(run, dev_qrels)
            log_experiment_run(
                log_id=f"{sys_id}_seed{seed}",
                system_name=label,
                config_path=cfg_path,
                seed=seed,
                train_wall_seconds=t_tr,
                infer_wall_seconds=t_inf,
                metrics=full_agg,
                run_files=[rf],
                extra={"temporal_features": tp_cols},
            )
            seed_runs.append(run)

        for sname, sq in subsets:
            sub_aggs = [eval_subset_metrics(r, dev_qrels, sq) for r in seed_runs]
            ref_m = dense_ref[sname]["macro"]["ndcg_cut_10"]
            m_mean = float(np.mean([a["macro"]["ndcg_cut_10"] for a in sub_aggs]))
            m_std = float(np.std([a["macro"]["ndcg_cut_10"] for a in sub_aggs]))
            table_rows.append({
                "variant": label,
                "subset": sname,
                "n_queries": sub_aggs[0]["n_queries"],
                "quant_ndcg10": f"{np.mean([a['per_domain']['quant']['ndcg_cut_10'] for a in sub_aggs]):.4f}" if "quant" in sub_aggs[0]["per_domain"] else "N/A",
                "law_ndcg10": f"{np.mean([a['per_domain']['law']['ndcg_cut_10'] for a in sub_aggs]):.4f}" if "law" in sub_aggs[0]["per_domain"] else "N/A",
                "workplace_ndcg10": f"{np.mean([a['per_domain']['workplace']['ndcg_cut_10'] for a in sub_aggs]):.4f}" if "workplace" in sub_aggs[0]["per_domain"] else "N/A",
                "macro_ndcg10": f"{m_mean:.4f}",
                "macro_std": f"{m_std:.4f}",
                "recall_10": f"{np.mean([a['macro']['recall_10'] for a in sub_aggs]):.4f}",
                "recall_100": f"{np.mean([a['macro']['recall_100'] for a in sub_aggs]):.4f}",
                "map_10": f"{np.mean([a['macro']['map_cut_10'] for a in sub_aggs]):.4f}",
                "mrr": f"{np.mean([a['macro']['recip_rank'] for a in sub_aggs]):.4f}",
                "delta_vs_dense512": f"{m_mean - ref_m:+.4f}",
            })

    out_csv = table_dir / "temporal_decomposition.csv"
    df_out = pd.DataFrame(table_rows)
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} in {time.perf_counter() - t0:.1f}s")
    print(df_out[df_out["subset"].isin(["all_queries", "constrained_any", "hard_year_bound"])].to_string(index=False))


if __name__ == "__main__":
    main()
