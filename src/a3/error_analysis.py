"""
src/a3/error_analysis.py
Prompt 11: Automated failure-query categorization (nDCG@10 < 0.1) using the operational
rules defined in outputs/a3/error_taxonomy.md for Proposed-A3 Full and Frozen Dense-512,
FP/FN breakdown, dataset artifact audits (duplicate_map, year-overlap shortcuts,
gold-count skew), and 2-3 representative examples per category.

Outputs:
  outputs/a3/tables/error_categories.csv
  outputs/a3/error_analysis.md
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a
from src.a2.eval_utils import read_trec_run

DOMAINS = ["quant", "law", "workplace"]
PROPOSED = "Proposed-A3 Full (5-group LambdaRank)"
DENSE512 = "Frozen Dense-512 (bge-small)"

CATEGORIES = [
    "pool_miss",
    "temporal_mismatch",
    "formula_notation_failure",
    "long_document_truncation",
    "near_duplicate_ambiguity",
    "query_underspecification",
    "partial_gold",
    "lexical_semantic_gap",
]

HTML_RE = re.compile(r"<[^>]+>")
MATH_RE = re.compile(r"(\$\$?|\\frac|\\sum|\\int|\\partial|\\sigma|\\mu|[∑∫≈≤≥±×÷])")


def clean_snippet(text: str, n_chars: int = 240) -> str:
    s = " ".join(HTML_RE.sub(" ", text or "").split())
    return (s[:n_chars] + "...") if len(s) > n_chars else s


def load_duplicate_groups(dom_dir: Path) -> Tuple[Dict[str, str], Dict[str, Set[str]]]:
    """Load duplicate_map.json -> (doc_to_canonical, canonical_to_cluster)."""
    p = dom_dir / "duplicate_map.json"
    if not p.exists():
        return {}, {}
    dmap = json.loads(p.read_text(encoding="utf-8"))
    doc_to_canon: Dict[str, str] = {}
    clusters: Dict[str, Set[str]] = {}
    for dup, canon in dmap.items():
        doc_to_canon[str(dup)] = str(canon)
        clusters.setdefault(str(canon), {str(canon)}).add(str(dup))
    return doc_to_canon, clusters


def classify_query(
    dom: str,
    qid: str,
    q_text: str,
    ndcg10: float,
    ranked_top100: List[Tuple[str, float]],
    gold_set: Set[str],
    cand_df_q: pd.DataFrame,
    maxp_rank_map: Dict[str, int],
    doc_texts_map: Dict[str, str],
    doc_to_canon: Dict[str, str],
    clusters: Dict[str, Set[str]],
) -> Tuple[str, List[str], dict]:
    """Apply exact priority rules 1..8 from outputs/a3/error_taxonomy.md."""
    cand_ids = [d for d, _ in ranked_top100]
    gold_in_pool = [d for d in cand_ids if d in gold_set]
    top3_ids = cand_ids[:3]
    top3_nongold = [d for d in top3_ids if d not in gold_set]
    top10_ids = cand_ids[:10]
    gold_in_top10 = [d for d in top10_ids if d in gold_set]

    by_doc = cand_df_q.set_index("doc_id") if len(cand_df_q) else pd.DataFrame()
    flags: List[str] = []

    # Rule 1: pool_miss
    if not gold_in_pool:
        return "pool_miss", ["pool_miss"], {
            "best_gold_rank": None,
            "top3_nongold": top3_nongold,
            "gold_in_top10": 0,
            "n_gold": len(gold_set),
        }

    best_gold = gold_in_pool[0]
    best_gold_rank = cand_ids.index(best_gold) + 1
    gold_rows = by_doc.loc[gold_in_pool] if len(by_doc) else pd.DataFrame()
    nongold_top3_rows = by_doc.loc[[d for d in top3_nongold if d in by_doc.index]] if len(by_doc) and top3_nongold else pd.DataFrame()

    # Check all flags so multi-label diagnostics are preserved alongside primary priority category
    q_row = by_doc.iloc[0] if len(by_doc) else None
    has_temp = bool(q_row is not None and (float(q_row.get("tp_has_constraint", 0)) > 0 or float(q_row.get("has_year_query", 0)) > 0))
    if has_temp and len(gold_rows) and len(nongold_top3_rows):
        gold_min_dist = float(gold_rows["min_year_distance"].min())
        ng_max_dist = float(nongold_top3_rows["min_year_distance"].max())
        ng_viol = bool((nongold_top3_rows["tp_satisfies_bound"] < 0).any())
        gold_yr_overlap = float(gold_rows["year_overlap"].max())
        ng_yr_overlap = float(nongold_top3_rows["year_overlap"].min())
        if ng_viol or (ng_max_dist >= 3.0 and gold_min_dist < ng_max_dist) or (float(q_row["has_year_query"]) > 0 and ng_yr_overlap == 0 and gold_yr_overlap > 0):
            flags.append("temporal_mismatch")

    if dom == "quant" and len(gold_rows):
        gold_text_sample = " ".join(doc_texts_map.get(g, "")[:2000] for g in gold_in_pool[:2])
        has_math = bool(MATH_RE.search(q_text) or MATH_RE.search(gold_text_sample))
        if has_math and float(gold_rows["tfidf_cosine"].max()) < 0.08 and float(gold_rows["jaccard_overlap"].max()) < 0.08:
            flags.append("formula_notation_failure")

    if len(gold_rows) and (gold_rows["len_doc"].max() > 512):
        d512_best_r = int(gold_rows["dense_rank"].min())
        mp_best_r = min((maxp_rank_map.get(g, 999) for g in gold_in_pool), default=999)
        if mp_best_r <= d512_best_r - 5 or (mp_best_r <= 10 < d512_best_r):
            flags.append("long_document_truncation")

    # Rule 5: near_duplicate_ambiguity
    gold_canons = {doc_to_canon.get(g, g) for g in gold_set}
    dup_hit = False
    for ng in top3_nongold:
        if ng in doc_to_canon or doc_to_canon.get(ng, ng) in gold_canons or any(ng in clusters.get(c, set()) for c in gold_canons):
            dup_hit = True
            break
    if not dup_hit and top3_nongold and gold_in_pool:
        texts = [clean_snippet(doc_texts_map.get(best_gold, ""), 1500)] + [clean_snippet(doc_texts_map.get(d, ""), 1500) for d in top3_nongold]
        try:
            mat = TfidfVectorizer(stop_words="english").fit_transform(texts)
            sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
            if sims.size and float(sims.max()) > 0.55:
                dup_hit = True
        except ValueError:
            pass
    if dup_hit:
        flags.append("near_duplicate_ambiguity")

    # Rule 6: query_underspecification
    if q_row is not None and float(q_row["len_query"]) <= 8 and float(q_row["has_year_query"]) == 0 and float(q_row["tp_has_constraint"]) == 0:
        flags.append("query_underspecification")

    # Rule 7: partial_gold
    if len(gold_set) >= 2 and 0.0 < ndcg10 < 0.1 and len(gold_in_top10) >= 1:
        flags.append("partial_gold")

    primary = flags[0] if flags else "lexical_semantic_gap"
    if primary not in flags:
        flags.append(primary)

    return primary, flags, {
        "best_gold_doc": best_gold,
        "best_gold_rank": best_gold_rank,
        "top3_nongold": top3_nongold,
        "gold_in_top10": len(gold_in_top10),
        "n_gold": len(gold_set),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pq-path", default="outputs/a3/predictions/per_query_scores_a3.parquet")
    args = parser.parse_args()

    data_root = ROOT / "data" / "raw" / "track1_tempo"
    proc_dir = ROOT / "data" / "processed" / "a3"
    table_dir = ROOT / "outputs" / "a3" / "tables"

    df_pq = pd.read_parquet(ROOT / args.pq_path)
    df_avg = df_pq.groupby(["system", "domain", "qid"], as_index=False)["ndcg_cut_10"].mean()
    dev_feats = pd.read_parquet(proc_dir / "features_proposed_a3_full_dev.parquet")
    maxp_df = pd.read_parquet(proc_dir / "maxp_scores_dev.parquet")
    preds_df = pd.read_parquet(ROOT / "outputs" / "a3" / "predictions" / "proposed_a3_full_dev_preds.parquet")

    # Prebuild MaxP rank lookup
    maxp_ranks: Dict[Tuple[str, str], Dict[str, int]] = {}
    for (dom, qid), grp in maxp_df.groupby(["domain", "query_id"]):
        maxp_ranks[(str(dom), str(qid))] = {str(r["doc_id"]): int(r["dense_rank"]) for _, r in grp.iterrows()}

    # Build seed-averaged Proposed-A3 Full ranked lists
    prop_runs: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}
    for (dom, qid), grp in preds_df.groupby(["domain", "query_id"]):
        g_s = grp.sort_values("pred_mean", ascending=False)
        prop_runs[(str(dom), str(qid))] = [(str(r["doc_id"]), float(r["pred_mean"])) for _, r in g_s.iterrows()]

    d512_runs: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        d: read_trec_run(ROOT / "outputs" / "a3" / "runs" / f"dense512_{d}_dev.run") for d in DOMAINS
    }

    qrels_by_dom = {d: load_qrels(data_root / d, "dev") for d in DOMAINS}
    q_text_map: Dict[Tuple[str, str], str] = {}
    doc_text_map: Dict[str, Dict[str, str]] = {}
    dup_maps: Dict[str, Tuple[Dict[str, str], Dict[str, Set[str]]]] = {}

    for d in DOMAINS:
        d_dir = data_root / d
        for q in load_queries_1a(d_dir, "dev"):
            q_text_map[(d, str(q["id"]))] = q["query"]
        dids, dtxts = load_corpus(d_dir)
        doc_text_map[d] = dict(zip(dids, dtxts))
        dup_maps[d] = load_duplicate_groups(d_dir)

    error_rows = []
    example_pool: Dict[str, List[dict]] = {c: [] for c in CATEGORIES}

    for sys_label, sys_key in [("Proposed-A3 Full", PROPOSED), ("Frozen Dense-512", DENSE512)]:
        sub_scores = df_avg[(df_avg["system"] == sys_key) & (df_avg["ndcg_cut_10"] < 0.1)].copy()
        for _, r in sub_scores.sort_values(["domain", "ndcg_cut_10"]).iterrows():
            dom, qid, sc = str(r["domain"]), str(r["qid"]), float(r["ndcg_cut_10"])
            gold_set = {str(g) for g in qrels_by_dom[dom][qid]}
            ranked = prop_runs[(dom, qid)] if sys_key == PROPOSED else d512_runs[dom][qid]
            cand_q = dev_feats[(dev_feats["domain"] == dom) & (dev_feats["query_id"].astype(str) == qid)]
            doc_to_canon, clusters = dup_maps[dom]

            cat, flags, diag = classify_query(
                dom=dom,
                qid=qid,
                q_text=q_text_map[(dom, qid)],
                ndcg10=sc,
                ranked_top100=ranked,
                gold_set=gold_set,
                cand_df_q=cand_q,
                maxp_rank_map=maxp_ranks.get((dom, qid), {}),
                doc_texts_map=doc_text_map[dom],
                doc_to_canon=doc_to_canon,
                clusters=clusters,
            )

            fp_top3 = len([d for d, _ in ranked[:3] if d not in gold_set])
            fn_at10 = len(gold_set) - diag["gold_in_top10"]
            error_rows.append({
                "system": sys_label,
                "domain": dom,
                "qid": qid,
                "ndcg10": round(sc, 4),
                "category": cat,
                "secondary_flags": "|".join(flags),
                "n_gold": len(gold_set),
                "gold_in_top10": diag["gold_in_top10"],
                "best_gold_rank": diag["best_gold_rank"] if diag["best_gold_rank"] is not None else -1,
                "fp_in_top3": fp_top3,
                "fn_outside_top10": fn_at10,
            })

            if sys_key == PROPOSED and len(example_pool[cat]) < 3:
                top3_info = [
                    (did, round(score, 4), did in gold_set, clean_snippet(doc_text_map[dom].get(did, ""), 160))
                    for did, score in ranked[:3]
                ]
                g_example = diag.get("best_gold_doc") or sorted(gold_set)[0]
                example_pool[cat].append({
                    "domain": dom,
                    "qid": qid,
                    "query": clean_snippet(q_text_map[(dom, qid)], 220),
                    "ndcg10": round(sc, 4),
                    "gold_doc": g_example,
                    "gold_rank": diag["best_gold_rank"],
                    "gold_snippet": clean_snippet(doc_text_map[dom].get(g_example, ""), 180),
                    "top3": top3_info,
                    "flags": flags,
                })

    df_err = pd.DataFrame(error_rows)

    # Summary table (counts & % per domain + FP/FN breakdown)
    summary_rows = []
    for sys_label in ["Proposed-A3 Full", "Frozen Dense-512"]:
        s_df = df_err[df_err["system"] == sys_label]
        tot_n = len(s_df)
        for cat in CATEGORIES:
            c_df = s_df[s_df["category"] == cat]
            if len(c_df) == 0:
                continue
            q_cnt = int((c_df["domain"] == "quant").sum())
            l_cnt = int((c_df["domain"] == "law").sum())
            w_cnt = int((c_df["domain"] == "workplace").sum())
            summary_rows.append({
                "system": sys_label,
                "category": cat,
                "total_count": int(len(c_df)),
                "pct_of_failures": round(100.0 * len(c_df) / max(tot_n, 1), 1),
                "quant_count": q_cnt,
                "law_count": l_cnt,
                "workplace_count": w_cnt,
                "fp_top3_total": int(c_df["fp_in_top3"].sum()),
                "fn_outside_top10_total": int(c_df["fn_outside_top10"].sum()),
            })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(table_dir / "error_categories.csv", index=False)

    # Dataset artifact checks on ALL 32 dev queries
    prop_all = df_avg[df_avg["system"] == PROPOSED].copy()
    # 1. duplicate_map artifacts
    dup_gold_cnt, dup_top10_prop, dup_top10_d512 = 0, 0, 0
    for d in DOMAINS:
        d2c, _ = dup_maps[d]
        for qid, gset in qrels_by_dom[d].items():
            if any(str(g) in d2c for g in gset):
                dup_gold_cnt += 1
            if any(did in d2c for did, _ in prop_runs[(d, str(qid))][:10]):
                dup_top10_prop += 1
            if any(did in d2c for did, _ in d512_runs[d][str(qid)][:10]):
                dup_top10_d512 += 1

    # 2. Year-overlap shortcut audit
    q_yr_ov = dev_feats[dev_feats["label"] > 0].groupby(["domain", "query_id"])["year_overlap"].max().reset_index()
    q_yr_ov["query_id"] = q_yr_ov["query_id"].astype(str)
    yr_merge = prop_all.merge(q_yr_ov, left_on=["domain", "qid"], right_on=["domain", "query_id"], how="left")
    has_gold_yr = yr_merge[yr_merge["year_overlap"] > 0]["ndcg_cut_10"]
    no_gold_yr = yr_merge[(yr_merge["year_overlap"].isna()) | (yr_merge["year_overlap"] == 0)]["ndcg_cut_10"]

    # 3. Gold-count skew per domain
    gold_skew = []
    for d in DOMAINS:
        cnts = [len(v) for v in qrels_by_dom[d].values()]
        mean_sc = float(prop_all[prop_all["domain"] == d]["ndcg_cut_10"].mean())
        n_fail = int(((prop_all["domain"] == d) & (prop_all["ndcg_cut_10"] < 0.1)).sum())
        gold_skew.append((d, len(cnts), sum(cnts), float(np.mean(cnts)), max(cnts), n_fail, mean_sc))

    # Build error_analysis.md
    lines = [
        "# Error Analysis (`nDCG@10 < 0.1` Failures, Dataset Artifacts & Case Studies)",
        "",
        "Applied fixed taxonomy (`outputs/a3/error_taxonomy.md`) across all `32` dev queries.",
        "",
        "## 1. Failure Counts by Category, Domain, and FP/FN Breakdown",
        "",
        f"- **Proposed-A3 Full** failed queries (`nDCG@10 < 0.1`): **{int((df_err['system']=='Proposed-A3 Full').sum())} / 32**",
        f"- **Frozen Dense-512** failed queries (`nDCG@10 < 0.1`): **{int((df_err['system']=='Frozen Dense-512').sum())} / 32**",
        "",
        "| System | Category | Count (% Fail) | quant / law / workplace | FP in Top-3 | FN Outside Top-10 |",
        "|---|---|---:|:---:|---:|---:|",
    ]
    for _, r in df_sum.iterrows():
        lines.append(
            f"| {r['system']} | `{r['category']}` | {r['total_count']} ({r['pct_of_failures']:.1f}%) | "
            f"{r['quant_count']} / {r['law_count']} / {r['workplace_count']} | {r['fp_top3_total']} | {r['fn_outside_top10_total']} |"
        )

    lines += [
        "",
        "## 2. Dataset Artifact Audits (All 32 Dev Queries)",
        "",
        f"- **Duplicate Map Coverage**: Corpus `duplicate_map.json` contains `3,745` (quant), `7,178` (law), and `21,075` (workplace) duplicate mappings. Across 32 dev queries, **{dup_gold_cnt}/32** queries have gold documents listed as duplicate keys, and **{dup_top10_prop}/32** (`Proposed-A3`) vs **{dup_top10_d512}/32** (`Dense-512`) return mapped duplicates inside top-10.",
        f"- **Year-Overlap Shortcut Audit**: Queries whose candidate gold doc shares an exact year (`year_overlap > 0`, `n={len(has_gold_yr)}`) average **{has_gold_yr.mean():.4f}** nDCG@10 on `Proposed-A3`, vs **{no_gold_yr.mean():.4f}** when gold lacks exact year overlap (`n={len(no_gold_yr)}`).",
        "- **Gold-Count Skew Across Domains**:",
        "",
        "| Domain | Queries | Total Gold | Mean Gold/Query | Max Gold | Failed (`<0.1`) | Mean nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d, nq, tg, mg, mxg, nf, msc in gold_skew:
        lines.append(f"| {d} | {nq} | {tg} | {mg:.2f} | {mxg} | {nf}/{nq} | {msc:.4f} |")

    lines += ["", "## 3. Representative Examples per Observed Category (`Proposed-A3 Full`)", ""]
    for cat in CATEGORIES:
        exs = example_pool[cat]
        if not exs:
            continue
        lines.append(f"### Category: `{cat}` ({len(exs)} examples)")
        lines.append("")
        for ex in exs:
            rank_str = f"rank {ex['gold_rank']}" if ex["gold_rank"] else "NOT IN TOP-100 POOL"
            lines.append(f"- **[{ex['domain']} | `{ex['qid']}` | nDCG@10 = {ex['ndcg10']:.4f}]** Flags: `{', '.join(ex['flags'])}`")
            lines.append(f"  - **Query:** {ex['query']}")
            lines.append(f"  - **Gold doc** (`{ex['gold_doc']}`, {rank_str}): {ex['gold_snippet']}")
            lines.append("  - **Top-3 predictions:**")
            for idx, (did, sc, is_g, snip) in enumerate(ex["top3"], start=1):
                tag = "GOLD" if is_g else "non-gold"
                lines.append(f"    {idx}. `{did}` ({tag}, score={sc:.4f}): {snip}")
            lines.append("")

    # Per-query error table appendix
    lines += [
        "## 4. Full Per-Query Failure Listing (`Proposed-A3 Full`)",
        "",
        "| Domain | QID | nDCG@10 | Primary Category | Secondary Flags | Best Gold Rank |",
        "|---|---|---:|---|---|---:|",
    ]
    for _, r in df_err[df_err["system"] == "Proposed-A3 Full"].iterrows():
        br = str(r["best_gold_rank"]) if r["best_gold_rank"] > 0 else "MISS"
        lines.append(f"| {r['domain']} | `{r['qid']}` | {r['ndcg10']:.4f} | `{r['category']}` | `{r['secondary_flags']}` | {br} |")

    out_md = ROOT / "outputs" / "a3" / "error_analysis.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {table_dir / 'error_categories.csv'} and {out_md}")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
