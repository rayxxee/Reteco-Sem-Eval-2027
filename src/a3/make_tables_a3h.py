"""
src/a3/make_tables_a3h.py
Phase 8: every number the A3 paper uses -> paper/results_macros.tex (one \\newcommand per number) and
paper/tables/*.tex (booktabs). Reads only committed output files; nothing is typed by hand.

    python -m src.a3.make_tables_a3h
"""
from __future__ import annotations

import json
import re

import pandas as pd

from src.a3.core import ROOT

PAPER = ROOT / "paper"
TAB = PAPER / "tables"
RES = ROOT / "outputs" / "a3" / "hybrid" / "results"
DIG = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
       "8": "Eight", "9": "Nine"}
SYS = {"proposed_final": "Prop", "Dense256": "Dense", "Dense512": "DenseLong", "S5": "SFive", "S3": "SThree",
       "BM25": "BMTF", "BM25_clean": "BMClean", "TFIDF": "Tfidf", "C1": "COne", "C2": "CTwo", "C3": "CThree",
       "C4": "CFour", "E1_minilm": "EOneMini", "E1_bge": "EOneBge", "CE_MiniLM_k20_prior": "PriorCEMini",
       "CE_BGE_k20_prior": "PriorCEBge", "FT_BGE_hardneg": "PriorFTBge", "PriorTeamA3_system": "PriorSys",
       "S5_ref": "SFiveRef", "P_final": "Prop",
       "A1_no_temporal": "NoTemporal", "A2_no_dense": "NoDense", "A3_no_lexical": "NoLexical",
       "A4_pointwise": "Pointwise", "A5a_pool_bm25at50": "PoolBMFifty", "A5b_pool_dense100": "PoolDenseHundred",
       "A10a_dense_only": "DenseOnly", "A10b_dense_temporal": "DenseTemporal", "A11_neg10": "NegTen",
       "A11_neg25": "NegTwentyFive", "A11_neg100": "NegHundred", "A11_negall": "NegAll",
       "P_CEonly": "PCEOnly", "P_BGE": "PBge", "P_densepool": "PDensePool"}
MACROS: dict[str, str] = {}

# Display names used in the paper, slides and demo. The earlier A3 package is our own team's exploratory
# iteration ("A3-v0"); the output CSVs keep their internal labels.
DISPLAY = {"proposed_final": "Proposed (final)", "P_final": "Proposed (final)", "Dense256": "Dense-256",
           "S5": "S5 (A2 LambdaRank)", "S5_harness": "S5 (retrained)", "S5_ref": "S5 (retrained)",
           "S3": "S3 (A2 pointwise)", "BM25": "BM25", "TFIDF": "TF-IDF",
           "C1": "C1 (S5 re-tuned)", "C2": r"C2 (dense \texttt{init\_score})", "C3": "C3 (dense/S5 interp.)",
           "C4": "C4 (S5 + CE features)", "E1_minilm": "E1 MiniLM (zero-shot)",
           "E1_bge": "E1 BGE-reranker (zero-shot)", "Dense512": "A3-v0 Dense-512",
           "BM25_clean": "A3-v0 BM25-Clean", "CE_MiniLM_k20_prior": "A3-v0 CE-MiniLM@20",
           "CE_BGE_k20_prior": "A3-v0 CE-BGE@20", "FT_BGE_hardneg": "A3-v0 FT-BGE",
           "PriorTeamA3_system": "A3-v0 system",
           "P_CEonly": r"P: CE only ($\alpha$=0)", "P_BGE": "P: BGE-reranker", "P_densepool": "P: Dense@100 pool",
           "A1_no_temporal": "A1 no temporal", "A2_no_dense": "A2 no dense", "A3_no_lexical": "A3 no lexical",
           "A4_pointwise": "A4 pointwise", "A5a_pool_bm25at50": "A5a BM25@50 pool",
           "A5b_pool_dense100": "A5b Dense@100 pool", "A10a_dense_only": "A10a dense only",
           "A10b_dense_temporal": "A10b dense+temporal", "A11_neg10": "A11 10 neg.", "A11_neg25": "A11 25 neg.",
           "A11_neg100": "A11 100 neg.", "A11_negall": "A11 all neg.", "S1_random": "S1 random (5 seeds)",
           "S1_len_shortest": "S1 shortest-first", "S1_len_longest": "S1 longest-first"}
A3V0 = {"Dense512", "BM25_clean", "CE_MiniLM_k20_prior", "CE_BGE_k20_prior", "FT_BGE_hardneg", "PriorTeamA3_system"}


def disp(sid: str) -> str:
    return DISPLAY.get(sid, sid.replace("_", r"\_"))


def cs(s: str) -> str:
    """Any id -> a letters-only TeX control-sequence fragment."""
    s = SYS.get(s, s)
    s = "".join(DIG.get(c, c) for c in s)
    parts = re.split(r"[^A-Za-z]+", s)
    return "".join(p[:1].upper() + p[1:] for p in parts if p)


def put(name: str, value, fmt: str = ".3f"):
    if name in MACROS:
        raise ValueError(f"duplicate macro {name}")
    if isinstance(value, str):
        txt = value
    elif value is None or (isinstance(value, float) and pd.isna(value)):
        txt = "n/a"
    elif fmt == "int":
        txt = f"{int(round(value))}"
    elif fmt == "pct":
        txt = f"{100 * value:.1f}\\%"
    elif fmt == "p":
        txt = "<0.001" if value < 0.001 else f"{value:.3f}"
    elif fmt == "+":
        txt = f"{value:+.3f}"
    else:
        txt = f"{value:{fmt}}"
    MACROS[name] = minus(txt)


MINUS_RE = re.compile(r"(?<![\w$\-}])-(?=\d|\.\d)")


def minus(txt: str) -> str:
    """Typeset negative numbers with a true minus sign (formatting only; the value is unchanged)."""
    return MINUS_RE.sub(r"\\ensuremath{-}", txt) if isinstance(txt, str) else txt


def main_numbers():
    mt = pd.read_csv(RES / "main_table.csv").set_index("system")
    for s, r in mt.iterrows():
        b = cs(s)
        put(f"{b}Dev", r.ndcg10)
        if r.n_seeds > 1:
            put(f"{b}DevSD", r.ndcg10_sd)
        for d in ("quant", "law", "workplace"):
            put(f"{b}Dev{cs(d)}", r[f"ndcg10_{d}"])
        for m, mm in (("r10", "RTen"), ("mrr", "MRR"), ("r100", "RHundred"), ("map10", "MAPTen")):
            put(f"{b}{mm}", r[m])
        if not pd.isna(r.get("cv_ndcg10")):
            put(f"{b}CV", r.cv_ndcg10, ".4f")
    return mt


def significance():
    sig = pd.read_csv(RES / "significance.csv")
    for _, r in sig.iterrows():
        b = f"{cs(r.A)}Vs{cs(r.B)}"
        put(f"{b}Delta", r.delta_macro, "+")
        put(f"{b}Lo", r.ci_lo, "+")
        put(f"{b}Hi", r.ci_hi, "+")
        put(f"{b}PHolm", r.p_holm, "p")
        put(f"{b}W", r.W, "int")
        put(f"{b}T", r["T"], "int")
        put(f"{b}L", r.L, "int")
        put(f"{b}BothZero", r.ties_both_zero, "int")
        put(f"{b}Dz", r.d_z, ".2f")
        put(f"{b}MDE", r.mde80, ".3f")
    fam = sig.groupby("family").size()
    put("NPrimary", fam["primary"], "int")
    put("NSecondary", fam["secondary"], "int")
    put("NSecondarySig", int(sig[(sig.family == "secondary") & sig.significant_holm_05].shape[0]), "int")
    return sig


def selection():
    sel = json.loads((ROOT / "outputs/a3/selection/selection.json").read_text(encoding="utf-8"))
    put("PropAlpha", sel["chosen_config"]["alpha"], ".1f")
    put("PropOneMinusAlpha", 1 - sel["chosen_config"]["alpha"], ".1f")
    put("SelectionCommit", "b7e9f0c")
    put("ProtocolCommit", "494e26d")
    for st in sel["steps"]:
        b = f"Sel{cs(st['leader'])}Vs{cs(st['simpler'])}"
        put(f"{b}Delta", st["delta_macro"], "+")
        put(f"{b}Lo", st["ci_lo"], "+")
        put(f"{b}Hi", st["ci_hi"], "+")
    v = sel["vs_dense"]["C5"]
    put("SelCFiveVsDenseDelta", v["delta_macro"], "+")
    put("SelCFiveVsDenseLo", v["ci_lo"], "+")
    put("SelCFiveVsDenseHi", v["ci_hi"], "+")
    put("DenseCVSE", sel["dense256_cv"]["se"], ".4f")
    ad = json.loads((ROOT / "outputs/a3/selection/addendum_c1_gridbest.json").read_text(encoding="utf-8"))
    put("AddCOneGridBestCV", ad["c1_gridbest_cv_seedavg"], ".4f")
    put("AddCFiveVsCOneGridBestDelta", ad["c5_vs_c1_gridbest"]["delta_macro"], "+")
    put("AddCFiveVsCOneGridBestLo", ad["c5_vs_c1_gridbest"]["ci_lo"], "+")
    put("AddCFiveVsCOneGridBestHi", ad["c5_vs_c1_gridbest"]["ci_hi"], "+")
    st = pd.read_csv(ROOT / "outputs/a3/selection/selection_table.csv")
    nested = pd.read_csv(ROOT / "outputs/a3/selection/nested_cv.csv").set_index("candidate")
    rows = []
    for _, r in st.iterrows():
        c = r.candidate
        put(f"Cand{cs(c)}CVSeedAvg", r.cv_seedavg, ".4f")
        # fold-averaged CV minus fold-averaged dense CV (Table 7 last column); differs from the paired-bootstrap
        # point estimate SelCFiveVsDenseDelta (domain-macro mean of pooled out-of-fold per-query differences)
        put(f"Cand{cs(c)}MinusDense", r.minus_dense, "+.4f")
        if c in nested.index:
            put(f"Cand{cs(c)}Nested", nested.loc[c, "nested_cv"], ".4f")
            put(f"Cand{cs(c)}NestedSE", nested.loc[c, "nested_se"], ".4f")
            put(f"Cand{cs(c)}NonNestedSFortyTwo", nested.loc[c, "non_nested_seed42"], ".4f")
        rows.append((r["name"], r.cv_seedavg, r.sd_over_seeds if r.n_seeds > 1 else None,
                     nested.loc[c, "nested_cv"] if c in nested.index else None, r.minus_dense))
    return rows


def grid():
    g = pd.read_csv(ROOT / "outputs/a3/cv/a2_grid_old_vs_corrected.csv")
    put("GridN", len(g), "int")
    put("GridOldBeatDense", int((g.old_minus_dense_old > 0).sum()), "int")
    put("GridCorrBeatDense", int((g.corrected_minus_dense > 0).sum()), "int")
    put("DenseCVOld", float((g.old_recomputed - g.old_minus_dense_old).median()), ".4f")


def ablations():
    t = pd.read_csv(RES / "ablation_table.csv")
    for _, r in t.iterrows():
        b = f"Abl{cs(r.ablation)}"
        put(f"{b}Delta", r.delta_dev_macro, "+")
        put(f"{b}Lo", r.ci_lo, "+")
        put(f"{b}Hi", r.ci_hi, "+")
        put(f"{b}CV", r.delta_cv, "+")
        put(f"{b}Doms", r.domains_same_sign)
        put(f"{b}Seeds", r.seeds_same_sign)
    a12 = pd.read_csv(ROOT / "outputs/a3/ablations/a12_grid.csv")
    col = [c for c in a12.columns if "cv" in c.lower() or "ndcg" in c.lower()][0]
    put("AtwelveMin", a12[col].min(), ".3f")
    put("AtwelveMax", a12[col].max(), ".3f")
    a8d = pd.read_csv(ROOT / "outputs/a3/ablations/a8_dev.csv").groupby(["system", "frac"]).ndcg10.mean()
    a8c = pd.read_csv(ROOT / "outputs/a3/ablations/a8_cv.csv").groupby(["system", "frac"]).cv_ndcg10.mean()
    for s in ("S5", "C4"):
        for f, nm in ((0.25, "Quarter"), (1.0, "Full")):
            put(f"AEight{cs(s)}{nm}Dev", a8d[(s, f)])
            put(f"AEight{cs(s)}{nm}CV", a8c[(s, f)])
    a13 = pd.read_csv(RES / "a13_year_subset.csv")
    y = a13[a13.has_year]
    for src in ("dev", "cv"):
        g = y[y.source == src].set_index("system")
        put(f"AThirteen{cs(src)}N", g.n_queries.iloc[0], "int")
        put(f"AThirteen{cs(src)}SFive", g.loc["S5_ref", "mean_ndcg10"])
        put(f"AThirteen{cs(src)}NoTemporal", g.loc["A1_no_temporal", "mean_ndcg10"])
    return t


def recall_coverage():
    r = pd.read_csv(ROOT / "outputs/a3/ablations/pool_recall.csv")
    for _, x in r.iterrows():
        put(f"Recall{cs(x.split)}{cs(x.pool)}{cs(x.domain)}", x.recall)
    cov = pd.read_csv(RES / "coverage.csv")
    d = cov[cov.split == "dev"].set_index("feature")
    put("YearOverlapDevPct", d.loc["year_overlap", "frac_nonzero_pairs"], "pct")
    put("YearQueriesDevPct", float(d.loc["has_year_query", "frac_queries_any_nonzero"]) if "has_year_query" in d.index else None, "pct")
    imp = pd.read_csv(RES / "feature_importance.csv")
    put("LenDocShapRankSFive", int(imp[(imp.model == "S5") & (imp.feature == "len_doc")].rank_shap.iloc[0]), "int")


def robustness():
    rb = pd.read_csv(RES / "robustness_summary.csv")
    for _, r in rb.iterrows():
        a, b = r.comparison.split(" vs ")
        put(f"Rob{cs(a)}Vs{cs(b)}{cs(r.source)}", f"{int(r.positive)}/{int(r.n)}")
        put(f"Rob{cs(a)}Vs{cs(b)}{cs(r.source)}Neg", f"{int(r.negative)}/{int(r.n)}")


def errors():
    c = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/error_counts.csv")
    c = c[c.domain == "all"].set_index("system")
    for s in c.index:
        b = cs("proposed_final" if s.startswith("Proposed") else s)
        put(f"Fails{b}", c.loc[s, "fails"], "int")
        for k in ("E-RECALL", "E-RANK", "E-RANK-demoted", "E-VOCAB", "E-TRUNC", "E-TEMPORAL"):
            put(f"Err{b}{cs(k[2:])}", c.loc[s, k], "int")
    m = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/manual_labels.csv")
    fp = m[m.item.str.startswith("FP")]
    put("ManualFPN", len(fp), "int")
    for k in ("relevant", "partially", "not"):
        put(f"ManualFP{cs(k)}", int((fp.final_label == k).sum()), "int")  # final = after the verification pass
    put("ManualAnnotQueries", int(fp[fp.final_label == "relevant"].query_id.nunique()), "int")
    put("ManualMultihop", int((m[m.item == "MULTIHOP"].final_label == "yes").sum()), "int")
    put("ManualQueries", m.query_id.nunique(), "int")
    put("ManualLabelsChanged", int((m.changed == "y").sum()), "int")
    put("ManualLabelsTotal", len(m), "int")
    ms = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/manual_summary.csv").set_index("statistic")["final"]
    put("ManualSameThreadFP", int(ms["same_thread_fp"]), "int")
    for k in ("relevant", "partially", "not"):
        put(f"ManualSameThread{cs(k)}", int(ms[f"same_thread_{k}"]), "int")
    t = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/thread_docs.csv")
    for sp in ("dev", "train"):
        g = t[t.split == sp]
        put(f"Thread{cs(sp)}Docs", f"{int(g.n_thread_docs.sum()):,}".replace(",", "{,}"))
        put(f"Thread{cs(sp)}Queries", int((g.n_thread_docs > 0).sum()), "int")
        put(f"Thread{cs(sp)}Gold", int(g.n_thread_docs_gold.sum()), "int")
    sens = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/thread_sensitivity.csv")
    for _, x in sens.iterrows():
        tag = "Reported" if x.variant == "as reported" else "NoThread"
        put(f"ThreadSens{cs(x.system.replace(' (final)', '_final').replace('Proposed_final', 'proposed_final'))}{tag}", x.ndcg10)
    dv = t[t.split == "dev"]
    put("ThreadTopTenDense", dv["Dense256_thread_docs_in_top10"].sum(), "int")
    put("ThreadTopTenProp", dv["Proposed (final)_thread_docs_in_top10"].sum(), "int")
    put("TaxonomyCommit", "e042a7f")   # error taxonomy committed before any example was inspected
    # per-domain failure counts
    cd = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/error_counts.csv")
    for _, x in cd[cd.domain != "all"].iterrows():
        b = cs("proposed_final" if x.system.startswith("Proposed") else x.system)
        put(f"Fails{b}{cs(x.domain)}", x.fails, "int")
        put(f"Recall{b}Fails{cs(x.domain)}", x["E-RECALL"], "int")
    # regressions (S5 < Dense: per-query TreeSHAP; Proposed < Dense: exact two-term decomposition)
    rg = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/regressions.csv")
    s5 = rg[rg.type == "S5<Dense"]
    top3 = s5.top_features_pushing_gold_down.fillna("").str.split("; ").apply(lambda L: [f.split(" (")[0] for f in L])
    put("RegSFiveN", len(s5), "int")
    put("RegSFiveDenseTopThree", int(top3.apply(lambda L: any(f in ("dense_rank", "dense_score_norm", "dense_score")
                                                                for f in L)).sum()), "int")
    put("RegSFiveLenDocTopThree", int(top3.apply(lambda L: "len_doc" in L).sum()), "int")
    put("RegSFiveLenDocTopOne", int(top3.apply(lambda L: bool(L) and L[0] == "len_doc").sum()), "int")
    pr = rg[rg.type == "Proposed<Dense"].set_index("query_id")
    put("RegPropN", len(pr), "int")
    r = pr.loc["106440_824"]
    put("RegPropCETerm", r.ce_term_gold_minus_fp, "+")
    put("RegPropDenseTerm", r.dense_term_gold_minus_fp, "+")
    put("RegPropGoldRankDense", r.gold_rank_dense, "int")
    put("RegPropGoldRankProp", r.gold_rank_p, "int")
    imp = pd.read_csv(RES / "feature_importance.csv")
    top = imp[imp.model == "S5"].sort_values("rank_shap")
    put("ShapTopSFive", top.feature.iloc[0].replace("_", "\\_"))
    put("ShapSecondSFive", top.feature.iloc[1].replace("_", "\\_"))
    # error categories x domain x system table
    rows, prev = [], None
    for _, x in cd.sort_values(["system", "domain"], key=lambda s: s.map(
            {"Dense256": 0, "S5": 1, "Proposed (final)": 2, "quant": 0, "law": 1, "workplace": 2, "all": 3})
            if s.name in ("system", "domain") else s).iterrows():
        if prev is not None and x.system != prev:
            rows.append("MIDRULE")
        prev = x.system
        nm = {"Dense256": "Dense-256", "S5": "S5", "Proposed (final)": "Proposed (final)"}[x.system]
        rows.append([nm, "\\textbf{all}" if x.domain == "all" else x.domain, f"{int(x.fails)}/{int(x.n_queries)}"]
                    + [str(int(x[k])) for k in ("E-RECALL", "E-RANK", "E-RANK-demoted", "E-VOCAB", "E-TRUNC",
                                                "E-NOTATION", "E-TEMPORAL", "E-DUP")])
    tex_table("errors.tex", ["System", "Domain", "Fails", "RECALL", "RANK", "demoted", "VOCAB", "TRUNC", "NOTATION",
                             "TEMPORAL", "DUP"], rows, "llccccccccc",
              "Automatic error categories (E-$\\ast$) over failing dev queries (nDCG@10 = 0), by system and domain. "
              "RECALL and RANK partition the failures; the other labels can co-occur. S5: a label counts if it "
              "holds in $\\geq$3 of 5 seeds. Taxonomy fixed before inspection (commit \\TaxonomyCommit{}).",
              "tab:errors", wide=True, size="\\footnotesize", sep=3)


def efficiency_external():
    e = pd.read_csv(RES / "efficiency.csv").set_index("system")
    put("LatSFive", e.loc["S5", "latency_ms_per_query"], ".1f")
    put("LatCFour", e.loc["C4", "latency_ms_per_query"], ".1f")
    put("LatInterp", e.loc["Proposed (final)", "latency_ms_per_query"], ".1f")
    put("LatCEMiniUnion", e.loc["cross-encoder minilm", "latency_ms_per_query"] / 1000, ".2f")
    put("LatCEMiniDense", e.loc["cross-encoder minilm", "latency_ms_per_query_dense100"] / 1000, ".2f")
    put("LatCEBgeUnion", e.loc["cross-encoder bge", "latency_ms_per_query"] / 1000, ".2f")
    put("TrainSFive", e.loc["S5", "train_s_full"], ".2f")
    put("ParamsCEMini", e.loc["cross-encoder minilm", "trainable_params"] / 1e6, ".1f")
    put("ParamsCEBge", e.loc["cross-encoder bge", "trainable_params"] / 1e6, ".0f")
    put("PoolPairsPerQuery", e.pool_pairs_per_query.iloc[0], ".0f")
    x = pd.read_csv(RES / "external_comparison.csv")
    o = x[(x.system == "Official BM25") & (x.split == "dev")].iloc[0]
    put("OfficialBMDevMacro", o.macro3, ".4f")
    for _, r in x[x.source.str.startswith("TEMPO (")].iterrows():
        put(f"Tempo{cs(r.system)}Macro", r.macro3)
    return x


LEGACY_LAYOUT_SUPERSEDED = True


def tex_table(path, header, rows, colspec, caption, label, note=None, wide=False, size="\\small", sep=None,
              place="t"):
    """Write a booktabs float (paper) and a bare tabular (slides). label=None writes an unlabelled float.
    sep sets \\tabcolsep (pt) locally; negative numbers in cells get a true minus sign."""
    if LEGACY_LAYOUT_SUPERSEDED:   # every table is now written by src/a3/tables_a3h.py (siunitx house style)
        return
    env = "table*" if wide else "table"
    rows = [r if r == "MIDRULE" else [minus(c) for c in r] for r in rows]
    lines = [" & ".join(header) + " \\\\", "\\midrule"]
    lines += [("\\midrule" if r == "MIDRULE" else " & ".join(r) + " \\\\") for r in rows]
    out = ["% generated by src/a3/make_tables_a3h.py -- do not edit", f"\\begin{{{env}}}[{place}]", "\\centering",
           size]
    if sep is not None:
        out.append(f"\\setlength{{\\tabcolsep}}{{{sep}pt}}")
    out += [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"] + lines + ["\\bottomrule", "\\end{tabular}"]
    if note:
        out.append(f"\\par\\smallskip\\footnotesize {note}")
    out.append(f"\\caption{{{caption}}}")
    if label:
        out.append(f"\\label{{{label}}}")
    out.append(f"\\end{{{env}}}")
    (TAB / path).write_text("\n".join(out) + "\n", encoding="utf-8")
    # bare tabular (no float) for the Beamer slides
    body = [out[0], f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"] + lines + ["\\bottomrule", "\\end{tabular}"]
    (TAB / path.replace(".tex", "_body.tex")).write_text("\n".join(body) + "\n", encoding="utf-8")


def f4(v, sd=None):
    """Tables use 4 decimals (text uses 3, via the macros)."""
    if v is None or pd.isna(v):
        return "--"
    return f"{v:.4f}" + (f"$\\pm${sd:.4f}" if sd is not None and not pd.isna(sd) else "")


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def sig_rows(sig):
    rows = []
    for _, r in sig.iterrows():
        rows.append([f"{disp(r.A)} vs {disp(r.B)}", f"{r.delta_macro:+.4f}", f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]",
                     pfmt(r.p_holm), f"{int(r.W)}/{int(r['T'])}/{int(r.L)}", str(int(r.ties_both_zero)),
                     f"{r.d_z:.2f}", f"{r.mde80:.3f}"])
    return rows


SIG_HEAD = ["Comparison", "$\\Delta$ macro", "95\\% CI", "$p_\\text{Holm}$", "W/T/L", "0/0", "$d_z$", "MDE$_{80}$"]


def write_tables(mt, sig, sel_rows, abl):
    TAB.mkdir(parents=True, exist_ok=True)
    dag = " \\textsuperscript{\\dag}"
    groups = [["proposed_final"], ["C4", "C2", "C3", "C1", "E1_minilm", "E1_bge"],
              ["Dense256", "S5", "S3", "TFIDF", "BM25"],
              ["PriorTeamA3_system", "FT_BGE_hardneg", "CE_MiniLM_k20_prior", "CE_BGE_k20_prior", "Dense512", "BM25_clean"]]
    rows = []
    for gi, g in enumerate(groups):
        if gi:
            rows.append("MIDRULE")
        for s in g:
            r = mt.loc[s]
            name = disp(s) + (dag if s in A3V0 else "")
            rows.append([("\\textbf{" + name + "}") if s == "proposed_final" else name,
                         f4(r.ndcg10, r.ndcg10_sd if r.n_seeds > 1 else None), f4(r.ndcg10_quant), f4(r.ndcg10_law),
                         f4(r.ndcg10_workplace), f4(r.r10), f4(r.map10), f4(r.mrr), f4(r.r100), f4(r.get("cv_ndcg10"))])
    tex_table("main_results.tex", ["System", "nDCG@10", "quant", "law", "workplace", "R@10", "MAP@10", "MRR", "R@100",
                                   "CV"], rows, "lccccccccc",
              "Main results. nDCG@10 is the official domain-macro metric; quant/law/workplace are per-domain nDCG@10; "
              "R@10, MAP@10, MRR and R@100 are domain-macro. Dev split (32 queries) evaluated once; official test "
              "results are not yet available (the test set is released with the evaluation phase, 10--31 January "
              "2027). Seeded systems: mean $\\pm$ sample SD over seeds 42--46; others are deterministic. "
              "CV = corrected train-CV (73 queries, 5 frozen folds). Groups: selected system; non-selected "
              "candidates and zero-shot cross-encoders; references; \\dag{} A3-v0 systems (re-scored; selection "
              "possibly informed by dev results; \\cref{app:a3v0}).", "tab:main", wide=True, sep=3.3)

    tex_table("significance_primary.tex", SIG_HEAD, sig_rows(sig[sig.family == "primary"]), "lccccccc",
              "Primary family (pre-registered at commit \\ProtocolCommit{}, Holm-corrected): paired two-sided "
              "sign-flip permutation test (10k) on the domain-macro $\\Delta$ nDCG@10, domain-stratified bootstrap "
              "95\\% CI (10k). W/T/L over the 32 dev queries; 0/0 = ties where both systems score 0; MDE$_{80}$ = "
              "minimum detectable effect at 80\\% power. Dev split; official test results are not yet available.",
              "tab:primary", wide=True, sep=5)
    tex_table("significance_secondary.tex", SIG_HEAD, sig_rows(sig[sig.family == "secondary"]), "lccccccc",
              "Secondary family (Holm-corrected separately; same tests as \\cref{tab:primary}). Includes the "
              "non-selected candidates, zero-shot cross-encoders, A3-v0 systems and all ablations.",
              "tab:secondary", wide=True, size="\\footnotesize", sep=3.5)

    rows = [[n.replace("&", "\\&").replace("_", "\\_"), f"{cv:.4f}", "--" if sd is None or pd.isna(sd) else f"{sd:.4f}",
             "--" if nn is None or pd.isna(nn) else f"{nn:.4f}", f"{md:+.4f}"] for n, cv, sd, nn, md in sel_rows]
    tex_table("selection.tex", ["Candidate", "CV", "SD", "Nested", "$-$Dense"], rows,
              "lcccc",
              "Selection on corrected train-CV only (no dev). CV = seed-averaged corrected CV; Nested = "
              "selection-adjusted estimate (configuration chosen inside each outer training fold; seed 42; reduced "
              "grids for C2/C4); SD = sample SD over seeds 42--46; $-$Dense = CV minus Dense-256 (\\DenseCV{}).",
              "tab:selection", wide=True)

    rows, full = [], []
    for _, r in abl.iterrows():
        verdict = r.verdict.split(" (")[0]
        short = {"consistent contributor": "consistent", "weak / suggestive": "weak",
                 "negative contributor": "negative"}.get(verdict)
        if short is None:   # "inconclusive / inactive": inactive iff a coverage explanation is recorded
            short = "inactive" if "(" in r.verdict else "inconclusive"
        p = pfmt(sig.set_index(["A", "B"]).p_holm.get((r.ablation, "P_final" if r.ablation.startswith("P_")
                                                       else "S5_ref"), float("nan")))
        num = [f"{r.delta_dev_macro:+.4f}", f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]", p, f"{r.delta_cv:+.4f}"]
        comp = r.component_tested.replace("α", "$\\alpha$").replace("≈", "$\\approx$")
        rows.append([disp(r.ablation)] + num + [short])
        full.append([disp(r.ablation), comp, r.hypothesis.replace("≈", "$\\approx$").replace("_", "\\_")]
                    + num + [r.domains_same_sign, r.seeds_same_sign, short])
    tex_table("ablations.tex", ["Ablation", "$\\Delta$ dev", "95\\% CI", "$p_\\text{Holm}$",
                                "$\\Delta$ CV", "Verdict"], rows, "lccccl",
              "Ablations: variant $-$ reference on dev (32 queries) and corrected train-CV. A* variants are "
              "measured against S5 retrained in the A3 harness (mean over seeds 42--46); P: variants against "
              "Proposed (final) (deterministic). $p_\\text{Holm}$ within the secondary family. Verdicts (\\cref{sec:ablation}): "
              "consistent contributor, weak / suggestive, inactive or inconclusive (no effect, with or without a "
              "coverage explanation). Full version with hypotheses and sign counts: \\cref{app:figures}.", "tab:ablations", wide=True, size="\\small", sep=5)
    tex_table("ablations_full.tex", ["Ablation", "Component tested", "Hypothesis (restated)", "$\\Delta$ dev",
                                     "95\\% CI", "$p_\\text{Holm}$", "$\\Delta$ CV", "dom.", "seeds", "Verdict"], full,
              ">{\\raggedright\\arraybackslash}p{1.7cm}>{\\raggedright\\arraybackslash}p{2.2cm}"
              ">{\\raggedright\\arraybackslash}p{2.9cm}cccccccl",
              "Ablations, full version of \\cref{tab:ablations}, with the hypothesis restated for each ablation. "
              "dom./seeds = number of domains/seeds with the same sign as the macro $\\Delta$.", None, wide=True,
              size="\\scriptsize", sep=2)


def extra_tables(mt):
    """Dataset, comparison, efficiency, subgroup, variance, nested-CV and per-domain tables (+ their macros)."""
    ds = pd.read_csv(ROOT / "outputs/a3/phase0/dataset_stats.csv").set_index("domain")
    rows = []
    for d in ("quant", "law", "workplace"):
        x = ds.loc[d]
        rows.append([d, f"{int(x.corpus_docs):,}".replace(",", "{,}"), str(int(x.train_queries)), str(int(x.dev_queries)),
                     f"{x.all_gold_per_query_median:g} [{int(x.all_gold_per_query_min)}--{int(x.all_gold_per_query_max)}]",
                     f"{x.doc_len_median_alnum:.0f} / {x.doc_len_mean_alnum:.0f} / {int(x.doc_len_max_alnum):,}".replace(",", "{,}"),
                     f"{x.all_query_len_median_alnum:g}",
                     f"{int(x.all_queries_with_year)}/{int(x.all_queries)}",
                     f"{int(x.dev_gold_gt256_subwords)}/{int(x.dev_gold_docs)}"])
        put(f"Data{cs(d)}Docs", f"{int(x.corpus_docs):,}".replace(",", "{,}"))
        put(f"Data{cs(d)}GoldMedian", f"{x.all_gold_per_query_median:g}")
        put(f"Data{cs(d)}GoldMax", x.all_gold_per_query_max, "int")
        put(f"Data{cs(d)}DocMedian", x.doc_len_median_alnum, ".0f")
        put(f"Data{cs(d)}DocMean", x.doc_len_mean_alnum, ".0f")
        put(f"Data{cs(d)}DevGoldLong", x.dev_gold_gt256_subwords, "int")
        put(f"Data{cs(d)}DevGold", x.dev_gold_docs, "int")
    put("DataDocsTotal", f"{int(ds.corpus_docs.sum()):,}".replace(",", "{,}"))
    put("DataDocMaxK", ds.doc_len_max_alnum.max() / 1000, ".0f")
    put("DataYearQueriesAll", int(ds.all_queries_with_year.sum()), "int")
    put("DataYearRangeAll", int(ds.all_queries_with_year_range.sum()), "int")
    put("DataQueriesAll", int(ds.all_queries.sum()), "int")
    put("DataDevGoldLongTotal", int(ds.dev_gold_gt256_subwords.sum()), "int")
    put("DataDevGoldTotal", int(ds.dev_gold_docs.sum()), "int")
    tex_table("dataset.tex", ["Domain", "Docs", "Train q", "Dev q", "Gold/q", "Doc length",
                              "Query len.", "Year q", "Dev gold $>$256"], rows, "lrrrcccrr",
              "Dataset statistics (RETECO v1.1, Hugging Face revision \\EnvDataRevision{}), recomputed with one "
              "tokenizer (lower-cased \\texttt{[A-Za-z0-9]+}). Gold/q = gold documents per query, median [range]; Doc length = median/mean/max document length; Query len. = median query length; gold per query and query length over train+dev; "
              "Year q = queries with an explicit year (train+dev); Dev gold $>$256 = dev gold documents longer than "
              "256 BGE subwords.", "tab:data", wide=True, sep=4)

    x = pd.read_csv(RES / "external_comparison.csv")
    rows = [["Proposed (final) (ours)", "dev (32 q)", f4(mt.loc["proposed_final", "ndcg10_quant"]),
             f4(mt.loc["proposed_final", "ndcg10_law"]), f4(mt.loc["proposed_final", "ndcg10_workplace"]),
             f4(mt.loc["proposed_final", "ndcg10"]), "--"]]
    for s in ("PriorTeamA3_system", "FT_BGE_hardneg", "Dense512"):
        rows.append([disp(s), "dev (32 q)", f4(mt.loc[s, "ndcg10_quant"]), f4(mt.loc[s, "ndcg10_law"]),
                     f4(mt.loc[s, "ndcg10_workplace"]), f4(mt.loc[s, "ndcg10"]), "direct (selection caveat)"])
    rows.append("MIDRULE")
    o = x[(x.system == "Official BM25") & (x.split == "dev")].iloc[0]
    rows.append(["Official BM25 (starter kit)", "dev", f4(o.quant), f4(o.law), f4(o.workplace), f4(o.macro3), "direct"])
    tempo = x[x.source.str.startswith("TEMPO (")].sort_values("macro3")
    for _, r in tempo.iterrows():
        rows.append([f"TEMPO: {r.system}", "all q, v1.0", f"{r.quant:.3f}", f"{r.law:.3f}", f"{r.workplace:.3f}",
                     f"{r.macro3:.4f}", "approximate"])
    rows.append(["BRIGHT, ReasonIR, TimeQA, RECOR", "--", "--", "--", "--", "--", "non-comparable"])
    tex_table("external.tex", ["System", "Split", "quant", "law", "workplace", "Macro", "Comparability"], rows,
              "llcccccl",
              "Comparison with relevant work (nDCG@10). \\emph{Direct}: same data version, domains, split, qrels and "
              "metric. \\emph{Approximate}: TEMPO Table~3 \\citep{tempo} reports all queries of each domain on the "
              "corpus before the v1.1 deduplication; its macro over our three domains is computed here. "
              "\\emph{Non-comparable}: different domains, tasks or corpora. A3-v0 systems are direct on the split, "
              "but their selection was possibly informed by dev results. TEMPO values are 3-decimal as published.",
              "tab:external", wide=True, sep=4)

    e = pd.read_csv(RES / "efficiency.csv").set_index("system")
    def ms(v):
        return "--" if pd.isna(v) else (f"{v / 1000:.2f}\\,s" if v >= 1000 else f"{v:.1f}\\,ms")
    def params(v):
        return "--" if pd.isna(v) else (f"{v / 1e6:.1f}M" if v >= 1e6 else f"{int(v):,}".replace(",", "{,}"))
    names = {"S5": ("S5 (LambdaRank)", "feature gain + SHAP"), "C4": ("C4 (LambdaRank + CE)", "feature gain + SHAP"),
             "Proposed (final)": ("Proposed (final): interpolation", "exact 2-term decomposition"),
             "cross-encoder minilm": ("MiniLM cross-encoder scoring", "black box"),
             "cross-encoder bge": ("BGE-reranker scoring", "black box"),
             "Dense-256 (bge-small)": ("Dense-256 encoding", "black box")}
    rows = []
    for s, (nm, interp) in names.items():
        r = e.loc[s]
        lat = ms(r.latency_ms_per_query)
        if s.startswith("Dense"):
            lat = "not measured"
        hw = "--" if pd.isna(r.hardware) else str(r.hardware).replace("Colab Tesla T4", "T4 GPU")
        rows.append([nm, hw, lat,
                     "--" if pd.isna(r.train_s_full) or r.train_s_full == 0 else f"{r.train_s_full:.2f}\\,s",
                     params(r.trainable_params), interp])
    tex_table("efficiency.tex", ["Stage", "Hardware", "Latency / query", "Training", "Parameters", "Interpretability"],
              rows, "llcccl",
              "Efficiency and interpretability (union pool, about \\PoolPairsPerQuery{} documents per query; median "
              "of $\\geq$5 repeats). Rerank latencies exclude first-stage retrieval. LightGBM parameters = number of "
              "leaf values; the cross-encoders are frozen pretrained models (zero-shot). Peak process RAM for "
              "reranking: \\PeakRAM{}\\,MB. Dense-256 encoding latency was not measured: it needs \\texttt{torch}, "
              "which is not installed in the CPU environment (cached embeddings were used).", "tab:efficiency",
              wide=True)
    put("PeakRAM", e.peak_ram_mb_process.max(), ".0f")

    sg = pd.read_csv(RES / "subgroups.csv")
    lab = {("domain", "quant"): "quant", ("domain", "law"): "law",
           ("domain", "workplace"): "workplace", ("has_year", "True"): "has a year",
           ("has_year", "False"): "no year", ("n_gold_bin", "1"): "1 gold", ("n_gold_bin", "2"): "2 gold",
           ("n_gold_bin", ">=3"): "$\\geq$3 gold", ("qlen_tercile", "short"): "short query",
           ("qlen_tercile", "medium"): "medium query", ("qlen_tercile", "long"): "long query",
           ("gold_gt256", "True"): "gold $>$256", ("gold_gt256", "False"): "gold $\\leq$256"}
    rows, prev = [], None
    for _, r in sg.iterrows():
        if prev is not None and r.subgroup != prev:
            rows.append("MIDRULE")
        prev = r.subgroup
        n = int(r.n)
        rows.append([lab.get((r.subgroup, str(r.value)), f"{r.subgroup}={r.value}") + ("" if n >= 10 else "$^\\ast$"),
                     str(n), f4(r.ndcg10_Dense256), f4(r.ndcg10_S5), f4(r.ndcg10_proposed_final),
                     f"{r.delta_P_minus_Dense:+.4f}", f"{r.delta_S5_minus_Dense:+.4f}"])
        put(f"Sub{cs(r.subgroup)}{cs(str(r.value).replace('>=', 'ge'))}N", n, "int")
        put(f"Sub{cs(r.subgroup)}{cs(str(r.value).replace('>=', 'ge'))}PropDelta", r.delta_P_minus_Dense, "+")
        put(f"Sub{cs(r.subgroup)}{cs(str(r.value).replace('>=', 'ge'))}SFiveDelta", r.delta_S5_minus_Dense, "+")
    tex_table("subgroups.tex", ["Subgroup", "$n$", "D", "S5", "P", "P$-$D", "S5$-$D"], rows,
              "lcccccc",
              "Dev subgroups (per-query mean nDCG@10, not domain-macro). D = Dense-256, P = Proposed (final), "
              "S5 = mean over seeds 42--46. Groups: domain; query has an explicit year; number of gold documents; "
              "query length tercile; whether a gold document is longer than 256 subwords. $^\\ast$ cells with "
              "$n<10$ are descriptive only.", "tab:subgroups",
              size="\\scriptsize", sep=3)

    v = pd.read_csv(RES / "variance.csv").set_index("system")
    rows = []
    for s in ("proposed_final", "Dense256", "S5", "C1", "C2", "C3", "C4", "PriorTeamA3_system", "FT_BGE_hardneg"):
        r = v.loc[s]
        rows.append([disp(s), str(int(r.n_seeds)), f4(r.seed_sd), f4(r.query_bootstrap_sd),
                     "--" if pd.isna(r.seed_sd) else f"{r.query_bootstrap_sd / r.seed_sd:.1f}"])
    for s, nm in (("S5", "SFive"), ("C4", "CFour"), ("proposed_final", "Prop"), ("Dense256", "Dense")):
        put(f"Var{nm}SeedSD", v.loc[s, "seed_sd"], ".3f")
        put(f"Var{nm}BootSD", v.loc[s, "query_bootstrap_sd"], ".3f")
    put("VarRatioMin", (v.query_bootstrap_sd / v.seed_sd).min(), ".1f")
    put("VarRatioMax", (v.query_bootstrap_sd / v.seed_sd).max(), ".1f")
    tex_table("variance.tex", ["System", "Seeds", "Seed SD", "Boot.\\ SD", "Ratio"], rows, "lcccc",
              "Variance decomposition of dev macro nDCG@10: sample SD over seeds vs SD of the domain-stratified "
              "query bootstrap (Boot.\\ SD, 10k); Ratio = Boot.\\ SD / Seed SD. Query sampling dominates for every "
              "seeded system.", "tab:variance", size="\\footnotesize", sep=2)

    nested = pd.read_csv(ROOT / "outputs/a3/selection/nested_cv.csv")
    rows = [[r.candidate, f"{r.non_nested_seedavg:.4f}", f"{r.non_nested_seed42:.4f}", f"{r.nested_cv:.4f}",
             f"{r.nested_se:.4f}", f"{r.nested_cv - r.non_nested_seedavg:+.4f}", str(int(r.grid_size))]
            for _, r in nested.sort_values("nested_cv", ascending=False).iterrows()]
    rows.append(["Dense-256", f"{float(MACROS['DenseCV']):.4f}", f"{float(MACROS['DenseCV']):.4f}",
                 f"{float(MACROS['DenseCV']):.4f}", MACROS["DenseCVSE"], "+0.0000", "0"])
    tex_table("nested.tex", ["Cand.", "CV avg.", "CV s42", "Nested", "SE", "Cost", "Grid"], rows, "lcccccc",
              "Nested CV: the configuration of each candidate is chosen inside each outer training fold (seed 42), "
              "so the estimate includes the cost of selection. CV avg./CV s42 = non-nested corrected CV averaged "
              "over seeds 42--46 / at seed 42; SE over the 5 outer folds; Cost = Nested $-$ CV avg.; Grid = number "
              "of configurations searched.", "tab:nested", wide=True)

    rows = []
    for s in ("proposed_final", "C4", "C2", "C3", "C1", "E1_minilm", "E1_bge", "Dense256", "S5", "S3", "TFIDF", "BM25",
              "PriorTeamA3_system", "FT_BGE_hardneg", "CE_MiniLM_k20_prior", "CE_BGE_k20_prior", "Dense512",
              "BM25_clean", "S1_random", "S1_len_shortest", "S1_len_longest"):
        r = mt.loc[s]
        sd = r.n_seeds > 1
        rows.append([disp(s).replace("S1_random", "S1 random"),
                     f4(r.ndcg10_quant, r.ndcg10_quant_sd if sd else None),
                     f4(r.ndcg10_law, r.ndcg10_law_sd if sd else None),
                     f4(r.ndcg10_workplace, r.ndcg10_workplace_sd if sd else None),
                     f4(r.r10, r.r10_sd if sd else None), f4(r.map10, r.map10_sd if sd else None),
                     f4(r.mrr, r.mrr_sd if sd else None)])
    tex_table("per_domain_full.tex", ["System", "quant", "law", "workplace", "R@10", "MAP@10", "MRR"], rows,
              "lcccccc",
              "Full dev results with sample SD over seeds 42--46 where seeded (per-domain nDCG@10; secondary metrics "
              "domain-macro). S1 baselines (random, shortest-first, longest-first) score 0 on every metric. "
              "R@100 and corrected-CV nDCG@10 are in \\cref{tab:main}.",
              "tab:perdomain", wide=True, size="\\scriptsize", sep=3)


def environment_and_grids():
    """Environment facts (env/system_info.txt, ce_scores_meta.json, package versions) and search grids."""
    import platform

    import lightgbm
    import numpy
    import sklearn

    from src.a3 import candidates as C

    info = dict(line.split(" ", 1) for line in (ROOT / "env/system_info.txt").read_text(encoding="utf-8").splitlines() if " " in line)
    put("EnvPython", platform.python_version())
    put("EnvLightGBM", lightgbm.__version__)
    put("EnvNumpy", numpy.__version__)
    put("EnvSklearn", sklearn.__version__)
    put("EnvCPU", info["processor"].split(",")[0])
    logical, _, physical = info["logical_cpus"].split()   # line: "logical_cpus 8 physical_cpus 4"
    put("EnvCores", f"{physical} physical / {logical} logical")
    put("EnvRAM", float(info["ram_gb"]), ".0f")
    put("EnvDataRevision", info["data_hf_revision"][:8])
    meta = json.loads((ROOT / "outputs/a3/ce/ce_scores_meta.json").read_text(encoding="utf-8"))
    put("CEGpu", meta["gpu"])
    put("CEMaxLen", meta["max_length"], "int")
    put("CETotalMini", meta["timing"]["minilm"]["total_s"], ".0f")
    put("CETotalBge", meta["timing"]["bge"]["total_s"], ".0f")
    put("CEMsPairMini", meta["timing"]["minilm"]["ms_per_pair"], ".1f")
    put("CEMsPairBge", meta["timing"]["bge"]["ms_per_pair"], ".1f")
    put("CEModelRevMini", meta["model_revisions"]["cross-encoder/ms-marco-MiniLM-L-6-v2"][:8])
    put("CEScoresHash", meta["content_sha256"][:12])
    vals = lambda k: sorted({str(g[k]).replace("None", "all") for g in C.C1_GRID}, key=lambda v: (v == "all", int(v) if v != "all" else 0))
    def tset(items):  # TeX set {a, b, c}
        return r"\{" + ", ".join(str(x) for x in items) + r"\}"
    X = r" $\times$ "
    tree = (f"trees {tset(vals('n_estimators'))}{X}leaves {tset(vals('num_leaves'))}{X}"
            f"negatives {tset(vals('max_negatives'))}")
    alphas = r"$\alpha \in \{" + f"{C.C3_ALPHAS[0]}, {C.C3_ALPHAS[1]}, " + r"\ldots" + f", {C.C3_ALPHAS[-1]}" + r"\}$"
    n1 = len(C.C1_GRID)
    rows = [["C1", "LambdaRank, 27 features", tree, str(n1)],
            ["C2", r"LambdaRank + dense \texttt{init\_score}", "C1 grid" + X + r"$\lambda \in$ " + tset(C.C2_LAMBDAS),
             str(n1 * len(C.C2_LAMBDAS))],
            ["C3", "dense / C1 interpolation", "C1 grid" + X + alphas, str(n1 * len(C.C3_ALPHAS))],
            ["C4", "LambdaRank + CE features", "C1 grid" + X + "CE set " + tset(C.C4_SETS), str(n1 * len(C.C4_SETS))],
            ["C5", "dense / CE interpolation", "CE model " + tset(C.CE_MODELS) + X + alphas,
             str(len(C.CE_MODELS) * len(C.C5_ALPHAS))]]
    tex_table("grids.tex", ["", "Model", "Search space", r"\#"], rows,
              r"l>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{3.6cm}r",
              "Pre-registered search spaces (corrected train-CV, seed 42 per configuration; the selected configuration "
              "of each candidate is then averaged over seeds 42--46). \\# = number of configurations.", "tab:grids",
              size="\\footnotesize", sep=3)


def main():
    mt = main_numbers()
    sig = significance()
    sel_rows = selection()
    grid()
    abl = ablations()
    recall_coverage()
    robustness()
    errors()
    efficiency_external()
    put("NDevQueries", 32, "int")
    put("NTrainQueries", 73, "int")
    PAPER.mkdir(exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    environment_and_grids()   # must run before the macro file is written
    extra_tables(mt)          # also defines macros
    lines = ["% generated by src/a3/make_tables_a3h.py from outputs/ -- do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    (PAPER / "results_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_tables(mt, sig, sel_rows, abl)   # legacy layout: a no-op now (tex_table returns early)
    from src.a3.tables_a3h import write_all
    write_all(mt, sig, abl, MACROS)
    print(f"{len(MACROS)} macros; tables: {sorted(p.name for p in TAB.glob('*.tex'))}")


if __name__ == "__main__":
    main()
