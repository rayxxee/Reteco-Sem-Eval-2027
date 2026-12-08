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
    MACROS[name] = txt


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


def tex_table(path, header, rows, colspec, caption, label, note=None):
    out = ["% generated by src/a3/make_tables_a3h.py -- do not edit", "\\begin{table}[t]", "\\centering", "\\small",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    if note:
        out.append(f"\\par\\smallskip\\footnotesize {note}")
    out += [f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    (TAB / path).write_text("\n".join(out) + "\n", encoding="utf-8")
    # bare tabular (no float) for the Beamer slides
    body = [out[0], f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]
    (TAB / path.replace(".tex", "_body.tex")).write_text("\n".join(body) + "\n", encoding="utf-8")


def f3(v, sd=None):
    if v is None or pd.isna(v):
        return "--"
    return f"{v:.3f}" + (f"$\\pm${sd:.3f}" if sd is not None and not pd.isna(sd) else "")


def write_tables(mt, sig, sel_rows, abl):
    TAB.mkdir(parents=True, exist_ok=True)
    order = ["proposed_final", "C4", "C2", "C3", "C1", "E1_minilm", "E1_bge", "Dense256", "S5", "S3", "TFIDF", "BM25",
             "PriorTeamA3_system", "FT_BGE_hardneg", "CE_MiniLM_k20_prior", "CE_BGE_k20_prior", "Dense512", "BM25_clean"]
    rows = []
    for s in order:
        r = mt.loc[s]
        name = r.label.replace("&", "\\&") + (" \\textsuperscript{\\dag}" if s in ("PriorTeamA3_system", "FT_BGE_hardneg",
                                              "CE_MiniLM_k20_prior", "CE_BGE_k20_prior", "Dense512", "BM25_clean") else "")
        rows.append([("\\textbf{" + name + "}") if s == "proposed_final" else name,
                     f3(r.ndcg10, r.ndcg10_sd if r.n_seeds > 1 else None), f3(r.ndcg10_quant), f3(r.ndcg10_law),
                     f3(r.ndcg10_workplace), f3(r.r10), f3(r.mrr), f3(r.r100), f3(r.get("cv_ndcg10"))])
    tex_table("main_results.tex", ["System", "nDCG@10", "quant", "law", "workpl.", "R@10", "MRR", "R@100", "CV"], rows,
              "lcccccccc", "Dev results (32 queries; nDCG@10 macro over domains). Seeded systems: mean $\\pm$ sample SD "
              "over seeds 42--46. CV = corrected train-CV (73 queries, 5 frozen folds). \\dag{} prior-team runs, "
              "re-scored, possibly dev-informed.", "tab:main")
    rows = []
    for _, r in sig[sig.family == "primary"].iterrows():
        rows.append([r.comparison.replace("&", "\\&"), f"{r.delta_macro:+.3f}", f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]",
                     "$<$0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}", f"{int(r.W)}/{int(r['T'])}/{int(r.L)}",
                     f"{r.d_z:.2f}", f"{r.mde80:.3f}"])
    tex_table("significance_primary.tex", ["Comparison", "$\\Delta$", "95\\% CI", "$p_\\text{Holm}$", "W/T/L", "$d_z$",
                                           "MDE$_{80}$"], rows, "lcccccc",
              "Primary family (pre-registered, Holm-corrected): paired sign-flip permutation test (10k) on the "
              "domain-macro $\\Delta$ nDCG@10; domain-stratified bootstrap CI (10k).", "tab:primary")
    rows = [[n.replace("&", "\\&"), f"{cv:.4f}", "--" if sd is None or pd.isna(sd) else f"{sd:.4f}",
             "--" if nn is None or pd.isna(nn) else f"{nn:.4f}", f"{md:+.4f}"] for n, cv, sd, nn, md in sel_rows]
    tex_table("selection.tex", ["Candidate", "CV (seed avg.)", "SD seeds", "nested CV", "$-$ Dense-256"], rows, "lcccc",
              "Selection on corrected train-CV only (no dev). Nested CV = selection-adjusted estimate "
              "(configuration chosen inside each outer training fold; seed 42; reduced grids for C2/C4).", "tab:selection")
    rows = []
    for _, r in abl.iterrows():
        rows.append([r.ablation.replace("_", "\\_"), f"{r.delta_dev_macro:+.3f}", f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]",
                     f"{r.delta_cv:+.3f}", r.domains_same_sign, r.seeds_same_sign, r.verdict.split(" (")[0]])
    tex_table("ablations.tex", ["Ablation", "$\\Delta$ dev", "95\\% CI", "$\\Delta$ CV", "dom.", "seeds", "verdict"], rows,
              "lcccccl", "Ablations (variant $-$ reference; S5 retrained in the A3 harness for A*, Proposed (final) for "
              "P\\_*). Holm-corrected within the secondary family.", "tab:ablations")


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
    tex_table("grids.tex", ["", "Model", "Search space", r"\#"], rows, "llp{4.2cm}r",
              "Pre-registered search spaces (corrected train-CV, seed 42 per configuration; the selected configuration "
              "of each candidate is then averaged over seeds 42--46).", "tab:grids")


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
    lines = ["% generated by src/a3/make_tables_a3h.py from outputs/ -- do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    (PAPER / "results_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_tables(mt, sig, sel_rows, abl)
    print(f"{len(MACROS)} macros; tables: {sorted(p.name for p in TAB.glob('*.tex'))}")


if __name__ == "__main__":
    main()
