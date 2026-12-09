"""
src/a3/tables_a3h.py
Every paper table (paper/tables/*.tex) in one house style, generated from the committed output files.

House style (paper/main.tex loads booktabs + siunitx):
  * booktabs rules only; \\midrule for real group breaks, \\addlinespace inside groups;
  * numbers in siunitx S columns aligned on the decimal point, signed values with a true minus;
  * 95% CIs as one bracketed column whose brackets and commas line up ([lo, hi] built from 4 sub-columns);
  * SD as its own column right after the value, empty for deterministic systems;
  * text columns left-aligned; missing values "--" (en dash) centred;
  * \\small in the main text, \\footnotesize in the appendix; \\tabcolsep 4pt by default.
Called from make_tables_a3h.main() after the macros are computed (it reads values, never writes macros).

    python -m src.a3.make_tables_a3h
"""
from __future__ import annotations

import pandas as pd

from src.a3.core import ROOT

PAPER = ROOT / "paper"
TAB = PAPER / "tables"
RES = ROOT / "outputs" / "a3" / "hybrid" / "results"
MAIN, APPX = r"\small", r"\footnotesize"
DASH = "{--}"

# One name per system everywhere (as in the main results table), one order everywhere.
# Reader-facing names (no course-internal IDs): "LTR-27" = LightGBM LambdaRank on 27 hand-crafted features;
# "(prior)" = our earlier system; "Expl." = our exploratory iteration (internal CSV labels are unchanged).
NAME = {"proposed_final": "Dense+CE interp. (proposed)", "C4": "LTR + CE features", "C2": "LTR + dense init",
        "C3": "Dense / LTR interp.", "C1": "LTR-27 (re-tuned)", "E1_minilm": "MiniLM (zero-shot)",
        "E1_bge": "BGE-reranker (zero-shot)", "Dense256": "Dense-256", "S5": "LTR-27 (prior)",
        "S3": "Pointwise-27 (prior)", "TFIDF": "TF-IDF", "BM25": "BM25", "PriorTeamA3_system": "Expl. LightGBM-37",
        "FT_BGE_hardneg": "Expl. FT-BGE", "CE_MiniLM_k20_prior": "Expl. CE-MiniLM@20",
        "CE_BGE_k20_prior": "Expl. CE-BGE@20", "Dense512": "Expl. Dense-512", "BM25_clean": "Expl. BM25-Clean",
        "S1_random": "Random (5 seeds)", "S1_len_shortest": "Shortest-first",
        "S1_len_longest": "Longest-first", "S5_ref": "LTR-27 (retrained)", "P_final": "Dense+CE interp. (proposed)",
        "P_CEonly": r"P: CE only ($\alpha$=0)", "P_BGE": "P: BGE-reranker", "P_densepool": "P: Dense@100 pool",
        "A1_no_temporal": "A1 no temporal", "A2_no_dense": "A2 no dense", "A3_no_lexical": "A3 no lexical",
        "A4_pointwise": "A4 pointwise", "A5a_pool_bm25at50": "A5a BM25@50 pool",
        "A5b_pool_dense100": "A5b Dense@100 pool", "A10a_dense_only": "A10a dense only",
        "A10b_dense_temporal": "A10b dense+temporal", "A11_neg10": "A11 10 neg.", "A11_neg25": "A11 25 neg.",
        "A11_neg100": "A11 100 neg.", "A11_negall": "A11 all neg."}
GROUPS = [["proposed_final"], ["C4", "C2", "C3", "C1", "E1_minilm", "E1_bge"],
          ["Dense256", "S5", "S3", "TFIDF", "BM25"],
          ["PriorTeamA3_system", "FT_BGE_hardneg", "CE_MiniLM_k20_prior", "CE_BGE_k20_prior", "Dense512",
           "BM25_clean"]]
ORDER = [s for g in GROUPS for s in g]
A3V0 = set(GROUPS[3])
ABL_GROUPS = [["A1_no_temporal", "A2_no_dense", "A3_no_lexical", "A4_pointwise"],
              ["A5a_pool_bm25at50", "A5b_pool_dense100"], ["A10a_dense_only", "A10b_dense_temporal"],
              ["A11_neg10", "A11_neg25", "A11_neg100", "A11_negall"], ["P_CEonly", "P_BGE", "P_densepool"]]
# Core of each pre-registered hypothesis (full wording: outputs/a3/hybrid/results/ablation_table.csv).
HYP = {"A1_no_temporal": "H3: temporal features help (exp.: inactive)",
       "A2_no_dense": "the dense signal is the largest contributor",
       "A3_no_lexical": "lexical features add little beyond dense",
       "A4_pointwise": "listwise optimisation of nDCG helps",
       "A5a_pool_bm25at50": r"H1: a BM25@50 pool hurts the reranker",
       "A5b_pool_dense100": r"H1: Union $\approx$ Dense@100 pool",
       "A10a_dense_only": "a dense-only tree recovers dense",
       "A10b_dense_temporal": "temporal on top of dense adds nothing",
       "A11_neg10": "the negative-sampling ratio matters little",
       "A11_neg25": "the negative-sampling ratio matters little",
       "A11_neg100": "the negative-sampling ratio matters little",
       "A11_negall": "the negative-sampling ratio matters little",
       "P_CEonly": "the dense anchor helps the cross-encoder",
       "P_BGE": "the CE choice matters (MiniLM via CV)",
       "P_densepool": r"H1: Union $\approx$ Dense@100 pool"}
VERDICT = {"consistent contributor": "consistent", "weak / suggestive": "weak", "negative contributor": "negative"}


# ----------------------------------------------------------------------------------------------- layout
class Col:
    """One logical column. kind: l or r (text), p (wrapping text), S (number), SD (±value), CI ([lo, hi])."""

    def __init__(self, kind, fmt=None, width=None, gap=False, extra=""):
        self.kind, self.fmt, self.width, self.gap, self.extra = kind, fmt, width, gap, extra

    @property
    def n(self):
        return 4 if self.kind == "CI" else 1

    def spec(self):
        pre = "" if not self.gap else (rf"@{{\hspace{{{self.gap}}}}}" if isinstance(self.gap, str)
                                       else r"@{\hspace{3\tabcolsep}}")
        x = f",{self.extra}" if self.extra else ""
        if self.kind in ("l", "r"):
            return pre + self.kind
        if self.kind == "p":
            return pre + rf">{{\raggedright\arraybackslash}}p{{{self.width}}}"
        if self.kind == "S":
            return pre + f"S[table-format={self.fmt}{x}]"
        if self.kind == "U":    # unit after a number column, hugging it
            return r"@{\,}l"
        if self.kind == "SD":   # hugs the value column on its left
            return rf"@{{\hspace{{{self.width or '3pt'}}}}}S[table-format={self.fmt}]"
        if self.kind == "CI":   # "[" lo "," hi "]" -- the brackets live inside the span of the header
            f = f"S[table-format=+{self.fmt}]"
            return (pre + r">{[}c@{}" + f + r"@{,\,}" + f + r"@{}>{]}c")
        raise ValueError(self.kind)


def num(v, fmt=".4f", sign=False):
    """A number for an S column (plain ASCII minus: siunitx typesets a true minus); NaN -> centred dash."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return DASH
    return f"{v:+{fmt}}" if sign else f"{v:{fmt}}"


def sd(v, fmt=".4f"):
    return "" if v is None or pd.isna(v) else f"{v:{fmt}}"


def pval(p):
    if p is None or pd.isna(p):
        return DASH
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def stack(*lines, align="c"):
    """A header cell on several lines (at most 2 by the house style)."""
    return rf"\begin{{tabular}}[b]{{@{{}}{align}@{{}}}}" + r" \\ ".join(lines) + r"\end{tabular}"


def write(path, cols, header, rows, caption, label=None, wide=False, size=APPX, sep=4, place="t", labels=(),
          pre_head=()):
    """rows: list of cell lists (CI cells are (lo, hi) tuples), or "MID", "ADD", ("GROUP", text).
    pre_head: raw header lines (e.g. column-group spans with cmidrules) placed above the header row."""
    ncol = sum(c.n for c in cols)
    head = []
    for c, h in zip(cols, header):
        if c.kind == "CI":
            head.append(rf"\multicolumn{{4}}{{c}}{{{h}}}")
        elif c.kind in ("S", "SD"):
            head.append("{" + h + "}")
        else:
            head.append(h)
    body = list(pre_head) + [" & ".join(head) + r" \\", r"\midrule"]
    for r in rows:
        if r == "MID":
            body.append(r"\midrule")
        elif r == "ADD":
            body.append(r"\addlinespace")
        elif isinstance(r, tuple) and r[0] == "GROUP":
            body.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textit{{{r[1]}}}}} \\")
        else:
            cells = []
            for c, v in zip(cols, r):
                cells += ["", v[0], v[1], ""] if c.kind == "CI" else [v]
            body.append(" & ".join(cells) + r" \\")
    spec = "".join(c.spec() for c in cols)
    tab = [rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule"] + body + [r"\bottomrule", r"\end{tabular}"]
    env = "table*" if wide else "table"
    out = ["% generated by src/a3/tables_a3h.py -- do not edit", rf"\begin{{{env}}}[{place}]", r"\centering",
           size, rf"\setlength{{\tabcolsep}}{{{sep}pt}}"] + tab + [rf"\caption{{{caption}}}"]
    out += [rf"\label{{{x}}}" for x in ([label] if label else []) + list(labels)]
    out.append(rf"\end{{{env}}}")
    (TAB / path).write_text("\n".join(out) + "\n", encoding="utf-8")
    bare = ["% generated by src/a3/tables_a3h.py -- do not edit (bare tabular for the slides)",
            rf"\setlength{{\tabcolsep}}{{{sep}pt}}"] + tab
    (TAB / path.replace(".tex", "_body.tex")).write_text("\n".join(bare) + "\n", encoding="utf-8")


def grouped(groups, fn, sep="MID"):
    rows = []
    for i, g in enumerate(groups):
        if i:
            rows.append(sep)
        rows += [fn(s) for s in g]
    return rows


# ----------------------------------------------------------------------------------------------- main text
def t_main(mt):
    def row(s):
        r = mt.loc[s]
        nm = NAME[s] + (r"\textsuperscript{\dag}" if s in A3V0 else "")
        nm = r"\textbf{" + nm + "}" if s == "proposed_final" else nm
        seeded = r.n_seeds > 1
        return [nm, num(r.ndcg10), sd(r.ndcg10_sd) if seeded else "", num(r.ndcg10_quant), num(r.ndcg10_law),
                num(r.ndcg10_workplace), num(r.r10), num(r.map10), num(r.mrr), num(r.r100), num(r.get("cv_ndcg10"))]
    cols = [Col("l"), Col("S", "1.4"), Col("SD", "1.4"), Col("S", "1.4", gap=True), Col("S", "1.4"), Col("S", "1.4"),
            Col("S", "1.4", gap=True), Col("S", "1.4"), Col("S", "1.4"), Col("S", "1.4"), Col("S", "1.4", gap=True)]
    write("main_results.tex", cols, ["System", "nDCG@10", "SD", "quant", "law", "workplace", "R@10", "MAP@10", "MRR",
                                     "R@100", "CV"], grouped(GROUPS, row),
          "Main results on the dev split (32 queries, evaluated once). nDCG@10 = official domain-macro metric; SD = "
          "sample SD over seeds 42--46 (seeded systems only); quant, law, workplace = per-domain nDCG@10 (SDs: "
          "\\cref{app:full}, \\cref{tab:perdomain}); R@10, MAP@10, MRR, R@100 = domain-macro; CV = corrected "
          "train-CV nDCG@10 (73 queries, 5 frozen folds). Groups: proposed; non-selected candidates and zero-shot "
          "cross-encoders; references (LTR-27 = LightGBM LambdaRank on 27 hand-crafted features; ``prior'' = our "
          "earlier system); \\dag{} Expl.\\ = our exploratory iteration (re-scored; selection possibly "
          "informed by dev results; \\cref{app:a3v0}). Official test results are not yet available (test "
          "phase: 10--31 January 2027).",
          "tab:main", wide=True, size=MAIN, sep=2.0,
          pre_head=[r" & \multicolumn{2}{c}{Macro} & \multicolumn{3}{c}{nDCG@10 per domain} & "
                    r"\multicolumn{4}{c}{Secondary metrics (macro)} & {Train} \\",
                    r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-10}\cmidrule(l){11-11}"])


SIG_COLS = [Col("l"), Col("S", "+1.4"), Col("CI", "1.4"), Col("S", "<1.3"), Col("l"), Col("S", "2.0"),
            Col("S", "+1.2"), Col("S", "1.3")]
SIG_HEAD = [r"Comparison", r"$\Delta$", r"95\% CI", r"$p_\text{Holm}$", "W/T/L", "0/0", "$d_z$", r"MDE$_{80}$"]


def short(s):
    """Comparison-table name: the proposed system is just "Proposed" (defined in the caption)."""
    return "Proposed" if s in ("proposed_final", "P_final") else NAME.get(s, s)


def sig_row(r, a=None, b=None):
    return [f"{a or short(r.A)} vs {b or short(r.B)}", num(r.delta_macro, sign=True),
            (num(r.ci_lo, sign=True), num(r.ci_hi, sign=True)), pval(r.p_holm),
            f"{int(r.W)}/{int(r['T'])}/{int(r.L)}", str(int(r.ties_both_zero)), f"{r.d_z:.2f}", f"{r.mde80:.3f}"]


def t_primary(sig):
    rows = [sig_row(r) for _, r in sig[sig.family == "primary"].iterrows()]
    write("significance_primary.tex", SIG_COLS, SIG_HEAD, rows,
          "Primary family of paired tests on the dev split (32 queries; family fixed in advance, Holm-corrected). $\\Delta$ = difference in domain-macro nDCG@10; CI = domain-stratified bootstrap (10k); "
          "$p_\\text{Holm}$: two-sided sign-flip permutation test (10k); W/T/L = wins/ties/losses; 0/0 = ties where "
          "both score 0; $d_z$ = paired effect size; MDE$_{80}$ = minimum detectable effect at 80\\% power; "
          "Proposed = Dense+CE interp.\\ (proposed). Test results are not yet available.",
          "tab:primary", wide=True, size=MAIN)


def abl_cells(abl, sig):
    p = sig.set_index(["A", "B"]).p_holm
    out = {}
    for _, r in abl.iterrows():
        v = r.verdict.split(" (")[0]
        # "inactive" only when a coverage explanation is given; a dev/CV sign disagreement is "inconclusive"
        cov_note = "(" in r.verdict and "signs disagree" not in r.verdict
        short = VERDICT.get(v) or ("inactive" if cov_note else "inconclusive")
        ref = "P_final" if r.ablation.startswith("P_") else "S5_ref"
        out[r.ablation] = dict(r=r, short=short, p=pval(p.get((r.ablation, ref), float("nan"))))
    return out


def t_ablations(abl, sig):
    a = abl_cells(abl, sig)

    def row(s):
        x = a[s]
        r = x["r"]
        return [NAME[s], num(r.delta_dev_macro, sign=True), (num(r.ci_lo, sign=True), num(r.ci_hi, sign=True)),
                x["p"], num(r.delta_cv, sign=True), x["short"]]
    cols = [Col("l"), Col("S", "+1.4"), Col("CI", "1.4"), Col("S", "<1.3"), Col("S", "+1.4"), Col("l")]
    write("ablations.tex", cols, ["Ablation", r"$\Delta$ dev", r"95\% CI", r"$p_\text{Holm}$", r"$\Delta$ CV",
                                  "Verdict"], grouped(ABL_GROUPS, row, "ADD"),
          "Ablations: variant minus reference on the dev split (32 queries) and in corrected train-CV. A-variants "
          "are compared with LTR-27 (prior) retrained in the current harness (mean over seeds 42--46), P-variants "
          "with the proposed Dense+CE interpolation (deterministic). 95\\% CI = domain-stratified bootstrap; $p_\\text{Holm}$ within the secondary "
          "family. Verdicts follow the rules in \\cref{sec:ablation} (inactive = no effect with a coverage "
          "explanation). Hypotheses and sign counts: \\cref{app:figures}.", "tab:ablations", wide=True, size=MAIN)
    return a


def t_dataset():
    ds = pd.read_csv(ROOT / "outputs/a3/phase0/dataset_stats.csv").set_index("domain")
    rows = []
    for d in ("quant", "law", "workplace"):
        x = ds.loc[d]
        rows.append([d, f"{int(x.corpus_docs)}", str(int(x.train_queries)), str(int(x.dev_queries)),
                     f"{x.all_gold_per_query_median:g}",
                     f"[{int(x.all_gold_per_query_min)}--{int(x.all_gold_per_query_max)}]",
                     f"{x.doc_len_median_alnum:.0f}", f"{x.doc_len_mean_alnum:.0f}", f"{int(x.doc_len_max_alnum)}",
                     f"{x.all_query_len_median_alnum:g}", f"{int(x.all_queries_with_year)}/{int(x.all_queries)}",
                     f"{int(x.dev_gold_gt256_subwords)}/{int(x.dev_gold_docs)}"])
    g = "group-digits=integer,group-minimum-digits=4,group-separator={,}"
    cols = [Col("l"), Col("S", "5.0", extra=g), Col("S", "2.0"), Col("S", "2.0"), Col("S", "1.0", gap=True),
            Col("l"), Col("S", "3.0", gap=True), Col("S", "3.0"), Col("S", "6.0", extra=g),
            Col("S", "3.1", gap=True), Col("r", gap=True), Col("r")]   # fractions such as 13/34: right-aligned
    head = ["Domain", "Docs", "Train q", "Dev q", "median", "range", "median", "mean", "max",
            stack("Query", "len.", align="r"), stack("Year", "q", align="r"), stack("Dev gold", r"$>$256", align="r")]
    pre = [r" & & & & \multicolumn{2}{c}{Gold/q} & \multicolumn{3}{c}{Doc length (tokens)} & & & \\",
           r"\cmidrule(lr){5-6}\cmidrule(lr){7-9}"]
    write("dataset.tex", cols, head, rows,
          "Dataset statistics (RETECO v1.1, Hugging Face revision \\EnvDataRevision{}; one tokenizer, lower-cased "
          "\\texttt{[A-Za-z0-9]+}). Gold/q = gold documents per query; Query len. = median query length; Year q = "
          "queries with an explicit year (Gold/q, Query len. and Year q over train+dev); Dev gold $>$256 = dev gold "
          "documents longer than 256 BGE subwords.", "tab:data", wide=True, size=MAIN,
          pre_head=pre)


def write_spanning(path, cols, head, rows, caption, label, wide, size, sep=4):
    """Like write(), but the header is given as raw cells (may contain \\multicolumn spans)."""
    write(path, cols, [""] * len(cols), rows, caption, label, wide, size, sep)
    p = TAB / path
    t = p.read_text(encoding="utf-8")
    blank = " & ".join("{}" if c.kind in ("S", "SD") else (r"\multicolumn{4}{c}{}" if c.kind == "CI" else "")
                       for c in cols) + r" \\"
    assert blank in t, path
    new = " & ".join(head) + r" \\"
    p.write_text(t.replace(blank, new), encoding="utf-8")
    b = TAB / path.replace(".tex", "_body.tex")
    b.write_text(b.read_text(encoding="utf-8").replace(blank, new), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- appendix
def t_grids():
    from src.a3 import candidates as C
    vals = lambda k: sorted({str(g[k]).replace("None", "all") for g in C.C1_GRID},
                            key=lambda v: (v == "all", int(v) if v != "all" else 0))
    tset = lambda items: r"\{" + ", ".join(str(x) for x in items) + r"\}"
    X = r" $\times$ "
    tree = f"trees {tset(vals('n_estimators'))}{X}leaves {tset(vals('num_leaves'))}{X}negatives {tset(vals('max_negatives'))}"
    alphas = r"$\alpha \in \{" + f"{C.C3_ALPHAS[0]}, {C.C3_ALPHAS[1]}, " + r"\ldots" + f", {C.C3_ALPHAS[-1]}" + r"\}$"
    n1 = len(C.C1_GRID)
    rows = [[NAME["C1"], "LambdaRank, 27 features", tree, str(n1)],
            [NAME["C2"], r"LambdaRank + dense \texttt{init\_score}", "LTR-27 grid" + X + r"$\lambda \in$ " + tset(C.C2_LAMBDAS),
             str(n1 * len(C.C2_LAMBDAS))],
            [NAME["C3"], "dense / LTR-27 interpolation", "LTR-27 grid" + X + alphas, str(n1 * len(C.C3_ALPHAS))],
            [NAME["C4"], "LambdaRank + CE features", "LTR-27 grid" + X + "CE set " + tset(C.C4_SETS), str(n1 * len(C.C4_SETS))],
            [NAME["proposed_final"], "dense / CE interpolation", "CE model " + tset(C.CE_MODELS) + X + alphas,
             str(len(C.CE_MODELS) * len(C.C5_ALPHAS))]]
    cols = [Col("l"), Col("l"), Col("p", width="5.6cm"), Col("S", "3.0")]
    write("grids.tex", cols, ["Candidate", "Model", "Search space", r"\#configs"], rows,
          "Search spaces of the trained candidates, fixed in advance (corrected train-CV, seed 42 per configuration; "
          "the selected configuration of each candidate is then averaged over seeds 42--46). \\#configs = number "
          "of configurations searched.", "tab:grids", wide=True)


def t_selection(macros):
    st = pd.read_csv(ROOT / "outputs/a3/selection/selection_table.csv").set_index("candidate")
    ne = pd.read_csv(ROOT / "outputs/a3/selection/nested_cv.csv").set_index("candidate")
    nm = {"C5": NAME["proposed_final"], "C4": NAME["C4"], "C3": NAME["C3"], "C2": NAME["C2"], "C1": NAME["C1"]}
    rows = []
    for c in ("C5", "C4", "C3", "C2", "C1"):
        s, n = st.loc[c], ne.loc[c]
        rows.append([nm[c], num(s.cv_seedavg), num(s.sd_over_seeds) if s.n_seeds > 1 else DASH,
                     num(n.non_nested_seed42), num(n.nested_cv), num(n.nested_se),
                     num(n.nested_cv - n.non_nested_seedavg, sign=True), str(int(n.grid_size)),
                     num(s.minus_dense, sign=True)])
    d = float(macros["DenseCV"])
    rows += ["MID", ["Dense-256 (frozen)", num(d), DASH, num(d), num(d), macros["DenseCVSE"], num(0.0, sign=True), "0",
                     DASH]]
    cols = [Col("l"), Col("S", "1.4"), Col("S", "1.4"), Col("S", "1.4"), Col("S", "1.4", gap=True), Col("S", "1.4"),
            Col("S", "+1.4"), Col("S", "3.0"), Col("S", "+1.4", gap=True)]
    write("selection.tex", cols, ["Candidate", stack("CV", "(seed avg.)"), stack("Seed", "SD"),
                                  stack("CV", "(seed 42)"), stack("Nested", "CV"), "SE", stack("Selection", "cost"),
                                  stack("Nested", "grid size"), stack(r"$\Delta$ vs", "Dense-256")], rows,
          "Selection on corrected train-CV only (no dev): CV (seed avg.) is the selection criterion, with its "
          "sample SD over seeds 42--46; CV (seed 42) is the single-seed score used inside the nested CV; Nested "
          "CV chooses each candidate's configuration inside every outer training fold (seed 42; reduced grids for "
          "LTR + dense init and LTR + CE features), so it includes the cost of selection; SE over the 5 outer folds; Selection cost = Nested CV "
          "$-$ CV (seed avg.); Nested grid size = configurations searched per outer fold in the nested CV (selection CV used the full grids of \\cref{tab:grids}; the nested CV used reduced grids for two candidates); $\\Delta$ vs Dense-256 = CV (seed avg.) "
          "$-$ \\DenseCV{}.", None, wide=True, sep=3.0, labels=("tab:selection", "tab:nested"))


def t_perdomain(mt):
    """Seed SDs only (Table 2 already gives every mean): per-domain nDCG@10 and the secondary metrics."""
    mets = ("ndcg10_quant", "ndcg10_law", "ndcg10_workplace", "r10", "map10", "mrr", "r100")
    seeded = [s for s in ORDER if s in mt.index and mt.loc[s, "n_seeds"] > 1 and s not in ("S1_random",)]

    def row(s):
        r = mt.loc[s]
        return [NAME[s], str(int(r.n_seeds))] + [sd(r[f"{m}_sd"]) for m in mets]
    cols = [Col("l"), Col("S", "1.0"), Col("S", "1.4", gap="6pt"), Col("S", "1.4"), Col("S", "1.4"),
            Col("S", "1.4", gap="10pt"), Col("S", "1.4"), Col("S", "1.4"), Col("S", "1.4")]
    pre = [" & & \\multicolumn{3}{c}{nDCG@10 per domain} & \\multicolumn{4}{c}{Domain-macro} \\\\",
           "\\cmidrule(lr){3-5}\\cmidrule(l){6-9}"]
    write("per_domain_full.tex", cols, ["System", "Seeds", "quant", "law", "workplace", "R@10", "MAP@10", "MRR", "R@100"],
          [row(s) for s in seeded],
          "Seed variability on dev (32 queries): sample SD over seeds of per-domain nDCG@10 and of the domain-macro "
          "secondary metrics, for the seeded systems only. All means are in \\cref{tab:main}; deterministic systems "
          "have no seed SD. The random baseline (5 seeds) scores 0 on every metric. Dev split; test results are not "
          "yet available.", "tab:perdomain", wide=True, sep=4, pre_head=pre)


def t_secondary(sig):
    rows = []
    for _, r in sig[sig.family == "secondary"].iterrows():
        rows.append(sig_row(r))
    write("significance_secondary.tex", SIG_COLS, SIG_HEAD, rows,
          "Secondary family of paired tests on the dev split (Holm-corrected separately; same tests and columns as "
          "\\cref{tab:primary}): the non-selected candidates, the zero-shot cross-encoders, the exploratory-iteration "
          "systems (Expl.) and all ablations (IDs as in \\cref{tab:ablations}). Proposed = Dense+CE interp.\\ "
          "(proposed).", "tab:secondary", wide=True, sep=3.5)


def t_variance():
    v = pd.read_csv(RES / "variance.csv").set_index("system")
    rows = []
    for s in [x for x in ORDER if x in v.index]:
        r = v.loc[s]
        rows.append([short(s), str(int(r.n_seeds)), num(r.seed_sd), num(r.query_bootstrap_sd),
                     DASH if pd.isna(r.seed_sd) else f"{r.query_bootstrap_sd / r.seed_sd:.1f}"])
    cols = [Col("l"), Col("S", "1.0"), Col("S", "1.4"), Col("S", "1.4"), Col("S", "2.1")]
    write("variance.tex", cols, ["System", "Seeds", "Seed SD", r"Boot.\ SD", "Ratio"], rows,
          "Variance of dev macro nDCG@10: sample SD over seeds versus the SD of the domain-stratified query "
          "bootstrap (Boot.\\ SD, 10k resamples); Ratio = Boot.\\ SD / Seed SD. Query sampling dominates for every "
          "seeded system. Proposed = Dense+CE interp.\\ (proposed).", "tab:variance", sep=3)


def t_subgroups():
    sg = pd.read_csv(RES / "subgroups.csv")
    lab = {("domain", "quant"): "quant", ("domain", "law"): "law", ("domain", "workplace"): "workplace",
           ("has_year", "True"): "query has a year", ("has_year", "False"): "query has no year",
           ("n_gold_bin", "1"): "1 gold document", ("n_gold_bin", "2"): "2 gold documents",
           ("n_gold_bin", ">=3"): r"$\geq$3 gold documents", ("qlen_tercile", "short"): "short query",
           ("qlen_tercile", "medium"): "medium query", ("qlen_tercile", "long"): "long query",
           ("gold_gt256", "True"): r"a gold document $>$256 subwords",
           ("gold_gt256", "False"): r"all gold documents $\leq$256 subwords"}
    rows, prev = [], None
    for _, r in sg.iterrows():
        if prev is not None and r.subgroup != prev:
            rows.append("ADD")
        prev = r.subgroup
        n = int(r.n)
        rows.append([lab.get((r.subgroup, str(r.value)), f"{r.subgroup}={r.value}") + ("" if n >= 10 else "$^\\ast$"),
                     str(n), num(r.ndcg10_proposed_final), num(r.ndcg10_Dense256), num(r.ndcg10_S5),
                     num(r.delta_P_minus_Dense, sign=True), num(r.delta_S5_minus_Dense, sign=True)])
    cols = [Col("l"), Col("S", "2.0"), Col("S", "1.4", gap=True), Col("S", "1.4"), Col("S", "1.4"),
            Col("S", "+1.4", gap=True), Col("S", "+1.4")]
    write("subgroups.tex", cols, ["Subgroup", "$n$", "Proposed", "Dense-256",
                                  stack("LTR-27", "(prior)"), stack("Proposed $-$", "Dense-256"),
                                  stack(r"LTR-27 $-$", "Dense-256")], rows,
          "Dev subgroups: per-query mean nDCG@10 (not domain-macro). Proposed = Dense+CE interp.\\ (proposed); "
          "LTR-27 (prior) is the mean over seeds 42--46. Groups: "
          "domain; explicit year in the query; number of gold documents; query-length tercile; gold document "
          "length. $^\\ast$ $n<10$: descriptive only.", "tab:subgroups", wide=True)


def t_ablations_full(a):
    def row(s):
        x = a[s]
        r = x["r"]
        seeds = "--" if str(r.seeds_same_sign) == "deterministic" else str(r.seeds_same_sign)
        return [NAME[s], HYP[s], num(r.delta_dev_macro, sign=True), (num(r.ci_lo, sign=True), num(r.ci_hi, sign=True)),
                x["p"], num(r.delta_cv, sign=True), f"{r.domains_same_sign}, {seeds}", x["short"]]
    cols = [Col("l"), Col("p", width="2.9cm"), Col("S", "+1.4"), Col("CI", "1.4"), Col("S", "<1.3"),
            Col("S", "+1.4"), Col("l"), Col("l")]
    write("ablations_full.tex", cols, ["Ablation", "Hypothesis (core)", r"$\Delta$ dev", r"95\% CI",
                                       r"$p_\text{Holm}$", r"$\Delta$ CV", stack("Same sign", "dom., seeds", align="l"),
                                       "Verdict"],
          grouped(ABL_GROUPS, row, "ADD"),
          r"Ablations, full version of \cref{tab:ablations}, with the core of each hypothesis committed in advance, the dev "
          r"and CV differences, and the number of domains and of seeds with the same sign as the macro $\Delta$ "
          r"(P-variants are deterministic: --). The full hypothesis wording is in \texttt{ablation\_table.csv}.", None,
          wide=True, sep=2.5)


def t_errors():
    cd = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/error_counts.csv")
    rows = []
    for i, (sysid, nm) in enumerate((("Proposed (final)", NAME["proposed_final"]), ("Dense256", NAME["Dense256"]),
                                     ("S5", NAME["S5"]))):
        if i:
            rows.append("ADD")
        rows.append(("GROUP", nm))
        g = cd[cd.system == sysid].set_index("domain")
        for d in ("quant", "law", "workplace", "all"):
            x = g.loc[d]
            rows.append([r"\quad " + (r"\textbf{all}" if d == "all" else d), f"{int(x.fails)}/{int(x.n_queries)}"]
                        + [str(int(x[k])) for k in ("E-RECALL", "E-RANK", "E-RANK-demoted", "E-VOCAB", "E-TRUNC",
                                                    "E-NOTATION", "E-TEMPORAL", "E-DUP")])
    cols = [Col("l"), Col("l")] + [Col("S", "2.0") for _ in range(8)]
    write("errors.tex", cols, ["System / domain", "Fails", "RECALL", "RANK", "Dem.", "VOCAB", "TRUNC", "NOTAT.",
                               "TEMP.", "DUP"], rows,
          "Automatic error categories over failing dev queries (nDCG@10 = 0), by system and domain. Fails = failing "
          "/ all queries; RECALL = no gold in the pool; RANK = gold in the pool but below rank 10; Dem. = RANK cases "
          "where Dense-256 had the gold in its top 10; VOCAB = query--gold Jaccard below the train median; TRUNC = "
          "gold longer than 256 subwords and scored low by dense; NOTAT. = mathematical notation in the query; "
          "TEMP. = year conflict with the top false positive; DUP = near-duplicate of a gold document. RECALL and "
          "RANK partition the failures; the other labels can co-occur. LTR-27 (prior): a label counts if it holds in $\\geq$3 "
          "of 5 seeds. Taxonomy fixed before inspection (\\cref{app:repro}).", "tab:errors", wide=True)


def t_external(mt):
    x = pd.read_csv(RES / "external_comparison.csv")
    m = mt
    rows = [[NAME["proposed_final"], "dev (32 q)", num(m.loc["proposed_final", "ndcg10_quant"]),
             num(m.loc["proposed_final", "ndcg10_law"]), num(m.loc["proposed_final", "ndcg10_workplace"]),
             num(m.loc["proposed_final", "ndcg10"]), "--"]]
    for s in ("PriorTeamA3_system", "FT_BGE_hardneg", "Dense512"):
        rows.append([NAME[s], "dev (32 q)", num(m.loc[s, "ndcg10_quant"]), num(m.loc[s, "ndcg10_law"]),
                     num(m.loc[s, "ndcg10_workplace"]), num(m.loc[s, "ndcg10"]), "direct (selection caveat)"])
    rows.append("ADD")   # group gap, as everywhere else
    o = x[(x.system == "Official BM25") & (x.split == "dev")].iloc[0]
    rows.append(["Official BM25 (starter kit)", "dev", num(o.quant), num(o.law), num(o.workplace), num(o.macro3),
                 "direct"])
    rows.append("ADD")
    for _, r in x[x.source.str.startswith("TEMPO (")].sort_values("macro3").iterrows():
        rows.append([f"TEMPO: {r.system}", "all q, v1.0", f"{r.quant:.3f}", f"{r.law:.3f}", f"{r.workplace:.3f}",
                     num(r.macro3), "approximate"])
    rows += ["ADD", ["BRIGHT, ReasonIR, TimeQA, RECOR", "--", DASH, DASH, DASH, DASH, "non-comparable"]]
    cols = [Col("l"), Col("l"), Col("S", "1.4", gap=True), Col("S", "1.4"), Col("S", "1.4"), Col("S", "1.4"),
            Col("l", gap=True)]
    write("external.tex", cols, ["System", "Split", "quant", "law", "workplace", "Macro", "Comparability"], rows,
          "Comparison with relevant work (nDCG@10). \\emph{Direct}: same data version, domains, split, judgments and "
          "metric. \\emph{Approximate}: TEMPO Table~3 \\citep{tempo} reports all queries of each domain on the "
          "corpus before the v1.1 deduplication; its macro over our three domains is computed here; TEMPO values "
          "are 3-decimal as published. \\emph{Non-comparable}: different domains, tasks or corpora. Expl.\\ "
          "(exploratory-iteration) systems are direct on the split, but their selection was possibly informed by dev "
          "results.", "tab:external",
          wide=True)


def t_efficiency(macros):
    e = pd.read_csv(RES / "efficiency.csv").set_index("system")

    def lat(v):
        return ("not measured", "") if pd.isna(v) else ((f"{v / 1000:.2f}", "s") if v >= 1000 else (f"{v:.1f}", "ms"))

    def par(v):
        return (DASH, "") if pd.isna(v) else ((f"{v / 1e6:.1f}", "M") if v >= 1e6 else (f"{int(v)}", ""))
    names = {"S5": (NAME["S5"], "feature gain + SHAP"), "C4": (NAME["C4"], "feature gain + SHAP"),
             "Proposed (final)": ("Interpolation step (proposed)", "exact two-term decomposition"),
             "cross-encoder minilm": ("MiniLM cross-encoder scoring", "black box"),
             "cross-encoder bge": ("BGE-reranker scoring", "black box"),
             "Dense-256 (bge-small)": ("Dense-256 encoding", "black box")}
    rows = []
    for s, (nm, interp) in names.items():
        r = e.loc[s]
        hw = "--" if pd.isna(r.hardware) else str(r.hardware).replace("Colab Tesla T4", "T4 GPU")
        lv, lu = ("not measured", "") if s.startswith("Dense") else lat(r.latency_ms_per_query)
        lv = "{" + lv + "}" if lv == "not measured" else lv
        tr = (DASH, "") if pd.isna(r.train_s_full) or r.train_s_full == 0 else (f"{r.train_s_full:.2f}", "s")
        pv, pu = par(r.trainable_params)
        rows.append([nm, hw, lv, lu, tr[0], tr[1], pv, pu, interp])
    g = "group-digits=integer,group-minimum-digits=4,group-separator={,}"
    cols = [Col("l"), Col("l"), Col("S", "4.2", gap=True), Col("U"), Col("S", "1.2", gap=True), Col("U"),
            Col("S", "4.1", extra=g, gap=True), Col("U"), Col("l", gap=True)]
    gap = r"@{\hspace{3\tabcolsep}}"
    head = ["Stage", "Hardware", rf"\multicolumn{{2}}{{{gap}c}}{{Latency / query}}",
            rf"\multicolumn{{2}}{{{gap}c}}{{Training}}", rf"\multicolumn{{2}}{{{gap}c}}{{Parameters}}",
            "Interpretability"]
    write_spanning("efficiency.tex", cols, head, rows,
                   "Efficiency and interpretability on the union pool (about \\PoolPairsPerQuery{} documents per "
                   "query; median of $\\geq$5 repeats). Rerank latencies exclude first-stage retrieval; LightGBM "
                   "parameters = number of leaf values; the cross-encoders are frozen pretrained models (zero-shot). "
                   "Peak process RAM for reranking: \\PeakRAM{}\\,MB. Dense-256 encoding latency was not measured: it "
                   "needs \\texttt{torch}, which is not installed in the CPU environment (cached embeddings were "
                   "used).", "tab:efficiency", wide=True, size=APPX)


def write_all(mt, sig, abl, macros):
    TAB.mkdir(parents=True, exist_ok=True)
    for old in ("nested.tex", "nested_body.tex"):   # merged into selection.tex; kept as a stub, no longer input
        (TAB / old).write_text("% merged into tables/selection.tex (labels tab:selection and tab:nested)\n",
                               encoding="utf-8")
    t_main(mt)
    t_primary(sig)
    a = t_ablations(abl, sig)
    t_dataset()
    t_grids()
    t_selection(macros)
    t_perdomain(mt)
    t_secondary(sig)
    t_variance()
    t_subgroups()
    t_ablations_full(a)
    t_errors()
    t_external(mt)
    t_efficiency(macros)
