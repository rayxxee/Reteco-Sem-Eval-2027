"""
src/a3/make_figures_a3h.py
Phase 7: all A3 (hybrid) figures, generated from the output files only. Vector PDF, single-column width,
colour-blind-validated categorical palette (dataviz reference palette, validated light mode), legends or direct
labels on every multi-series figure (relief for the <3:1 contrast WARN), recessive grids.

    python -m src.a3.make_figures_a3h   -> outputs/a3/hybrid/figures/*.pdf + captions.md
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.a3 import stats_a3h as S  # noqa: E402
from src.a3.core import ROOT  # noqa: E402
from src.a3.results_a3h import LABELS, load_dev  # noqa: E402
from src.a3.results_a3h import LABELS as _LABELS  # noqa: E402

# Display names come from the paper's tables (tables_a3h.NAME) so figures and tables agree
# (internal CSV labels unchanged). LaTeX-free plain strings only.
from src.a3.tables_a3h import NAME as _NAME  # noqa: E402
LABELS = dict(_LABELS, **_NAME)

FIG = ROOT / "outputs" / "a3" / "hybrid" / "figures"
RES = ROOT / "outputs" / "a3" / "hybrid" / "results"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# colour follows the system (fixed slot order of the validated palette; bars are drawn in slot order)
SYS_COL = {"Dense256": PAL[0], "proposed_final": PAL[1], "S5": PAL[2], "C4": PAL[3], "E1_minilm": PAL[4],
           "PriorTeamA3_system": PAL[5], "E1_bge": PAL[6]}
DOM_COL = {"quant": PAL[0], "law": PAL[1], "workplace": PAL[2]}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
W1, W2 = 7.7 / 2.54, 16.0 / 2.54   # ACL \columnwidth / \textwidth (inches): figures are included at 100%
FS, FS_SMALL = 8, 7   # body text / smallest text in every figure (pt, at printed size)
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": FS_SMALL,
                     "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "figure.constrained_layout.use": True, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "lines.linewidth": 1.5})
CAPTIONS = {}


def save(fig, name, caption):
    # no bbox_inches="tight": the saved canvas keeps exactly the printed size (constrained layout fits it)
    # no background rectangle: transparent PDF for the paper, white PNG for previews
    fig.savefig(FIG / f"{name}.pdf", transparent=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    CAPTIONS[name] = caption


def fig_pipeline():
    """Pipeline of the proposed system and where the non-selected candidates branch off (schematic; no numbers)."""
    from matplotlib.patches import FancyBboxPatch
    alpha = json.loads((ROOT / "outputs/a3/selection/selection.json").read_text(encoding="utf-8"))["chosen_config"]["alpha"]
    pool = pd.read_csv(RES / "efficiency.csv").pool_pairs_per_query.iloc[0]
    fig, ax = plt.subplots(figsize=(W2, 1.45))
    ax.set_xlim(-1, 107)
    ax.set_ylim(2, 28)
    ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec=INK2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS_SMALL, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2,
                                                             shrinkA=0, shrinkB=0, mutation_scale=7))
    box(0, 11, 11, 8, "Query\n(whole post)")
    box(15, 20, 17, 7, "BM25 top-100\n(starter kit)")
    box(15, 3, 17, 7, "Dense top-100\nbge-small, 256 tok.")
    box(36, 11, 12, 8, f"Union pool\n(~{pool:.0f} docs)")
    box(52, 20, 20, 7, "MiniLM cross-encoder\nlogit (zero-shot)")
    box(52, 3, 20, 7, "Dense cosine\nscore")
    box(76.5, 11, 12, 8, "per-query\nmin-max", fc="#fde6d8", ec=PAL[1])
    box(93, 11, 13, 8, f"{alpha:.1f} dense\n+ {1 - alpha:.1f} CE\n→ top-10", fc="#fde6d8", ec=PAL[1], bold=True)
    arrow(11.6, 16, 14.6, 23.5)
    arrow(11.6, 14, 14.6, 6.5)
    arrow(32.6, 23.5, 35.6, 17)
    arrow(32.6, 6.5, 35.6, 13)
    arrow(48.6, 17, 51.6, 23.5)
    arrow(48.6, 13, 51.6, 6.5)
    arrow(72.6, 23.5, 76.1, 17)
    arrow(72.6, 6.5, 76.1, 13)
    arrow(89.1, 15, 92.6, 15)
    save(fig, "fig_pipeline",
         "Pipeline of the proposed Dense+CE interpolation. Candidates come from the union of the BM25 and dense top-100 lists; the "
         "frozen dense score and the zero-shot MiniLM cross-encoder logit are min-max normalised per query and "
         "interpolated with α chosen by corrected train-CV. The non-selected LTR candidates rerank the "
         "same pool with LightGBM LambdaRank.")


def boot_ci(q: pd.DataFrame, n=S.N_BOOT, seed=S.RNG_SEED):
    """Domain-stratified bootstrap CI of the macro nDCG@10 of one system (per-query seed means)."""
    rng = np.random.default_rng(seed)
    doms = sorted(q.domain.unique())
    boot = np.zeros(n)
    for d in doms:
        v = q[q.domain == d].ndcg10.to_numpy()
        boot += v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1) / len(doms)
    return np.percentile(boot, [2.5, 97.5])


def fig_main(dev, mt):
    order = ["proposed_final", "PriorTeamA3_system", "FT_BGE_hardneg", "CE_MiniLM_k20_prior", "C4", "E1_minilm",
             "Dense512", "Dense256", "C2", "E1_bge", "CE_BGE_k20_prior", "C3", "C1", "S5", "TFIDF", "BM25_clean",
             "S3", "BM25"]
    rows = []
    for s in order:
        q = dev[dev.system == s].groupby(["query_id", "domain"]).ndcg10.mean().reset_index()
        lo, hi = boot_ci(q)
        rows.append((s, float(mt.set_index("system").loc[s, "ndcg10"]), lo, hi))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(W1, 3.6))
    for i, (s, m, lo, hi) in enumerate(rows):
        prior = s in ("PriorTeamA3_system", "FT_BGE_hardneg", "CE_MiniLM_k20_prior", "Dense512", "CE_BGE_k20_prior", "BM25_clean")
        col = PAL[1] if s == "proposed_final" else (INK2 if prior else PAL[0])
        ax.plot([lo, hi], [i, i], color=col, lw=1.2)
        ax.plot(m, i, ls="none", ms=4.5, color=col, mec="white", mew=0.8, marker="s" if prior else "o")
    dense = float(mt.set_index("system").loc["Dense256", "ndcg10"])
    ax.axvline(dense, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), [LABELS[s] for s, *_ in rows])
    ax.set_xlabel("Dev nDCG@10 (domain macro)", loc="right")
    ax.grid(axis="y", visible=False)
    ax.text(dense, len(rows) - 0.3, " Dense-256", color=INK2, fontsize=FS_SMALL, va="bottom")
    save(fig, "fig_main_results",
         "Dev nDCG@10 (macro over quant, law, workplace; 32 queries). Points: mean over seeds 42–46 for seeded "
         "systems, single run for deterministic ones; bars: 95% domain-stratified bootstrap CI over queries "
         "(10,000 resamples). Orange: proposed; grey squares: Expl. runs (our exploratory iteration; re-scored; selection possibly "
         "dev-informed); dashed: frozen Dense-256.")


def fig_domains(mt):
    syss = ["Dense256", "proposed_final", "S5", "C4", "E1_minilm", "PriorTeamA3_system"]
    t = mt.set_index("system").loc[syss]
    fig, ax = plt.subplots(figsize=(W2, 2.2))
    x = np.arange(3)
    w = 0.13
    for i, s in enumerate(syss):
        vals = [t.loc[s, f"ndcg10_{d}"] for d in ("quant", "law", "workplace")]
        ax.bar(x + (i - 2.5) * w, vals, w * 0.92, color=SYS_COL[s], label=LABELS[s], edgecolor="white", linewidth=0.5)
    ax.set_ylim(0, 0.6)
    ax.set_xticks(x, ["quant", "law", "workplace"])
    ax.set_ylabel("Dev nDCG@10")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_per_domain",
         "Per-domain dev nDCG@10 (quant n=10, law n=11, workplace n=11 queries). Seeded systems: mean over 5 seeds.")


def fig_recall():
    r = pd.read_csv(ROOT / "outputs/a3/ablations/pool_recall.csv")
    r = r[r.split == "dev"]
    pools = ["bm25@50", "dense@100", "union"]
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    x = np.arange(4)
    w = 0.26
    for i, p in enumerate(pools):
        v = r[r.pool == p].set_index("domain").recall.reindex(["quant", "law", "workplace", "macro"])
        ax.bar(x + (i - 1) * w, v, w * 0.92, color=PAL[i], label={"bm25@50": "BM25@50", "dense@100": "Dense@100", "union": "Union"}[p],
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, ["quant", "law", "workplace", "macro"])
    ax.set_ylabel("Gold recall of pool (dev)")
    ax.set_ylim(0, 1)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    q0 = r[(r.pool == "bm25@50") & (r.domain == "quant")].recall.iloc[0]
    ax.annotate(f"{q0:.2f}", (-w, q0), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=FS_SMALL, color=INK2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_pool_recall", "Recall ceiling: fraction of dev gold documents inside each candidate pool "
         "(macro = unweighted mean over domains). Deterministic.")


def fig_forest(sig):
    s = sig[sig.family == "secondary"].copy()
    s = s[s.B.isin(["S5_ref", "P_final"])].iloc[::-1]
    fig, ax = plt.subplots(figsize=(W1, 3.2))
    for i, (_, r) in enumerate(s.iterrows()):
        col = PAL[1] if r.B == "P_final" else PAL[0]
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=col, lw=1.2)
        ax.plot(r.delta_macro, i, "o", ms=4, color=col, mec="white", mew=0.7)
        if r.p_holm < 0.05:
            ax.text(r.ci_hi + 0.004, i, "*", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
    from src.a3.tables_a3h import NAME   # the names of Table 4
    ax.set_yticks(range(len(s)), [NAME[a] for a in s.A])
    ax.set_xlabel("Δ dev nDCG@10 (variant − reference)", loc="right")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))   # uncrowded ticks at print size
    ax.grid(axis="y", visible=False)
    save(fig, "fig_ablation_forest",
         "Ablations: paired Δ macro nDCG@10 on dev (32 queries) with 95% domain-stratified bootstrap CI; seeded "
         "variants use per-query means over seeds 42–46. Blue: ablations of LTR-27 (prior), retrained in the current "
         "harness; orange: variants of the proposed system. * = p_Holm < 0.05 (secondary family, sign-flip permutation test).")


def fig_learning():
    d = pd.read_csv(ROOT / "outputs/a3/ablations/a8_dev.csv")
    c = pd.read_csv(ROOT / "outputs/a3/ablations/a8_cv.csv")
    mt = pd.read_csv(RES / "main_table.csv").set_index("system")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), sharey=True)
    for ax, df, col, title, dense in ((axs[0], d, "ndcg10", "Dev", mt.loc["Dense256", "ndcg10"]),
                                      (axs[1], c, "cv_ndcg10", "Corrected train-CV", mt.loc["Dense256", "cv_ndcg10"])):
        for i, s in enumerate(["S5", "C4"]):
            g = df[df.system == s].groupby("frac")[col].agg(["mean", "std"])
            x = g.index * 73 if title == "Dev" else g.index * 73 * 0.8
            ax.errorbar(x, g["mean"], yerr=g["std"], color=SYS_COL[s], marker="o", ms=3.5, capsize=2, lw=1.5,
                        label=LABELS[s])
        ax.axhline(dense, color=INK2, ls="--", lw=0.8, label="Dense-256 (frozen, no training)")
        ax.set_title(title)
        ax.set_xlabel("# training queries" + ("" if title == "Dev" else " (per fold)"))
    axs[0].set_ylabel("nDCG@10")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    save(fig, "fig_learning_curve",
         "Learning curve: 25/50/75/100% of the training queries (domain-stratified), 3 subsamples × 5 seeds "
         "(100%: 1 × 5). Points: mean; bars: SD over subsamples × seeds. Dashed: frozen Dense-256 (no training).")


def fig_scatter(dev):
    a = dev[dev.system == "Dense256"].groupby(["query_id", "domain"]).ndcg10.mean()
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), sharex=True, sharey=True)
    for ax, s in zip(axs, ["S5", "proposed_final"]):
        b = dev[dev.system == s].groupby(["query_id", "domain"]).ndcg10.mean().reindex(a.index)
        both0 = (a == 0) & (b == 0)
        for dom, col in DOM_COL.items():
            m = (a.index.get_level_values("domain") == dom) & ~both0.to_numpy()
            ax.scatter(a[m], b[m], s=16, color=col, edgecolor="white", linewidth=0.6, label=dom, zorder=3)
        ax.scatter([0] * int(both0.sum()), [0] * int(both0.sum()), s=40, facecolor="none", edgecolor=INK2, lw=0.8, zorder=2)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls="--")
        ax.set_xlabel("Dense-256 nDCG@10")
        ax.set_title(f"{LABELS[s]} vs Dense-256\n(hollow circle at 0: {int(both0.sum())} queries, both 0)")
        ax.set_aspect("equal")
    axs[0].set_ylabel("System nDCG@10")
    axs[1].legend(loc="lower right")
    save(fig, "fig_per_query_scatter",
         "Per-query dev nDCG@10 (32 queries) of LTR-27 (prior; mean over 5 seeds) and the proposed system against Dense-256. "
         "Above the diagonal = better than dense. The hollow circle at the origin marks queries where both score 0.")


def fig_errors():
    c = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/error_counts.csv")
    c = c[c.domain == "all"].set_index("system").loc[["Dense256", "Proposed (final)", "S5"]]
    cats = ["E-RECALL", "E-RANK", "E-VOCAB", "E-TRUNC", "E-NOTATION", "E-TEMPORAL"]
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    x = np.arange(len(cats))
    w = 0.26
    for i, s in enumerate(c.index):
        ax.bar(x + (i - 1) * w, c.loc[s, cats], w * 0.92, color=SYS_COL["proposed_final" if "Prop" in s else s],
               label="Proposed" if "Prop" in s else LABELS.get(s, s), edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, cats, rotation=25, ha="right")
    ax.set_ylabel("# failing dev queries")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0.2, handlelength=1.2,
              columnspacing=1.0)   # outside the axes: never covers a bar
    ax.grid(axis="x", visible=False)
    save(fig, "fig_error_categories",
         "Automatic error categories over failing dev queries (nDCG@10 = 0; 32 queries). Labels can co-occur except "
         "E-RECALL/E-RANK, which partition the failures. LTR-27 (prior): label holds in ≥ 3 of 5 seeds. E-DUP occurred 0 times.")


def fig_shap():
    imp = pd.read_csv(RES / "feature_importance.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))   # constrained layout spaces the panels
    for ax, (m, col) in zip(axs, (("S5", SYS_COL["S5"]), ("C4", SYS_COL["C4"]))):
        t = imp[imp.model == m].nsmallest(12, "rank_shap").iloc[::-1]
        ax.barh(t.feature, t.mean_abs_shap_dev, xerr=t.shap_sd_over_seeds, color=col, height=0.7,
                error_kw={"lw": 0.7, "ecolor": INK2})
        ax.set_title(LABELS[m])
        ax.set_xlabel("mean |SHAP| on dev pool")
        ax.grid(axis="y", visible=False)
    save(fig, "fig_shap", "Exact TreeSHAP (LightGBM pred_contrib) on the dev union pool, mean |contribution| per "
         "feature; bars: mean over 5 models (seeds 42–46), whiskers: SD over seeds. Top 12 features.")


def fig_seeds(dev):
    syss = ["S5", "C1", "C2", "C3", "C4", "PriorTeamA3_system"]
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    from src.a3 import metrics
    for i, s in enumerate(syss):
        g = dev[dev.system == s]
        vals = [metrics.macro(g[g.seed == k])["macro"]["ndcg10"] for k in sorted(g.seed.unique())]
        ax.plot([i] * len(vals), vals, "o", ms=4, color=PAL[0], mec="white", mew=0.6, alpha=0.9)
        ax.plot([i - 0.25, i + 0.25], [np.mean(vals)] * 2, color=INK, lw=1.2)
    for s, ls in (("proposed_final", "-"), ("Dense256", "--")):
        v = metrics.macro(dev[dev.system == s])["macro"]["ndcg10"]
        ax.axhline(v, color=PAL[1] if s == "proposed_final" else INK2, ls=ls, lw=0.9)
        ax.text(-0.45, v + 0.002, LABELS[s], ha="left", va="bottom", fontsize=FS_SMALL, color=INK2)
    ax.set_xticks(range(len(syss)), ["LTR-27 (prior)", "LTR-27 (re-tuned)", "LTR + dense init", "Dense / LTR interp.",
                                     "LTR + CE features", "Expl. LightGBM-37"], fontsize=FS_SMALL,
                  rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Dev nDCG@10 (macro)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_seed_stability", "Seed stability: dev macro nDCG@10 per seed (42–46) for seeded systems; "
         "horizontal tick = mean. Lines: deterministic proposed system and Dense-256.")


def fig_tradeoff(mt):
    eff = pd.read_csv(RES / "efficiency.csv").set_index("system")
    lat = {"S5": eff.loc["S5", "latency_ms_per_query"], "C4": eff.loc["C4", "latency_ms_per_query"] + eff.loc["cross-encoder minilm", "latency_ms_per_query"],
           "proposed_final": eff.loc["Proposed (final)", "latency_ms_per_query"] + eff.loc["cross-encoder minilm", "latency_ms_per_query"],
           "E1_minilm": eff.loc["cross-encoder minilm", "latency_ms_per_query_dense100"],
           "E1_bge": eff.loc["cross-encoder bge", "latency_ms_per_query_dense100"]}
    m = mt.set_index("system")
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for i, (s, l) in enumerate(lat.items()):
        ax.scatter(l, m.loc[s, "ndcg10"], s=28, color=SYS_COL[s], edgecolor="white", lw=0.7, zorder=3)
        # labels stay inside the axes: left of the point for the right-hand cluster, right of it otherwise
        left = s in ("E1_minilm", "C4", "E1_bge")
        ax.annotate(LABELS[s].replace(" (zero-shot)", ""), (l, m.loc[s, "ndcg10"]), textcoords="offset points",
                    xytext=(4 if s == "C4" else (-5 if left else 5), -9 if s == "C4" else 2), ha="right" if left else "left",
                    va="top" if s == "C4" else "bottom", fontsize=FS_SMALL, color=INK)
    ax.axhline(m.loc["Dense256", "ndcg10"], color=INK2, ls="--", lw=0.8)
    ax.annotate("Dense-256 (no reranking)", (0.02, m.loc["Dense256", "ndcg10"]),
                xycoords=("axes fraction", "data"), textcoords="offset points", xytext=(0, 2.5),
                ha="left", va="bottom", fontsize=FS_SMALL, color=INK2)   # above its line
    ax.set_xscale("log")
    ax.margins(x=0.08, y=0.12)
    ax.set_xlabel("Reranking latency per query (ms, log scale)")
    ax.set_ylabel("Dev nDCG@10")
    save(fig, "fig_tradeoff", "Quality vs reranking latency per dev query, excluding first-stage retrieval (dense "
         "encoding is not measured locally). Cross-encoder time measured on a Colab T4 (fp32, median over 20 dev "
         "queries); LightGBM and interpolation on the 4-core CPU (median of 7 repeats). Dashed: Dense-256.")


def fig_cv_grid():
    g = pd.read_csv(ROOT / "outputs/a3/cv/a2_grid_old_vs_corrected.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.2), sharey=True)   # one full column
    for ax, col, title in ((axs[0], "old_recomputed", "Pool-only scoring\n(earlier system)"),
                            (axs[1], "corrected", "Corrected\n(full judgments)")):
        p = g.pivot(index="num_leaves", columns="n_estimators", values=col)
        diff = "old_minus_dense_old" if col == "old_recomputed" else "corrected_minus_dense"
        dense = float((g[col] - g[diff]).median())  # dense reference under the same scoring, from the file
        im = ax.imshow(p.to_numpy() - dense, cmap="RdBu", vmin=-0.04, vmax=0.04, aspect="auto")
        for (i, j), v in np.ndenumerate(p.to_numpy()):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=FS_SMALL,
                    color="white" if abs(v - dense) > 0.025 else INK)
        ax.set_xticks(range(p.shape[1]), p.columns)
        ax.set_yticks(range(p.shape[0]), p.index)
        ax.set_xlabel("n_estimators")
        ax.set_title(f"{title}\ndense = {dense:.3f}")
        ax.grid(False)
    axs[0].set_ylabel("num_leaves")
    cb = fig.colorbar(im, ax=axs, orientation="horizontal", shrink=0.8, aspect=30, pad=0.02)
    cb.set_label("CV nDCG@10 − dense (same scoring)")
    save(fig, "fig_cv_grid_old_vs_corrected",
         "Hyperparameter grid of our earlier system (LTR-27, 50 negatives, seed 42) under its pool-only CV scoring "
         "(left; pool-only qrels, queries without in-pool gold dropped) and the corrected CV (right; full official "
         "qrels, domain-macro per fold, 73 queries). Cell text = raw CV nDCG@10; colour = difference from dense under "
         "the same scoring (blue = better than dense). 3/12 configurations beat dense under pool-only scoring, 0/12 "
         "under the corrected one.")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    dev = load_dev()
    mt = pd.read_csv(RES / "main_table.csv")
    sig = pd.read_csv(RES / "significance.csv")
    fig_pipeline()
    fig_main(dev, mt)
    fig_domains(mt)
    fig_recall()
    fig_forest(sig)
    fig_learning()
    fig_scatter(dev)
    fig_errors()
    fig_shap()
    fig_seeds(dev)
    fig_tradeoff(mt)
    fig_cv_grid()
    md = ["# A3 (hybrid) figure captions", "", "Generated by `src/a3/make_figures_a3h.py` from the output files.", ""]
    md += [f"- **{k}**: {v}" for k, v in CAPTIONS.items()]
    (FIG / "captions.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump(CAPTIONS, open(FIG / "captions.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(CAPTIONS)} figures")


if __name__ == "__main__":
    main()
