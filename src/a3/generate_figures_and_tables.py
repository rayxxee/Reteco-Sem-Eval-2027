"""
src/a3/generate_figures_and_tables.py
Prompt 13: Generate 7 publication-grade figures (.pdf + 300-DPI .png),
6 booktabs LaTeX tables, and letters-only report/a3/numbers.tex macros
from authoritative Assignment 3 CSV/parquet/JSON outputs.
"""
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

TABLE_DIR = ROOT / "outputs" / "a3" / "tables"
PRED_DIR = ROOT / "outputs" / "a3" / "predictions"
CKPT_DIR = ROOT / "outputs" / "a3" / "checkpoints"
OUT_FIG_DIR = ROOT / "outputs" / "a3" / "figures"
REP_DIR = ROOT / "report" / "a3"
REP_FIG_DIR = REP_DIR / "figures"
REP_TAB_DIR = REP_DIR / "tables"

for d in (OUT_FIG_DIR, REP_FIG_DIR, REP_TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "gray": "#666666",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_rep = REP_FIG_DIR / f"{stem}.pdf"
    png_rep = REP_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_rep, bbox_inches="tight", dpi=300)
    fig.savefig(png_rep, bbox_inches="tight", dpi=300)
    shutil.copy2(pdf_rep, OUT_FIG_DIR / f"{stem}.pdf")
    shutil.copy2(png_rep, OUT_FIG_DIR / f"{stem}.png")
    plt.close(fig)


def tex_escape(text: str) -> str:
    s = str(text)
    s = s.replace("\\", "\\textbackslash{}")
    s = s.replace("&", "\\&")
    s = s.replace("%", "\\%")
    s = s.replace("#", "\\#")
    s = s.replace("_", "\\_")
    s = s.replace("±", "$\\pm$")
    s = s.replace("Δ", "$\\Delta$")
    s = s.replace("~", "$\\sim$")
    return s


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) <= 1 or np.allclose(arr, arr[0]):
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    bmeans = arr[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return mean, float(lo), float(hi)


def fig1_domain_bars(pq_df: pd.DataFrame) -> None:
    systems = [
        ("BM25-Raw (StarterKit, A2)", "BM25-Raw", OKABE_ITO["gray"]),
        ("BM25-Clean (noHTML+SW)", "BM25-Clean", OKABE_ITO["skyblue"]),
        ("A2 Proposed-512 (LambdaRank)", "A2 Prop-512", OKABE_ITO["orange"]),
        ("Frozen Dense-512 (bge-small)", "Frozen Dense-512", OKABE_ITO["blue"]),
        ("CE (MiniLM-L-6-v2) top-20", "CE MiniLM@20", OKABE_ITO["purple"]),
        ("Fine-Tuned BGE (Temporal Hard Negs)", "FT BGE (HN)", OKABE_ITO["yellow"]),
        ("Proposed-A3 Full (5-group LambdaRank)", "Proposed-A3 Full", OKABE_ITO["green"]),
    ]
    domains = ["quant", "law", "workplace"]
    dom_labels = ["Quant ($n$=10)", "Law ($n$=11)", "Workplace ($n$=11)"]

    # Average over seeds per query first so n=10/11 represents query-level CI
    pq_mean = pq_df.groupby(["system", "domain", "qid"], as_index=False)["ndcg_cut_10"].mean()

    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    x = np.arange(len(domains))
    width = 0.115
    offsets = (np.arange(len(systems)) - (len(systems) - 1) / 2.0) * width

    for i, (sys_key, label, color) in enumerate(systems):
        means, err_lo, err_hi = [], [], []
        for dom in domains:
            sub = pq_mean[(pq_mean["system"] == sys_key) & (pq_mean["domain"] == dom)]["ndcg_cut_10"].values
            m, lo, hi = bootstrap_mean_ci(sub, seed=42 + i)
            means.append(m)
            err_lo.append(max(0.0, m - lo))
            err_hi.append(max(0.0, hi - m))
        edge = "#222222" if color == OKABE_ITO["yellow"] else "none"
        bars = ax.bar(
            x + offsets[i], means, width=width * 0.94, label=label, color=color,
            edgecolor=edge, linewidth=0.6, yerr=[err_lo, err_hi],
            error_kw={"elinewidth": 0.9, "capsize": 2.0, "ecolor": "#333333"},
        )
        if sys_key == "Proposed-A3 Full (5-group LambdaRank)":
            for b, m in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2.0, m + 0.018, f"{m:.3f}",
                        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#111111")

    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("Mean nDCG@10 (95% query bootstrap CI)")
    ax.set_ylim(0, 0.72)
    ax.set_title("Per-Domain Retrieval Effectiveness Across Key Model Tiers (Dev, 32 Queries)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper left", frameon=True, framealpha=0.92)
    save_fig(fig, "fig1_domain_bars")


def fig2_seed_variance(pq_df: pd.DataFrame, main_df: pd.DataFrame) -> None:
    stoch_systems = [
        ("A2 Proposed-256 (LambdaRank)", "A2 Prop-256", OKABE_ITO["gray"]),
        ("A2 Proposed-512 (LambdaRank)", "A2 Prop-512", OKABE_ITO["orange"]),
        ("Proposed-A3 Stage-1 (Interp alpha=0.3)", "A3 Stage-1", OKABE_ITO["skyblue"]),
        ("Proposed-A3 Residual (Dense-512)", "A3 Residual", OKABE_ITO["blue"]),
        ("Proposed-A3 Residual + TempParse", "A3 Res+Temp", OKABE_ITO["purple"]),
        ("LambdaRank + MiniLM CE", "LR + MiniLM CE", OKABE_ITO["vermillion"]),
        ("Fine-Tuned BGE (Random Neg Control)", "FT BGE (Rand)", OKABE_ITO["yellow"]),
        ("Fine-Tuned BGE (Temporal Hard Negs)", "FT BGE (Hard)", "#117733"),
        ("Proposed-A3 Full (5-group LambdaRank)", "Proposed-A3 Full", OKABE_ITO["green"]),
    ]

    # Domain-macro per (system, seed)
    dom_means = pq_df.groupby(["system", "seed", "domain"], as_index=False)["ndcg_cut_10"].mean()
    seed_macros = dom_means.groupby(["system", "seed"], as_index=False)["ndcg_cut_10"].mean()

    m_idx = main_df.set_index("system")
    dense_ref = float(m_idx.loc["Frozen Dense-512 (bge-small)", "macro_ndcg10_mean"])
    ce_ref = float(m_idx.loc["CE (MiniLM-L-6-v2) top-20", "macro_ndcg10_mean"])

    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    data_lists, labels, colors = [], [], []
    for sys_key, lbl, col in stoch_systems:
        vals = seed_macros[seed_macros["system"] == sys_key]["ndcg_cut_10"].values
        data_lists.append(vals)
        labels.append(lbl)
        colors.append(col)

    bp = ax.boxplot(
        data_lists, patch_artist=True, widths=0.52, showfliers=False,
        medianprops={"color": "#000000", "linewidth": 1.6},
        whiskerprops={"color": "#444444", "linewidth": 1.0},
        capprops={"color": "#444444", "linewidth": 1.0},
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.62)
        patch.set_edgecolor("#222222")

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data_lists, start=1):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full_like(vals, idx, dtype=float) + jitter, vals,
                   color="#111111", s=22, zorder=4, alpha=0.85)

    ax.axhline(dense_ref, color=OKABE_ITO["blue"], linestyle="--", linewidth=1.3,
               label=f"Frozen Dense-512 ({dense_ref:.4f}, det.)")
    ax.axhline(ce_ref, color=OKABE_ITO["purple"], linestyle=":", linewidth=1.5,
               label=f"CE MiniLM top-20 ({ce_ref:.4f}, det.)")

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Dev Macro nDCG@10 (per seed)")
    ax.set_ylim(0.15, 0.34)
    ax.set_title("Multi-Seed Stability Across Stochastic Rerankers (5 Seeds) and Contrastive FT (3 Seeds)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    save_fig(fig, "fig2_seed_variance")


def fig3_ablation_forest(abl_df: pd.DataFrame) -> None:
    sub = abl_df.iloc[1:].copy()  # exclude reference row
    sub = sub.iloc[::-1].reset_index(drop=True)  # top-to-bottom order

    color_map = {
        "consistent": OKABE_ITO["vermillion"],
        "weak": OKABE_ITO["orange"],
        "within-noise": OKABE_ITO["skyblue"],
        "negative": OKABE_ITO["green"],
    }

    deltas = sub["delta_vs_full"].astype(float).values
    ci_lo = sub["ci_low"].astype(float).values
    ci_hi = sub["ci_high"].astype(float).values
    labels = sub["ablation"].tolist()
    classes = sub["label"].tolist()

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(sub))
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=1)

    for idx, (d, lo, hi, lbl, cls) in enumerate(zip(deltas, ci_lo, ci_hi, labels, classes)):
        col = color_map.get(cls, OKABE_ITO["gray"])
        ax.errorbar(
            d, idx, xerr=[[d - lo], [hi - d]], fmt="o", color=col,
            ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6.5, zorder=3,
        )
        ax.text(max(hi, d) + 0.004, idx, f"{d:+.4f} ({cls})", va="center", fontsize=7.8, color="#222222")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(r"$\Delta$ Macro nDCG@10 vs. Proposed-A3 Full (95% stratified bootstrap CI)")
    ax.set_xlim(-0.165, 0.068)
    ax.set_title("5-Seed Ablation Deltas and Classification (Full Proposed-A3 = 0.3105)")
    ax.xaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    handles = [
        plt.Line2D([0], [0], marker="o", color=c, lw=1.8, markersize=6, label=k)
        for k, c in color_map.items()
    ]
    ax.legend(handles=handles, loc="lower left", ncol=2, frameon=True, framealpha=0.92)
    save_fig(fig, "fig3_ablation_forest")


def fig4_pareto_latency(trade_df: pd.DataFrame) -> None:
    df = trade_df.copy()
    df["lat"] = df["query_latency_ms"].astype(float)
    df["ndcg"] = df["macro_ndcg10"].astype(float)
    df["is_gpu"] = df["gpu_required"].str.startswith("Yes")

    short_names = {
        "Random Baseline": "Random",
        "BM25-Raw (StarterKit, A2)": "BM25-Raw",
        "BM25-Clean (noHTML+SW)": "BM25-Clean",
        "TF-IDF": "TF-IDF",
        "Classical LGBM (BM25-Clean@50)": "Classical LGBM",
        "Frozen Dense-256 (bge-small)": "Dense-256",
        "Frozen Dense-512 (bge-small)": "Dense-512",
        "RRF-Clean512 (BM25-Clean + Dense-512)": "RRF-Clean512",
        "A2 Proposed-512 (LambdaRank)": "A2 Prop-512",
        "Proposed-A3 Residual (Dense-512)": "A3 Residual",
        "Dense-512 + Hard Temporal Filter (tol=0)": "Dense+TempFilter",
        "CE (bge-reranker-base) top-30": "BGE-Rerank@30 (GPU)",
        "CE (MiniLM-L-6-v2) top-20": "MiniLM-CE@20",
        "Fine-Tuned BGE (Temporal Hard Negs)": "FT BGE (Hard)",
        "Proposed-A3 Full (5-group LambdaRank)": "Proposed-A3 Full",
    }

    # Compute accuracy-latency Pareto frontier (higher nDCG, lower latency)
    pts = df[["system", "lat", "ndcg"]].sort_values(["lat", "ndcg"], ascending=[True, False])
    pareto_x, pareto_y, best_y = [], [], -1.0
    for _, row in pts.iterrows():
        if row["ndcg"] > best_y + 1e-9:
            pareto_x.append(row["lat"])
            pareto_y.append(row["ndcg"])
            best_y = row["ndcg"]

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.plot(pareto_x, pareto_y, linestyle="--", color=OKABE_ITO["green"], linewidth=1.4,
            alpha=0.8, label="Pareto Frontier", zorder=2)

    cpu_df = df[~df["is_gpu"]]
    gpu_df = df[df["is_gpu"]]
    ax.scatter(cpu_df["lat"], cpu_df["ndcg"], color=OKABE_ITO["blue"], s=58, marker="o",
               edgecolor="#111111", linewidth=0.6, label="CPU-only online", zorder=3)
    ax.scatter(gpu_df["lat"], gpu_df["ndcg"], color=OKABE_ITO["vermillion"], s=64, marker="^",
               edgecolor="#111111", linewidth=0.6, label="GPU used (encode/FT/rerank)", zorder=3)

    # Custom text offsets to eliminate collisions
    offsets = {
        "Random Baseline": (8, 5),
        "BM25-Raw (StarterKit, A2)": (-18, 11),
        "BM25-Clean (noHTML+SW)": (-64, -12),
        "TF-IDF": (-36, 7),
        "Classical LGBM (BM25-Clean@50)": (-42, -16),
        "Frozen Dense-256 (bge-small)": (-62, -10),
        "Frozen Dense-512 (bge-small)": (8, -8),
        "RRF-Clean512 (BM25-Clean + Dense-512)": (8, 3),
        "A2 Proposed-512 (LambdaRank)": (8, -9),
        "Proposed-A3 Residual (Dense-512)": (-82, -10),
        "Dense-512 + Hard Temporal Filter (tol=0)": (8, 3),
        "CE (bge-reranker-base) top-30": (-95, -14),
        "CE (MiniLM-L-6-v2) top-20": (-74, -14),
        "Fine-Tuned BGE (Temporal Hard Negs)": (-15, 11),
        "Proposed-A3 Full (5-group LambdaRank)": (-96, 8),
    }
    for _, row in df.iterrows():
        s = row["system"]
        dx, dy = offsets.get(s, (6, 4))
        fw = "bold" if "Proposed-A3 Full" in s or "Fine-Tuned BGE" in s else "normal"
        ax.annotate(short_names.get(s, s), (row["lat"], row["ndcg"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.5, fontweight=fw)

    ax.set_xscale("log")
    ax.set_xlabel("Online Query-Time Latency (ms / query, log scale)")
    ax.set_ylabel("Dev Macro nDCG@10")
    ax.set_ylim(-0.02, 0.365)
    ax.set_xlim(0.2, 16000)
    ax.set_title("Effectiveness vs. Online Query Latency Pareto Tradeoff")
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)
    save_fig(fig, "fig4_pareto_latency")


def fig5_recall_vs_ndcg(main_df: pd.DataFrame) -> None:
    keys = [
        ("BM25-Raw (StarterKit, A2)", "BM25-Raw", OKABE_ITO["gray"], (6, 4)),
        ("BM25-Clean (noHTML+SW)", "BM25-Clean", OKABE_ITO["skyblue"], (6, -10)),
        ("TF-IDF", "TF-IDF", OKABE_ITO["skyblue"], (6, 6)),
        ("RRF-Clean512 (BM25-Clean + Dense-512)", "RRF-Clean512", OKABE_ITO["orange"], (-72, -12)),
        ("A2 Proposed-512 (LambdaRank)", "A2 Prop-512", OKABE_ITO["orange"], (-65, -14)),
        ("Frozen Dense-256 (bge-small)", "Dense-256", OKABE_ITO["blue"], (6, -10)),
        ("Frozen Dense-512 (bge-small)", "Dense-512", OKABE_ITO["blue"], (-62, -10)),
        ("CE (MiniLM-L-6-v2) top-20", "CE MiniLM@20", OKABE_ITO["purple"], (-76, -3)),
        ("Proposed-A3 Full (5-group LambdaRank)", "Proposed-A3 Full", OKABE_ITO["green"], (-88, 9)),
        ("Fine-Tuned BGE (Random Neg Control)", "FT BGE (Rand)", OKABE_ITO["yellow"], (6, -11)),
        ("Fine-Tuned BGE (Temporal Hard Negs)", "FT BGE (Hard)", "#117733", (-82, 9)),
    ]
    m = main_df.set_index("system")
    fig, ax = plt.subplots(figsize=(7.6, 4.0))

    # Also plot Clean-Union-512 candidate ceiling reference
    ax.axvline(0.7177, color=OKABE_ITO["orange"], linestyle=":", linewidth=1.2,
               label="Clean-Union-512 Pool Recall@100 (0.7177)")

    for sys_key, lbl, col, (dx, dy) in keys:
        r100 = float(m.loc[sys_key, "recall_100"])
        ndcg = float(m.loc[sys_key, "macro_ndcg10_mean"])
        edge = "#111111"
        size = 85 if "Proposed-A3 Full" in sys_key or "Hard Negs" in sys_key else 60
        ax.scatter(r100, ndcg, color=col, s=size, edgecolor=edge, linewidth=0.7, zorder=3)
        fw = "bold" if "Proposed-A3 Full" in sys_key or "Hard Negs" in sys_key else "normal"
        ax.annotate(lbl, (r100, ndcg), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.8, fontweight=fw)

    ax.set_xlabel("Candidate Pool / Top-100 Gold Recall (Recall@100)")
    ax.set_ylabel("Dev Macro nDCG@10")
    ax.set_xlim(0.14, 0.85)
    ax.set_ylim(0.0, 0.36)
    ax.set_title("First-Stage Recall Ceiling vs. Top-10 Ranking Effectiveness")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94)
    save_fig(fig, "fig5_recall_vs_ndcg")


def fig6_error_taxonomy(err_df: pd.DataFrame) -> None:
    cats = ["pool_miss", "lexical_semantic_gap", "temporal_mismatch", "partial_gold"]
    cat_labels = {
        "pool_miss": "Pool Miss",
        "lexical_semantic_gap": "Lexical-Semantic Gap",
        "temporal_mismatch": "Temporal Mismatch",
        "partial_gold": "Partial Gold",
    }
    cat_colors = {
        "pool_miss": OKABE_ITO["vermillion"],
        "lexical_semantic_gap": OKABE_ITO["blue"],
        "temporal_mismatch": OKABE_ITO["orange"],
        "partial_gold": OKABE_ITO["purple"],
    }
    domains = ["quant", "law", "workplace"]
    systems = ["Proposed-A3 Full", "Frozen Dense-512"]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    x = np.arange(len(domains))

    for ax, sys_name in zip(axes, systems):
        sub = err_df[err_df["system"] == sys_name].set_index("category")
        bottom = np.zeros(len(domains))
        for cat in cats:
            vals = np.array(
                [int(sub.loc[cat, f"{d}_count"]) if cat in sub.index else 0 for d in domains],
                dtype=float,
            )
            ax.bar(x, vals, bottom=bottom, width=0.52, label=cat_labels[cat],
                   color=cat_colors[cat], edgecolor="#222222", linewidth=0.5)
            for j, v in enumerate(vals):
                if v >= 1:
                    ax.text(x[j], bottom[j] + v / 2.0, f"{int(v)}", ha="center", va="center",
                            color="white", fontsize=8.5, fontweight="bold")
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(["Quant\n($n$=10)", "Law\n($n$=11)", "Workplace\n($n$=11)"])
        ax.set_title(f"{sys_name}\n(14/32 failed queries, nDCG@10 < 0.1)")
        ax.yaxis.grid(True, linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Failed Queries Count")
    axes[0].set_ylim(0, 8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig6_error_taxonomy")


def fig7_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec="#222222"):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                             facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center",
                fontsize=7.3, color="#222222")

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "#333333"})
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.3, label, ha="center", va="bottom",
                    fontsize=7.1, color="#333333")

    # Main 2-stage flow
    draw_box(2, 23, 15, 13, "Query + Corpus", "RETECO v1.1\n104.7k docs (3 dom)", "#EEF4FA")
    draw_box(22, 26, 20, 13, "Stage 1: Bi-Encoder", "Frozen BGE-small-512\nTop-100 Pool (R@100=0.625)", "#DCEAF7")
    draw_box(22, 6, 20, 13, "Temporal + Lexical", "Regex + spaCy DATE (5)\nBM25-Clean + TFIDF (13)", "#FFF3D6")
    draw_box(47, 26, 20, 13, "Stage 1b: Cross-Enc.", "MiniLM-L-6-v2 Top-50\n(4 CE features, 0.3032)", "#EFE2F5")
    draw_box(47, 6, 20, 13, "5-Group Matrix", "37 Leakage-Free Feats\n(Dense/Lex/Temp/Parse/CE)", "#E3F5EC")
    draw_box(73, 21, 24, 15, "Stage 2: LambdaRank", "Regularized LightGBM\n(leaves=7, reg=5, 18 trees)\nDev nDCG@10 = 0.3105", "#CDECD9", ec=OKABE_ITO["green"])
    draw_box(73, 4, 24, 11, "Parallel Track: FT BGE", "A100 Contrastive Hard Negs\nR@100=0.7838 | nDCG=0.3059", "#FDE8DF", ec=OKABE_ITO["vermillion"])

    draw_arrow(17.6, 31, 21.4, 32.5)
    draw_arrow(17.6, 25, 21.4, 13.5)
    draw_arrow(42.6, 32.5, 46.4, 32.5)
    draw_arrow(57.0, 25.4, 57.0, 19.6)
    draw_arrow(42.6, 12.5, 46.4, 12.5)
    draw_arrow(67.6, 12.5, 72.4, 25.5)
    draw_arrow(67.6, 32.5, 72.4, 30.0)
    draw_arrow(32.0, 25.4, 32.0, 19.6, "")

    ax.set_title("RETECO Assignment 3 Two-Stage Retrieval-and-Reranking Architecture + Contrastive FT Track",
                 fontsize=10.0, fontweight="bold", pad=6)
    save_fig(fig, "fig7_architecture")


def write_booktabs_tables(
    main_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    scale_df: pd.DataFrame,
    scale_dom_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    err_df: pd.DataFrame,
) -> None:
    # 1. tab_main_results.tex (selected representative rows covering every category)
    keep_systems = [
        "Random Baseline",
        "BM25-Raw (StarterKit, A2)",
        "BM25-Clean (noHTML+SW)",
        "TF-IDF",
        "Classical LGBM (BM25-Clean@50)",
        "Frozen Dense-256 (bge-small)",
        "Frozen Dense-512 (bge-small)",
        "RRF-Clean512 (BM25-Clean + Dense-512)",
        "A2 Proposed-512 (LambdaRank)",
        "Proposed-A3 Stage-1 (Interp alpha=0.3)",
        "Proposed-A3 Residual (Dense-512)",
        "Dense-512 + Hard Temporal Filter (tol=0)",
        "CE (bge-reranker-base) top-30",
        "CE (MiniLM-L-6-v2) top-20",
        "LambdaRank + MiniLM CE",
        "Fine-Tuned BGE (Random Neg Control)",
        "Fine-Tuned BGE (Temporal Hard Negs)",
        "Proposed-A3 Full (5-group LambdaRank)",
    ]
    m_idx = main_df.set_index("system")
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main dev results across 3 primary domains (\\texttt{quant}, \\texttt{law}, \\texttt{workplace}; 32 queries). Multi-seed runs report mean $\\pm$ std over 5 seeds (42--46) or 3 seeds (42--44 for contrastive FT). Best per-column value is \\textbf{bolded}.}",
        "\\label{tab:main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "\\textbf{System} & \\textbf{Category} & \\textbf{Quant} & \\textbf{Law} & \\textbf{Work.} & \\textbf{Macro nDCG@10} & \\textbf{R@10} & \\textbf{R@100} & \\textbf{MAP@10} & \\textbf{MRR} \\\\",
        "\\midrule",
    ]
    sub_main = m_idx.loc[keep_systems]
    best_q = sub_main["quant_ndcg10"].astype(float).max()
    best_l = sub_main["law_ndcg10"].astype(float).max()
    best_w = sub_main["workplace_ndcg10"].astype(float).max()
    best_m = sub_main["macro_ndcg10_mean"].astype(float).max()
    best_r10 = sub_main["recall_10"].astype(float).max()
    best_r100 = sub_main["recall_100"].astype(float).max()
    best_map = sub_main["map_10"].astype(float).max()
    best_mrr = sub_main["mrr"].astype(float).max()

    def fmt_b(val: float, best: float, extra: str = "") -> str:
        s = f"{val:.4f}{extra}"
        return f"\\textbf{{{s}}}" if abs(val - best) < 1e-6 else s

    for sys_name in keep_systems:
        r = m_idx.loc[sys_name]
        if sys_name in ("Proposed-A3 Stage-1 (Interp alpha=0.3)", "CE (bge-reranker-base) top-30"):
            pass
        if sys_name == "Frozen Dense-256 (bge-small)":
            lines.append("\\midrule")
        elif sys_name == "Proposed-A3 Stage-1 (Interp alpha=0.3)":
            lines.append("\\midrule")
        elif sys_name == "CE (bge-reranker-base) top-30":
            lines.append("\\midrule")
        q_v, l_v, w_v = float(r["quant_ndcg10"]), float(r["law_ndcg10"]), float(r["workplace_ndcg10"])
        mac_v, std_v = float(r["macro_ndcg10_mean"]), float(r["macro_ndcg10_std"])
        r10_v, r100_v = float(r["recall_10"]), float(r["recall_100"])
        map_v, mrr_v = float(r["map_10"]), float(r["mrr"])
        mac_str = fmt_b(mac_v, best_m, f" $\\pm$ {std_v:.4f}" if "seeds" in str(r["stochasticity"]) else "")
        row_tex = (
            f"{tex_escape(sys_name)} & {tex_escape(r['category'])} & "
            f"{fmt_b(q_v, best_q)} & {fmt_b(l_v, best_l)} & {fmt_b(w_v, best_w)} & "
            f"{mac_str} & {fmt_b(r10_v, best_r10)} & {fmt_b(r100_v, best_r100)} & "
            f"{fmt_b(map_v, best_map)} & {fmt_b(mrr_v, best_mrr)} \\\\"
        )
        lines.append(row_tex)
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (REP_TAB_DIR / "tab_main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. tab_ablations.tex
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{5-seed ablation study on \\texttt{Proposed-A3 Full} with domain-stratified 10,000-resample 95\\% bootstrap CIs. Pool Recall reports candidate coverage ceiling at $k=100$.}",
        "\\label{tab:ablations}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "\\textbf{Ablation Variant} & \\textbf{Type} & \\textbf{Pool Recall} & \\textbf{Macro nDCG@10} & $\\Delta$ \\textbf{vs. Full} & \\textbf{95\\% Bootstrap CI} & \\textbf{Classification} \\\\",
        "\\midrule",
    ]
    for i, r in abl_df.iterrows():
        if i in (1, 6, 8, 9, 11):
            lines.append("\\midrule")
        ci_str = f"[{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}]"
        mac_str = f"{float(r['macro_ndcg10']):.4f} $\\pm$ {float(r['macro_std']):.4f}"
        d_str = f"{float(r['delta_vs_full']):+.4f}" if i > 0 else "0.0000"
        lines.append(
            f"{tex_escape(r['ablation'])} & {tex_escape(r['group_type'])} & "
            f"{float(r['pool_recall']):.4f} & {mac_str} & {d_str} & {ci_str} & \\texttt{{{tex_escape(r['label'])}}} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (REP_TAB_DIR / "tab_ablations.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. tab_significance.tex
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Paired significance tests ($n=32$ dev queries, 10,000 sign-flip permutations, 10,000 bootstrap resamples, Holm-Bonferroni correction across 14 pairs). MDE denotes 80\\%-power minimum detectable effect.}",
        "\\label{tab:significance}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{System A} & \\textbf{System B} & $\\Delta$ \\textbf{Macro} & \\textbf{95\\% CI} & $d_z$ & $p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & \\textbf{W/T/L} & \\textbf{MDE (Holm)} \\\\",
        "\\midrule",
    ]
    for i, r in sig_df.iterrows():
        if i == 12:
            lines.append("\\midrule")
        ci_str = f"[{float(r['ci95_low']):+.4f}, {float(r['ci95_high']):+.4f}]"
        wtl = f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}"
        p_h = float(r["p_holm"])
        ph_str = f"\\textbf{{{p_h:.4f}}}" if p_h < 0.05 else f"{p_h:.4f}"
        lines.append(
            f"{tex_escape(r['system_a'])} & {tex_escape(r['system_b'])} & "
            f"{float(r['macro_delta']):+.4f} & {ci_str} & {float(r['cohens_dz']):+.3f} & "
            f"{float(r['p_raw_10k']):.4f} & {ph_str} & {wtl} & {float(r['mde_holm_pwr80']):.4f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (REP_TAB_DIR / "tab_significance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. tab_scale_6domains.tex
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Partial 6-domain scaling results (69 dev queries, 215,878 corpus docs) vs. Official Lucene BM25 on the identical 6-domain slice (0.0950) and 13-domain reference (0.1147).}",
        "\\label{tab:scale_6domains}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{System} & \\textbf{Macro nDCG@10} & \\textbf{R@10} & \\textbf{R@100} & \\textbf{MAP@10} & \\textbf{MRR} & $\\Delta$ \\textbf{BM25-6D} & $\\Delta$ \\textbf{BM25-13D} \\\\",
        "\\midrule",
    ]
    for _, r in scale_df.iterrows():
        lines.append(
            f"{tex_escape(r['system'])} & {tex_escape(r['macro_ndcg10'])} & {tex_escape(r['recall_10'])} & "
            f"{tex_escape(r['recall_100'])} & {tex_escape(r['map_10'])} & {tex_escape(r['mrr'])} & "
            f"{tex_escape(r['delta_vs_bm25_6d'])} & {tex_escape(r['delta_vs_bm25_13d'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (REP_TAB_DIR / "tab_scale_6domains.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. tab_tradeoffs.tex
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Accuracy, interpretability, and compute cost tradeoffs across representative internal tiers. Query latency measures online query-time scoring/reranking excluding one-time offline corpus encoding.}",
        "\\label{tab:tradeoffs}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "\\textbf{System} & \\textbf{Tier} & \\textbf{Macro nDCG@10} & \\textbf{Online ms/q} & \\textbf{Peak RAM (MB)} & \\textbf{GPU Req.} & \\textbf{Interpretability} \\\\",
        "\\midrule",
    ]
    for _, r in trade_df.iterrows():
        lines.append(
            f"{tex_escape(r['system'])} & {tex_escape(r['tier'])} & {float(r['macro_ndcg10']):.4f} & "
            f"{float(r['query_latency_ms']):.1f} & {float(r['peak_ram_mb']):.1f} & "
            f"{tex_escape(r['gpu_required'])} & {tex_escape(r['interpretability'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    (REP_TAB_DIR / "tab_tradeoffs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 6. tab_errors.tex
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Failure taxonomy counts (dev queries with nDCG@10 $< 0.1$) across \\texttt{quant}, \\texttt{law}, and \\texttt{workplace}.}",
        "\\label{tab:errors}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\textbf{System} & \\textbf{Category} & \\textbf{Count (\\%)} & \\textbf{Q/L/W} & \\textbf{FP@3} & \\textbf{FN$>$10} \\\\",
        "\\midrule",
    ]
    for i, r in err_df.iterrows():
        if i == 4:
            lines.append("\\midrule")
        qlw = f"{int(r['quant_count'])}/{int(r['law_count'])}/{int(r['workplace_count'])}"
        lines.append(
            f"{tex_escape(r['system'])} & \\texttt{{{tex_escape(r['category'])}}} & "
            f"{int(r['total_count'])} ({float(r['pct_of_failures']):.1f}\\%) & {qlw} & "
            f"{int(r['fp_top3_total'])} & {int(r['fn_outside_top10_total'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (REP_TAB_DIR / "tab_errors.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_numbers_tex(
    main_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    tau_df: pd.DataFrame,
    scale_df: pd.DataFrame,
    scale_dom_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    err_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    ce_df: pd.DataFrame,
    ft_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    meta: dict,
) -> None:
    m = main_df.set_index("system")
    abl = abl_df.set_index("ablation")
    sig = sig_df[sig_df["system_a"] == "Proposed-A3 Full (5-group LambdaRank)"].set_index("system_b")
    tau = tau_df.set_index(tau_df.columns[0])
    sc = scale_df.set_index("system")
    tr = trade_df.set_index("system")
    ce = ce_df.set_index("system")
    ft = ft_df.set_index("variant")
    cand = cand_df.set_index(["split", "domain"])

    prop = m.loc["Proposed-A3 Full (5-group LambdaRank)"]
    dense = m.loc["Frozen Dense-512 (bge-small)"]
    dense256 = m.loc["Frozen Dense-256 (bge-small)"]
    bm_raw = m.loc["BM25-Raw (StarterKit, A2)"]
    bm_clean = m.loc["BM25-Clean (noHTML+SW)"]
    tfidf = m.loc["TF-IDF"]
    cl_raw = m.loc["Classical LGBM (BM25-Raw@50)"]
    cl_clean = m.loc["Classical LGBM (BM25-Clean@50)"]
    rrf_raw = m.loc["RRF (BM25-Raw + Dense-256, A2)"]
    rrf_clean = m.loc["RRF-Clean512 (BM25-Clean + Dense-512)"]
    a2_256 = m.loc["A2 Proposed-256 (LambdaRank)"]
    a2_512 = m.loc["A2 Proposed-512 (LambdaRank)"]
    st1 = m.loc["Proposed-A3 Stage-1 (Interp alpha=0.3)"]
    res = m.loc["Proposed-A3 Residual (Dense-512)"]
    restp = m.loc["Proposed-A3 Residual + TempParse"]
    htf = m.loc["Dense-512 + Hard Temporal Filter (tol=0)"]
    ce_m20 = m.loc["CE (MiniLM-L-6-v2) top-20"]
    ce_m30 = m.loc["CE (MiniLM-L-6-v2) top-30"]
    ce_m50 = m.loc["CE (MiniLM-L-6-v2) top-50"]
    ce_b20 = m.loc["CE (bge-reranker-base) top-20"]
    ce_b30 = m.loc["CE (bge-reranker-base) top-30"]
    ce_b50 = m.loc["CE (bge-reranker-base) top-50"]
    lr_m = m.loc["LambdaRank + MiniLM CE"]
    lr_both = m.loc["LambdaRank + Both CE"]
    ft_rand = m.loc["Fine-Tuned BGE (Random Neg Control)"]
    ft_hard = m.loc["Fine-Tuned BGE (Temporal Hard Negs)"]

    best_cv = meta["best_cv_config"]
    err_prop = err_df[err_df["system"] == "Proposed-A3 Full"].set_index("category")
    err_dense = err_df[err_df["system"] == "Frozen Dense-512"].set_index("category")

    # Helper to extract sig row safely
    s_dense = sig.loc["Frozen Dense-512 (bge-small)"]
    s_dense256 = sig.loc["Frozen Dense-256 (bge-small)"]
    s_bm_raw = sig.loc["BM25-Raw (StarterKit, A2)"]
    s_bm_clean = sig.loc["BM25-Clean (noHTML+SW)"]
    s_tfidf = sig.loc["TF-IDF"]
    s_cl = sig.loc["Classical LGBM (BM25-Clean@50)"]
    s_rrf = sig.loc["RRF-Clean512 (BM25-Clean + Dense-512)"]
    s_a2256 = sig.loc["A2 Proposed-256 (LambdaRank)"]
    s_a2512 = sig.loc["A2 Proposed-512 (LambdaRank)"]
    s_ce20 = sig.loc["CE (MiniLM-L-6-v2) top-20"]
    s_fthn = sig.loc["Fine-Tuned BGE (Temporal Hard Negs)"]
    s_fthn_vs_d = sig_df[
        (sig_df["system_a"] == "Fine-Tuned BGE (Temporal Hard Negs)")
        & (sig_df["system_b"] == "Frozen Dense-512 (bge-small)")
    ].iloc[0]

    macros: Dict[str, str] = {
        # Corpus & protocol counts
        "AthreeNumDomainsPrimary": "3",
        "AthreeNumDomainsScale": "6",
        "AthreeNumDomainsFull": "13",
        "AthreePrimaryDocs": "104,734",
        "AthreeScaleDocs": "215,878",
        "AthreeTrainQueries": "73",
        "AthreeDevQueries": "32",
        "AthreeScaleDevQueries": "69",
        "AthreeFullDevQueries": "519",
        "AthreeNumSystems": str(len(main_df)),
        "AthreeNumFeatures": str(len(meta["features"])),
        "AthreeNumSeeds": "5",
        "AthreeNumFtSeeds": "3",
        "AthreeCvFolds": "5",
        "AthreePermResamples": "10,000",
        "AthreeNumSigPairs": str(len(sig_df)),
        "AthreeSigPrimaryCount": "12",
        "AthreeSigHolmWins": str(int((sig_df.iloc[:12]["sig_holm_05"]).sum())),
        # Proposed-A3 Full metrics & CV
        "AthreeProposedMacro": f"{float(prop['macro_ndcg10_mean']):.4f}",
        "AthreeProposedStd": f"{float(prop['macro_ndcg10_std']):.4f}",
        "AthreeProposedQuant": f"{float(prop['quant_ndcg10']):.4f}",
        "AthreeProposedLaw": f"{float(prop['law_ndcg10']):.4f}",
        "AthreeProposedWorkplace": f"{float(prop['workplace_ndcg10']):.4f}",
        "AthreeProposedRecallTen": f"{float(prop['recall_10']):.4f}",
        "AthreeProposedRecallHundred": f"{float(prop['recall_100']):.4f}",
        "AthreeProposedMapTen": f"{float(prop['map_10']):.4f}",
        "AthreeProposedMrr": f"{float(prop['mrr']):.4f}",
        "AthreeProposedCvMean": f"{float(best_cv['cv_ndcg10_mean']):.5f}",
        "AthreeProposedCvStd": f"{float(best_cv['cv_ndcg10_std']):.5f}",
        "AthreeProposedTrees": str(int(best_cv["resolved_n_estimators"])),
        "AthreeProposedLeaves": str(int(best_cv["num_leaves"])),
        "AthreeProposedMinChild": str(int(best_cv["min_child_samples"])),
        "AthreeProposedRegLambda": f"{float(best_cv['reg_lambda']):.1f}",
        # Key baselines
        "AthreeBmRawMacro": f"{float(bm_raw['macro_ndcg10_mean']):.4f}",
        "AthreeBmRawQuant": f"{float(bm_raw['quant_ndcg10']):.4f}",
        "AthreeBmRawLaw": f"{float(bm_raw['law_ndcg10']):.4f}",
        "AthreeBmRawWorkplace": f"{float(bm_raw['workplace_ndcg10']):.4f}",
        "AthreeBmCleanMacro": f"{float(bm_clean['macro_ndcg10_mean']):.4f}",
        "AthreeBmCleanQuant": f"{float(bm_clean['quant_ndcg10']):.4f}",
        "AthreeBmCleanLaw": f"{float(bm_clean['law_ndcg10']):.4f}",
        "AthreeBmCleanWorkplace": f"{float(bm_clean['workplace_ndcg10']):.4f}",
        "AthreeBmCleanRecallHundred": f"{float(bm_clean['recall_100']):.4f}",
        "AthreeTfidfMacro": f"{float(tfidf['macro_ndcg10_mean']):.4f}",
        "AthreeClassicalRawMacro": f"{float(cl_raw['macro_ndcg10_mean']):.4f}",
        "AthreeClassicalCleanMacro": f"{float(cl_clean['macro_ndcg10_mean']):.4f}",
        "AthreeDenseTwoFiveSixMacro": f"{float(dense256['macro_ndcg10_mean']):.4f}",
        "AthreeDenseTwoFiveSixRecallHundred": f"{float(dense256['recall_100']):.4f}",
        "AthreeDenseFiveTwelveMacro": f"{float(dense['macro_ndcg10_mean']):.4f}",
        "AthreeDenseFiveTwelveQuant": f"{float(dense['quant_ndcg10']):.4f}",
        "AthreeDenseFiveTwelveLaw": f"{float(dense['law_ndcg10']):.4f}",
        "AthreeDenseFiveTwelveWorkplace": f"{float(dense['workplace_ndcg10']):.4f}",
        "AthreeDenseFiveTwelveRecallTen": f"{float(dense['recall_10']):.4f}",
        "AthreeDenseFiveTwelveRecallHundred": f"{float(dense['recall_100']):.4f}",
        "AthreeDenseFiveTwelveMapTen": f"{float(dense['map_10']):.4f}",
        "AthreeDenseFiveTwelveMrr": f"{float(dense['mrr']):.4f}",
        "AthreeRrfRawMacro": f"{float(rrf_raw['macro_ndcg10_mean']):.4f}",
        "AthreeRrfCleanMacro": f"{float(rrf_clean['macro_ndcg10_mean']):.4f}",
        "AthreeAtwoTwoFiveSixMacro": f"{float(a2_256['macro_ndcg10_mean']):.4f}",
        "AthreeAtwoTwoFiveSixStd": f"{float(a2_256['macro_ndcg10_std']):.4f}",
        "AthreeAtwoFiveTwelveMacro": f"{float(a2_512['macro_ndcg10_mean']):.4f}",
        "AthreeAtwoFiveTwelveStd": f"{float(a2_512['macro_ndcg10_std']):.4f}",
        "AthreeStageOneMacro": f"{float(st1['macro_ndcg10_mean']):.4f}",
        "AthreeResidualMacro": f"{float(res['macro_ndcg10_mean']):.4f}",
        "AthreeResidualStd": f"{float(res['macro_ndcg10_std']):.4f}",
        "AthreeResidualTempMacro": f"{float(restp['macro_ndcg10_mean']):.4f}",
        "AthreeHardFilterMacro": f"{float(htf['macro_ndcg10_mean']):.4f}",
        "AthreeHardFilterDelta": f"{float(htf['macro_ndcg10_mean']) - float(dense['macro_ndcg10_mean']):+.4f}",
        # Cross-encoders & Contrastive FT
        "AthreeCeMinilmTwentyMacro": f"{float(ce_m20['macro_ndcg10_mean']):.4f}",
        "AthreeCeMinilmThirtyMacro": f"{float(ce_m30['macro_ndcg10_mean']):.4f}",
        "AthreeCeMinilmFiftyMacro": f"{float(ce_m50['macro_ndcg10_mean']):.4f}",
        "AthreeCeBgeTwentyMacro": f"{float(ce_b20['macro_ndcg10_mean']):.4f}",
        "AthreeCeBgeThirtyMacro": f"{float(ce_b30['macro_ndcg10_mean']):.4f}",
        "AthreeCeBgeFiftyMacro": f"{float(ce_b50['macro_ndcg10_mean']):.4f}",
        "AthreeLrMinilmMacro": f"{float(lr_m['macro_ndcg10_mean']):.4f}",
        "AthreeLrBothMacro": f"{float(lr_both['macro_ndcg10_mean']):.4f}",
        "AthreeFtRandMacro": f"{float(ft_rand['macro_ndcg10_mean']):.4f}",
        "AthreeFtRandStd": f"{float(ft_rand['macro_ndcg10_std']):.4f}",
        "AthreeFtRandRecallHundred": f"{float(ft_rand['recall_100']):.4f}",
        "AthreeFtHardMacro": f"{float(ft_hard['macro_ndcg10_mean']):.4f}",
        "AthreeFtHardStd": f"{float(ft_hard['macro_ndcg10_std']):.4f}",
        "AthreeFtHardQuant": f"{float(ft_hard['quant_ndcg10']):.4f}",
        "AthreeFtHardLaw": f"{float(ft_hard['law_ndcg10']):.4f}",
        "AthreeFtHardWorkplace": f"{float(ft_hard['workplace_ndcg10']):.4f}",
        "AthreeFtHardRecallTen": f"{float(ft_hard['recall_10']):.4f}",
        "AthreeFtHardRecallHundred": f"{float(ft_hard['recall_100']):.4f}",
        "AthreeUnionFiveTwelveRecall": f"{float(cand.loc[('dev', 'Macro'), 'union_clean512_recall']):.4f}",
        # Official BM25 & 6-domain scaling
        "AthreeOfficialBmThreeDom": "0.0347",
        "AthreeOfficialBmSixDom": f"{float(sc.loc['Official Lucene BM25 (6-dom direct, BASELINE_RESULTS.md)', 'macro_ndcg10']):.4f}",
        "AthreeOfficialBmThirteenDom": "0.1147",
        "AthreeTempoFullBm": "0.108",
        "AthreeScaleDenseMacro": f"{float(sc.loc['Frozen Dense-512 (bge-small)', 'macro_ndcg10']):.4f}",
        "AthreeScaleCeMinilmTwentyMacro": f"{float(sc.loc['CE (MiniLM-L-6-v2) top-20', 'macro_ndcg10']):.4f}",
        "AthreeScaleCeMinilmThirtyMacro": f"{float(sc.loc['CE (MiniLM-L-6-v2) top-30', 'macro_ndcg10']):.4f}",
        "AthreeScaleCeBgeThirtyMacro": f"{float(sc.loc['CE (bge-reranker-base) top-30', 'macro_ndcg10']):.4f}",
        "AthreeScaleDeltaVsBmSix": f"{float(sc.loc['CE (MiniLM-L-6-v2) top-20', 'delta_vs_bm25_6d']):+.4f}",
        # Significance & Kendall's tau
        "AthreeDeltaVsDense": f"{float(s_dense['macro_delta']):+.4f}",
        "AthreePrawVsDense": f"{float(s_dense['p_raw_10k']):.4f}",
        "AthreePholmVsDense": f"{float(s_dense['p_holm']):.4f}",
        "AthreeMdeDenseUncorr": f"{float(s_dense['mde_alpha05_pwr80']):.4f}",
        "AthreeMdeDenseHolm": f"{float(s_dense['mde_holm_pwr80']):.4f}",
        "AthreeCiVsDense": f"[{float(s_dense['ci95_low']):+.4f}, {float(s_dense['ci95_high']):+.4f}]",
        "AthreeWtlVsDense": f"{int(s_dense['wins'])}/{int(s_dense['ties'])}/{int(s_dense['losses'])}",
        "AthreePholmVsBmRaw": f"{float(s_bm_raw['p_holm']):.4f}",
        "AthreePholmVsBmClean": f"{float(s_bm_clean['p_holm']):.4f}",
        "AthreePholmVsTfidf": f"{float(s_tfidf['p_holm']):.4f}",
        "AthreePholmVsClassical": f"{float(s_cl['p_holm']):.4f}",
        "AthreePholmVsRrf": f"{float(s_rrf['p_holm']):.4f}",
        "AthreePholmVsAtwoTwoFiveSix": f"{float(s_a2256['p_holm']):.4f}",
        "AthreePholmVsAtwoFiveTwelve": f"{float(s_a2512['p_holm']):.4f}",
        "AthreeDeltaVsAtwoFiveTwelve": f"{float(s_a2512['macro_delta']):+.4f}",
        "AthreeDeltaVsBmClean": f"{float(s_bm_clean['macro_delta']):+.4f}",
        "AthreePrawFtVsDense": f"{float(s_fthn_vs_d['p_raw_10k']):.4f}",
        "AthreePholmFtVsDense": f"{float(s_fthn_vs_d['p_holm']):.4f}",
        "AthreeKendallMap": f"{float(tau.loc['ndcg_cut_10', 'map_cut_10']):.4f}",
        "AthreeKendallMrr": f"{float(tau.loc['ndcg_cut_10', 'recip_rank']):.4f}",
        "AthreeKendallRecall": f"{float(tau.loc['ndcg_cut_10', 'recall_10']):.4f}",
        # Ablations
        "AthreeAblNoCeDelta": f"{float(abl.loc['- cross_encoder (MiniLM CE)', 'delta_vs_full']):+.4f}",
        "AthreeAblNoCeMacro": f"{float(abl.loc['- cross_encoder (MiniLM CE)', 'macro_ndcg10']):.4f}",
        "AthreeAblNoLexDelta": f"{float(abl.loc['- lexical (BM25/TFIDF/length)', 'delta_vs_full']):+.4f}",
        "AthreeAblNoTempDelta": f"{float(abl.loc['- temporal (A2 year/recency)', 'delta_vs_full']):+.4f}",
        "AthreeAblNoDenseDelta": f"{float(abl.loc['- dense (bge-small scores/ranks)', 'delta_vs_full']):+.4f}",
        "AthreeAblNoTempParseDelta": f"{float(abl.loc['- temporal_parse (regex+spaCy bounds)', 'delta_vs_full']):+.4f}",
        "AthreeAblTwoWayTdDelta": f"{float(abl.loc['- (temporal + dense) [2-way]', 'delta_vs_full']):+.4f}",
        "AthreeAblTwoWayLdDelta": f"{float(abl.loc['- (lexical + dense) [2-way]', 'delta_vs_full']):+.4f}",
        "AthreeAblPointwiseDelta": f"{float(abl.loc['Loss: Pointwise (L2 regression)', 'delta_vs_full']):+.4f}",
        "AthreeAblBmPoolDelta": f"{float(abl.loc['Pool: BM25-Clean@100', 'delta_vs_full']):+.4f}",
        "AthreeAblUnionPoolDelta": f"{float(abl.loc['Pool: Clean-Union-512 (BM25+Dense)', 'delta_vs_full']):+.4f}",
        "AthreeAblTwoFiveSixDelta": f"{float(abl.loc['Doc Length: 256 tokens (Dense-256)', 'delta_vs_full']):+.4f}",
        "AthreeAblMaxpDelta": f"{float(abl.loc['Doc Length: MaxP (256w chunks)', 'delta_vs_full']):+.4f}",
        # Errors & temporal coverage & latency
        "AthreeFailCount": "14",
        "AthreePoolMissCount": str(int(err_prop.loc["pool_miss", "total_count"])),
        "AthreePoolMissPct": f"{float(err_prop.loc['pool_miss', 'pct_of_failures']):.1f}\\%",
        "AthreeLexGapCount": str(int(err_prop.loc["lexical_semantic_gap", "total_count"])),
        "AthreeLexGapPct": f"{float(err_prop.loc['lexical_semantic_gap', 'pct_of_failures']):.1f}\\%",
        "AthreeTempMisCount": str(int(err_prop.loc["temporal_mismatch", "total_count"])),
        "AthreePartialGoldCount": str(int(err_prop.loc["partial_gold", "total_count"])),
        "AthreeDenseLexGapCount": str(int(err_dense.loc["lexical_semantic_gap", "total_count"])),
        "AthreeTempCovTrainPct": "91.8\\%",
        "AthreeTempCovDevPct": "71.9\\%",
        "AthreeTempHardDevPct": "15.6\\%",
        "AthreePropLatencyMs": f"{float(tr.loc['Proposed-A3 Full (5-group LambdaRank)', 'query_latency_ms']):.1f}",
        "AthreeDenseLatencyMs": f"{float(tr.loc['Frozen Dense-512 (bge-small)', 'query_latency_ms']):.1f}",
        "AthreeCeMinilmLatencyMs": f"{float(tr.loc['CE (MiniLM-L-6-v2) top-20', 'query_latency_ms']):.1f}",
        "AthreeCeBgeLatencyMs": f"{float(tr.loc['CE (bge-reranker-base) top-30', 'query_latency_ms']):.1f}",
        "AthreePropRamMb": f"{float(tr.loc['Proposed-A3 Full (5-group LambdaRank)', 'peak_ram_mb']):.1f}",
    }

    lines = ["% Auto-generated by src/a3/generate_figures_and_tables.py — DO NOT EDIT BY HAND"]
    for name, val in macros.items():
        if not re.match(r"^[a-zA-Z]+$", name):
            raise ValueError(f"Macro name '{name}' violates letters-only constraint!")
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    out_path = REP_DIR / "numbers.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(macros)} letters-only macros to {out_path}")


def main() -> None:
    main_df = pd.read_csv(TABLE_DIR / "main_results_a3.csv")
    abl_df = pd.read_csv(TABLE_DIR / "ablations_a3.csv")
    sig_df = pd.read_csv(TABLE_DIR / "significance_a3.csv")
    tau_df = pd.read_csv(TABLE_DIR / "metric_kendall_tau.csv")
    scale_df = pd.read_csv(TABLE_DIR / "scale_6domains.csv", keep_default_na=False, dtype=str)
    scale_dom_df = pd.read_csv(TABLE_DIR / "scale_6domains_per_domain.csv")
    trade_df = pd.read_csv(TABLE_DIR / "tradeoffs.csv")
    err_df = pd.read_csv(TABLE_DIR / "error_categories.csv")
    cv_df = pd.read_csv(TABLE_DIR / "proposed_a3_full_cv.csv")
    ce_df = pd.read_csv(TABLE_DIR / "cross_encoder.csv")
    ft_df = pd.read_csv(TABLE_DIR / "finetuned_dense.csv")
    cand_df = pd.read_csv(TABLE_DIR / "candidate_recall_bm25_clean.csv")
    pq_df = pd.read_parquet(PRED_DIR / "per_query_scores_a3.parquet")
    meta = json.loads((CKPT_DIR / "final_proposed_a3_meta.json").read_text(encoding="utf-8"))

    fig1_domain_bars(pq_df)
    fig2_seed_variance(pq_df, main_df)
    fig3_ablation_forest(abl_df)
    fig4_pareto_latency(trade_df)
    fig5_recall_vs_ndcg(main_df)
    fig6_error_taxonomy(err_df)
    fig7_architecture()

    write_booktabs_tables(main_df, abl_df, sig_df, scale_df, scale_dom_df, trade_df, err_df)
    write_numbers_tex(
        main_df, abl_df, sig_df, tau_df, scale_df, scale_dom_df,
        trade_df, err_df, cv_df, ce_df, ft_df, cand_df, meta,
    )
    print("Generated all 7 figures (.pdf/.png), 6 booktabs tables, and numbers.tex cleanly.")


if __name__ == "__main__":
    main()
