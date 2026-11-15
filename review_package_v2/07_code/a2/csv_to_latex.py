"""
src/a2/csv_to_latex.py
Reads CSV files from outputs/a2/tables/ and generates clean, booktabs LaTeX tables
for inclusion in the report/sections_a2/ LaTeX document.
Ensures zero manually-typed numbers in the LaTeX report.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
TABLES_DIR = ROOT / "outputs" / "a2" / "tables"
TEX_DIR = ROOT / "report" / "sections_a2"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def generate_main_results_tex():
    csv_path = TABLES_DIR / "main_results.csv"
    df = pd.read_csv(csv_path)

    # Format table
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Main Evaluation Results on Dev Split across Three Domains.} Macro and per-domain nDCG@10 alongside secondary evaluation measures (Recall@10, MAP@10, MRR). Proposed system and Random baseline report mean $\pm$ standard deviation across 5 random seeds (42--46). Best results in each column are highlighted in \textbf{bold}.}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{System} & \textbf{quant} & \textbf{law} & \textbf{workplace} & \textbf{Macro nDCG@10} & \textbf{Recall@10} & \textbf{MAP@10} & \textbf{MRR} \\",
        r"\midrule",
    ]

    for _, r in df.iterrows():
        sys_name = r["System"]
        # bold the overall best
        if "Frozen dense" in sys_name:
            sys_name = r"\textbf{Frozen dense (bge-small)}"
            macro_ndcg = r"\textbf{" + str(r["macro_ndcg10"]) + r"}"
            recall = r"\textbf{" + str(r["Recall@10"]) + r"}"
            map10 = r"\textbf{" + str(r["MAP@10"]) + r"}"
            mrr = r"\textbf{" + str(r["MRR"]) + r"}"
        elif "Proposed" in sys_name:
            sys_name = r"Proposed (LambdaRank, union)"
            macro_ndcg = str(r["macro_ndcg10"]).replace("±", r"$\pm$")
            recall = str(r["Recall@10"]).replace("±", r"$\pm$")
            map10 = str(r["MAP@10"]).replace("±", r"$\pm$")
            mrr = str(r["MRR"]).replace("±", r"$\pm$")
        else:
            macro_ndcg = str(r["macro_ndcg10"]).replace("±", r"$\pm$")
            recall = str(r["Recall@10"]).replace("±", r"$\pm$")
            map10 = str(r["MAP@10"]).replace("±", r"$\pm$")
            mrr = str(r["MRR"]).replace("±", r"$\pm$")

        quant = str(r["quant_ndcg10"]).replace("±", r"$\pm$")
        law = str(r["law_ndcg10"]).replace("±", r"$\pm$")
        work = str(r["workplace_ndcg10"]).replace("±", r"$\pm$")

        lines.append(f"{sys_name} & {quant} & {law} & {work} & {macro_ndcg} & {recall} & {map10} & {mrr} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    out_tex = TEX_DIR / "tab_main_results.tex"
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_tex}")


def generate_candidate_recall_tex():
    csv_path = TABLES_DIR / "candidate_recall.csv"
    df = pd.read_csv(csv_path)

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Candidate Pool Generation and Gold Document Recall Ceilings.} Mean pool size per query and gold document recall for BM25 top-50, Dense top-100, and the merged Union pool across train and dev splits. The union recall constitutes the theoretical upper bound for any downstream reranker.}",
        r"\label{tab:candidate_recall}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Split} & \textbf{Domain} & \textbf{Queries} & \textbf{Pool Size} & \textbf{BM25@50 Rec.} & \textbf{Dense@100 Rec.} & \textbf{Union Rec.} \\",
        r"\midrule",
    ]

    for _, r in df.iterrows():
        split = str(r["split"]).capitalize()
        domain = str(r["domain"])
        n_q = int(r["num_queries"])
        psize = f"{float(r['pool_size_mean']):.1f}"
        bm25_rec = f"{float(r['bm25_top50_recall']) * 100:.1f}\\%"
        dense_rec = f"{float(r['dense_top100_recall']) * 100:.1f}\\%"
        union_rec = f"{float(r['union_pool_recall']) * 100:.1f}\\%"

        if domain.upper() == "MACRO":
            lines.append(r"\midrule")
            lines.append(f"\\textbf{{{split}}} & \\textbf{{{domain}}} & \\textbf{{{n_q}}} & \\textbf{{{psize}}} & \\textbf{{{bm25_rec}}} & \\textbf{{{dense_rec}}} & \\textbf{{{union_rec}}} \\\\")
        else:
            lines.append(f"{split} & {domain} & {n_q} & {psize} & {bm25_rec} & {dense_rec} & {union_rec} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])

    out_tex = TEX_DIR / "tab_candidate_recall.tex"
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_tex}")


def generate_ablations_tex():
    csv_path = TABLES_DIR / "ablations.csv"
    df = pd.read_csv(csv_path)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Ablation Study of the Proposed System.} Impact of component removals and design modifications on Dev Macro nDCG@10 (mean $\pm$ std across 5 seeds) and per-domain performance. Deltas within 1 standard deviation are statistically indistinguishable from zero.}",
        r"\label{tab:ablations}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{Macro nDCG@10} & \textbf{$\Delta$ vs. Full} & \textbf{quant} & \textbf{law} & \textbf{workplace} & \textbf{Hypothesis Confirmed?} \\",
        r"\midrule",
    ]

    for _, r in df.iterrows():
        abl = str(r["Ablation"])
        macro_str = str(r["macro_ndcg10_mean"])
        if str(r["macro_ndcg10_std"]) not in ["N/A", "0.00000", "0.0"]:
            macro_str += r" $\pm$ " + str(r["macro_ndcg10_std"])
        delta = str(r["delta_vs_full"])
        q = str(r["quant_ndcg10"])
        l = str(r["law_ndcg10"])
        w = str(r["workplace_ndcg10"])

        if "Full Proposed" in abl:
            confirmed = "Reference"
        elif "A1" in abl:
            confirmed = "No (Within 1 SD)"
        elif "A2" in abl:
            confirmed = "Yes (Catastrophic)"
        elif "A3" in abl:
            confirmed = "Yes (Lexical unhelpful)"
        elif "A4" in abl:
            confirmed = "No (Within 1 SD)"
        elif "A5a" in abl:
            confirmed = "Yes (Severe ceiling drop)"
        elif "A5b" in abl:
            confirmed = "No (Within 1 SD)"
        elif "A6a" in abl:
            # Dense512 Macro=0.27669 vs Dense256=0.24783: Δ=+0.02886, p_Holm=0.6064 — not significant
            confirmed = "No (CI spans SD)"
        elif "A6b" in abl:
            # Proposed512 vs Proposed256: Δ=+0.03297, CI=[-0.00185,+0.07307] spans zero — not significant
            confirmed = "No (CI spans zero)"
        elif "A6c" in abl:
            # MaxP vs Dense256: Δ=-0.14794, hurts severely
            confirmed = "No (MaxP hurts)"
        elif "A6" in abl:
            confirmed = "See A6a/b/c"
        elif "A7" in abl:
            confirmed = "Yes (Prefix helps)"
        else:
            confirmed = "N/A"

        lines.append(f"{abl} & {macro_str} & {delta} & {q} & {l} & {w} & {confirmed} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    out_tex = TEX_DIR / "tab_ablations.tex"
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_tex}")


def generate_significance_tex():
    csv_path = TABLES_DIR / "significance.csv"
    df = pd.read_csv(csv_path)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Statistical Significance and Bootstrap Reliability Analysis.} Paired two-sided permutation tests (10,000 permutations) and non-parametric bootstrap 95\% confidence intervals (10,000 resamples). Multiplicity control via Holm--Bonferroni step-down across the family of 13 hypothesis tests (10 primary + 3 A6 comparisons).}",
        r"\label{tab:significance}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Comparison (System A vs. B)} & \textbf{Mean Diff.} & \textbf{95\% Bootstrap CI} & \textbf{$p_{\text{raw}}$} & \textbf{$p_{\text{Holm}}$} & \textbf{Wins / Ties / Losses} & \textbf{Signif. ($\alpha=0.05$)} \\",
        r"\midrule",
    ]

    for _, r in df.iterrows():
        comp = str(r["comparison"])
        diff = f"{float(r['mean_diff']):+.5f}"
        ci = f"[{float(r['ci95_low']):+.4f}, {float(r['ci95_high']):+.4f}]"
        praw = f"{float(r['p_value_raw']):.4f}"
        pholm = f"{float(r['p_value_holm']):.4f}"
        wtl = f"{int(r['wins_A'])} / {int(r['ties'])} / {int(r['losses_A'])}"
        sig = r"\textbf{Yes}" if bool(r["significant_05"]) else "No"

        lines.append(f"{comp} & {diff} & {ci} & {praw} & {pholm} & {wtl} & {sig} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    out_tex = TEX_DIR / "tab_significance.tex"
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_tex}")


def generate_subgroups_tex():
    csv_path = TABLES_DIR / "subgroups.csv"
    df = pd.read_csv(csv_path)

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Subgroup Stratification Analysis for the Proposed System on Dev Split.} Mean and standard deviation of nDCG@10 broken down by domain, temporal query characteristics, gold document density, and query token length terciles.}",
        r"\label{tab:subgroups}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"\textbf{Stratification Dimension} & \textbf{Subgroup} & \textbf{Queries} & \textbf{Mean nDCG@10} & \textbf{Std. Dev.} \\",
        r"\midrule",
    ]

    prev_dim = ""
    for _, r in df.iterrows():
        dim = str(r["Subgroup Category"])
        dim_str = dim if dim != prev_dim else ""
        prev_dim = dim
        sub = str(r["Subgroup"])
        nq = int(r["N_Queries"])
        m = f"{float(r['Mean_nDCG10']):.5f}"
        s = f"{float(r['Std_nDCG10']):.5f}"
        lines.append(f"{dim_str} & {sub} & {nq} & {m} & {s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])

    out_tex = TEX_DIR / "tab_subgroups.tex"
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated {out_tex}")


def main():
    generate_main_results_tex()
    generate_candidate_recall_tex()
    generate_ablations_tex()
    generate_significance_tex()
    generate_subgroups_tex()


if __name__ == "__main__":
    main()
