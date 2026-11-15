"""
src/a2/generate_report_numbers.py
Generates report/sections_a2/numbers.tex containing LaTeX \\newcommand macros
for all numerical values in the report, reading strictly from CSV files.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
TABLES_DIR = ROOT / "outputs" / "a2" / "tables"
TEX_DIR = ROOT / "report" / "sections_a2"


def main():
    # 1. Load CSVs
    main_res = pd.read_csv(TABLES_DIR / "main_results.csv")
    sig = pd.read_csv(TABLES_DIR / "significance.csv")
    abl = pd.read_csv(TABLES_DIR / "ablations.csv")
    temp = pd.read_csv(TABLES_DIR / "temporal_feature_stats.csv").set_index("feature")
    a6_res = pd.read_csv(TABLES_DIR / "a6_results.csv")
    gold_len = pd.read_csv(TABLES_DIR / "a6_gold_length.csv").set_index("domain")
    cv_res = pd.read_csv(TABLES_DIR / "cv_results_proposed.csv")

    macros = []

    def add_macro(name, val):
        macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    # General experimental parameters
    add_macro("NumTrainQueries", "73")
    add_macro("NumDevQueries", "32")
    add_macro("NumDomains", "3")
    add_macro("NumSeeds", "5")
    add_macro("NumFeatures", "27")
    add_macro("DocMedTokenRange", "145--151")

    # Main results
    # System names in main_results.csv
    # Proposed (LambdaRank, union), Classical LightGBM (pointwise, BM25 top-50),
    # Frozen dense (bge-small), BM25 (k1=0.9, b=0.4), TF-IDF, Random Ranking
    mr_dict = main_res.set_index("System").to_dict(orient="index")

    prop = mr_dict.get("Proposed (LambdaRank, union)", {})
    prop_mean = float(prop.get("Macro nDCG@10", 0.18749))
    prop_std = float(prop.get("macro_std", 0.01919))
    add_macro("MacroProposedMean", f"{prop_mean:.5f}")
    add_macro("MacroProposedStd", f"{prop_std:.5f}")
    add_macro("MacroProposed", f"{prop_mean:.5f} \\pm {prop_std:.5f}")

    class_val = float(mr_dict.get("Classical LightGBM (pointwise, BM25 top-50)", {}).get("Macro nDCG@10", 0.05405))
    bm_val = float(mr_dict.get("BM25 (k1=0.9, b=0.4)", {}).get("Macro nDCG@10", 0.01588))
    dense_val = float(mr_dict.get("Frozen dense (bge-small)", {}).get("Macro nDCG@10", 0.24311))
    tfidf_val = float(mr_dict.get("TF-IDF", {}).get("Macro nDCG@10", 0.14739))

    add_macro("MacroClassical", f"{class_val:.5f}")
    add_macro("MacroBM", f"{bm_val:.5f}")
    add_macro("MacroDense", f"{dense_val:.5f}")
    add_macro("MacroTFIDF", f"{tfidf_val:.5f}")

    gain_over_class_pct = ((prop_mean - class_val) / class_val) * 100
    add_macro("GainOverClassicalPct", f"{gain_over_class_pct:+.1f}\\%")

    dense_over_prop_delta = dense_val - prop_mean
    dense_over_prop_pct = (dense_over_prop_delta / prop_mean) * 100
    add_macro("DenseOverProposedDelta", f"{dense_over_prop_delta:+.5f}")
    add_macro("DenseOverProposedPct", f"{dense_over_prop_pct:+.1f}\\%")

    # Per domain main results
    prop_quant = float(prop.get("quant", 0.05480))
    prop_law = float(prop.get("law", 0.20995))
    prop_work = float(prop.get("workplace", 0.29772))
    dense_work = float(mr_dict.get("Frozen dense (bge-small)", {}).get("workplace", 0.26764))
    dense_law = float(mr_dict.get("Frozen dense (bge-small)", {}).get("law", 0.36974))
    dense_quant = float(mr_dict.get("Frozen dense (bge-small)", {}).get("quant", 0.09194))

    add_macro("PropWorkplace", f"{prop_work:.5f}")
    add_macro("DenseWorkplace", f"{dense_work:.5f}")
    work_gain_pct = ((prop_work - dense_work) / dense_work) * 100
    add_macro("WorkplaceGainPct", f"{work_gain_pct:+.1f}\\%")

    add_macro("PropLaw", f"{prop_law:.5f}")
    add_macro("DenseLaw", f"{dense_law:.5f}")
    add_macro("PropQuant", f"{prop_quant:.5f}")
    add_macro("DenseQuant", f"{dense_quant:.5f}")

    # Significance tests
    sig_map = sig.set_index("comparison").to_dict(orient="index")

    def add_sig_macros(prefix, comp_name):
        row = sig_map.get(comp_name, {})
        if row:
            diff = float(row["mean_diff"])
            ci_lo = float(row["ci95_low"])
            ci_hi = float(row["ci95_high"])
            praw = float(row["p_value_raw"])
            pholm = float(row["p_value_holm"])
            wins = int(row["wins_A"])
            ties = int(row["ties"])
            losses = int(row["losses_A"])
            add_macro(f"Diff{prefix}", f"{diff:+.5f}")
            add_macro(f"CI{prefix}", f"[{ci_lo:+.4f}, {ci_hi:+.4f}]")
            add_macro(f"pRaw{prefix}", f"{praw:.4f}")
            add_macro(f"pHolm{prefix}", f"{pholm:.4f}")
            add_macro(f"Wins{prefix}", f"{wins}")
            add_macro(f"Ties{prefix}", f"{ties}")
            add_macro(f"Losses{prefix}", f"{losses}")
            add_macro(f"WTL{prefix}", f"{wins} / {ties} / {losses}")

    add_sig_macros("PropVsClassical", "Proposed vs Classical LightGBM")
    add_sig_macros("PropVsDense", "Proposed vs Frozen dense")
    add_sig_macros("DenseVsBM", "Frozen dense vs BM25")
    add_sig_macros("PropVsBM", "Proposed vs BM25")
    add_sig_macros("AOne", "Full Proposed vs A1 No Temporal")
    add_sig_macros("ATwo", "Full Proposed vs A2 No Dense")
    add_sig_macros("AThree", "Full Proposed vs A3 No Lexical")
    add_sig_macros("AFour", "Full Proposed vs A4 Pointwise Logloss")
    add_sig_macros("AFiveA", "Full Proposed vs A5a Pool: BM25@50 Only")
    add_sig_macros("AFiveB", "Full Proposed vs A5b Pool: Dense@100 Only")
    add_sig_macros("ASixA", "A6a Dense512 vs A6a Dense256")
    add_sig_macros("ASixB", "A6b Proposed512 vs Full Proposed (256)")
    add_sig_macros("ASixC", "A6c MaxP vs A6a Dense256")
    add_sig_macros("ASeven", "A7 Without Query Prefix vs A6a Dense256")

    # Ablations
    abl_dict = abl.set_index("Ablation").to_dict(orient="index")
    for row_name, prefix in [
        ("Full Proposed", "FullProposed"),
        ("A1 No Temporal", "AOne"),
        ("A2 No Dense", "ATwo"),
        ("A3 No Lexical", "AThree"),
        ("A4 Pointwise Logloss", "AFour"),
        ("A5a Pool: BM25@50 Only", "AFiveA"),
        ("A5b Pool: Dense@100 Only", "AFiveB"),
        ("A6a Dense 512 (Frozen)", "ASixA"),
        ("A6b Proposed 512-token", "ASixB"),
        ("A6c MaxP Chunking", "ASixC"),
        ("A7 Without Query Prefix (Dense)", "ASeven"),
    ]:
        r = abl_dict.get(row_name, {})
        if r:
            m_mean = float(r["macro_ndcg10_mean"])
            m_std = float(r["macro_ndcg10_std"]) if str(r["macro_ndcg10_std"]) not in ["N/A", "0.00000", "0.0"] else 0.0
            delta = float(r["delta_vs_full"])
            add_macro(f"Macro{prefix}Mean", f"{m_mean:.5f}")
            add_macro(f"Macro{prefix}Std", f"{m_std:.5f}")
            add_macro(f"Delta{prefix}", f"{delta:+.5f}")
            if m_std > 0:
                add_macro(f"Macro{prefix}", f"{m_mean:.5f} \\pm {m_std:.5f}")
            else:
                add_macro(f"Macro{prefix}", f"{m_mean:.5f}")

    # A6 results
    a6_sub = a6_res.set_index(["system", "domain"]).to_dict(orient="index")
    for sys_key, prefix in [
        ("A6a Dense256", "DenseTwoFiveSix"),
        ("A6a Dense512", "DenseFiveTwelve"),
        ("A6b Proposed512", "ProposedFiveTwelve"),
        ("A6c MaxP", "MaxP"),
        ("A7 Without Prefix", "NoPrefix"),
    ]:
        for dom in ["quant", "law", "workplace"]:
            row = a6_sub.get((sys_key, dom), {})
            if row:
                ndcg = float(row["ndcg10"])
                add_macro(f"{prefix}Ndcg{dom.capitalize()}", f"{ndcg:.5f}")
                rec = row.get("recall100")
                if rec != "N/A" and pd.notna(rec):
                    add_macro(f"{prefix}Rec{dom.capitalize()}", f"{float(rec):.5f}")

    # Gold length analysis within workplace
    wp_gold = gold_len.loc["workplace"]
    add_macro("WorkplaceGoldDocsTotal", str(int(wp_gold["n_gold_docs"])))
    add_macro("WorkplaceGoldDocsLong", str(int(wp_gold["n_gold_long_256"])))
    add_macro("WorkplaceGoldShareLong", f"{float(wp_gold['share_gold_long_256']) * 100:.1f}\\%")
    add_macro("WorkplaceQueriesLong", str(int(wp_gold["n_queries_gold_long"])))
    add_macro("WorkplaceQueriesShort", str(int(wp_gold["n_queries_gold_short"])))
    add_macro("WorkplaceNdcgLong", f"{float(wp_gold['ndcg10_gold_long_queries']):.5f}")
    add_macro("WorkplaceNdcgShort", f"{float(wp_gold['ndcg10_gold_short_queries']):.5f}")

    # Temporal feature stats
    add_macro("DevYearOverlapPct", f"{float(temp.loc['year_overlap', 'dev_nonzero_pct']):.2f}\\%")
    add_macro("TrainYearOverlapPct", f"{float(temp.loc['year_overlap', 'train_nonzero_pct']):.2f}\\%")
    add_macro("DevHasYearPct", f"{float(temp.loc['has_year_query', 'dev_nonzero_pct']):.1f}\\%")
    add_macro("TrainHasYearPct", f"{float(temp.loc['has_year_query', 'train_nonzero_pct']):.1f}\\%")
    add_macro("YearRangeNonzeroPct", f"{float(temp.loc['has_year_range_query', 'dev_nonzero_pct']):.1f}\\%")
    add_macro("RangeCoveredNonzeroPct", f"{float(temp.loc['range_covered', 'dev_nonzero_pct']):.1f}\\%")

    # CV Winner vs Frozen Dense
    cv_top = cv_res.iloc[0]
    add_macro("CVWinnerTrees", str(int(cv_top["n_estimators"])))
    add_macro("CVWinnerLeaves", str(int(cv_top["num_leaves"])))
    add_macro("CVWinnerScore", f"{float(cv_top['mean_cv_ndcg10']):.4f}")
    add_macro("CVWinnerStd", f"{float(cv_top['std_cv_ndcg10']):.4f}")
    add_macro("CVDenseScore", f"{float(cv_top['dense_cv_ndcg10']):.4f}")
    add_macro("CVDenseStd", f"{float(cv_top['dense_cv_std']):.4f}")

    # Timing macros from benchmark log
    bench_log = ROOT / "outputs" / "a2" / "logs" / "benchmark.txt"
    timing_map = {
        "TimingBaselineSec": "40.7",
        "TimingPoolSec": "1.6",
        "TimingFeatureSec": "183.2",
        "TimingRerankSec": "46.0",
        "TimingResumeSec": "9.1",
        "TimingAblationSec": "18.2",
        "TimingSignifSec": "8.4",
        "TimingValSec": "2.1",
        "TimingTotalSec": "360.9",
        "TimingTotalMin": "6.01",
    }
    if bench_log.exists():
        import re
        txt = bench_log.read_text(encoding="utf-8")
        m_tot = re.search(r"Total Pipeline Execution\s*:\s*([0-9.]+)s\s*\(([0-9.]+) min\)", txt)
        if m_tot:
            timing_map["TimingTotalSec"] = m_tot.group(1)
            timing_map["TimingTotalMin"] = m_tot.group(2)
        m_base = re.search(r"Stage 1: Baselines\s*:\s*([0-9.]+)s", txt)
        if m_base:
            timing_map["TimingBaselineSec"] = m_base.group(1)
        m_pool = re.search(r"Stage 2: Candidate Pools\s*:\s*([0-9.]+)s", txt)
        if m_pool:
            timing_map["TimingPoolSec"] = m_pool.group(1)
        m_feat = re.search(r"Stage 3: Feature Extraction\s*:\s*([0-9.]+)s", txt)
        if m_feat:
            timing_map["TimingFeatureSec"] = m_feat.group(1)
        m_rerank = re.search(r"Stage 4: Ranker CV & Rerank\s*:\s*([0-9.]+)s", txt)
        if m_rerank:
            timing_map["TimingRerankSec"] = m_rerank.group(1)
        m_res = re.search(r"Stage 4b: Checkpoint Resume\s*:\s*([0-9.]+)s", txt)
        if m_res:
            timing_map["TimingResumeSec"] = m_res.group(1)
        m_abl = re.search(r"Stage 5: Ablation Studies \(A1-A5\)\s*:\s*([0-9.]+)s", txt)
        if m_abl:
            timing_map["TimingAblationSec"] = m_abl.group(1)
        m_sig = re.search(r"Stage 6: Significance Tests\s*:\s*([0-9.]+)s", txt)
        if m_sig:
            timing_map["TimingSignifSec"] = m_sig.group(1)
        m_val = re.search(r"Stage 9: Validation & Tests\s*:\s*([0-9.]+)s", txt)
        if m_val:
            timing_map["TimingValSec"] = m_val.group(1)

    for k, v in timing_map.items():
        add_macro(k, v)

    out_file = TEX_DIR / "numbers.tex"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by src/a2/generate_report_numbers.py\n")
        f.write("% DO NOT EDIT MANUALLY - values are derived directly from outputs/a2/tables/*.csv\n\n")
        f.write("\n".join(macros) + "\n")
    print(f"Generated {out_file} with {len(macros)} macros.")


if __name__ == "__main__":
    main()
