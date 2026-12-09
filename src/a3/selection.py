"""
src/a3/selection.py
Candidate selection for "Proposed (final)" (DEVIATIONS CP2-1). Train data only.

    python -m src.a3.selection            # draft report (any candidates available)
    python -m src.a3.selection --freeze   # frozen selection; refused unless C1-C5 all have CV results

Rule:
 1. leader = highest SEED-AVERAGED corrected-CV macro nDCG@10 (seeds 42-46, frozen folds).
 2. for each candidate simpler than the leader (C1 < C3 < C2 < C5 < C4): paired difference
    leader - simpler over the 73 train queries (out-of-fold per-query nDCG@10, averaged over seeds),
    95% bootstrap CI, 10,000 resamples stratified by domain, statistic = domain-macro mean difference.
 3. first simpler candidate (in simplicity order) whose CI includes 0 is chosen; else the leader.
 4. C1 = 50 trees x 15 leaves x 50 negatives (corrected A2-grid best); C2-C5 = best seed-42 grid config.
 5. frozen Dense-256 is reported on the same folds.

Writes outputs/a3/selection/{oof_per_query.csv, selection_table.csv, bootstrap.csv,
selection.json, selection_report.md}.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.a2.features_a2 import FEATURE_COLUMNS
from src.a3 import candidates as C
from src.a3 import cv_corrected as cv
from src.a3.core import ROOT, SEEDS, seed_stats

CVD = ROOT / "outputs" / "a3" / "cv"
SEL = ROOT / "outputs" / "a3" / "selection"
ORDER = ["C1", "C3", "C2", "C5", "C4"]          # simplest first
NAMES = {"C1": "C1 (S5 LambdaRank grid)", "C2": "C2 (LambdaRank, dense init_score)",
         "C3": "C3 (dense/S5 interpolation)", "C4": "C4 (S5 + cross-encoder features)",
         "C5": "C5 (dense/cross-encoder interpolation)"}
N_BOOT, BOOT_SEED = 10_000, 20261208


def _neg(v):
    return None if str(v) == "all" else int(v)


def _best(path, **filt):
    df = pd.read_csv(path)
    return df.loc[df["cv_mean"].idxmax()]


def candidate_configs() -> dict:
    """Configs per DEVIATIONS CP2-1 item 4. Only candidates whose grid results exist are returned."""
    cfgs = {"C1": {"n_estimators": 50, "num_leaves": 15, "max_negatives": 50,
                   "source": "corrected best of the A2 grid (outputs/a3/cv/a2_grid_old_vs_corrected.csv)"}}
    if (CVD / "cv_c2.csv").exists():
        b = _best(CVD / "cv_c2.csv")
        cfgs["C2"] = {"n_estimators": int(b.n_estimators), "num_leaves": int(b.num_leaves),
                      "max_negatives": _neg(b.max_negatives), "init_lambda": float(b.init_lambda),
                      "source": "best seed-42 config of outputs/a3/cv/cv_c2.csv"}
    if (CVD / "cv_c3.csv").exists():
        b = _best(CVD / "cv_c3.csv")
        cfgs["C3"] = {"n_estimators": int(b.n_estimators), "num_leaves": int(b.num_leaves),
                      "max_negatives": _neg(b.max_negatives), "alpha": float(b.alpha),
                      "source": "best seed-42 config of outputs/a3/cv/cv_c3.csv"}
    if (CVD / "cv_c4.csv").exists():
        b = _best(CVD / "cv_c4.csv")
        cfgs["C4"] = {"n_estimators": int(b.n_estimators), "num_leaves": int(b.num_leaves),
                      "max_negatives": _neg(b.max_negatives), "ce_set": str(b.ce_set),
                      "source": "best seed-42 config of outputs/a3/cv/cv_c4.csv"}
    if (CVD / "cv_c5.csv").exists():
        b = _best(CVD / "cv_c5.csv")
        cfgs["C5"] = {"ce_model": str(b.ce_model), "alpha": float(b.alpha), "deterministic": True,
                      "source": "best config of outputs/a3/cv/cv_c5.csv"}
    return cfgs


def oof(cand: str, cfg: dict, pool: pd.DataFrame, folds: pd.DataFrame, seed: int) -> cv.CVResult:
    """Out-of-fold result of one candidate config for one seed."""
    g = {k: cfg[k] for k in ("n_estimators", "num_leaves", "max_negatives") if k in cfg}
    if cand == "C1":
        return C.score_predictions(C.fold_predictions(g, pool, folds, seed), folds)
    if cand == "C2":
        return C.score_predictions(C.fold_predictions(g, pool, folds, seed, init_scale=cfg["init_lambda"]), folds)
    if cand == "C3":
        p = C.fold_predictions(g, pool, folds, seed)
        for v in p.values():
            v["mix"] = C.mix(v, cfg["alpha"], v["pred"].to_numpy())
        return C.score_predictions(p, folds, col="mix")
    if cand == "C4":
        feats = FEATURE_COLUMNS + C.ce_cols(C.C4_SETS[cfg["ce_set"]])
        return C.score_predictions(C.fold_predictions_feats(g, feats, pool, folds, seed), folds)
    if cand == "C5":
        return C.score_predictions(C.c5_predictions(pool, folds, cfg["ce_model"], cfg["alpha"]), folds, col="mix")
    raise KeyError(cand)


def paired_bootstrap(diff: pd.DataFrame, n=N_BOOT, seed=BOOT_SEED) -> dict:
    """diff: columns domain, d (per-query difference). Domain-stratified; statistic = domain-macro mean."""
    rng = np.random.default_rng(seed)
    groups = [g["d"].to_numpy() for _, g in diff.groupby("domain")]
    point = float(np.mean([g.mean() for g in groups]))
    boot = np.mean([g[rng.integers(0, len(g), size=(n, len(g)))].mean(axis=1) for g in groups], axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta_macro": point, "ci_lo": float(lo), "ci_hi": float(hi), "delta_query_mean": float(diff["d"].mean()),
            "p_le_0": float((boot <= 0).mean()), "includes_0": bool(lo <= 0 <= hi), "n_boot": n, "boot_seed": seed}


def select(table: pd.DataFrame, per_query: pd.DataFrame):
    """Apply the CP2-1 rule. table: candidate, cv_seedavg. per_query: candidate, query_id, domain, ndcg10 (seed-avg)."""
    leader = table.sort_values("cv_seedavg", ascending=False).iloc[0]["candidate"]
    pq = per_query.pivot_table(index=["query_id", "domain"], columns="candidate", values="ndcg10").reset_index()
    steps = []
    chosen = leader
    for c in ORDER[:ORDER.index(leader)] if leader in ORDER else []:
        if c not in pq:
            continue
        b = paired_bootstrap(pd.DataFrame({"domain": pq["domain"], "d": pq[leader] - pq[c]}))
        steps.append({"leader": leader, "simpler": c, **b})
        if b["includes_0"]:
            chosen = c
            break
    return leader, chosen, steps


FOOTNOTE = "per-domain CV = mean over folds of within-fold domain means"


def per_domain_cv(pq: pd.DataFrame) -> dict:
    """Canonical per-domain CV (DEVIATIONS P0-21): within-fold domain means, then the mean over folds.
    The domains' values average exactly to the headline (mean over folds of the fold domain-macro)."""
    return pq.groupby(["fold", "domain"])["ndcg10"].mean().groupby("domain").mean().to_dict()


def _git():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute cached out-of-fold scores")
    a = ap.parse_args(argv)
    SEL.mkdir(parents=True, exist_ok=True)
    cfgs = candidate_configs()
    missing = [c for c in ORDER if c not in cfgs]
    if a.freeze and missing:
        raise SystemExit(f"refusing to freeze: no CV results for {missing} (DEVIATIONS CP2-1 item 6)")

    pool, folds = cv.load_pool("train"), cv.load_folds()
    if any(c in cfgs for c in ("C4", "C5")):
        pool = C.attach_ce(pool, "train")
    cache = SEL / "oof_per_query.csv"
    old = pd.read_csv(cache, dtype={"query_id": str}) if cache.exists() and not a.force else pd.DataFrame()
    rows, fold_rows = [old], []
    cfg_key = {c: json.dumps({k: v for k, v in cfg.items() if k != "source"}, sort_keys=True) for c, cfg in cfgs.items()}
    for c, cfg in cfgs.items():
        seeds = [SEEDS[0]] if cfg.get("deterministic") else SEEDS
        for s in seeds:
            if len(old) and ((old.candidate == c) & (old.seed == s) & (old.config == cfg_key[c])).any():
                continue
            r = oof(c, cfg, pool, folds, s)
            rows.append(r.per_query[["query_id", "domain", "fold", "ndcg10"]].assign(candidate=c, seed=s, config=cfg_key[c]))
            print(f"{c} seed {s}: {r.stats['mean']:.5f}")
    allpq = pd.concat(rows, ignore_index=True)
    allpq = allpq[allpq.apply(lambda r: r.candidate in cfg_key and r.config == cfg_key[r.candidate], axis=1)]
    allpq.to_csv(cache, index=False)

    # seed-level CV score = mean over folds of the fold-level domain-macro (same as CVResult.stats['mean'])
    def cv_of(df):
        return float(df.groupby("fold").apply(lambda f: f.groupby("domain")["ndcg10"].mean().mean(),
                                              include_groups=False).mean())
    seed_cv = allpq.groupby(["candidate", "seed"]).apply(cv_of, include_groups=False).rename("cv").reset_index()
    dense = cv.cv_reference("dense256")
    table = []
    for c in cfgs:
        v = seed_cv[seed_cv.candidate == c]["cv"]
        st = seed_stats(v) if len(v) > 1 else {"mean": float(v.iloc[0]), "sd": 0.0, "n": 1}
        sub = allpq[allpq.candidate == c]
        dom = pd.DataFrame([per_domain_cv(g) for _, g in sub.groupby("seed")]).mean()   # seed-averaged
        table.append({"candidate": c, "name": NAMES[c], "cv_seedavg": st["mean"], "sd_over_seeds": st["sd"],
                      "n_seeds": st["n"], "seed_min": float(v.min()), "seed_max": float(v.max()),
                      **{f"q_{d}": float(dom[d]) for d in dom.index},
                      "minus_dense": st["mean"] - dense.stats["mean"], "config": cfg_key[c]})
    table = pd.DataFrame(table)
    pq_avg = allpq.groupby(["candidate", "query_id", "domain"], as_index=False)["ndcg10"].mean()
    leader, chosen, steps = select(table, pq_avg)

    # leader / chosen vs dense (paired, same bootstrap) - informational
    dpq = dense.per_query.set_index("query_id")["ndcg10"]
    vs_dense = {}
    for c in sorted({leader, chosen}):
        x = pq_avg[pq_avg.candidate == c].set_index("query_id")
        vs_dense[c] = paired_bootstrap(pd.DataFrame({"domain": x["domain"], "d": x["ndcg10"] - dpq.reindex(x.index)}))

    table.to_csv(SEL / "selection_table.csv", index=False)
    pd.DataFrame(steps).to_csv(SEL / "bootstrap.csv", index=False)
    frozen = bool(a.freeze)
    result = {"status": "FROZEN" if frozen else "DRAFT", "leader": leader, "chosen": chosen,
              "chosen_name": NAMES[chosen], "chosen_config": cfgs[chosen], "candidates_missing": missing,
              "steps": steps, "vs_dense": vs_dense, "dense256_cv": dense.stats,
              "git_commit": _git(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "rule": "DEVIATIONS CP2-1"}
    (SEL / ("selection.json" if frozen else "selection_draft.json")).write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8")
    write_report(result, table, dense, cfgs)
    print(f"[{result['status']}] leader={leader} chosen={chosen}")
    return result


def write_report(res, table, dense, cfgs):
    f = lambda x: f"{x:.4f}"  # noqa: E731
    draft = res["status"] != "FROZEN"
    md = [f"# Selection report: Proposed (final) — **{res['status']}**", ""]
    if draft:
        md += [f"> **Draft, not frozen.** Missing candidate CV results: {', '.join(res['candidates_missing']) or 'none'}. "
               "The selection is frozen only after C4/C5 exist and is shown to the user (checkpoint 4) before any dev run.", ""]
    md += ["Rule: `outputs/a3/phase0/DEVIATIONS.md` CP2-1 (refined after C1–C3 train-CV, before cross-encoder scores and "
           "before any dev evaluation). Train data only: 73 queries, frozen folds, full official train qrels. No dev data was read.", "",
           f"Commit `{res['git_commit'][:7]}`, {res['utc']}.", "",
           "## Candidates (seed-averaged corrected CV, macro nDCG@10)", "",
           "| Candidate | CV (mean over seeds) | sample SD over seeds | seeds | min–max | Δ vs Dense-256 | quant | law | workplace | Config |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.sort_values("cv_seedavg", ascending=False).iterrows():
        md.append(f"| {r['name']} | {f(r.cv_seedavg)} | {f(r.sd_over_seeds)} | {r.n_seeds} | {f(r.seed_min)}–{f(r.seed_max)} | "
                  f"{r.minus_dense:+.4f} | {f(r.q_quant)} | {f(r.q_law)} | {f(r.q_workplace)} | `{r.config}` |")
    dq = per_domain_cv(dense.per_query)
    md.append(f"| Dense-256 (frozen, reference) | {f(dense.stats['mean'])} | — | — | — | — | {f(dq['quant'])} | {f(dq['law'])} | "
              f"{f(dq['workplace'])} | A1 saved run |")
    md += ["", f"Per-domain columns: {FOOTNOTE} (seed-averaged for candidates); the three values average exactly to the CV column.", "",
           "## Paired comparisons (leader − simpler; 73 queries; 95% CI; 10,000 domain-stratified resamples)", ""]
    if res["steps"]:
        md += ["| Leader | Simpler | Δ macro | 95% CI | Δ query-mean | CI includes 0 → |", "|---|---|---|---|---|---|"]
        for s in res["steps"]:
            md.append(f"| {s['leader']} | {s['simpler']} | {s['delta_macro']:+.4f} | [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}] | "
                      f"{s['delta_query_mean']:+.4f} | {'yes: choose ' + s['simpler'] if s['includes_0'] else 'no: keep looking'} |")
    else:
        md.append(f"The leader ({res['leader']}) is the simplest available candidate; no comparison needed.")
    md += ["", f"**Leader: {res['leader']}. Selected: {res['chosen_name']}**" + (" (draft)" if draft else " — named **Proposed (final)**."),
           "", "Configuration: `" + json.dumps(res["chosen_config"]) + "`", "",
           "## Selected/leader vs frozen Dense-256 (same folds, paired; informational)", "",
           "| System | Δ macro vs dense | 95% CI |", "|---|---|---|"]
    for c, b in res["vs_dense"].items():
        md.append(f"| {c} | {b['delta_macro']:+.4f} | [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}] |")
    md += ["", "Whatever is selected, its dev result will be reported as-is, including if it loses to Dense-256."]
    (SEL / "selection_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
