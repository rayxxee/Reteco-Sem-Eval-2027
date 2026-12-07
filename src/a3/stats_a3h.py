"""
src/a3/stats_a3h.py
Statistics for the A3 dev evaluation (PROTOCOL_A3.md §4).

- unit: per-query nDCG@10; a seeded system's per-query value = mean over its seeds
- statistic: domain-macro Δ (also query-mean Δ)
- p: paired two-sided sign-flip permutation test (10,000), macro statistic
- CI: 95% domain-stratified bootstrap (10,000)
- W/T/L with both-zero ties; paired effect size d_z; bootstrap MDE (80% power, α=.05)
- Holm within the primary and the secondary family separately
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

N_PERM = N_BOOT = 10_000
RNG_SEED = 20261208
METRICS = ["ndcg10", "r10", "map10", "mrr", "r100"]


def seed_avg(pq: pd.DataFrame, system: str, metric="ndcg10") -> pd.Series:
    s = pq[pq.system == system]
    if s.empty:
        raise KeyError(system)
    return s.groupby(["query_id", "domain"])[metric].mean()


def _dom_matrix(domains: np.ndarray):
    doms = sorted(set(domains))
    M = np.stack([(domains == d) / (domains == d).sum() for d in doms], axis=1)  # n x D, column = domain mean weights
    return M / len(doms), doms                                                    # x @ M sum -> macro


def paired_test(a: pd.Series, b: pd.Series, n_perm=N_PERM, n_boot=N_BOOT, seed=RNG_SEED) -> dict:
    """a, b indexed by (query_id, domain). Δ = a - b."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1)
    assert not j.isna().any().any(), "systems cover different queries"
    d = (j.a - j.b).to_numpy()
    dom = j.index.get_level_values("domain").to_numpy()
    W, doms = _dom_matrix(dom)
    w = W.sum(axis=1)                                   # per-query macro weight
    obs = float(d @ w)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = (signs * d) @ w
    p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    # domain-stratified bootstrap
    boot = np.zeros(n_boot)
    for dm in doms:
        idx = np.where(dom == dm)[0]
        bs = d[idx][rng.integers(0, len(idx), size=(n_boot, len(idx)))].mean(axis=1)
        boot += bs / len(doms)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = float(boot.std(ddof=1))
    both0 = int(((j.a == 0) & (j.b == 0)).sum())
    ties = int((d == 0).sum())
    sd = float(d.std(ddof=1))
    return {"delta_macro": obs, "ci_lo": float(lo), "ci_hi": float(hi), "p": p,
            "delta_query_mean": float(d.mean()), "W": int((d > 0).sum()), "T": ties, "L": int((d < 0).sum()),
            "ties_both_zero": both0, "ties_equal_nonzero": ties - both0,
            "d_z": float(d.mean() / sd) if sd > 0 else np.nan,
            "boot_se": se, "mde80": float((norm.ppf(0.975) + norm.ppf(0.8)) * se), "n": len(d)}


def holm(ps) -> np.ndarray:
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, (m - r) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def run_family(pq: pd.DataFrame, pairs, family: str) -> pd.DataFrame:
    rows = []
    for a, b, label in pairs:
        r = paired_test(seed_avg(pq, a), seed_avg(pq, b))
        rows.append({"family": family, "comparison": label, "A": a, "B": b, **r})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    df["significant_holm_05"] = df.p_holm < 0.05
    return df


def summary_table(pq: pd.DataFrame) -> pd.DataFrame:
    """Per system: macro metrics (mean, sample SD over seeds), per-domain nDCG@10 (seed mean)."""
    rows = []
    for sysname, g in pq.groupby("system", sort=False):
        per_seed = []
        for s, gs in g.groupby("seed"):
            dom = gs.groupby("domain")[METRICS].mean()
            per_seed.append({"seed": s, **{m: float(dom[m].mean()) for m in METRICS},
                             **{f"ndcg10_{d}": float(dom.loc[d, "ndcg10"]) for d in dom.index}})
        ps = pd.DataFrame(per_seed)
        n = len(ps)
        row = {"system": sysname, "n_seeds": n}
        for c in [c for c in ps.columns if c != "seed"]:
            row[c] = float(ps[c].mean())
            row[c + "_sd"] = float(ps[c].std(ddof=1)) if n > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
