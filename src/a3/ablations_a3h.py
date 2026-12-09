"""
src/a3/ablations_a3h.py
Pre-registered ablations (PROTOCOL_A3.md §4), each on dev (seeds 42-46) AND corrected train-CV
(frozen folds, full qrels, seeds 42-46).

On the A2 design (reference = S5 retrained in the A3 harness, 50 trees x 31 leaves x 50 negatives):
  A1 no temporal | A2 no dense | A3 no lexical | A4 pointwise (binary) | A5a BM25@50 pool | A5b Dense@100 pool
  A10a dense features only | A10b dense + temporal | A11 negatives {10, 25, 100, all}
On Proposed (final) (deterministic):
  P-CEonly (alpha=0) | P-BGE (BGE instead of MiniLM) | P-densepool (Dense@100 pool)
Descriptive:
  A8 learning curve (S5 and C4; 25/50/75/100% of train queries x 3 subsamples x 5 seeds)
  A12 regularisation grid around S5 (min_child_samples x lambda_l2; CV only, seed 42)

    python -m src.a3.ablations_a3h [--only A8 ...]
Outputs: outputs/a3/ablations/{dev_per_query.csv, cv_per_query.csv, pool_recall.csv, a8_*.csv, a12_grid.csv}
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import downsample_negatives_per_query, evaluate_predictions_to_run, prepare_lgbm_data
from src.a3 import candidates as C
from src.a3 import cv_corrected as cv
from src.a3 import metrics
from src.a3.core import N_FOLDS, ROOT, SEEDS, lgb_params, load_yaml
from src.a3.dev_eval import load_dev_pool, load_train_pool

OUT = ROOT / "outputs" / "a3" / "ablations"
GROUPS = load_yaml(ROOT / "configs" / "ablations.yaml")["feature_groups"]
TEMPORAL, DENSE, LEXICAL = (GROUPS[k] for k in ("temporal", "dense", "lexical"))
S5_CFG = {"n_estimators": 50, "num_leaves": 31, "max_negatives": 50}
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
N_SUB = 3


class PointwiseSystem(cv.LambdaRankSystem):
    """A4: same features / hyperparameters, binary log-loss (LGBMClassifier), as in A2 ablations.py."""

    def fit(self, train_rows, seed, fold):
        import lightgbm as lgb
        rows = train_rows
        if self.max_negatives is not None:
            rows = downsample_negatives_per_query(train_rows, max_negatives=self.max_negatives, seed=seed + fold)
        X, y, _, _ = prepare_lgbm_data(rows, self.features)
        self.model = lgb.LGBMClassifier(objective="binary", **lgb_params(seed, **self.hp))
        self.model.fit(X, y)
        return self

    def predict(self, rows):
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return self.model.predict_proba(rows[self.features].to_numpy(dtype=np.float32))[:, 1]


def s5_feats(drop=(), keep=None):
    if keep is not None:
        return [f for f in FEATURE_COLUMNS if f in set(keep)]
    return [f for f in FEATURE_COLUMNS if f not in set(drop)]


def lr(feats, max_negatives=50, **kw):
    return lambda: cv.LambdaRankSystem(feats, n_estimators=50, num_leaves=31, max_negatives=max_negatives,
                                       **{**C.A2_FIXED, **kw})


ABLATIONS = {  # name -> (system factory, pool filter or None)
    "S5_ref": (lr(FEATURE_COLUMNS), None),
    "A1_no_temporal": (lr(s5_feats(drop=TEMPORAL)), None),
    "A2_no_dense": (lr(s5_feats(drop=DENSE)), None),
    "A3_no_lexical": (lr(s5_feats(drop=LEXICAL)), None),
    "A4_pointwise": (lambda: PointwiseSystem(FEATURE_COLUMNS, n_estimators=50, num_leaves=31, max_negatives=50,
                                             **C.A2_FIXED), None),
    "A5a_pool_bm25at50": (lr(FEATURE_COLUMNS), lambda d: d[d["bm25_rank"] <= 50]),
    "A5b_pool_dense100": (lr(FEATURE_COLUMNS), lambda d: d[d["in_dense"] == 1]),
    "A10a_dense_only": (lr(s5_feats(keep=DENSE)), None),
    "A10b_dense_temporal": (lr(s5_feats(keep=DENSE + TEMPORAL)), None),
    "A11_neg10": (lr(FEATURE_COLUMNS, max_negatives=10), None),
    "A11_neg25": (lr(FEATURE_COLUMNS, max_negatives=25), None),
    "A11_neg100": (lr(FEATURE_COLUMNS, max_negatives=100), None),
    "A11_negall": (lr(FEATURE_COLUMNS, max_negatives=None), None),
}
P_ABLATIONS = {  # deterministic variants of Proposed (final)
    "P_final": ("minilm", 0.3, None),
    "P_CEonly": ("minilm", 0.0, None),
    "P_BGE": ("bge", 0.3, None),
    "P_densepool": ("minilm", 0.3, lambda d: d[d["in_dense"] == 1]),
}


def _run(rows, scores):
    return evaluate_predictions_to_run(rows, np.asarray(scores), top_k=100)


def dev_and_cv(name, factory, filt, tr, dv, folds, qrels, seeds=SEEDS):
    trp = filt(tr) if filt else tr
    dvp = filt(dv) if filt else dv
    dev_rows, cv_rows = [], []
    for s in seeds:
        m = factory().fit(trp, seed=s, fold=0)
        dev_rows.append(metrics.evaluate(_run(dvp, m.predict(dvp)), qrels).assign(system=name, seed=s))
        for k in range(N_FOLDS):
            tq = set(folds[folds.fold != k].query_id)
            vq = folds[folds.fold == k]
            t, v = trp[trp.query_id.isin(tq)], trp[trp.query_id.isin(set(vq.query_id))]
            cv.assert_fit_scope(t, tq, what=f"{name} fold {k}")
            mk = factory().fit(t, seed=s, fold=k)
            cv_rows.append(cv.score_fold(_run(v, mk.predict(v)), vq).assign(system=name, seed=s, fold=k))
    return pd.concat(dev_rows), pd.concat(cv_rows)


def p_dev_and_cv(name, model, alpha, filt, tr, dv, folds, qrels):
    trp = filt(tr) if filt else tr
    dvp = filt(dv) if filt else dv
    dev = metrics.evaluate(_run(dvp, C.mix(dvp, alpha, dvp[f"ce_{model}"].to_numpy())), qrels).assign(system=name, seed=-1)
    parts = []
    for k in range(N_FOLDS):
        vq = folds[folds.fold == k]
        v = trp[trp.query_id.isin(set(vq.query_id))]
        parts.append(cv.score_fold(_run(v, C.mix(v, alpha, v[f"ce_{model}"].to_numpy())), vq)
                     .assign(system=name, seed=-1, fold=k))
    return dev, pd.concat(parts)


def pool_recall(tr, dv):
    """Gold recall of each pool (fraction of all gold docs that are in the pool; macro over domains)."""
    rows = []
    for split, pool in (("train", tr), ("dev", dv)):
        qrels = metrics.load_qrels_split(split)
        for pname, f in (("union", lambda d: d), ("bm25@50", lambda d: d[d.bm25_rank <= 50]),
                         ("dense@100", lambda d: d[d.in_dense == 1])):
            p = f(pool)
            inpool = set(zip(p.query_id, p.doc_id))
            per_dom = []
            for dom, qr in qrels.items():
                rec = [np.mean([(q, g) in inpool for g in gs]) for q, gs in qr.items() if gs]
                per_dom.append(np.mean(rec))
                rows.append({"split": split, "pool": pname, "domain": dom, "recall": float(np.mean(rec))})
            rows.append({"split": split, "pool": pname, "domain": "macro", "recall": float(np.mean(per_dom))})
    return pd.DataFrame(rows)


def subsample_queries(qdf: pd.DataFrame, frac: float, rng) -> set:
    """Domain-stratified query subsample."""
    keep = []
    for _, g in qdf.groupby("domain"):
        n = max(1, int(round(frac * len(g))))
        keep += list(rng.choice(g.query_id.to_numpy(), size=n, replace=False))
    return set(keep)


def learning_curve(tr, dv, folds, qrels):
    systems = {"S5": (lr(FEATURE_COLUMNS), FEATURE_COLUMNS),
               "C4": (lambda: cv.LambdaRankSystem(FEATURE_COLUMNS + C.ce_cols(["minilm"]), n_estimators=50,
                                                  num_leaves=15, max_negatives=25, **C.A2_FIXED), None)}
    qall = folds[["query_id", "domain"]]
    dev_rows, cv_rows = [], []
    for sname, (factory, _) in systems.items():
        for frac in FRACTIONS:
            for sub in range(N_SUB if frac < 1 else 1):
                rng = np.random.default_rng(1000 * sub + int(frac * 100))
                q_dev = subsample_queries(qall, frac, rng)
                for s in SEEDS:
                    m = factory().fit(tr[tr.query_id.isin(q_dev)], seed=s, fold=0)
                    ev = metrics.evaluate(_run(dv, m.predict(dv)), qrels)
                    dev_rows.append({"system": sname, "frac": frac, "sub": sub, "seed": s, "n_queries": len(q_dev),
                                     "ndcg10": metrics.macro(ev)["macro"]["ndcg10"]})
                    fm = []
                    for k in range(N_FOLDS):
                        tq_all = folds[folds.fold != k][["query_id", "domain"]]
                        rng_k = np.random.default_rng(1000 * sub + int(frac * 100) + 7 * k)
                        tq = subsample_queries(tq_all, frac, rng_k) if frac < 1 else set(tq_all.query_id)
                        vq = folds[folds.fold == k]
                        v = tr[tr.query_id.isin(set(vq.query_id))]
                        mk = factory().fit(tr[tr.query_id.isin(tq)], seed=s, fold=k)
                        pq = cv.score_fold(_run(v, mk.predict(v)), vq)
                        fm.append(pq.groupby("domain").ndcg10.mean().mean())
                    cv_rows.append({"system": sname, "frac": frac, "sub": sub, "seed": s,
                                    "n_train_queries_per_fold": len(tq), "cv_ndcg10": float(np.mean(fm))})
                print(f"A8 {sname} frac={frac} sub={sub} done", flush=True)
    return pd.DataFrame(dev_rows), pd.DataFrame(cv_rows)


def a12_grid(tr, folds):
    """S5 (50 x 31 x 50) with min_child_samples x lambda_l2; corrected CV, seed 42 (descriptive)."""
    rows = []
    for mcs in (5, 20, 50):
        for l2 in (0.0, 1.0, 10.0):
            fac = lambda mcs=mcs, l2=l2: cv.LambdaRankSystem(  # noqa: E731
                FEATURE_COLUMNS, n_estimators=50, num_leaves=31, max_negatives=50, learning_rate=0.05,
                min_child_samples=mcs, subsample=0.8, colsample_bytree=0.8)
            def make(mcs=mcs, l2=l2):
                m = fac()
                m.hp["reg_lambda"] = l2
                return m
            r = cv.cv_pool_system(make, tr, seed=42, folds=folds)
            rows.append({"min_child_samples": mcs, "reg_lambda": l2, "cv_mean": r.stats["mean"], "cv_se": r.stats["se"]})
            print(f"A12 mcs={mcs} l2={l2}: {r.stats['mean']:.4f}", flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    tr, dv, folds = load_train_pool(), load_dev_pool(), cv.load_folds()
    qrels = metrics.load_qrels_split("dev")
    want = lambda k: not a.only or k in a.only  # noqa: E731

    if want("main"):
        devs, cvs = [], []
        for name, (fac, filt) in ABLATIONS.items():
            d, c = dev_and_cv(name, fac, filt, tr, dv, folds, qrels)
            devs.append(d); cvs.append(c)
            print(f"{name}: dev {d.groupby('seed').apply(lambda g: metrics.macro(g)['macro']['ndcg10'], include_groups=False).mean():.4f}"
                  f" | cv {c.groupby(['seed', 'fold', 'domain']).ndcg10.mean().groupby(['seed', 'fold']).mean().mean():.4f}", flush=True)
        for name, (m, al, filt) in P_ABLATIONS.items():
            d, c = p_dev_and_cv(name, m, al, filt, tr, dv, folds, qrels)
            devs.append(d); cvs.append(c)
            print(f"{name}: dev {metrics.macro(d)['macro']['ndcg10']:.4f}", flush=True)
        pd.concat(devs).to_csv(OUT / "dev_per_query.csv", index=False)
        pd.concat(cvs).to_csv(OUT / "cv_per_query.csv", index=False)
        pool_recall(tr, dv).to_csv(OUT / "pool_recall.csv", index=False)
    if want("A8"):
        d, c = learning_curve(tr, dv, folds, qrels)
        d.to_csv(OUT / "a8_dev.csv", index=False)
        c.to_csv(OUT / "a8_cv.csv", index=False)
    if want("A12"):
        a12_grid(tr, folds).to_csv(OUT / "a12_grid.csv", index=False)


if __name__ == "__main__":
    main()
