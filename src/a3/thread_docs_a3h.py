"""
src/a3/thread_docs_a3h.py
Same-thread documents (DEVIATIONS CP5-4; post-hoc observation, never used by any reported system).

Definition: a corpus document is "same-thread" for a query when the part of its id before the first "_"
(after the "<domain>/" prefix) equals the query's thread id (the part of the query id before "_").
Example: query 78710_1068 <-> document quant/78710_0a223f7676d42e6c_6.txt.

1. Census -> outputs/a3/hybrid/errors/thread_docs.csv (per query: #same-thread docs, #gold among them,
   #in the top 10 of Dense-256 / Proposed (final)).
2. Sensitivity (post-hoc, NOT a system): re-score saved dev runs after removing same-thread documents,
   to see whether any reported comparison depends on them -> outputs/a3/hybrid/errors/thread_sensitivity.csv

    python -m src.a3.thread_docs_a3h
"""
from __future__ import annotations

import pandas as pd

from src.a3 import metrics
from src.a3.core import DATA, DOMAINS, ROOT, SEEDS
from src.a3.dev_eval import read_runs
from src.data_utils import iter_jsonl

OUT = ROOT / "outputs" / "a3" / "hybrid" / "errors"
R = ROOT / "outputs"


def thread_of_doc(doc_id: str) -> str:
    return doc_id.split("/", 1)[-1].split("_")[0]


def thread_of_query(qid: str) -> str:
    return qid.split("_")[0]


def corpus_threads() -> dict:
    by = {}
    for dom in DOMAINS:
        for rec in iter_jsonl(DATA / dom / "documents.jsonl"):
            by.setdefault((dom, thread_of_doc(rec["id"])), set()).add(rec["id"])
    return by


def runs() -> dict:
    out = {"Dense256": [read_runs([R / f"runs/dense_{d}_dev.trec" for d in DOMAINS])],
           "Proposed (final)": [metrics.read_trec_run(R / "a3/dev/runs/proposed_final.trec")],
           "S5": [read_runs([R / f"a2/runs/proposed_seed{s}.run"]) for s in SEEDS],
           "E1_minilm": [metrics.read_trec_run(R / "a3/dev/runs/E1_minilm.trec")],
           "C4": [metrics.read_trec_run(R / f"a3/dev/runs/C4_s{s}.trec") for s in SEEDS]}
    return out


def drop_thread(run: dict) -> dict:
    return {q: [(d, s) for d, s in docs if thread_of_doc(d) != thread_of_query(q)] for q, docs in run.items()}


def top10(run, q):
    return [d for d, _ in sorted(run.get(q, []), key=lambda x: -x[1])[:10]]


def main():
    by = corpus_threads()
    rs = runs()
    rows = []
    for split in ("train", "dev"):
        qrels = metrics.load_qrels_split(split)
        for dom in DOMAINS:
            for q, gold in qrels[dom].items():
                same = by.get((dom, thread_of_query(q)), set())
                r = {"split": split, "domain": dom, "query_id": q, "n_thread_docs": len(same),
                     "n_thread_docs_gold": len(same & set(gold)), "n_gold": len(gold)}
                if split == "dev":
                    for name in ("Dense256", "Proposed (final)"):
                        r[f"{name}_thread_docs_in_top10"] = sum(d in same for d in top10(rs[name][0], q))
                rows.append(r)
    census = pd.DataFrame(rows)
    census.to_csv(OUT / "thread_docs.csv", index=False)

    qd = metrics.load_qrels_split("dev")
    sens = []
    for name, rl in rs.items():
        for variant, f in (("as reported", lambda x: x), ("same-thread removed (post-hoc)", drop_thread)):
            vals = [metrics.macro(metrics.evaluate(f(run), qd))["macro"]["ndcg10"] for run in rl]
            sens.append({"system": name, "variant": variant, "ndcg10": sum(vals) / len(vals), "n_runs": len(vals)})
    s = pd.DataFrame(sens)
    s.to_csv(OUT / "thread_sensitivity.csv", index=False)
    g = census.groupby("split")
    print(g[["n_thread_docs", "n_thread_docs_gold"]].sum(), g.apply(lambda x: (x.n_thread_docs > 0).sum(), include_groups=False))
    print(s.pivot(index="system", columns="variant", values="ndcg10").round(4))


if __name__ == "__main__":
    main()
