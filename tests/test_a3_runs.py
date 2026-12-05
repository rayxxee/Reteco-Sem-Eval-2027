"""
tests/test_a3_runs.py
Validates every TREC run file in outputs/a3/runs/ and every JSON log in outputs/a3/logs/.
"""
import json
import math
import re
from pathlib import Path

from src.data_utils import load_corpus, load_qrels
from src.a2.eval_utils import validate_run_file

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "raw" / "track1_tempo"
A3_RUNS_DIR = ROOT / "outputs" / "a3" / "runs"
A3_LOGS_DIR = ROOT / "outputs" / "a3" / "logs"

DOMAINS = ["quant", "law", "workplace"]
DOMAIN_SPLIT_RE = re.compile(r"_(quant|law|workplace)_(train|dev)$")
REQUIRED_LOG_KEYS = {
    "system_name",
    "config_path",
    "config_sha256",
    "seed",
    "git_commit",
    "hardware",
    "train_wall_seconds",
    "infer_wall_seconds",
    "peak_ram_mb",
    "metrics",
    "run_files",
    "timestamp_utc",
}
REQUIRED_METRICS = {"ndcg_cut_10", "recall_10", "recall_100", "map_cut_10", "recip_rank"}


def test_all_a3_run_files_valid():
    run_files = sorted(A3_RUNS_DIR.glob("*.run"))
    assert len(run_files) > 0, f"No .run files found in {A3_RUNS_DIR}"

    valid_docs_by_dom = {}
    qrels_by_dom_split = {}
    for dom in DOMAINS:
        d_dir = DATA_ROOT / dom
        doc_ids, _ = load_corpus(d_dir)
        valid_docs_by_dom[dom] = set(doc_ids)
        qrels_by_dom_split[dom] = {
            "train": set(load_qrels(d_dir, "train").keys()),
            "dev": set(load_qrels(d_dir, "dev").keys()),
        }

    all_dev_qids = set().union(*(qrels_by_dom_split[d]["dev"] for d in DOMAINS))
    all_valid_docs = set().union(*(valid_docs_by_dom[d] for d in DOMAINS))

    for rf in run_files:
        m = DOMAIN_SPLIT_RE.search(rf.stem)
        if m:
            dom, split = m.group(1), m.group(2)
            expected_qids = qrels_by_dom_split[dom][split]
            valid_docs = valid_docs_by_dom[dom]
        else:
            expected_qids = all_dev_qids
            valid_docs = all_valid_docs

        res = validate_run_file(rf, expected_qids=expected_qids, valid_doc_ids=valid_docs)
        assert res["is_valid"] is True, f"Run {rf.name} invalid: {res['errors']}"
        assert res["errors"] == [], f"Errors in {rf.name}: {res['errors']}"
        assert res["warnings"] == [], f"Warnings in {rf.name}: {res['warnings']}"


def test_all_a3_experiment_logs_valid():
    log_files = sorted(A3_LOGS_DIR.glob("*.json"))
    assert len(log_files) > 0, f"No .json experiment logs found in {A3_LOGS_DIR}"

    for lf in log_files:
        data = json.loads(lf.read_text(encoding="utf-8"))
        missing = REQUIRED_LOG_KEYS - set(data.keys())
        assert not missing, f"Log {lf.name} missing keys: {missing}"
        assert "macro" in data["metrics"], f"Log {lf.name} missing metrics['macro']"
        macro = data["metrics"]["macro"]
        for m in REQUIRED_METRICS:
            assert m in macro, f"Log {lf.name} missing macro metric '{m}'"
            val = float(macro[m])
            assert math.isfinite(val) and 0.0 <= val <= 1.0, (
                f"Log {lf.name} metric {m}={val} out of [0, 1]"
            )
