"""
src/a3/experiment_logger.py
Unified experiment evaluator and JSON logger for Assignment 3.
Reuses src/a2/eval_utils.py and cross-checks starter_kit/starter_kit/scorer.py.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "starter_kit" / "starter_kit"))

from src.a2.eval_utils import aggregate_scores, evaluate_run_per_query
from ir_metrics import ndcg_at_k

A3_METRICS = ["ndcg_cut_10", "recall_10", "recall_100", "map_cut_10", "recip_rank"]


def file_sha256(path: Union[Path, str]) -> str:
    """Return hex SHA-256 hash of a file (or 'missing' if absent)."""
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_info() -> Dict[str, Any]:
    """Return current git commit SHA, short SHA, and dirty flag."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"commit": commit, "short": commit[:7], "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "short": "unknown", "dirty": True}


def get_hardware_info() -> Dict[str, Any]:
    """Return CPU, RAM, OS, Python, and GPU info."""
    gpu = "none (CPU-only)"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "gpu": gpu,
    }


def get_peak_ram_mb() -> float:
    """Return process peak working set (or RSS fallback) in MB."""
    mi = psutil.Process().memory_info()
    peak_bytes = getattr(mi, "peak_wset", mi.rss)
    return round(float(peak_bytes) / (1024 ** 2), 2)


def evaluate_run_a3(
    run_or_by_domain: Union[Dict[str, List[Tuple[str, float]]], Dict[str, Dict[str, List[Tuple[str, float]]]]],
    qrels_by_domain: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Any]]:
    """
    Evaluate a combined flat run {qid: [(doc_id, score), ...]} or per-domain dict
    using src/a2/eval_utils.py with A3_METRICS, plus starter_kit ndcg_at_k cross-check.
    """
    per_query_by_domain: Dict[str, Dict[str, Dict[str, float]]] = {}
    sk_domain_ndcgs: List[float] = []

    for dom, qrels in qrels_by_domain.items():
        dom_run = run_or_by_domain[dom] if (dom in run_or_by_domain and isinstance(run_or_by_domain[dom], dict)) else run_or_by_domain
        per_query_by_domain[dom] = evaluate_run_per_query(dom_run, qrels, metrics=A3_METRICS)

        # Cross-check official starter_kit ir_metrics.ndcg_at_k
        q_ndcgs = []
        for qid, gold in qrels.items():
            ranked_docs = [d for d, _ in dom_run.get(qid, [])]
            q_ndcgs.append(ndcg_at_k(ranked_docs, set(gold), k=10))
        sk_domain_ndcgs.append(float(np.mean(q_ndcgs)) if q_ndcgs else 0.0)

    agg = aggregate_scores(per_query_by_domain, metrics=A3_METRICS)
    agg["starter_kit_macro_ndcg10"] = round(float(np.mean(sk_domain_ndcgs)) if sk_domain_ndcgs else 0.0, 5)
    return per_query_by_domain, agg


def log_experiment_run(
    log_id: str,
    system_name: str,
    config_path: Union[Path, str],
    seed: Union[int, str],
    train_wall_seconds: float,
    infer_wall_seconds: float,
    metrics: Dict[str, Any],
    run_files: List[Union[Path, str]],
    log_dir: Optional[Path] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write structured JSON experiment log to outputs/a3/logs/{log_id}.json."""
    out_dir = log_dir or (ROOT / "outputs" / "a3" / "logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_p = Path(config_path)
    cfg_rel = str(cfg_p.relative_to(ROOT)).replace("\\", "/") if cfg_p.is_absolute() and ROOT in cfg_p.parents else str(config_path).replace("\\", "/")
    cfg_abs = cfg_p if cfg_p.is_absolute() else (ROOT / cfg_p)

    git_info = get_git_info()
    record = {
        "system_name": system_name,
        "config_path": cfg_rel,
        "config_sha256": file_sha256(cfg_abs),
        "seed": seed,
        "git_commit": git_info["commit"],
        "git_dirty": git_info["dirty"],
        "hardware": get_hardware_info(),
        "train_wall_seconds": round(float(train_wall_seconds), 4),
        "infer_wall_seconds": round(float(infer_wall_seconds), 4),
        "peak_ram_mb": get_peak_ram_mb(),
        "metrics": metrics,
        "run_files": [
            str(Path(rf).relative_to(ROOT)).replace("\\", "/") if Path(rf).is_absolute() and ROOT in Path(rf).parents else str(rf).replace("\\", "/")
            for rf in run_files
        ],
        "extra": extra or {},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    out_path = out_dir / f"{log_id}.json"
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return out_path


def save_predictions(df_preds: pd.DataFrame, filename: str, pred_dir: Optional[Path] = None) -> Path:
    """Save prediction DataFrame under outputs/a3/predictions/."""
    out_dir = pred_dir or (ROOT / "outputs" / "a3" / "predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    if filename.endswith(".parquet"):
        df_preds.to_parquet(out_path, index=False)
    else:
        df_preds.to_csv(out_path, index=False)
    return out_path
