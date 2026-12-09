"""
src/a3/core.py
Small shared helpers for the A3 (hybrid) pipeline: constants, config hashing,
CRLF-safe LightGBM loading, seed statistics (sample SD) and reproducible LightGBM params.

Conventions (A3_HYBRID_PLAN.md):
  * seeds 42-46 for final models; CV fold seed fixed at 42;
  * variation across seeds is reported as the SAMPLE SD (ddof=1), captioned
    "sample SD over n seeds" (DEVIATIONS P0-12 / P0-21).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data" / "raw" / "track1_tempo"
SPLITS = ROOT / "data" / "splits"
PROC_A2 = ROOT / "data" / "processed" / "a2"
CACHE = ROOT / "data" / "processed" / "a3h" / "cache"
OUT = ROOT / "outputs" / "a3"
REGISTRY = OUT / "registry"

DOMAINS = ["quant", "law", "workplace"]
SEEDS = [42, 43, 44, 45, 46]
FOLD_SEED = 42
N_FOLDS = 5


def load_yaml(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_hash(cfg: dict) -> str:
    """sha256 of the canonical (sorted-key, compact) JSON of a config."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_booster(path: Path | str):
    """Load a LightGBM text model; tolerant of CRLF checkouts (DEVIATIONS P0-14)."""
    import lightgbm as lgb
    text = Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n")
    return lgb.Booster(model_str=text)


def seed_stats(values: Iterable[float]) -> dict:
    """Mean and SAMPLE SD (ddof=1) over seeds; SD is 0.0 for a single value."""
    v = np.asarray(list(values), dtype=float)
    n = int(v.size)
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {"mean": float(v.mean()) if n else math.nan, "sd": sd, "n": n,
            "caption": f"sample SD over {n} seeds"}


def fold_stats(values: Iterable[float]) -> dict:
    """Mean, sample SD (ddof=1) and standard error SD/sqrt(k) over CV folds."""
    v = np.asarray(list(values), dtype=float)
    k = int(v.size)
    sd = float(np.std(v, ddof=1)) if k > 1 else 0.0
    return {"mean": float(v.mean()), "sd": sd, "se": sd / math.sqrt(k) if k else math.nan, "k": k}


def lgb_params(seed: int, **kw) -> dict:
    """LightGBM sklearn-API params made reproducible: deterministic, row-wise, fixed threads."""
    p = {"random_state": seed, "deterministic": True, "force_row_wise": True,
         "n_jobs": 4, "verbose": -1}
    p.update(kw)
    return p
