"""
src/a3/cache.py
Content-addressed parquet cache for expensive intermediates (feature matrices,
cross-encoder scores). Key = sha256 of a JSON-able dict describing exactly what
was computed (inputs, model, params, code version tag). Stored under
data/processed/a3h/cache/ (gitignored; never under outputs/).
"""
from __future__ import annotations

import json
from typing import Callable

import pandas as pd

from src.a3.core import CACHE, config_hash


def cache_path(key: dict):
    return CACHE / f"{config_hash(key)[:16]}.parquet"


def cached(key: dict, builder: Callable[[], pd.DataFrame], force: bool = False) -> pd.DataFrame:
    p = cache_path(key)
    if p.exists() and not force:
        return pd.read_parquet(p)
    df = builder()
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    p.with_suffix(".key.json").write_text(json.dumps(key, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return df
