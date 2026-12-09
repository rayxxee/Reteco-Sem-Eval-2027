"""
src/a3/run_registry.py
Every A3 run gets an ID, its own directory and a summary.json.

  run_id  = {exp}-{config_hash[:8]}-s{seed}
  dir     = outputs/a3/registry/<run_id>/
            config.yaml, log.txt, summary.json, [per_query.csv], [run.trec], [checkpoints/*]
  index   = outputs/a3/registry/index.csv  (one row per finished run)

Runs are idempotent: if summary.json exists the run is skipped unless force=True.
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import psutil
import yaml

from src.a3 import metrics
from src.a3.core import REGISTRY, ROOT, config_hash

TRACKED_PKGS = ["lightgbm", "numpy", "pandas", "scikit-learn", "pytrec_eval-terrier", "pyarrow", "scipy"]


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in TRACKED_PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def _peak_ram_mb() -> float:
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)  # Windows
    if peak is None:
        import resource  # POSIX
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = ru * (1 if sys.platform == "darwin" else 1024)
    return round(peak / 2**20, 1)


class Run:
    def __init__(self, exp: str, config: dict, seed: Optional[int] = None, force: bool = False,
                 registry: Path = REGISTRY):
        self.exp, self.config, self.seed = exp, config, seed
        self.hash = config_hash(config)
        self.run_id = f"{exp}-{self.hash[:8]}" + (f"-s{seed}" if seed is not None else "")
        self.dir = registry / self.run_id
        self.registry = registry
        self.skip = (self.dir / "summary.json").exists() and not force
        self._t0 = None
        self._start = None

    # ── lifecycle ──
    def __enter__(self):
        if self.skip:
            return self
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8")
        (self.dir / "log.txt").write_text("", encoding="utf-8")
        self._t0, self._start = time.perf_counter(), datetime.now(timezone.utc)
        self.log(f"run {self.run_id} started; config sha256 {self.hash}")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and not self.skip:
            self.log(f"FAILED: {exc_type.__name__}: {exc}")
        return False

    def log(self, msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line)
        with open(self.dir / "log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ── artefacts ──
    def save_per_query(self, df: pd.DataFrame, name: str = "per_query.csv") -> Path:
        p = self.dir / name
        df.to_csv(p, index=False)
        return p

    def save_run(self, run: dict, expected_qids: Optional[Iterable[str]] = None, k: int = 100,
                 name: str = "run.trec") -> Path:
        p = self.dir / name
        metrics.write_run(p, run, run_id=self.run_id, k=k, expected_qids=expected_qids)
        return p

    def save_checkpoint(self, booster, name: str) -> Path:
        d = self.dir / "checkpoints"
        d.mkdir(exist_ok=True)
        p = d / name
        booster.save_model(str(p))
        return p

    def finish(self, results: dict) -> dict:
        end = datetime.now(timezone.utc)
        summary = {
            "run_id": self.run_id, "experiment": self.exp, "seed": self.seed,
            "config_sha256": self.hash,
            "git_commit": _git("rev-parse", "HEAD"),
            # dirty = uncommitted changes to TRACKED files (the run's own new outputs don't count)
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "started_utc": self._start.isoformat(timespec="seconds"),
            "finished_utc": end.isoformat(timespec="seconds"),
            "runtime_s": round(time.perf_counter() - self._t0, 2),
            "peak_ram_mb": _peak_ram_mb(),
            "platform": platform.platform(),
            "versions": _versions(),
            "results": results,
        }
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
        self._index(summary)
        self.log(f"finished in {summary['runtime_s']}s")
        return summary

    def _index(self, s: dict) -> None:
        idx = self.registry / "index.csv"
        new = not idx.exists()
        with open(idx, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run_id", "experiment", "seed", "config_sha256", "git_commit", "git_dirty",
                            "finished_utc", "runtime_s", "peak_ram_mb"])
            w.writerow([s["run_id"], s["experiment"], s["seed"], s["config_sha256"], s["git_commit"],
                        s["git_dirty"], s["finished_utc"], s["runtime_s"], s["peak_ram_mb"]])

    def load_summary(self) -> dict:
        return json.loads((self.dir / "summary.json").read_text(encoding="utf-8"))
