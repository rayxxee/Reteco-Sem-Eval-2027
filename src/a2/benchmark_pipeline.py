"""
src/a2/benchmark_pipeline.py
Runs the full reproduction pipeline end-to-end,
records exact wall-clock timing for each stage using time.perf_counter(),
asserts zero failures, and prints/saves a formatted benchmark summary to outputs/a2/logs/benchmark.txt.
"""
import time
import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LOGS_DIR = ROOT / "outputs" / "a2" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

STAGES = [
    ("Stage 1: Baselines", ["py", "-3.12", "src/a2/run_baselines.py", "configs/base.yaml"]),
    ("Stage 2: Candidate Pools", ["py", "-3.12", "src/a2/candidates.py", "configs/base.yaml"]),
    ("Stage 3: Feature Extraction", ["py", "-3.12", "src/a2/features_a2.py", "configs/base.yaml"]),
    ("Stage 4: Ranker CV & Rerank", ["py", "-3.12", "src/a2/rerank_a2.py", "--config", "configs/proposed.yaml"]),
    ("Stage 4b: Checkpoint Resume", ["py", "-3.12", "src/a2/rerank_a2.py", "--resume"]),
    ("Stage 5: Ablation Studies (A1-A5)", ["py", "-3.12", "src/a2/ablations.py", "--config", "configs/ablations.yaml"]),
    ("Stage 6: Significance Tests", ["py", "-3.12", "src/a2/stats.py"]),
    ("Stage 7: A6/A7 Ablations & Holm Significance", ["py", "-3.12", "src/a2/run_a6.py"]),
    ("Stage 8a: LaTeX Tables", ["py", "-3.12", "src/a2/csv_to_latex.py"]),
    ("Stage 8b: Report Number Macros", ["py", "-3.12", "src/a2/generate_report_numbers.py"]),
    ("Stage 9: Validation & Tests", ["py", "-3.12", "src/a2/validate_runs.py"]),
]


def main():
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    log("=" * 80)
    log("RETECO ASSIGNMENT 2: FULL END-TO-END BENCHMARK & TIMING AUDIT")
    log("=" * 80)

    timings = {}
    total_start = time.perf_counter()

    for name, cmd in STAGES:
        log(f"\n>>> Running {name}...")
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        t1 = time.perf_counter()
        elapsed = t1 - t0
        timings[name] = elapsed
        if res.returncode != 0:
            log(f"FAILED {name} (exit code {res.returncode}):")
            log(res.stderr[:500])
            # Save partial log before exiting
            with open(LOGS_DIR / "benchmark.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(log_lines) + "\n")
            sys.exit(res.returncode)
        log(f"    Completed in {elapsed:.1f}s")

    # Run pytest separately in Stage 9
    log("\n>>> Running Stage 9b: Pytest Suite...")
    t0 = time.perf_counter()
    res_pytest = subprocess.run(["py", "-3.12", "-m", "pytest", "tests/", "-v"], cwd=str(ROOT), capture_output=True, text=True)
    t1 = time.perf_counter()
    timings["Stage 9b: Pytest Suite"] = t1 - t0
    assert res_pytest.returncode == 0, f"Pytest failed:\n{res_pytest.stdout}"
    log(f"    Completed in {t1 - t0:.1f}s")

    total_elapsed = time.perf_counter() - total_start

    log("\n" + "=" * 80)
    log("BENCHMARK SUMMARY: EXACT WALL-CLOCK TIMINGS PER STAGE")
    log("=" * 80)
    for name, el in timings.items():
        log(f"  {name:<45}: {el:>6.1f}s ({el/60:>4.2f} min)")
    log("-" * 80)
    log(f"  {'Total Pipeline Execution':<45}: {total_elapsed:>6.1f}s ({total_elapsed/60:>4.2f} min)")
    log("=" * 80)

    out_file = LOGS_DIR / "benchmark.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"\nSaved benchmark log to {out_file}")


if __name__ == "__main__":
    main()
