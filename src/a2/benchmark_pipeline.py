"""
src/a2/benchmark_pipeline.py
Runs the full 7-stage reproduction pipeline end-to-end,
records exact wall-clock timing for each stage using time.perf_counter(),
asserts zero failures, and prints a formatted benchmark summary.
"""
import time
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

STAGES = [
    ("Stage 1: Baselines", ["py", "-3.12", "src/a2/run_baselines.py", "configs/base.yaml"]),
    ("Stage 2: Candidate Pools", ["py", "-3.12", "src/a2/candidates.py", "configs/base.yaml"]),
    ("Stage 3: Feature Extraction", ["py", "-3.12", "src/a2/features_a2.py", "configs/base.yaml"]),
    ("Stage 4: Ranker CV & Rerank", ["py", "-3.12", "src/a2/rerank_a2.py", "--config", "configs/proposed.yaml"]),
    ("Stage 5: Ablation Studies", ["py", "-3.12", "src/a2/ablations.py", "--config", "configs/ablations.yaml"]),
    ("Stage 6: Significance Tests", ["py", "-3.12", "src/a2/stats.py"]),
    ("Stage 7: Validation & Pytest", ["py", "-3.12", "src/a2/validate_runs.py"]),
]


def main():
    print("=" * 80)
    print("RETECO ASSIGNMENT 2: FULL END-TO-END BENCHMARK & TIMING AUDIT")
    print("=" * 80)

    timings = {}
    total_start = time.perf_counter()

    for name, cmd in STAGES:
        print(f"\n>>> Running {name}...")
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        t1 = time.perf_counter()
        elapsed = t1 - t0
        timings[name] = elapsed
        if res.returncode != 0:
            print(f"FAILED {name} (exit code {res.returncode}):")
            print(res.stderr[:500])
            sys.exit(res.returncode)
        print(f"    Completed in {elapsed:.1f}s")

    # Run pytest separately in stage 7
    t0 = time.perf_counter()
    res_pytest = subprocess.run(["py", "-3.12", "-m", "pytest", "tests/", "-v"], cwd=str(ROOT), capture_output=True, text=True)
    t1 = time.perf_counter()
    timings["Stage 7 (Pytest)"] = t1 - t0
    assert res_pytest.returncode == 0, f"Pytest failed:\n{res_pytest.stdout}"

    total_elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY: EXACT WALL-CLOCK TIMINGS PER STAGE")
    print("=" * 80)
    for name, el in timings.items():
        print(f"  {name:<30}: {el:>6.1f}s ({el/60:>4.2f} min)")
    print("-" * 80)
    print(f"  {'Total Pipeline Execution':<30}: {total_elapsed:>6.1f}s ({total_elapsed/60:>4.2f} min)")
    print("=" * 80)


if __name__ == "__main__":
    main()
