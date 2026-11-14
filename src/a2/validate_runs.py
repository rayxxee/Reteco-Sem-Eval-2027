"""
src/a2/validate_runs.py
Validates every TREC run file in outputs/a2/runs/ and prints
one PASS or FAIL line per file with the exact reason for any failure.
Returns exit code 0 if all pass, 1 if any fail.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.a2.eval_utils import validate_run_file


def main():
    run_dir = ROOT / "outputs" / "a2" / "runs"
    if not run_dir.exists():
        print(f"Directory not found: {run_dir}")
        sys.exit(1)

    run_files = sorted(list(run_dir.glob("*.run")))
    if not run_files:
        print(f"No .run files found in {run_dir}")
        sys.exit(1)

    failures = 0
    print(f"Validating {len(run_files)} TREC run files in {run_dir}:")
    for rf in run_files:
        res = validate_run_file(rf)
        if res["is_valid"]:
            print(f"PASS: {rf.name:<35} | queries={res['num_queries']:<3} | rows={res['num_rows']:<5}")
        else:
            err_str = "; ".join(res["errors"][:3])
            print(f"FAIL: {rf.name:<35} | {err_str}")
            failures += 1

    print(f"\nValidation Summary: {len(run_files)} checked, {failures} failures.")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
