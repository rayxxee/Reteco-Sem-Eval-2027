"""Build review_package_v3/ and review_package_v3.zip."""
import os, shutil, zipfile, glob, csv
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
OUT  = ROOT / "review_package_v3"

DIRS = [
    "01_report",
    "02_runs",
    "03_data_outputs",
    "04_source",
    "05_tests",
    "06_logs",
]

def mk(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path

def cp(src: Path, dst: Path, label: str = ""):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.copy2(src, dst)
        print(f"  OK  {label or src.name}")
    else:
        print(f"  MISS {src}")

# ── 1. Clean slate ────────────────────────────────────────────────────────────
if OUT.exists():
    shutil.rmtree(OUT)
for d in DIRS:
    mk(OUT / d)

# ── 2. 01_report ─────────────────────────────────────────────────────────────
cp(ROOT / "report/main_a2.pdf",               OUT / "01_report/main_a2.pdf")
cp(ROOT / "report/main_a2.tex",               OUT / "01_report/main_a2.tex")
cp(ROOT / "report/main_a2.log",               OUT / "01_report/main_a2.log")
# sections
sec_src = ROOT / "report/sections_a2"
sec_dst = OUT  / "01_report/sections_a2"
if sec_src.exists():
    shutil.copytree(sec_src, sec_dst, dirs_exist_ok=True)
    print("  OK  sections_a2/")

# ── 3. 02_runs ────────────────────────────────────────────────────────────────
runs_src = ROOT / "outputs/a2/runs"
if runs_src.exists():
    for f in runs_src.glob("*.txt"):
        cp(f, OUT / "02_runs" / f.name)

# ── 4. 03_data_outputs ────────────────────────────────────────────────────────
csv_src = ROOT / "outputs/a2/tables"
for csv_name in [
    "main_results.csv",
    "significance.csv",
    "ablations.csv",
    "temporal_feature_stats.csv",
    "a6_results.csv",
]:
    cp(csv_src / csv_name, OUT / "03_data_outputs" / csv_name)

# also copy all other tables
for f in csv_src.glob("*.csv"):
    if f.name not in ["main_results.csv","significance.csv","ablations.csv",
                      "temporal_feature_stats.csv","a6_results.csv"]:
        cp(f, OUT / "03_data_outputs" / f.name)

# figures
for fig in (ROOT / "outputs/a2/figures").glob("*.png"):
    cp(fig, OUT / "03_data_outputs/figures" / fig.name)

cp(ROOT / "outputs/a2/stats_notes.md",
   OUT / "03_data_outputs/stats_notes.md")
cp(ROOT / "outputs/a2/audit_notes.md",
   OUT / "03_data_outputs/audit_notes.md")

# ── 5. 04_source ─────────────────────────────────────────────────────────────
src_src = ROOT / "src/a2"
src_dst = OUT  / "04_source"
if src_src.exists():
    shutil.copytree(src_src, src_dst / "a2", dirs_exist_ok=True)
    print("  OK  src/a2/")

cp(ROOT / "colab/README_colab.md", OUT / "04_source/README_colab.md")

# ── 6. 05_tests ───────────────────────────────────────────────────────────────
test_src = ROOT / "tests"
if test_src.exists():
    shutil.copytree(test_src, OUT / "05_tests", dirs_exist_ok=True)
    print("  OK  tests/")

# ── 7. 06_logs ────────────────────────────────────────────────────────────────
logs_src = ROOT / "outputs/a2/logs"
for log_name in [
    "benchmark.txt",
    "environment.txt",
    "git_info.txt",
    "latex_warnings.txt",
    "pytest.txt",
]:
    cp(logs_src / log_name, OUT / "06_logs" / log_name)

# ── 8. CHANGES.md ─────────────────────────────────────────────────────────────
changes = """# CHANGES — review_package_v3

Generated: {now}

## Numerical corrections (old → new)

| Item | Old value | New value | Source |
|------|-----------|-----------|--------|
| A6c MaxP macro nDCG@10 | 0.09989 | 0.23127 | Bug fix: added 256-token fallback for docs with no chunks |
| Dense512 macro nDCG@10 | 0.27669 | 0.27110 | Domain-macro convention (mean-of-domain-means, not per-query mean) |
| Dense256 macro nDCG@10 | 0.24783 | 0.24311 | Domain-macro convention |
| A6b macro nDCG@10 | 0.22046 | 0.21505 | Domain-macro convention |
| A6a Holm p-value | 0.6064 | 0.7580 | 14-test Holm family (was 13) |
| Proposed vs Frozen Dense Holm p | 0.5411 | 0.8117 | 14-test Holm family |
| Benchmark timing total | 249.9 s | 360.9 s | Real re-run log |
| Median token range (Sec 1) | "110–138" | "145–151" | Audited whitespace-token count |

## Structural corrections

- **MaxP (A6c) bug fixed**: short documents (no Colab chunks) now fall back to Dense256 score instead of being excluded from ranking.
- **Domain-macro convention**: all systems now use unweighted mean of 3 domain means everywhere (tables + text). Per-query differences only in significance table, labelled accordingly.
- **Script-generated prose**: all numbers in abstract, Sec 9.1, 9.3, 9.5 now read from CSVs via `numbers.tex` macros.
- **Audit notes**: A1 BM25/TF-IDF/LightGBM explanation cells rewritten to "cause not determined".
- **A7 test added**: paired significance test for A7 (Without Query Prefix) added to 14-test Holm family.
- **Table 4**: landscape layout, no font smaller than \\footnotesize.
- **Evidence files**: real benchmark log, environment.txt, git_info.txt, latex_warnings.txt, pytest.txt added to 06_logs/.
- **Colab README**: prominent warning that executed notebook outputs are unavailable.
- **Long-doc analysis**: uses real bge-small tokenizer (AutoTokenizer, CPU, local_files_only=True); workplace-only analysis to avoid domain confound.
""".format(now=datetime.now().isoformat(timespec="seconds"))

(OUT / "CHANGES.md").write_text(changes, encoding="utf-8")
print("  OK  CHANGES.md")

# ── 9. MANIFEST.md ────────────────────────────────────────────────────────────
manifest_lines = ["# MANIFEST — review_package_v3\n", f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n"]
manifest_lines.append("| File | Status |\n|------|--------|\n")
for f in sorted(OUT.rglob("*")):
    if f.is_file() and f.name not in ("MANIFEST.md",):
        rel = f.relative_to(OUT)
        manifest_lines.append(f"| {rel} | present |\n")

(OUT / "MANIFEST.md").write_text("".join(manifest_lines), encoding="utf-8")
print("  OK  MANIFEST.md")

# ── 10. Forbidden-word scan ────────────────────────────────────────────────────
FORBIDDEN = ["proving", "camera-ready"]
hits = []
for f in (OUT / "01_report").rglob("*.tex"):
    text = f.read_text(encoding="utf-8", errors="ignore")
    for word in FORBIDDEN:
        if word.lower() in text.lower():
            hits.append(f"  WARN forbidden word '{word}' in {f.relative_to(OUT)}")
if hits:
    print("\n".join(hits))
else:
    print("  OK  no forbidden words found")

# ── 11. Zip ───────────────────────────────────────────────────────────────────
zip_path = ROOT / "review_package_v3.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            zf.write(f, f.relative_to(ROOT))
print(f"\n  ZIP  {zip_path.name}  ({zip_path.stat().st_size/1024:.1f} KiB)")
print("\nreview_package_v3 build COMPLETE")
