"""
src/a3/package_submission.py
Prompt 18: Build RETECO_A3_submission.zip and Overleaf-ready report_a3_overleaf.zip,
verify zip integrity via testzip(), and test standalone Overleaf compilation via
bin/tectonic.exe --only-cached in a temporary directory.
"""
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def add_path_to_zip(zf: zipfile.ZipFile, path: Path, arc_prefix: str = "") -> int:
    count = 0
    if path.is_file():
        arcname = f"{arc_prefix}/{path.name}".lstrip("/") if arc_prefix else path.relative_to(ROOT).as_posix()
        zf.write(path, arcname)
        return 1
    for p in sorted(path.rglob("*")):
        if p.is_dir():
            continue
        parts = set(p.parts)
        if "__pycache__" in parts or ".pytest_cache" in parts or ".git" in parts:
            continue
        if p.suffix == ".pyc":
            continue
        rel = p.relative_to(ROOT).as_posix()
        zf.write(p, rel)
        count += 1
    return count


def build_submission_zip() -> Path:
    out_zip = ROOT / "RETECO_A3_submission.zip"
    include_paths = [
        ROOT / "README.md",
        ROOT / "MANIFEST.md",
        ROOT / "requirements.txt",
        ROOT / "run_all_a3.ps1",
        ROOT / "run_all_a3.sh",
        ROOT / "src",
        ROOT / "configs",
        ROOT / "colab",
        ROOT / "tests",
        ROOT / "demo",
        ROOT / "outputs" / "a3",
        ROOT / "report" / "a3",
        ROOT / "report" / "refs.bib",
    ]
    total = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in include_paths:
            if p.exists():
                total += add_path_to_zip(zf, p)
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in {out_zip}: {bad}"
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Built {out_zip.name}: {total} files, {size_mb:.2f} MB (testzip=OK)")
    return out_zip


def build_overleaf_zip() -> Path:
    out_zip = ROOT / "report_a3_overleaf.zip"
    rep_dir = ROOT / "report" / "a3"

    main_tex = (rep_dir / "main.tex").read_text(encoding="utf-8")
    overleaf_main = main_tex.replace(r"\bibliography{../refs}", r"\bibliography{refs}")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", overleaf_main)
        zf.write(rep_dir / "numbers.tex", "numbers.tex")
        zf.write(ROOT / "report" / "refs.bib", "refs.bib")
        for sub in ("sections", "tables"):
            for f in sorted((rep_dir / sub).glob("*.tex")):
                zf.write(f, f"{sub}/{f.name}")
        for f in sorted((rep_dir / "figures").glob("*.pdf")):
            zf.write(f, f"figures/{f.name}")

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in {out_zip}: {bad}"
        n_files = len(zf.namelist())

    # Verify standalone compilation using bin/tectonic.exe --only-cached
    tectonic = ROOT / "bin" / "tectonic.exe"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with zipfile.ZipFile(out_zip, "r") as zf:
            zf.extractall(tmp)
        res = subprocess.run(
            [str(tectonic), "--only-cached", str(tmp / "main.tex")],
            cwd=str(tmp),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Overleaf standalone compile failed:\n{res.stdout}\n{res.stderr}"
        assert (tmp / "main.pdf").exists() and (tmp / "main.pdf").stat().st_size > 10000

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Built {out_zip.name}: {n_files} files, {size_mb:.2f} MB (testzip=OK, standalone Tectonic compile=OK)")
    return out_zip


def main() -> None:
    build_submission_zip()
    build_overleaf_zip()


if __name__ == "__main__":
    main()
