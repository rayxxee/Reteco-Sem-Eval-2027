# Repository hygiene proposal (A3, Phase 10)

**Nothing has been removed or moved.** This file only lists candidates. Each one needs a team decision. Each removal should be its own commit on `a3`; nothing in git history is rewritten.

Sizes are on-disk sizes measured on 2026-12-08. Every item below is tracked by git.

## A. Likely safe to remove (superseded build artefacts)

| Path | Size | Why it looks superseded | Check before removing |
|---|---|---|---|
| `review_package/`, `review_package.zip`, `review_package_v2/`, `review_package_v2.zip`, `review_package_v3/`, `review_package_v3.zip` | 2.5M + 0.7M + 2.4M + 0.7M + 1.7M + 1.2M | Snapshots of the A2 and A3-v0 reports. Three versions of the same package, plus their zips. | Is any of them a graded A2 submission that must stay in the repository? |
| `overleaf_assignment2.zip`, `overleaf_project_full.zip`, `report_overleaf.zip` | 764K, 260K, 24K | Overleaf packages of earlier reports. The A3 zips are `paper/overleaf_upload.zip` and `slides/overleaf_upload.zip`. | Same as above (A2 grading). |
| `RETECO_Project.zip`, `RETECO_Submission_Code.zip` | 32K, 2.4M | Old code snapshots. Phase 0 compared `RETECO_Submission_Code.zip` with the starter kit (AUDIT.md). | Keep if the A2 audit trail should stay self-contained. |
| `phase1_log.txt`, `phase3_log.txt`, `phase4_log.txt`, `phase5_log.txt` | 8K, 8K, 56K, 4K | A1 console logs at the repository root. | Could move to `outputs/a1/logs/` instead of being deleted. |

## B. Large or licence-sensitive files

| Path | Size | Issue | Proposal |
|---|---|---|---|
| `test_hf_download/` | 50M | A tracked partial copy of the RETECO corpus and qrels (quant). README_A3 says the corpus is not redistributed. The data is CC BY-SA 4.0, so redistributing it requires attribution and share-alike. | Remove it from the tree (it stays in history) and add it to `.gitignore`. The pipeline reads `data/raw/`, not this folder. |
| `bin/tectonic.exe` | 48M | A tracked LaTeX binary. Nothing in the A3 pipeline uses it; the paper compiles on Overleaf. | Remove it and add `bin/` to `.gitignore`, or keep it if the team compiles locally with it. |

## C. Duplicates or confusing names (keep, but clarify)

| Path | Issue | Proposal |
|---|---|---|
| `outputs/a3/deviations.md` vs `outputs/a3/phase0/DEVIATIONS.md` | The first is the A3-v0 deviation log. The second is the current one, which cross-references the first. | Add a one-line header to `outputs/a3/deviations.md` saying it belongs to A3-v0. |
| `outputs/a3/tables/`, `outputs/a3/figures/`, `outputs/a3/final_checklist_audit.md`, `outputs/a3/reviewer_audit.md` | These are A3-v0 outputs next to the final `outputs/a3/hybrid/`. | Move them to `outputs/a3/v0/` in a dedicated commit. Update the paths in AUDIT.md first. |
| `run_all_a3.sh`, `run_all_a3.ps1` | These are the A3-v0 pipeline. The final one is `run_all_a3h.*`. | Add a header comment pointing to `run_all_a3h.*`. |
| `run_all.sh`, `Colab_Setup.ipynb`, `MANIFEST.md`, `CHANGES.md` | A1 and A2 files at the repository root. | Keep them. They are referenced by the A1 and A2 READMEs. |

## D. Not proposed

- No file under `outputs/a2/`, `outputs/a3/phase0/`, `outputs/a3/selection/`, `outputs/a3/dev/`, `outputs/a3/cv/` or `outputs/a3/hybrid/` is a candidate. These hold the frozen evidence for the paper.
