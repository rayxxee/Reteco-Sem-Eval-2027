# A3 Progress Log

## Phase 0: Audit and exact reproduction (completed 2026-12-08, branch `a3`)

**Done**
- Environment:
  - `.venv` on Python 3.13.5, with A2-pinned packages; every pin had a cp313 wheel.
  - Lock file: `env/requirements-lock.txt`. Hardware: `env/system_info.txt`.
  - torch and sentence-transformers are not installed yet; they were not needed.
- Data:
  - RETECO Track 1 **v1.1**, pinned to HF rev `c21e10ba`; quant/law/workplace in full.
  - iota/cardano/monero: queries and qrels only, for the existing-A3 6-domain audit.
  - Starter kit cloned at `069fd1bc`.
  - A1 runs extracted from `RETECO_Submission_Code.zip`.
  - Everything verified: byte sizes, document counts and query counts.
- Rebuilt with the A2 modules, unchanged: candidate pools (byte-identical `candidate_recall.csv`) and features (13,882 / 6,150 pairs).
- `src/a3/phase0_repro.py`: **251/251 claimed numbers reproduce** (maximum |Δ| = 1e-5).
  - Covers BM25 (including a from-scratch starter-kit re-run), TF-IDF, Dense-256, S3, S5 (5 seeds, all 4 metrics, per domain, per query), the recall ceilings and the A2 CV.
  - Also covers 18 existing-A3 systems, re-scored from their saved runs.
  - Re-predicted rankings are byte-identical to the saved A2 runs. The pre-D1 and current evaluators agree on every number.
- `src/a3/phase0_dataset_stats.py`: one-tokenizer dataset statistics.
- Audit and deviation documents:
  - `outputs/a3/phase0/AUDIT.md`: inventory, number backing, existing-A3 audit X1–X10.
  - `outputs/a3/phase0/DEVIATIONS.md`: P0-1 … P0-19.

**Key numbers**
- S5 = 0.18749 ± 0.01919 (ddof 0) = **± 0.02146 (ddof 1)**. Seeds 42–46: 0.17220 / 0.18956 / 0.17487 / 0.22397 / 0.17685.
- Train-CV with **correct (full) qrels**: dense **0.2277** vs S5 **0.2214**. A2 reported 0.3003 vs 0.3026 using pool-only qrels, so the sign of the comparison reverses.
- 12/73 train queries (16%) have no gold document in the union pool.

**Surprises**
1. A2 train-CV used pool-only qrels (P0-10, P0-18). The existing A3 CV has the same flaw (AUDIT X1) and also early-stops on the held-out fold (X2).
2. "Seed 42 = 0.18455" belongs to a superseded model (P0-15).
3. The longest document is about 250k tokens, not 3k (P0-16).
4. The A2 boosters can't be loaded on a Windows CRLF checkout (P0-14).
5. A full A3 package by a teammate already exists on `main`. It is internally reproducible from its saved runs. Its weaknesses are the CV qrels, possibly dev-informed design choices, two systems both called "Proposed-A3", hand-typed numbers, and a section structure that doesn't follow the brief.

**Open questions for you**
1. Build on the existing A3 package or restart from the prompt's design (my recommendation is in the Phase 0 report).
2. Prompt §6 questions:
   - which Overleaf project (A1 `6acfc227…` or A2 `6af9dbc1…`), and whether it has git access;
   - page limit;
   - deadline, and whether Colab is available;
   - Beamer or PowerPoint, and the speaker split;
   - whether there is a test-phase submission.

**Next: Phase 1** (infrastructure: run registry, metrics wrapper, full-qrels CV, tests including the leakage and determinism tests, `.gitattributes` fix), after your decision on question 1.
