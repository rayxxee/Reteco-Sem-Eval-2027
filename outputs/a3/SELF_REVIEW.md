# Self-review of the A3 paper (strict-reviewer pass, 2026-12-08)

I read the paper as a strict reviewer and listed its five weakest points, most serious first. Each point says what was fixed in this round without new experiments and what remains open.

## 1. The "proposed" system is mostly an off-the-shelf cross-encoder
**Criticism.** Proposed (final) is an interpolation of two public models. Zero-shot MiniLM reranking of the dense top 100 (E1) is within +0.018 of it on dev, and the difference is not significant (p_Holm = 1.000). A3-v0 systems are within ±0.006. The method contributes little beyond the cross-encoder, and a reader could think the paper oversells it.

**Fixed.**
- §9 ("Which design choices mattered") now states that most of the gain comes from the cross-encoder itself, and reports the E1 gap and its p-value from macros.
- §9 also says explicitly that the interpolation is not claimed as a new method.
- The contributions in §1 already present the work as a controlled comparison plus a corrected protocol. No contribution claims novelty for the scorer.

**Remains.** This is a property of the result, not of the write-up.

## 2. Small dev set and no test results
**Criticism.** The 32 dev queries give an MDE of 0.066 against Dense-256, so most pairwise differences cannot be resolved. All numbers are dev numbers, from 3 of the 13 domains.

**Already addressed.**
- The paper reports the MDE in §6.
- Corrected train CV and nested CV (73 queries) are reported next to dev, and the conclusion holds in both.
- The test-set note (released 10–31 January 2027, 13 domains) appears in the abstract, the introduction, the setup, the main-table caption, the threats paragraph and the conclusion.

**Remains (not fixable now).** Submitting in the test window is listed as future work. No test number is estimated anywhere.

## 3. The temporal part of the task is not addressed
**Criticism.** RETECO 1a is about temporally grounded questions, but the temporal features are inactive: few queries contain a year, and year matches are rare. The final system has no temporal component.

**Already addressed.** The paper reports this as a negative result (§7 coverage analysis, §9). It does not present it as a gain.

**Fixed.** "Next steps" in §9 now names the concrete direction that follows from the finding: resolving relative time expressions to dates and matching the period a document describes. It notes that this replaces year matching rather than extending it.

## 4. Error analysis relies on one annotation process and on judgments that are possibly incomplete
**Criticism.**
- The manual labels behind E-ANNOT and E-MULTIHOP come from a single annotation process and have no inter-annotator agreement.
- The claim of "possible missing judgments" depends on those labels.
- Same-thread documents may be unjudged rather than non-relevant.

**Fixed in this round (Part 1.4).**
- A full-text verification pass changed 5 of 48 labels.
- The paper reports the final labels and how many changed (from macros).
- The criteria are in appendix `app:manual`, and the threats paragraph states the single-process limitation.

**Remains.** A second annotator is listed as a next step. The same-thread origin is an open question for the organisers (DEVIATIONS CP5-4). Removing same-thread documents does not change the system order (§7).

## 5. The paper has not been compiled locally, so length and layout are unverified
**Criticism.**
- No TeX installation was available, so the page count, float placement and overfull boxes are unchecked.
- The main text is about 5,200 words and has seven floats, so it may exceed 8 pages.

**Fixed.**
- The error-category and efficiency tables and one example moved to the appendix (they are referenced from the main text).
- A static check (`consistency_check.py`) verifies the following:
  - every macro, reference, citation and figure file resolves;
  - every table and figure is cited;
  - there are no literal numbers.
- The Overleaf zip is self-contained: the ACL style files are included.

**Remains (human).** Compile on Overleaf and check the page count. If it is over, the next floats to move are `tab:external` and `tab:selection`.

## Smaller points checked
- Dense-256 encoding latency is shown as "not measured" with a reason, not invented.
- The conclusion's claim about a one-command scoring step is backed by `src/a3/predict_final.py`. Its `--check-dev` mode reproduces the committed dev run: the evaluated top 10 is identical and the maximum score difference is 5e-7. A test covers this.
- Every A3-v0 mention carries the caveats "selection possibly informed by dev results" and "not regenerable locally" (§5, `app:a3v0`, table caption).
