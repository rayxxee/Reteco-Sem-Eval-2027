# Style notes (before the style pass, 2026-12-08)

This pass changes style only. It must not change any macro, number, claim, label, `\cref`, `\cite`, float or required statement. Several phrases are pinned by `consistency_check.py` and stay word for word:

| Section | Pinned phrase |
|---|---|
| abstract | "test set will be released" |
| setup | "official test results are not yet available" |
| discussion | "test set covers all 13" |
| conclusion | "official evaluation window" |

A grep for the banned-word list before the pass found only "robust" (`05_setup.tex:31`; `06_results.tex:30` as a paragraph title; one slide title). Most of the problems are in rhythm and structure rather than vocabulary.

## Abstract
- **Every sentence has the same shape:** a long main clause followed by a parenthetical. *Fix:* make the first sentence a short task statement and vary the lengths.
- **Tricolon chains:** "We pre-register …, choose …, and use …"; "Code, runs, configurations and the generators of every number …". *Fix:* split the first into two sentences and cut the second to "code, runs and the scripts that generate every number".
- **The results sentence is overloaded:** it carries the number, Δ, the test name and p_Holm in one parenthesis. *Fix:* keep all of them, but put the comparison with S5 in its own short sentence.

## 1 Introduction
- **The opener is a stacked list of three examples.** *Fix:* lead with one concrete case (a topically right document from the wrong year), then generalise.
- **"In this paper we repeat the comparison under a corrected and pre-registered protocol: …"** is a colon reveal that leads into a tricolon. *Fix:* tell the story in order: what we claimed in A2, what the audit found, what we did about it.
- **The contributions list starts with a stray sentence about the dev split.** *Fix:* move it into the connecting text before the list.
- **The RQ and contribution items are fine as lists** and are kept. Only the connecting text changes.

## 2 Related Work
- **A bold run-in label on every paragraph, including a one-sentence "Gap." paragraph.** *Fix:* use three themed prose paragraphs with no run-ins, and fold the gap into the last paragraph.
- **The catalogue rhythm:** "X does A. Y does B, and Z does C." *Fix:* say once what each group does and how it relates to us.
- **"To our knowledge, no study has …"** is stock phrasing. *Fix:* state the gap plainly, as what we could not find.

## 3 Task and Dataset
- **Colon reveals:** "Judgments are sparse: …", "Document length is strongly right-skewed: …". *Fix:* write plain declarative sentences.
- **One sentence chains the medians, the means and the maximum.** *Fix:* split it in two.
- **Run-in labels** are kept only where they help navigation (Task, Splits, Temporal anchors, Same-thread documents). "Judgments and lengths" and "Licence" are merged into neighbouring paragraphs.

## 4 Method
- **Mostly plain already.** The issues are small: "Every candidate reranks this pool, so differences between candidates are not recall differences" sits as a separate sentence with an abstract subject. *Fix:* tie it to the reason we did it.
- **The C5 paragraph ends with a three-part list of properties.** *Fix:* give the properties in two sentences, one of which says why the decomposition matters.
- **Equation lead-ins all repeat "For any … / where …".** They are kept: they are standard and define each symbol once.

## 5 Experimental Setup
- **Passive and impersonal** ("Each held-out fold is scored …", "Scores are …"), even though the brief asks for a story. *Fix:* use first person and explain why each rule exists.
- **The "Statistics" paragraph is one 80-word sentence.** *Fix:* split it into the test, the interval and the counts.
- **"A conclusion counts as robust only if …"** uses a banned word in a non-statistical sense. *Fix:* "We only trust a conclusion that holds both on dev and in corrected train-CV."

## 6 Results
- **The empty opener "This section reports measurements; …"** *Fix:* cut it. The section begins with the selection paragraph.
- **The dev paragraph is one long sentence with five parentheticals.** *Fix:* use one sentence per comparison group.
- **The "Robustness." heading** uses the word in its statistical sense (sign consistency), so it is allowed, but it is renamed "Sign consistency" for clarity. The label is unchanged. The sentences stay measurement-only.

## 7 Ablation and Error Analysis
- **Repeated colon reveals:** "…: the only consistent contributor.", "This is a coverage effect rather than a reranking effect: …". *Fix:* use plain sentences.
- **Every RQ paragraph ends with "H… is supported."** This is kept: the verdict is a required statement. The sentences leading up to it are varied.
- **The verdict rules are a run-on sentence held together by semicolons.** *Fix:* make it a short `description`-free list in prose, keeping each rule word for word in meaning.
- **The examples read like a template** ("Target: … Prediction: …"). *Fix:* keep target, prediction and explanation, but write them as short observations by someone who read the documents.
- **The "Interactions" paragraph uses (i)/(ii)/(iii) labels.** *Fix:* turn it into prose.

## 8 Comparison
- **"The strongest, the A3-v0 system and A3-v0 FT-BGE (…), are within …"** is an awkward appositive. *Fix:* split it.
- **The comparability reason is implicit in places** (approximate, non-comparable). *Fix:* state the reason in one clause each.

## 9 Discussion and Limitations
- **The bullet lists** for negative results and threats to validity are arguments, not enumerations. *Fix:* turn them into prose paragraphs. Every item and caveat is kept.
- **"The fix costs nothing: …"** is a colon reveal. *Fix:* use a plain sentence.
- **The "We observe / We hypothesise" separation is kept.** "We hypothesise" becomes "We think", and the paragraph labels marking it are kept.

## 10 Conclusion
- **The future-work itemize** consists of one-line fragments plus one 60-word item. *Fix:* two short prose paragraphs, keeping the test-window sentence and the `predict_final.py` statement.
- **"For small teams the practical lesson is …"** is a generic closing line. *Fix:* keep the claim, but say it as our own lesson.

## Slides
- **Speaker notes:** some are telegraphic and others repeat the slide verbatim. *Fix:* write natural spoken sentences and vary the openers.
- **Slide bullets** stay as fragments. The one "Robustness" title becomes "Do the results hold up?"
