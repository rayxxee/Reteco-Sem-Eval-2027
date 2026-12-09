# Demo script (about 3.5 minutes)

**Presenter:** Ahsan Haieder Zaidi (team: Eiman Zahra, Muhammad Rayyan, Sadia Ahmad, Ahsan Haieder Zaidi).

**Setup:** `streamlit run demo/a3h/app.py`, browser at full width, sidebar open. If the corpus is present locally, snippets are on.

| Time | Action | What to say |
|---|---|---|
| 0:00 | Point at the banner | "This is scripted mode, with saved runs and cached cross-encoder scores: everything comes from the single, pre-registered dev evaluation and cached cross-encoder scores. No model runs live." |
| 0:20 | Curated case **83939_1059** (quant) | "Dense retrieval and the A2 LambdaRank both score 0 here (dev data; the official test set is released 10–31 January 2027). Proposed (final) brings a gold document into the top 10." Point at ★ at rank 10 in the Proposed column. |
| 0:50 | *Explain one document*: the ★ gold | "BM25 never retrieved it; dense had it at rank 57. The cross-encoder term (0.48) lifts it; the dense term is tiny. On the right: why S5 kept it out. Document length and TF-IDF push it down. That's the length shortcut we found in the error analysis." |
| 1:30 | Curated case **78710_1068** (same-thread) | "Every 'yes' in the thread column is a document from the question's own Stack Exchange thread. None is gold, yet they fill the top ranks of all systems. We report this artefact; we don't exploit it." |
| 2:05 | Curated case **77873_1071** (vocabulary gap) | "The asker doesn't know the term 'time-weighted return'; the gold documents use it. No system finds them: the gold isn't even in the candidate pool." Point at the E-RECALL warning, if shown. |
| 2:35 | Curated case **79564_1066** | "The top false positive looks more relevant than the gold. This is a possible missing judgment: in our manual error analysis we rated it relevant against written criteria, in two passes." |
| 3:00 | Switch to *Custom query* and type a question | "New queries would need live encoders. This build says so and shows the closest dev query instead of inventing results." |
| 3:20 | Wrap-up | "Recall first, then a pretrained relevance signal. That's the whole story of our results." |

**Screen recording (optional, TODO(human)):** on Windows use Win+Alt+R (Xbox Game Bar), or OBS Studio. Record at 1920×1080 while following the table above, and save to `demo/a3h/recording.mp4` (do not commit it if it is larger than about 50 MB).
