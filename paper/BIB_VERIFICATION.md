# BibTeX verification (2026-12-08)

Each entry in `refs.bib` was checked by fetching its record: authors (in order), title, year and venue. DBLP refused automated access (an "access denied" page), so where no arXiv or ACL Anthology page settles an entry, OpenAlex (`api.openalex.org/works?search=…`) or Crossref (`api.crossref.org/works?query.bibliographic=…`) was used.

| Key | Source | Status |
|---|---|---|
| bright | https://arxiv.org/abs/2407.12883; OpenAlex W4406058578 (ICLR 2025) | **fixed**: 15 authors (was 5 + "others"), and the venue is ICLR 2025 (was "NeurIPS 2024") |
| reasonir | https://arxiv.org/abs/2504.20595 | **fixed**: 11 authors (was "Shao and others") |
| rankr1 | https://arxiv.org/abs/2503.06034 | OK (typed as arXiv misc) |
| topiocqa | https://aclanthology.org/2022.tacl-1.27/ | OK; DOI added |
| timeqa | https://arxiv.org/abs/2108.06314; OpenAlex W3195376057 | **fixed**: cited as arXiv. The arXiv comment says "Accepted to NeurIPS21 (dataset track)", but no venue record was found, so the NeurIPS volume claimed before was removed |
| tempo | https://arxiv.org/abs/2601.09523 | OK |
| recor | arXiv API (`ti:RECOR`) → arXiv:2601.05461 | **fixed**: authors were wrong (now Mohammed Ali, Abdelrahman Abdallah, Amit Agarwal, Hitesh Laxmichand Patel, Adam Jatowt), and the venue is arXiv (was "Findings of ACL 2026", which could not be verified) |
| bm25 | OpenAlex W4251326898 (SIGIR '94, Springer, pp. 232–241) | OK; second author given as "S. Walker", as in the record; DOI added |
| bge_models | https://arxiv.org/abs/2309.07597; OpenAlex W4400531953 | **fixed**: the title is "C-Pack: Packed Resources For General Chinese Embeddings"; 6 authors (was 4, one of them wrong); venue SIGIR 2024, pp. 641–649 |
| lightgbm | OpenAlex W2768348081 (NeurIPS 30) | **fixed**: pages removed, because the sources disagree (3146–3154 before vs 3108–3116 in a duplicate record) |
| burges2010ranknet | https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/ | OK |
| cormack2009rrf | OpenAlex W2148972377 | OK; "Büttcher" spelling and DOI added |
| reimers2019sbert | https://aclanthology.org/D19-1410/ | OK; full EMNLP-IJCNLP venue name and DOI |
| wang2020minilm | https://arxiv.org/abs/2002.10957; OpenAlex W3101045333 (NeurIPS 33, pp. 5776–5788) | OK |
| holm1979 | OpenAlex W2121044470 (vol. 6, pp. 65–70) | **fixed**: issue number removed (not in the record) |
| nogueira2019passage | https://arxiv.org/abs/1901.04085 | OK |
| lundberg2017shap | https://arxiv.org/abs/1705.07874; OpenAlex W2618851150 (NeurIPS 30) | added |
| smucker2007 | OpenAlex W1990190154 (CIKM 2007, pp. 623–632) | added |
| efron1979 | OpenAlex W2117897510 (Ann. Statist. 7(1):1–26) | added |
| buckley2004 | Crossref, DOI 10.1145/1008992.1009000 (SIGIR 2004, pp. 25–32) | added |
| zobel1998 | OpenAlex W2075893676 (SIGIR 1998, pp. 307–314) | added |
| msmarco | https://arxiv.org/abs/1611.09268 | added |
| pytreceval | https://arxiv.org/abs/1805.01597; Crossref, DOI 10.1145/3209978.3210065 (SIGIR 2018, pp. 873–876) | added |

**Removed:**
- **abdallah2027reteco:** no SemEval-2027 Task 1 paper exists yet. The arXiv search for "RETECO" found none, and the entry was uncited.
- **henderson2017mnrl, chen2024bgem3, dai2019maxp:** uncited in the A3 paper, so they were not re-verified and were dropped.
