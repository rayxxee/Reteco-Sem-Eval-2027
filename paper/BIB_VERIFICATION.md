# BibTeX verification (2026-12-08)

Each entry in `refs.bib` was checked by fetching its record: authors (in order), title, year and venue. DBLP refused automated access (an "access denied" page), so where no arXiv or ACL Anthology page settles an entry, OpenAlex (`api.openalex.org/works?search=…`) or Crossref (`api.crossref.org/works?query.bibliographic=…`) was used.

| Key | Source | Status |
|---|---|---|
| bright | https://arxiv.org/abs/2407.12883; OpenAlex W4406058578 (ICLR 2025) | **fixed**: 15 authors (was 5 + "others"), and the venue is ICLR 2025 (was "NeurIPS 2024") |
| reasonir | https://arxiv.org/abs/2504.20595; https://ai.meta.com/research/publications/reasonir-training-retrievers-for-reasoning-tasks/ | **fixed**: 11 authors (was "Shao and others"); re-checked 2026-12-09: no verified venue (a COLM 2025 claim could not be confirmed), stays arXiv |
| rankr1 | camera-ready PDF https://cs.uwaterloo.ca/~jimmylin/publications/Zhuang_etal_SIGIR2026_RankR1.pdf (ACM reference line); arXiv:2503.06034 | **updated 2026-12-09**: published at SIGIR 2026 (DOI 10.1145/3805712.3809961); the published author list has 7 authors (adds Zheng Yao and Shuai Wang) |
| topiocqa | https://aclanthology.org/2022.tacl-1.27/ | OK; DOI added |
| timeqa | https://neurips.cc/virtual/2021/29880; https://datasets-benchmarks-proceedings.neurips.cc/paper/2021 | **updated 2026-12-09**: verified in the NeurIPS 2021 Datasets and Benchmarks proceedings (vol. 1); now cited there instead of arXiv |
| tempo | https://aclanthology.org/2026.emnlp-main.291.bib | **updated 2026-12-09**: published at EMNLP 2026 (pp. 6657–6709); title as in the Anthology ("TEMPO: Realistic Multi-Domain Benchmark …", without "A") |
| recor | https://aclanthology.org/2026.findings-acl.129.bib | **updated 2026-12-09**: verified in Findings of ACL 2026 (pp. 2688–2723); authors unchanged |
| bm25 | OpenAlex W4251326898 (SIGIR '94, Springer, pp. 232–241) | OK; second author given as "S. Walker", as in the record; DOI added |
| bge_models | https://arxiv.org/abs/2309.07597; OpenAlex W4400531953 | **fixed**: the title is "C-Pack: Packed Resources For General Chinese Embeddings"; 6 authors (was 4, one of them wrong); venue SIGIR 2024, pp. 641–649 |
| lightgbm | OpenAlex W2768348081 (NeurIPS 30) | **fixed**: pages removed, because the sources disagree (3146–3154 before vs 3108–3116 in a duplicate record) |
| burges2010ranknet | https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/ | OK |
| cormack2009rrf | OpenAlex W2148972377 | OK; "Büttcher" spelling and DOI added |
| reimers2019sbert | https://aclanthology.org/D19-1410/ | OK; full EMNLP-IJCNLP venue name and DOI |
| wang2020minilm | https://arxiv.org/abs/2002.10957; OpenAlex W3101045333 (NeurIPS 33, pp. 5776–5788) | OK |
| holm1979 | OpenAlex W2121044470 (vol. 6, pp. 65–70) | **fixed**: issue number removed (not in the record) |
| nogueira2019passage | https://arxiv.org/abs/1901.04085 | OK; re-checked 2026-12-09: no published venue found, stays arXiv |
| lundberg2017shap | https://arxiv.org/abs/1705.07874; OpenAlex W2618851150 (NeurIPS 30) | added |
| smucker2007 | OpenAlex W1990190154 (CIKM 2007, pp. 623–632) | added |
| efron1979 | OpenAlex W2117897510 (Ann. Statist. 7(1):1–26) | added |
| buckley2004 | Crossref, DOI 10.1145/1008992.1009000 (SIGIR 2004, pp. 25–32) | added |
| zobel1998 | OpenAlex W2075893676 (SIGIR 1998, pp. 307–314) | added |
| msmarco | https://arxiv.org/abs/1611.09268; https://ceur-ws.org/Vol-1773/ | checked 2026-12-09: a workshop version is in CEUR-WS Vol-1773 (CoCo@NIPS 2016) but with a different, shorter author list (Nguyen et al.); we cite the arXiv version we use, so the entry stays arXiv |
| pytreceval | https://arxiv.org/abs/1805.01597; Crossref, DOI 10.1145/3209978.3210065 (SIGIR 2018, pp. 873–876) | added |

**Removed:**
- **abdallah2027reteco:** no SemEval-2027 Task 1 paper exists yet. The arXiv search for "RETECO" found none, and the entry was uncited.
- **henderson2017mnrl, chen2024bgem3, dai2019maxp:** uncited in the A3 paper, so they were not re-verified and were dropped.
