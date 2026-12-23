# Fallback question parser: options compared (21 December 2026)

Offline, no LLM. Test set: eval/query_testset/queries.jsonl (95: 4 real demo failures, 11 development review
titles, 80 varied questions). Held-out: heldout.jsonl (40, written before tuning, scored only after).
Expected concepts were drafted by Claude and have not yet been checked by the author.
Pass = every expected concept required in one search and no general word required on its own.

## Two required concepts (the current search design)

| Parser | Test (95) | Held-out (40) | Real (4) | Memory (steady, with app, macOS) |
|---|---|---|---|---|
| Current rules | 57 | 22 | 3 | ~0.4 GB |
| HunFlair2 alone | 30 | 15 | 2 | |
| GLiNER-BioMed base | 78 | 36 | 2 | ~1.8 GB |
| GLiNER-BioMed base + HunFlair2 | 78 | 36 | 2 | ~2.25 GB |
| GLiNER-BioMed base + scispaCy | 78 | 34 | 2 | |
| GLiNER-BioMed base + MeSH | 77 | 34 | 4 | ~1.95 GB |
| GLiNER-BioMed base, common-word demotion (English) | 76 | 37 | 2 | |
| **GLiNER-BioMed base + MeSH, common-word demotion (English)** | **79** | **37** | **4** | ~1.95 GB |
| same, demotion by PubMed frequency (>= 300,000 records) | 79 | 37 | 4 | + network calls |
| same, demotion by PubMed frequency (>= 1,000,000) | 78 | 34 | 4 | |
| GLiNER-BioMed large + MeSH (English demotion) | 82 | 36 | 3 | larger, 3x slower |
| GLiNER-BioMed base + general GLiNER (medium v2.1) + MeSH | 79 | 37 | 4 | |
| GLiNER-BioMed base + MeSH, question-role labels | 83 | 36 | 4 | ~1.95 GB |

## Every core search the plan runs (a third concept is searched with the first, protocol 2.6)

| Parser | Test (95) | Held-out (40) | Concept recall (test / held-out) | General word as a concept |
|---|---|---|---|---|
| Current rules | 54 | 21 | 86% / 80% | 32 / 12 |
| GLiNER-BioMed base | 80 | 32 | 96% / 96% | 7 / 6 |
| GLiNER-BioMed base + MeSH | 83 | 34 | 97% / 98% | 9 / 4 |
| GLiNER-BioMed base + MeSH, role labels | 84 | 33 | 98% / 98% | 8 / 5 |

## Reading

- Every model-based option beats the rules by a wide margin (about 20 more questions of 95, 12-15 of 40).
- Among the model options the differences are 1-3 questions, within what 40 held-out questions can separate.
  No partner (HunFlair2, scispaCy, a general GLiNER, the large model) clearly beats GLiNER-BioMed with MeSH.
- With a third concept, the expected concepts are found 96-98% of the time; the remaining failures are mostly
  the third slot taken by a general word (half-life, biomarkers, temperature).
- MeSH fixes the real demo failures (sleep quality) and adds MeSH headings as synonyms, for about 140 MB.

## Chosen: GLiNER-BioMed base + MeSH, entity-type labels, common-word demotion (protocol 2.10)

Final version (backend/services/concept_ner.py; a MeSH heading becomes a synonym only when it names the whole
phrase; a third concept only when it names a specific topic). eval/results/query_testset_final_*.md:

| Parser | Test (95), first two concepts | Test, every search run | Held-out (40), first two | Held-out, every search |
|---|---|---|---|---|
| Current rules | 57 | 54 | 22 | 21 |
| Typed concepts (2.10) | 79 | 86 | 37 | 38 |
