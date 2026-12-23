# CiteLume evaluation protocol (pre-registered)

Written and committed on 18 November 2026, before any benchmark review was loaded or run. Later changes are made
only by new commits that say what changed and why; the git history is the record. Analyses not described here are
reported as exploratory.

## 1. Benchmark

**Primary set: CLEF eHealth TAR 2019, Task 2, intervention reviews** (github.com/CLEF-TAR/tar, MIT licence). The 40
Cochrane intervention reviews of the 2019 track (20 training and 20 test topics), each with the PubMed IDs of the
studies the review included after full-text screening ("content-level" relevance judgements).

Why this set: Cochrane intervention reviews ask effect questions, the kind CiteLume's guided protocol is built
for; their included studies are given as PubMed IDs, so a study can be found in a CiteLume corpus without fuzzy
matching; the licence allows reuse. The 2017-2019 diagnostic-accuracy, prognosis and qualitative topics are not
used: CiteLume has no diagnostic-accuracy or prognosis workflow, and including them would measure something else.

**Second set (Session 6, exploratory): SYNERGY+** (github.com/asreview/synergy-dataset, CC0), its medical reviews
only, identified by OpenAlex ID and DOI. Reported separately, never pooled with the primary set.

CSMeD (325 reviews) was considered. It aggregates the CLEF sets and others under mixed licences; using the CLEF
source directly avoids a second layer of processing.

## 2. What is taken from each review

- **Review ID** (Cochrane CD number) and **title**, from the CLEF topic file.
- **Question:** the review title, unchanged. It is what a user would plausibly type, and it is not tuned.
- **Search date limit:** the publication year of the version of the review CLEF used, found from PubMed (the latest
  version published before 1 July 2019). Searches are limited to records up to that year, so studies published
  after the review cannot count against or for CiteLume.
- **Included studies:** the content-level PubMed IDs, each resolved to its DOI, title and year through PubMed.
- **Not stored in this repository:** the Cochrane search strategies and the review abstracts (copyright of the
  publisher). Session 6's "protocol written from the review's own question and eligibility criteria" fetches the
  review's PubMed abstract at run time into a git-ignored cache.

## 3. Exclusions (decided now)

- A review is excluded if fewer than 2 of its included studies resolve to a PubMed record, or if no version of it
  published before July 2019 can be found.
- A review listed in both CLEF parts (training and test) counts once. Each exclusion is listed with its reason in `eval/benchmark/EXCLUDED.md`.
- No review is excluded for any reason that depends on CiteLume's results.
- Reviews with very many included studies (for example 245) stay in. Recall at a fixed study limit is reported per
  review and summarised both over all reviews and over reviews with at most 60 included studies, because a review
  with 245 included studies cannot reach full recall with a limit of 60.

## 4. Development and test split

- The eligible reviews are sorted by review ID, shuffled with Python's `random.Random(20261118)`, and the first
  third (rounded down) form the **development set**; the rest form the **test set**. The split is written to
  `eval/benchmark/split.json` and committed before any run.
- Sessions 5b, 5c and 5d may look only at development reviews. Session 6 reports on test reviews only. Any run on
  a test review before Session 6 is a protocol deviation and is reported as one.

## 5. Measures (Session 6)

Primary measure: **recall of the review's included studies in the candidate pool** (records after duplicate
merging), per review, summarised as the median and the mean with a 95% bootstrap confidence interval across
reviews (10,000 resamples of reviews, seed 20261118).

Secondary measures, same summaries:
- Recall in the top 20 and the top 60 selected studies, and after PRISMA screening.
- Recall with and without citation chasing.
- Screening sensitivity (included studies kept by the model screening, of those reaching screening) and precision.
- Loss by stage: share of included studies lost at search, duplicate merging, eligibility, ranking and screening.

A study counts as found when a corpus record has its PubMed ID or DOI (case-insensitive), or, for records with
neither, the same title after removing case, punctuation and spaces.

Baselines on the same pools: BM25 ranking of the pool by the question, citation count only, and random order
(seed 20261118); recall in the top 20 and top 60.

## 6. Runs

- Modes: Standard (quick answer) and Deep Research with the systematic-style (PRISMA) review type.
- Model: the model recorded in each run's `run.json`; the main runs use one model throughout. Model comparisons
  belong to Session 7.
- Sources: the open sources only (PubMed, Europe PMC, Semantic Scholar / OpenAlex, arXiv, bioRxiv/medRxiv).
  No imports, no user PDFs.
- Every run goes through `python -m services.batch`, which stores the corpus, result, timings, model and code
  commit. Failed runs are re-run once; a review that fails twice is reported as failed, not dropped.
- Results are reported as they come out. Low recall is a finding, not a reason to change the protocol.

## Amendments

- **18 November 2026, before any run:** the date rule was "the latest version published before 1 January 2019".
  Building the benchmark showed that CLEF 2019 used nine reviews whose only PubMed version is dated March 2019, so
  that rule excluded reviews CLEF itself used. The rule is now "before 1 July 2019" (CLEF assembled the 2019
  topics in the first half of 2019). Two reviews listed in both CLEF parts are counted once. No CiteLume run had
  been made; the split was drawn after this change.

- **23 November 2026, after the Session 6 PRISMA test runs: the measured pipeline is frozen.** The recall results
  reported in the paper are those of selection protocol `citelume-selection/2.5` at code commit `47e40ef` (git tag
  `eval-freeze-2.5`): question parsing, search planning and MeSH terms, PubMed depth, citation chasing and review
  reference lists, eligibility, ranking and model screening. Test results were looked at on this date (including
  two reviews that failed at the question parse), so no change to these parts may be made on their account. The
  Standard-mode test runs, made later, use the same frozen code. Later sessions (repeatability, verification gates,
  component checks, release) build on top without changing what was measured; any later change to search or
  selection gets a new protocol version and is reported as post-freeze, separately from the recall results.

- **24 November 2026, post-freeze fix (no effect on the reported results):** the bioRxiv connector
  (`services/biorxiv_client.py`) referred to an undefined name when a preprint had no DOI, so such a result ended
  that search's bioRxiv part with an error. Found in the public demo's logs. It now links the preprint to its Europe
  PMC record. The error does not appear in any evaluation run log (the one bioRxiv warning there, in a development
  run, is a different, empty-message failure), so no measured corpus was affected and the selection protocol stays
  `citelume-selection/2.5`. The new file hash and the old one are recorded in eval/FREEZE.json under `post_freeze`.

- **26 November 2026, post-freeze: selection protocol `citelume-selection/2.6` (not used for any reported
  result).** A demo user's question, "Assesment of the atrazine biotransformation by aspergillus hortai", showed
  four general faults in search: (1) a research action in a title ("assessment of", "evaluation of", "analysis
  of", ...) was parsed as a concept and required in every search; (2) a third concept (here the organism) was never
  searched, because each search ANDs at most two; (3) when PubMed mapped only a term's head noun to MeSH
  ("biotransformation"), the heading became an alternative for the whole term, matching any biotransformation
  study; (4) environmental questions got biomedical default aspects. Protocol 2.6 treats those nouns as framing,
  adds a core search of the main concept with each further concept, keeps a substance named before a mapped
  head noun (one PubMed maps to a Supplementary Concept, such as atrazine) required with that heading, and adds
  environmental default aspects, and searches a concept ending in biotransformation, biodegradation or degradation
  under the other two names as well (none of the 33 benchmark reviews has such a concept). A first version that kept every leading word required lost records on two
  development reviews ("refractory glaucoma", "early childhood vaccination") and was narrowed before release. The files changed and their previous hashes
  are in eval/FREEZE.json (`post_freeze`). **All recall results reported for the paper remain those of protocol
  2.5** (tag `eval-freeze-2.5`). Protocol 2.6 is compared with 2.5 on the 11 development reviews only, without a
  model (rule-based planning, the same day, alternating question by question), in
  `eval/results/2.6_dev_check.md`; the test reviews are not run with 2.6.

- **26 November 2026, post-freeze: selection protocol `citelume-selection/2.7` (not used for any reported
  result).** Two sources are added to search: OpenAlex in its own right for the core and reviews searches (before,
  only a fallback when Semantic Scholar failed), which covers journals outside MEDLINE; and the ClinicalTrials.gov
  registry for the core search of health questions, which the PRISMA-S checklist of the evaluation lists as not
  searched. A registered trial contributes the publications the registry links as its results (fetched from PubMed,
  so they merge with the same paper found there), or its registry record when it posted results but links no
  publication. The benchmark counts included studies by PubMed ID, so registry-only records cannot count as found.
  The comparison with 2.6 on the development reviews is in `eval/results/2.7_dev_check.md`.

- **1 December 2026, post-freeze: selection protocol `citelume-selection/2.8` (not used for any reported
  result).** The verbs predict, predicts, predicting and predicted are treated as framing words, like the other
  verbs that join an exposure to an outcome. Before, "Does sleep quality after myocardial infarction predict
  recurrent cardiovascular events" gave the concept "myocardial infarction predict recurrent", which required the
  word "predict" in every search. The nouns "prediction" and "predictor" are unchanged. None of the 33 benchmark
  questions contains these verbs; their concepts and compiled queries are identical under 2.7 and 2.8 (checked
  offline). The files changed and their previous hashes are in eval/FREEZE.json (`post_freeze`).

- **21 December 2026, post-freeze: selection protocol `citelume-selection/2.9` (not used for any reported
  result).** Fixes from an independent review of the source clients. bioRxiv and medRxiv preprints with the newer
  DOI prefix 10.64898 (most preprints since late 2025) are recognised as preprints for full text, PDF links and
  merging with the published version, and 10.1101 DOIs of CSHL Press journals (Genome Research, Genes &
  Development) are no longer taken for preprints. The arXiv year limit is part of the query (submittedDate) rather
  than a filter on the returned records. Merging uses the same identity keys as before, so pool membership is
  unchanged; only the DOI kept for a merged preprint and its preprint label can differ. Outside the frozen files,
  OpenAlex now retries rate limits and server errors, and full-text retrieval retries once, caches a miss only when
  every source answered definitely (30-day expiry) and uses the export.arxiv.org mirror. The files changed and their
  previous hashes are in eval/FREEZE.json (`post_freeze`).

- **21 December 2026, post-freeze: selection protocol `citelume-selection/2.10` (not used for any reported
  result).** Searches planned without a language model keep the rule parser's concepts unless they look wrong:
  when a concept the searches would require is a general word (research vocabulary or question framing: time, wild,
  steps, dose, concentrations), when the rules give none, or when the rules give one concept block where typed
  concepts find two or more. Then typed concepts plan the search (`services/concept_ner.py`): GLiNER-BioMed (base)
  tags each phrase of the question with a type; MeSH 2027 headings and entry terms add phrases the model missed,
  correct its type and add the heading as a synonym; a very common single English word (wordfreq) is chosen after
  specific terms; research vocabulary is never required on its own. For a question about wild-type Drosophila on a
  high-sucrose diet, the rule parser required "time" AND "wild". Typed concepts are opt-in
  (`CITELUME_TYPED_CONCEPTS=1`, set in the container); without it, and whenever the model is unavailable or fails,
  the rule parser plans as in 2.9, and searches planned by a model are unchanged. Alternatives (HunFlair2, scispaCy, a
  general GLiNER model, the large model, PubMed frequency, question-role labels) were compared on a 95-question test
  set and checked on 40 held-out questions written before tuning (`eval/query_testset/`,
  `eval/results/query_parser_options.md`). Typed concepts for every question were tried first and rejected: on the
  development reviews pool recall fell from 52% to 34% (mean). With the hybrid, 8 of the 11 development reviews plan
  exactly as 2.9; over three runs of the 3 that switch, pool recall over the 11 is about 3 points lower and
  selection about 3 points higher (`eval/results/2.10_dev_check.md`). On the query test sets, counting every core
  search the plan runs, the hybrid required the expected concepts in 77 of 95 and 30 of 40 questions, the rule parser
  in 54 and 21; the expected concepts were drafted by Claude and have not yet been checked by the author.
