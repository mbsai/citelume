# How CiteLume chooses its studies

Protocol version: `citelume-selection/2.10`. This file is generated from the code (`backend/services/paper_selection.py` and `backend/services/query_planning.py`); do not edit it by hand.

A **quick answer** uses at most **20 studies**. A **guided review** sets its study limit in the review protocol: a narrative review uses up to **60** by default, and systematic-style and scoping reviews include **every study that meets the criteria**, up to a ceiling (150 for systematic-style and 200 for scoping reviews in a local install, 60 on the public demo). The ceiling is a cost limit, not a method choice: the model reads every included study, and eligible studies beyond it are listed. After the search, the user may choose a smaller number from the same records without searching again. A topic can have thousands of papers, so which ones are chosen matters. The choice follows the fixed steps below. Nothing in steps 2 to 5 uses an AI model: the same records always give the same result, and every result shows the counts at each step and the score of each included study.

An AI model, when one is configured, may widen the *searches* in step 1 by proposing synonyms and aspects. Steps 2 to 5 do not read the model's plan: studies are matched against the concepts parsed from the question's own words by rule, so the same records give the same included studies with any model or none.

## Step 0. The review protocol

Before searching, the question is turned into a review protocol: the review type and why, the parts of the question (concepts) with their synonyms and which of them is the main topic, the populations or places every study must name, the aspects that get their own searches, and the eligibility criteria (study designs, publication years, whether reviews are included). The tool proposes a default from the question's own words; in the guided review the user confirms or edits each part. An AI model may suggest extra synonyms or aspects, but they are used only if the user accepts them. The protocol is stored with the results, and running a search with the default protocol gives the same studies as running it without one. When the user supplies a protocol, no model is involved in steps 1 to 5.

## Step 1. Search

1. **Concepts.** The question is reduced to one to three concepts that every relevant paper must be about, each with synonyms and alternative spellings (for example *gentamicin* / *gentamycin*). A place or population named in the question (for example *India*, *older adults*) is required as well. When an AI model is configured it proposes the concepts and synonyms; they are accepted only if the leading concept is anchored in the question's own words. Without a model the concepts are taken from the question's wording. At most 2 concepts are required in every search (more makes searches too narrow); a further concept (for example the organism in *atrazine biotransformation by Aspergillus hortai*) gets its own core search together with the main concept.
   Reading the question's wording follows fixed rules, built for questions written as review titles: typographic dashes count as hyphens; a slash between two words names alternatives (*chronic prostatitis/chronic pelvic pain syndrome*); purpose words frame a concept rather than join it (*for the prevention of*, *treating*, *protecting*; the full list has 30 verbs); the research action a title names (*assessment of*, *evaluation of*, *analysis of*, *characterisation of*) frames the question and is not a concept; a label for a class of interventions (*non-pharmacological interventions*, *... strategies*, *... programmes*) is not required when the question names something else; and a term in brackets after a concept is another name for it (*intraocular lenses (IOLs)*).
2. **Breadth.** The question is classed as a *broad topic* to survey ("gut microbiome") or a *focused question* relating concepts ("Does vitamin D prevent COVID-19?"). A question that relates concepts is always treated as focused.
3. **Aspects.** The question is split into 4 aspects (Standard) or 6 (Deep Research), such as *Mechanisms*, *Treatment* or *Null or conflicting findings*. The model proposes them when available; otherwise a template for the field and type of question is used.
4. **Searches.** Each database (PubMed with its Europe PMC mirror, Semantic Scholar with OpenAlex as backup, bioRxiv/medRxiv, and arXiv) receives a *core* search (the concepts only), a *reviews* search (the concepts plus review and meta-analysis filters) and one search per aspect (the concepts plus that aspect's terms). The core search requests 30 records per database and every other search 15 (Deep Research: 50 and 25; a systematic-style review: 100 and 40). OpenAlex is also searched in its own right for the core and reviews searches (a title-and-abstract Boolean search built from the same concepts), which covers journals outside MEDLINE; and for health questions the ClinicalTrials.gov registry is searched with the core concepts: a registered trial contributes the publications the registry links as its results (fetched from PubMed), or, when it posted results but links no publication, the registry record itself. A local install can set a deeper PubMed core search (`pubmed_depth`, up to 2,000 records, fetched in batches of 200); the public demo keeps its limits. The search strings are compiled by fixed rules, never written by the model, and are shown with the results, with the number of records each PubMed search matched and how many were retrieved ("retrieved N of M").
5. **MeSH headings.** For each concept, PubMed is asked once how it maps the concept's words to its controlled vocabulary, and the MeSH headings and pharmacological actions it returns become one more alternative in the PubMed query (for example *antidepressants* also searches *Antidepressive Agents* [Pharmacological Action], which covers trials of doxepin or trazodone). Only parts of two or more words, and the word the concept ends with, are mapped, so a single leading word does not pull in another sense; at most 4 headings per part are used. When only the final word is mapped and a word before it is a substance (PubMed maps it to a Supplementary Concept), that word stays required with the heading (*atrazine biotransformation* searches *Biotransformation* [MeSH] together with *atrazine*, not any biotransformation study). The headings are stored with the plan, so the query is the same on every run; if PubMed does not answer, the query is used without them.
6. **Other methods** (Deep Research). After a first selection, the reference lists and the citing papers of up to 60 selected studies are fetched from Semantic Scholar; a paper linked to at least 2 of them and not already found is added (up to 100), as a record identified by citation searching. The reference lists of reviews that the eligibility rules set aside (on the topic, excluded only for being reviews; up to 20) are searched the same way, and every study they cite is added (up to 150). Missing abstracts and publication types of the added records are filled from PubMed. Selection then runs again over the enlarged pool, so the added records meet the same rules; the flow diagram counts them separately, as identified by other methods.

## Step 2. Merge duplicates

Records for the same paper from different databases, and a preprint with its published version, are merged by DOI, PubMed ID, arXiv ID or matching title.

## Step 3. Eligibility

A record is removed, and counted under its reason, if it is:

- **outside the place or population asked about** (matched on whole words: *Indiana* and *American Indian* do not count as India);
- **not about the topic**: the main concept, and its synonyms, appear nowhere in the title or abstract;
- **not a research report**: a correction, retraction notice or retracted article, a study protocol with no results, or a meeting abstract;
- **without an abstract**, when at least as many assessable records remain as are needed.

The first two rules apply only when at least 5 records pass them; otherwise the records are kept but flagged as off topic and left out of the written synthesis.

The review protocol's eligibility criteria then apply, each counted under its own reason:

- **published outside the years set in the review protocol** (when years are set);
- **study design not among those set in the review protocol** (when study designs are set; every design is eligible otherwise);
- **review article (excluded by the review protocol)** (when the protocol excludes reviews; in a systematic-style review reviews are excluded unless the protocol includes them).

## Step 4. Score (100 points)

| Criterion | Points | Rule |
|---|---|---|
| **Relevance to the question** | 50 | Up to 30 points for the question's concepts (or their synonyms), and any place or population it names, appearing in the study: full marks for the title, 70% for two or more mentions in the abstract, 40% for one mention; the main concept counts double. Up to 20 points for overall wording overlap with the question (BM25), ranked against the other candidate studies. |
| **Strength of study type** | 20 | Points by study type: systematic review, meta-analysis or guideline 20; randomised trial 18; cohort, case-control or other controlled study 14; cross-sectional, laboratory, computational or other primary study 10-11; narrative review 8 (16 when the question is a broad topic to survey); case report 5; commentary 2. Preprints that are not peer reviewed lose 3 points. |
| **Citation impact** | 15 | Citations per year since publication, ranked against the other candidate studies. Studies from the last two calendar years, and studies with no citation data, get at least the middle value so new work is not penalised. |
| **Recency** | 10 | 10 points for the last two years, then one point less for each year older (0 from 12 years). |
| **Found by several searches** | 5 | 5 points if three or more independent searches or databases returned the study, 3 points for two. |

### Points by study type

Study design decides how far a result can be trusted in health, life and social sciences, so those fields use the left column. Computing, mathematics, physics, chemistry and engineering have no such hierarchy, so primary work there is not ranked by design (right column).

| Study type | Health, life and social sciences | Technical fields |
|---|---|---|
| Systematic review / meta-analysis / guideline | 20 | 16 |
| Randomised controlled trial | 18 | 14 |
| Cohort / case-control / controlled study | 14 | 14 |
| Cross-sectional / survey study | 11 | 14 |
| Laboratory study (cell / animal / assay) | 11 | 14 |
| Computational / modelling study | 11 | 14 |
| Theoretical / formal study | 10 | 14 |
| Qualitative study | 10 | 12 |
| Primary research article | 10 | 14 |
| Narrative review | 8 | 10 |
| Case report / case series | 5 | 6 |
| Editorial / commentary / letter | 2 | 2 |

A narrative review scores 16 when the question is a broad topic, because reviews are what best answer a survey question. A preprint loses 3 points. The study type comes from the database's own publication type where it gives one (for example PubMed's *Randomized Controlled Trial*), otherwise from the wording of the title and abstract.

### Details

- **Concept match** (30 of the relevance points): each concept scores 1.0 if it, or a synonym, is in the title, 0.7 for two or more mentions in the abstract, 0.4 for one, 0 for none. An abbreviation on its own (for example *CHD*) scores 0.4, because abbreviations are ambiguous. The scores are averaged with the main concept counted twice, and multiplied by 30.
- **Wording overlap** (20 of the relevance points): the standard BM25 text-retrieval score of the title (counted twice) and abstract against the question and its concepts. The study's rank among the eligible studies, as a fraction, is multiplied by 20.
- **Citation impact**: citations divided by years since publication, ranked among the eligible studies and multiplied by 15. Counts come from NIH iCite for PubMed records and from Semantic Scholar, OpenAlex or Europe PMC for the rest.
- **Ranked against the other candidates** means the scale adapts to the topic: a study is compared with the other studies found for this question, not with all of science.

## Step 5. Fill the places

1. Studies that match every part of the question are placed ahead of studies that match only part of it; within each group the order is by score.
2. Coverage: each aspect of the question first receives its highest-scoring study (two in Deep Research), provided that study is on topic.
3. Null results: for questions about an effect or association, up to two studies (four in Deep Research) that report null or contrary findings are kept in if any are eligible.
4. Remaining places are filled in order of score.
5. Narrative reviews are limited to 30% of the included studies (50% for broad topics), and reviews of all kinds together (narrative, systematic and meta-analyses) to 60% (75% for broad topics), so primary studies are always represented.
6. No more than two studies with the same first author and year, to favour independent evidence.
7. Ties are broken by newer publication year, then citations per year, then title.

The included studies are then numbered [1], [2], ... in this order.

### Systematic-style (PRISMA 2020) reviews

A guided review of the systematic-style type replaces this step with eligibility criteria, so inclusion does not depend on quotas:

1. Eligibility criteria: a primary study (any design that reports its own data, including trials, cohort, case-control, cross-sectional, laboratory, computational and qualitative studies and case reports) whose title or abstract addresses every part of the question, including any place or population it names.
2. Studies matching the question's main concepts but not every part of it are judged by the model's screening, not excluded by word matching; eligible studies are screened in order of score. Excluded at eligibility: reviews of all kinds (narrative, systematic, meta-analyses, guidelines), which are listed and cited in the Discussion instead; editorials, commentaries and letters.
3. Every eligible study is included, up to the study limit. When more studies are eligible than the limit, they are taken in order of score (the 100-point score above) and the rest are listed as eligible but not synthesised.
4. If fewer than 5 studies meet the criteria, reviews are admitted, and the report says so.
5. No coverage quotas, author limits or caps on study types are applied: inclusion depends only on the criteria.
6. Screening is in two passes: matching of the question's concepts in the title and abstract, or in the record's MeSH indexing (headings expanded to narrower ones), then the model screens the remaining records on title and abstract, in order of score, until the limit is filled; each included study is checked once more during data extraction. There is no independent dual screening. A record without an abstract is kept when its title or indexing matches, and is marked as assessed on title only.

### Scoping reviews

A scoping review also includes every eligible study, but maps reviews as well and does not judge risk of bias:

1. Eligibility criteria: any study, primary research or review, whose title or abstract addresses every part of the question, including any place or population it names.
2. Studies matching the question's main concepts but not every part of it are judged by the model's screening, not excluded by word matching; eligible studies are screened in order of score. Excluded at eligibility: editorials, commentaries and letters; reviews only if the review protocol excludes them.
3. Every eligible study is included, up to the study limit (a cost limit: each included study is read by the model). When more studies are eligible than the limit, they are taken in order of score and the rest are listed as eligible but not analysed.
4. Screening is in two passes: matching of the question's concepts in the title and abstract, or in the record's MeSH indexing, then the model screens the remaining records on title and abstract, in order of score, until the limit is filled. A record without an abstract is kept when its title or indexing matches, and is marked as assessed on title only.

Every exclusion is counted at its PRISMA stage (identification, screening, eligibility) and shown in the flow diagram. Each included study also receives a risk-of-bias judgement on the domains of a tool matched to its design (RoB 2, ROBINS-I/E, JBI, SYRCLE, CASP, AMSTAR 2 or a technical validity checklist); the overall judgement is computed from the domains by a fixed rule.

## What you see with every result

- How many records were found, merged, removed for each reason, eligible and included.
- The concepts and synonyms every search required, and the exact search strings.
- For each included study: its total score, the five component scores, its study type, where its citation count came from, and the rule that included it.
- How many included studies cover each aspect of the question.

## After selection

When an AI model is configured it reads each included study and can mark one as not addressing the question. Such a study keeps its number and stays in the reference list, but is left out of the written synthesis, and the results say so.

In a systematic-style (PRISMA) review the model also screens titles and abstracts before the study limit is applied. That screening is a separate step after the rule-based selection, not part of it: it can differ between models and runs, so every decision is stored with its reason and the model's name, and the flow diagram counts its exclusions on their own line.

## Limits to state when presenting this

- It is a ranked sample, not a systematic search. The candidate pool is what the databases return for these searches (typically 150 to 300 unique records in Standard), not every paper on the topic.
- Topic matching is by words and synonyms, and by MeSH indexing for records PubMed indexes. A relevant paper that names a member of a class (a drug, a therapy) when the question names the class can still be scored low or missed, especially when PubMed maps the class to a narrower or different heading.
- Selection reads a rule-based parse of the question, not the model's, so that the same records give the same studies with any model. When the question's wording parses poorly (a verb or participle joined to a concept), this costs recall; the concepts used are shown with every result.
- Measured on 22 held-out Cochrane intervention reviews (eval/results/6_test.md): a systematic-style run's pool held 54% of the reviews' included studies on average and its selection 25%; most of the loss was at search. Changing any weight to half or one and a half times its value changed about one of 20 selected studies and recall by under half a point (eval/results/7_sensitivity_test.md).
- Citation counts favour older and English-language work; the neutral value for recent papers and the recency points offset this only partly.
- Study type recognised from wording can be wrong; the type shown for each study makes this checkable.
- The weights are choices, not laws. They are constants at the top of `backend/services/paper_selection.py` and can be changed in one place.
