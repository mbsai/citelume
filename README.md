---
title: CiteLume
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Evidence-grounded literature synthesis, evidence tables and gap maps
---

<div align="center">

# CiteLume

**Ask a research question. Get a cited answer, an evidence table and a map of what is still unknown,
with every study's selection shown and replayable.**

[![Live demo](https://img.shields.io/badge/live_demo-open-4f46e5)](https://citelume-976737283006.us-central1.run.app)
[![MCP server](https://img.shields.io/badge/MCP-ChatGPT_%7C_Claude-18181b)](docs/MCP.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-16a34a)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](backend/requirements.txt)
[![Any LLM](https://img.shields.io/badge/LLM-any_provider_or_none-6f6f78)](#run-it-yourself)

[Live demo](https://citelume-976737283006.us-central1.run.app) ·
[How studies are chosen](docs/RANKING.md) ·
[Evaluation](#evaluation) ·
[Use it from ChatGPT or Claude](docs/MCP.md) ·
[Cite](#citing-citelume)

![A quick answer: from question to cited synthesis, evidence table, open questions and literature map](docs/media/quick-answer.gif)

</div>

## Why CiteLume

Most AI research assistants return a fluent answer from studies you cannot audit, and a different set of studies
each time you ask. CiteLume separates the two jobs:

- **Study selection is rule-based and recorded.** Search strings are compiled by fixed rules (with MeSH headings),
  every record is screened and scored by a published 100-point score, and each search is stored as a corpus that
  replays to the same selection.
- **The model reads; it does not pick.** A language model plans searches, screens against your stated criteria and
  writes the synthesis. Every claim carries citations, and deterministic checks verify citation numbers and
  figures against the source text.
- **It searches where the evidence is.** PubMed (with MeSH), OpenAlex, Semantic Scholar, Europe PMC,
  bioRxiv/medRxiv, arXiv and ClinicalTrials.gov, plus citation searching, with open-access full text read where
  available.
- **It is free to run.** Any LLM provider works: OpenRouter (including free models), OpenAI, Anthropic, Gemini,
  Hugging Face, or a local model through Ollama. Without a model it still searches, selects and tabulates.

## Three ways to use it

### Quick answer: up to 20 studies, in a few minutes

A cited answer with how the studies agree, an evidence table (design, sample, figures and their sources), the open
questions the authors state, and a citation map of the included studies. Shown above.

### Guided review: up to 60 studies, with a protocol

![A guided review: protocol set-up, search preview, PRISMA flow and the review](docs/media/guided-review.gif)

Four decisions before anything is searched: the review's purpose, the concepts and their synonyms (the model
suggests, you accept), eligibility, and a preview of every database's search string and record count. The result
is a narrative, systematic-style (PRISMA 2020) or scoping review with a PRISMA flow, risk-of-bias appraisal
(RoB 2, ROBINS-I/E, QUADAS-3, PROBAST+AI, SYRCLE, REFORMS; [docs/FRAMEWORKS.md](docs/FRAMEWORKS.md)) and a
knowledge-gap matrix whose gaps state why the evidence cannot answer them (Robinson et al. 2011;
[docs/GAPS.md](docs/GAPS.md)). A review that synthesises fewer studies than are eligible is labelled
"Not complete" everywhere it appears.

### Evidence gap map: what has been studied, counted by design

![An evidence gap map: interventions by outcomes, filled with database counts](docs/media/gap-map.gif)

A grid of interventions by outcomes, filled with PubMed counts by study design (all records, randomised trials,
systematic reviews, observational studies) and OpenAlex counts, with every query and its date shown. Empty cells,
thin cells, cells without trials and cells with trials but no systematic review are flagged. No model is used.

## What you get

| | Quick answer | Guided review | Gap map |
|---|:-:|:-:|:-:|
| Cited synthesis with an agreement meter | ✓ | ✓ (2,500+ words) | |
| Record flow: found, duplicates, screened, eligible, included | ✓ | ✓ PRISMA 2020 | |
| Evidence table with figures traced to their source | ✓ | ✓ | |
| Risk-of-bias appraisal by study design | | ✓ | |
| Open questions and disagreements | ✓ | ✓ plus gap matrix | |
| Literature map (citations, topics, timeline) | ✓ | ✓ | |
| Database counts by design per cell | | | ✓ |
| Exports: Markdown, text, PDF, CSV, JSON, GraphML, BibTeX | ✓ | ✓ | ✓ CSV |

> Automated reviews are a starting point, not a substitute for a registered systematic review with dual
> independent screening. Always check the cited sources.

## Evaluation

CiteLume was evaluated under a protocol fixed before any data were loaded, on 33 Cochrane intervention reviews from
CLEF TAR 2019 (11 for development, 22 held out), with search and selection frozen before the test results were used
([eval/PROTOCOL.md](eval/PROTOCOL.md)). On the 22 test reviews:

| | Result |
|---|---|
| Included studies in the candidate pool (mean) | 54% (95% CI 41–67%) |
| Included studies selected | 25% (15–35%) |
| Model screening kept the included studies it saw | 87% (72–99%) |
| Selections replayed exactly from stored records | 44 of 44 corpora |
| Agreement of repeated screening (Cohen's κ) | 0.91–0.94 |

Most missed studies are lost at the search step (beyond the retrieval depth, or matched by no query), which is why
CiteLume reports its search strings and counts and supports, rather than replaces, a systematic search. Changes
made after the freeze are recorded with their effect in [eval/PROTOCOL.md](eval/PROTOCOL.md). A paper describing
the method and evaluation is in preparation.

## Try it

- **Live demo:** [citelume-976737283006.us-central1.run.app](https://citelume-976737283006.us-central1.run.app).
  Each day you get 3 quick answers, 1 guided review and 1 gap map free, on NVIDIA's free models via OpenRouter. Add
  your own key under **API keys and sources** for unlimited use; it is sent with each search and not stored. The
  demo sleeps when idle, so the first visit can take a few seconds.
- **From ChatGPT, Claude or Cursor:** connect the MCP server at
  `https://citelume-976737283006.us-central1.run.app/mcp`. The chat's own model reads the studies CiteLume selects.
  See [docs/MCP.md](docs/MCP.md).

## Run it yourself

Requirements: Python 3.10+ and Node.js 18+.

```bash
git clone https://github.com/mbsai/citelume.git
cd citelume
python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt
./start.sh
```

Open http://127.0.0.1:8000, click **API keys and sources** and choose a provider. The literature sources work
without keys; free keys from [NCBI](https://www.ncbi.nlm.nih.gov/account/),
[Semantic Scholar](https://www.semanticscholar.org/product/api) and [OpenAlex](https://openalex.org/settings/api)
make them more reliable. A local install has no usage limits.

Optional: `pip install -r backend/requirements-nlp.txt` and `CITELUME_TYPED_CONCEPTS=1` add a biomedical entity
model (GLiNER-BioMed) and MeSH for questions the rule parser misreads when no LLM is available.

**Docker:**

```bash
docker build -t citelume .
docker run -p 7860:7860 citelume
```

**Host your own public demo** on Google Cloud Run (scales to zero; a small demo usually stays in the free
allowance): store a shared OpenRouter key as the secret `demo-openrouter-key`, then run
`PROJECT=<your-project> ./deploy/cloudrun.sh`. Demo mode limits each IP address per day, restricts the shared key to
free models and blocks local model servers; see [.env.example](.env.example).

## Documentation

| | |
|---|---|
| [docs/RANKING.md](docs/RANKING.md) | Eligibility rules and the 100-point score, generated from the code |
| [docs/GAPS.md](docs/GAPS.md) | How open questions, gaps and the gap map are derived |
| [docs/FRAMEWORKS.md](docs/FRAMEWORKS.md) | Appraisal frameworks by study design |
| [docs/MCP.md](docs/MCP.md) | Tools for chat apps |
| [eval/PROTOCOL.md](eval/PROTOCOL.md) | Evaluation protocol and every change after the freeze |
| [docs/AI_USAGE.md](docs/AI_USAGE.md) | How AI was used to build CiteLume |

## Tests

```bash
cd backend && python -m unittest discover -s tests
```

## Citing CiteLume

If you use CiteLume in your work, please cite it using [CITATION.cff](CITATION.cff) (GitHub's **Cite this
repository** button gives APA and BibTeX).

## Licence

MIT. See [LICENSE](LICENSE).
