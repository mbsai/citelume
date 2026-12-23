"""
Alternatives to the typed-concept parser that were compared and not chosen (eval/results/query_parser_options.md).
Used only by eval/query_testset/score.py; backend/services/concept_ner.py holds the chosen parser.

Parser names: words joined by "+", starting with the span model:
  gliner              GLiNER-BioMed alone (CITELUME_GLINER_MODEL picks base or large)
  hunflair            HunFlair2 alone
  combined            HunFlair2 + GLiNER-BioMed (HunFlair2's type wins where they overlap)
then any of
  mesh                MeSH headings and entry terms (the chosen parser is "gliner+mesh+english")
  hunflair            HunFlair2 merged in
  scispacy            scispaCy en_core_sci_md entities
  gliner2             a general GLiNER model (CITELUME_GLINER_GENERAL_MODEL, default urchade/gliner_medium-v2.1)
  english             demote very common single English words (wordfreq)
  pubmed              demote terms in >= CITELUME_PUBMED_COMMON PubMed titles/abstracts (default 300000)
  roles               question-role labels instead of entity types
  pairs               score every core search the plan runs (up to three concepts), not only the first two
Constraints (place, population, model system) come from the rule parser, as in the searches.
"""
from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List

from services import concept_ner as cn
from services.concept_ner import Span

HUNFLAIR_MODEL = "hunflair/hunflair2-ner"
HUNFLAIR_TYPES = {"disease": "disease", "chemical": "chemical", "species": "organism", "gene": "gene",
                  "cellline": "anatomy", "cell_line": "anatomy"}
GLINER_GENERAL_MODEL = os.environ.get("CITELUME_GLINER_GENERAL_MODEL", "urchade/gliner_medium-v2.1")
PUBMED_COMMON = int(os.environ.get("CITELUME_PUBMED_COMMON", "300000"))
PUBMED_COUNT_CACHE = Path(os.environ.get("CITELUME_PUBMED_COUNT_CACHE",
                                         str(Path(__file__).resolve().parent.parent / ".cache" / "pubmed_tiab_counts.json")))

ROLE_LABELS: Dict[str, str] = {
    "organism or population studied": "organism",
    "disease or condition studied": "disease",
    "intervention, exposure or factor studied": "exposure",
    "drug, chemical or substance studied": "chemical",
    "gene, protein or molecule studied": "gene",
    "method or technique studied": "method",
    "biological process studied": "process",
    "outcome or effect measured": "outcome",
    "time, duration or frequency": "general",
    "quantity, amount or dose": "general",
    "geographic location": "place",
}


@lru_cache(maxsize=1)
def _hunflair():
    from flair.models.prefixed_tagger import PrefixedSequenceTagger
    return PrefixedSequenceTagger.load(HUNFLAIR_MODEL)


def hunflair_spans(question: str) -> List[Span]:
    from flair.data import Sentence
    q = cn._clean(question)
    try:
        from flair.tokenization import SciSpacyTokenizer
        sentence = Sentence(q, use_tokenizer=SciSpacyTokenizer())
    except Exception:
        sentence = Sentence(q)
    _hunflair().predict(sentence)
    out = []
    for s in sentence.get_spans("ner"):
        label = s.get_label("ner")
        t = HUNFLAIR_TYPES.get(label.value.lower().replace(" ", ""))
        if t:
            out.append(Span(s.text, s.start_position, s.end_position, t, float(label.score), "hunflair"))
    return out


def combine(hunflair: List[Span], gliner: List[Span]) -> List[Span]:
    """HunFlair2 first; an overlapping GLiNER-BioMed span of another topic type and longer text replaces it."""
    merged = [Span(**{**h.__dict__, "synonyms": list(h.synonyms)}) for h in hunflair]
    for g in gliner:
        hit = next((m for m in merged if cn._overlap(m, g)), None)
        if hit is None:
            merged.append(g)
        elif hit.source == "hunflair" and len(g.text) > len(hit.text) and g.type not in cn.NEVER:
            if g.type != hit.type and cn.TIER.get(g.type, 9) == 0:
                hit.synonyms.append(hit.text)
                hit.text, hit.start, hit.end, hit.type = g.text, g.start, g.end, g.type
            hit.source = "both"
        else:
            hit.source = "both" if hit.source != g.source else hit.source
    return sorted(merged, key=lambda s: s.start)


@lru_cache(maxsize=1)
def _scispacy():
    import spacy
    return spacy.load("en_core_sci_md")


def scispacy_spans(question: str) -> List[Span]:
    q = cn._clean(question)
    return [Span(e.text, e.start_char, e.end_char, "process", 0.5, "scispacy") for e in _scispacy()(q).ents]


@lru_cache(maxsize=1)
def _gliner_general():
    from gliner import GLiNER
    return GLiNER.from_pretrained(GLINER_GENERAL_MODEL)


def gliner_general_spans(question: str) -> List[Span]:
    q = cn._clean(question)
    ents = _gliner_general().predict_entities(q, list(cn.GLINER_LABELS), threshold=cn.GLINER_THRESHOLD, flat_ner=True)
    return [Span(e["text"], e["start"], e["end"], cn.GLINER_LABELS[e["label"]], float(e["score"]), "gliner2")
            for e in ents]


_COUNTS: Dict[str, int] = {}


def pubmed_tiab_count(term: str) -> int:
    import httpx
    if not _COUNTS and PUBMED_COUNT_CACHE.exists():
        _COUNTS.update(json.loads(PUBMED_COUNT_CACHE.read_text()))
    key = term.lower()
    if key not in _COUNTS:
        time.sleep(0.35)  # NCBI: at most 3 requests a second without a key
        r = httpx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                      params={"db": "pubmed", "term": f'"{term}"[tiab]', "rettype": "count", "retmode": "json",
                              "tool": "citelume"}, timeout=20)
        _COUNTS[key] = int(r.json()["esearchresult"]["count"])
        PUBMED_COUNT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PUBMED_COUNT_CACHE.write_text(json.dumps(_COUNTS))
    return _COUNTS[key]


SECONDS = {"mesh": cn.mesh_spans, "hunflair": hunflair_spans, "scispacy": scispacy_spans,
           "gliner2": gliner_general_spans}


def parser(name: str) -> Callable[[str], object]:
    parts = name.split("+")
    head, opts = parts[0], parts[1:]
    if head not in ("gliner", "hunflair", "combined"):
        raise ValueError(f"unknown parser {name!r}")
    unknown = [o for o in opts if o not in SECONDS and o not in ("english", "pubmed", "roles", "pairs")]
    if unknown:
        raise ValueError(f"unknown parts {unknown} in {name!r}")
    labels = ROLE_LABELS if "roles" in opts else cn.GLINER_LABELS
    seconds = [SECONDS[o] for o in opts if o in SECONDS]
    common = cn.is_common_word if "english" in opts else (
        (lambda low: pubmed_tiab_count(low) >= PUBMED_COMMON) if "pubmed" in opts else None)
    max_concepts = 3 if "pairs" in opts else 2
    from services.query_utils import understand_research_question

    def parse(question: str):
        g = cn.gliner_spans(question, labels) if head != "hunflair" else []
        base = combine(hunflair_spans(question), g) if head in ("hunflair", "combined") else g
        spans = cn._bracket_synonyms(question, cn._join_adjacent(question, base)) if not seconds else \
            cn.extract(question, base=base, seconds=seconds)
        concepts = cn.required_concepts(spans, max_concepts, common=common)
        u = understand_research_question(question)
        constraints = [list(c.spellings) or [c.name] for c in u.concepts.required_constraints]
        return (concepts, constraints) if "pairs" in opts else concepts + constraints
    return parse
