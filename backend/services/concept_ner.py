"""
Typed concepts for searches planned without a language model (selection protocol 2.10).

When no model plans the search (no key, or every model call failed), the concepts every search requires used to
come from the rule parser, which takes runs of content words in question order. That fails on ordinary phrasing:
"How much time does wild type drosophila take to absorb high sucrose diet" required "time" AND "wild". This module
finds the concepts with a biomedical entity model and NLM's vocabulary, and chooses them by type:

  GLiNER-BioMed base (Yazdani et al., Bioinformatics 2026; "Ihor/gliner-biomed-base-v1.0", Apache-2.0)
      tags each phrase with a type named in plain words (disease, chemical, organism, exposure, method, ...),
      including "time" and "quantity", which a search must never require.
  MeSH 2027 (NLM; headings and entry terms, data/mesh_terms_2027.json.gz)
      finds phrases the model missed ("sleep quality", "Bacillus subtilis"), corrects the model's type with
      MeSH's own tree, and adds the MeSH heading as a synonym when it names the whole phrase
      ("statins" -> "Hydroxymethylglutaryl-CoA Reductase Inhibitors").
  Common-word demotion (wordfreq, general-English frequency)
      a very common single word ("temperature", "primary") is chosen only after specific terms.

Chosen against the alternatives (HunFlair2, scispaCy, a general GLiNER model, the large model, PubMed frequency,
question-role labels) on a 95-question test set and 40 held-out questions: eval/results/query_parser_options.md.

Opt-in: with CITELUME_TYPED_CONCEPTS=1 and the gliner and wordfreq packages installed (backend/requirements-nlp.txt).
Otherwise `typed_concepts` returns [] and the rule parser is used as before.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

GLINER_MODEL = os.environ.get("CITELUME_GLINER_MODEL", "Ihor/gliner-biomed-base-v1.0")
# The model version measured for protocol 2.10 (a Hugging Face commit); another model ignores it
GLINER_REVISION = os.environ.get("CITELUME_GLINER_REVISION", "146c133ff9da643f738f9817bc38cee479cebe8c") \
    if GLINER_MODEL == "Ihor/gliner-biomed-base-v1.0" else None
GLINER_THRESHOLD = 0.35
MESH_TERMS_FILE = Path(os.environ.get("CITELUME_MESH_TERMS",
                                      str(Path(__file__).resolve().parent.parent / "data" / "mesh_terms_2027.json.gz")))
MAX_CONCEPTS = 3  # the plan requires the first two in every search and searches a third with the first (2.6)
COMMON_ZIPF = 4.5  # wordfreq Zipf scale: about 30 per million words of general English

# GLiNER-BioMed labels (asked in plain words) -> our types
GLINER_LABELS: Dict[str, str] = {
    "disease or condition": "disease",
    "drug or chemical": "chemical",
    "organism or species": "organism",
    "gene or protein": "gene",
    "intervention or treatment": "intervention",
    "exposure or diet": "exposure",
    "biological process or phenomenon": "process",
    "method or technique": "method",
    "anatomy, tissue or cell type": "anatomy",
    "outcome or measured property": "outcome",
    "population group": "population",
    "material or device": "material",
    "time, duration or frequency": "general",
    "quantity, amount or dose": "general",
    "geographic location": "place",
}
# MeSH tree (first letter) -> our types; a heading in several trees takes the first of MESH_TREE_ORDER
MESH_TREE_TYPES = {"B": "organism", "C": "disease", "D": "chemical", "A": "anatomy", "E": "method", "G": "process",
                   "F": "process", "J": "material", "M": "population", "Z": "place"}
MESH_TREE_ORDER = "BCDAEFJGMZ"

# Required first: anything naming what the question is about, in question order; then outcomes, then population
# groups. Never: general words and places (places are constraints, which the rule parser still supplies).
TIER = {"disease": 0, "chemical": 0, "intervention": 0, "exposure": 0, "gene": 0, "organism": 0, "material": 0,
        "method": 0, "process": 0, "anatomy": 0, "outcome": 1, "population": 2}
NEVER = {"general", "place"}
# Research vocabulary: words that describe how a question is asked or studied, not what it is about. A search never
# requires one on its own, whatever a model calls it. Grouped by kind.
GENERAL_WORDS = {
    # time and quantity
    "time", "times", "duration", "period", "day", "days", "week", "weeks", "month", "months", "year", "years",
    "long", "long term", "short term", "dose", "doses", "dosage", "amount", "level", "levels", "rate", "rates",
    "concentration", "concentrations", "frequency", "number", "much", "many", "end", "first generation",
    "generation", "generations",
    # study design and comparison
    "placebo", "sham", "control", "controls", "comparison", "versus", "trial", "trials", "study", "studies",
    "cohort", "review", "meta-analysis", "model", "models", "experiment", "experiments", "test", "tests",
    # what a question asks for about a topic ("the state of coronary artery disease")
    "state", "status", "overview", "evidence", "knowledge", "literature", "research", "advances", "trends",
    # measures and results
    "effect", "effects", "efficacy", "effectiveness", "accuracy", "outcome", "outcomes", "risk", "risks",
    "prevalence", "incidence", "mortality", "morbidity", "complications", "side", "side effects", "safety",
    "association", "associations", "relationship", "link", "changes", "change", "differences", "impact", "role",
    "mechanism", "mechanisms", "factors", "barriers", "predictors", "cost-effectiveness", "cost", "costs",
    "response", "variation", "progression", "development", "formation", "accumulation", "contamination",
    "exposure", "exposures", "ingestion", "uptake", "use", "usage",
    # actions and purposes
    "treatment", "treatments", "therapy", "therapies", "prevention", "management", "screening", "diagnosis",
    "detection", "detecting", "measure", "measuring", "measurement", "assessment", "evaluation", "analysis",
    "steps", "step", "protocol", "protocols", "method", "methods", "technique", "techniques", "procedure",
    "preventing", "prevent", "treating", "treat", "protecting", "protect", "reducing", "reduce", "improving",
    "improve", "promoting", "promotion", "managing", "increasing", "decreasing", "eating", "eat", "drink",
    "take", "taken", "treated", "used", "differentiate", "kill", "learn", "develop", "happens",
    # kinds and variants (an organism's genotype label is not the organism)
    "type", "types", "wild", "wild type", "wild-type", "mutant", "mutants", "mutation", "mutations", "variant",
    "variants", "strain", "strains", "form", "forms",
    # people in general (population constraints come from the rule parser)
    "people", "patients", "humans", "human", "adults", "children", "women", "men", "participants", "subjects",
    "someone", "individuals", "population", "populations",
}
# Laboratory animals: the rule parser already turns these into a model-system constraint the searches require
LAB_ANIMAL_WORDS = {"mouse", "mice", "murine", "rat", "rats"}
# Process nouns that are general alone but part of a concept at the end of a phrase ("biofilm formation")
KEEP_AT_EDGE = {"development", "formation", "progression", "response", "variation", "accumulation", "uptake",
                "ingestion", "use", "change", "changes", "risk"}
# Human groups are population constraints elsewhere, not organisms to require
HUMAN_WORDS = {"human", "humans", "patient", "patients", "people", "person", "persons", "women", "woman", "men",
               "man", "children", "child", "adults", "adult", "infants", "girls", "boys", "students", "athletes",
               "parents", "mothers", "teenagers", "adolescents", "elderly", "neonates", "migrants"}
_STOP = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "and", "or", "is", "are", "was", "be",
         "do", "does", "did", "how", "what", "why", "when", "which", "who", "can", "may", "will", "it", "its", "as",
         "from", "into", "after", "before", "under", "over", "between", "there", "any", "some", "this", "that",
         "per", "versus", "vs", "than", "should", "would", "could", "much", "many", "most", "more", "less"}

LABEL = "typed concepts (GLiNER-BioMed + MeSH)"


@dataclass
class Span:
    text: str
    start: int
    end: int
    type: str
    score: float
    source: str
    synonyms: List[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ availability
def enabled() -> bool:
    """On only when CITELUME_TYPED_CONCEPTS=1 (the container sets it) and the packages and vocabulary are present;
    otherwise the rule parser plans searches without a model, as in protocol 2.9."""
    if os.environ.get("CITELUME_TYPED_CONCEPTS", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    try:
        import gliner  # noqa: F401
        import wordfreq  # noqa: F401
    except ImportError:
        return False
    return MESH_TERMS_FILE.exists()


# One load each, even when the start-up warm-up and a first search ask at the same time
_LOAD_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _gliner_unlocked():
    from gliner import GLiNER
    return GLiNER.from_pretrained(GLINER_MODEL, revision=GLINER_REVISION) if GLINER_REVISION \
        else GLiNER.from_pretrained(GLINER_MODEL)


def _gliner():
    with _LOAD_LOCK:
        return _gliner_unlocked()


@lru_cache(maxsize=1)
def _mesh_terms_unlocked() -> Dict[str, list]:
    opener = gzip.open if MESH_TERMS_FILE.suffix == ".gz" else open
    with opener(MESH_TERMS_FILE, "rt") as f:
        return json.load(f)


def _mesh_terms() -> Dict[str, list]:
    with _LOAD_LOCK:
        return _mesh_terms_unlocked()


def warm_up() -> None:
    """Loads the model and the vocabulary (a few seconds), e.g. at start-up instead of in the first search."""
    if enabled():
        _gliner()
        _mesh_terms()


# ------------------------------------------------------------------------------------------------ spans
def _clean(question: str) -> str:
    q = re.sub(r"\s+", " ", (question or "").replace("\u2010", "-").replace("\u2011", "-")).strip()
    return q[0].upper() + q[1:] if q else q


def gliner_spans(question: str, labels: Optional[Dict[str, str]] = None) -> List[Span]:
    labels = labels or GLINER_LABELS
    q = _clean(question)
    ents = _gliner().predict_entities(q, list(labels), threshold=GLINER_THRESHOLD, flat_ner=True)
    return [Span(e["text"], e["start"], e["end"], labels[e["label"]], float(e["score"]), "gliner") for e in ents]


def mesh_spans(question: str, max_words: int = 6) -> List[Span]:
    """Longest MeSH heading or entry term at each position (case, hyphens and plural -s ignored)."""
    q = _clean(question)
    terms = _mesh_terms()
    toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'\u2019]*", q)]
    words = [t[0].lower().replace("\u2019", "'") for t in toks]
    out, i = [], 0
    while i < len(toks):
        hit = None
        for n in range(min(max_words, len(toks) - i), 0, -1):
            seq = words[i:i + n]
            if (n == 1 and len(seq[0]) < 3) or seq[0] in _STOP or seq[-1] in _STOP:
                continue
            variants = [seq, seq[:-1] + [seq[-1] + "s"]]
            if seq[-1].endswith("s"):
                variants.insert(1, seq[:-1] + [seq[-1][:-1]])
            key = next((" ".join(v) for v in variants if " ".join(v) in terms), None)
            if key:
                hit = (n, terms[key])
                break
        if not hit:
            i += 1
            continue
        n, (_ui, name, trees) = hit
        start, end = toks[i][1], toks[i + n - 1][2]
        kind = next((MESH_TREE_TYPES[t] for t in MESH_TREE_ORDER if t in trees), "general")
        sp = Span(q[start:end], start, end, kind, 1.0, "mesh")
        if name.lower() != q[start:end].lower():
            sp.synonyms.append(name)
        out.append(sp)
        i += n
    return out


def _overlap(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def merge_second(base: Sequence[Span], second: Sequence[Span]) -> List[Span]:
    """Adds a second source's spans to the model's: a span nobody found is added; a longer span around a found one
    extends it (the shorter text becomes a synonym); MeSH's type replaces the model's when it ranks higher; a MeSH
    heading becomes a synonym only when it names the whole phrase."""
    merged: List[Span] = [Span(**{**b.__dict__, "synonyms": list(b.synonyms)}) for b in base]
    for s2 in second:
        hits = [m for m in merged if _overlap(m, s2)]
        if not hits:
            if s2.type not in NEVER:
                merged.append(s2)
            continue
        m = hits[0]
        m.source = "both"
        if s2.source == "mesh" and s2.type not in NEVER and TIER.get(s2.type, 9) < TIER.get(m.type, 9):
            m.type = s2.type  # MeSH's curated tree ("Sleep Quality" under F) over the model's guess ("outcome")
        if len(hits) == 1 and s2.start <= m.start and s2.end >= m.end and len(s2.text) > len(m.text) \
                and s2.type not in NEVER:
            m.synonyms.append(m.text)
            m.text, m.start, m.end = s2.text, s2.start, s2.end
            if m.type in NEVER:
                m.type = s2.type
        if (s2.start, s2.end) == (m.start, m.end):
            for syn in s2.synonyms:
                if syn.lower() not in (x.lower() for x in [m.text] + m.synonyms):
                    m.synonyms.append(syn)
    return sorted(merged, key=lambda s: s.start)


def _join_adjacent(question: str, spans: List[Span]) -> List[Span]:
    """Spans with only a space or hyphen between them are one phrase: "DNA" + "methylation", "HPV" + "vaccine"."""
    q = _clean(question)
    out: List[Span] = []
    for s in spans:
        prev = out[-1] if out else None
        if prev and prev.type not in NEVER and s.type not in NEVER \
                and re.fullmatch(r"[\s-]{1,2}", q[prev.end:s.start] or "x"):
            head = s if TIER.get(s.type, 9) <= TIER.get(prev.type, 9) else prev
            out[-1] = Span(q[prev.start:s.end], prev.start, s.end, head.type, min(prev.score, s.score), "joined",
                           prev.synonyms + s.synonyms)
            continue
        out.append(s)
    return out


def _listed_alternatives(question: str, spans: List[Span]) -> List[Span]:
    """Spans joined by a slash or "or" are one concept under two names: "chronic prostatitis/chronic pelvic pain
    syndrome" (searched with OR, not required together)."""
    q = _clean(question)
    out: List[Span] = []
    for s in spans:
        prev = out[-1] if out else None
        if prev and prev.type not in NEVER and s.type not in NEVER \
                and re.fullmatch(r"\s*(?:/|\bor\b)\s*", q[prev.end:s.start], re.I):
            prev.synonyms = prev.synonyms + [s.text] + s.synonyms
            prev.end = s.end
            continue
        out.append(s)
    return out


def _bracket_synonyms(question: str, spans: List[Span]) -> List[Span]:
    """A span in brackets right after another is another name for it: "intraocular lenses (IOLs)"."""
    q = _clean(question)
    out: List[Span] = []
    for s in spans:
        prev = out[-1] if out else None
        if prev and re.fullmatch(r"\s*\(\s*", q[prev.end:s.start]) and q[s.end:s.end + 3].lstrip().startswith(")"):
            prev.synonyms.append(s.text)
            continue
        out.append(s)
    return out


def extract(question: str, base: Optional[List[Span]] = None, seconds: Sequence = ()) -> List[Span]:
    """GLiNER-BioMed spans merged with MeSH (or with `seconds`, other span sources, for the evaluation)."""
    spans = gliner_spans(question) if base is None else base
    for source in (seconds or (mesh_spans,)):
        spans = merge_second(spans, source(question))
    return _listed_alternatives(question, _bracket_synonyms(question, _join_adjacent(question, spans)))


# ------------------------------------------------------------------------------------------------ choosing concepts
def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", t.lower())).strip()


def _strip_general(text: str) -> str:
    """Drops general words at the edges of a span: "high sucrose diet" stays, "time taken" -> ""."""
    words = text.split()
    trim = (GENERAL_WORDS - KEEP_AT_EDGE) | {"the", "a", "an", "of", "for", "in", "on", "by", "with"}
    while len(words) > 1 and _norm(words[0]) in trim:
        words = words[1:]
    while len(words) > 1 and _norm(words[-1]) in trim:
        words = words[:-1]
    if len(words) == 1 and _norm(words[0]) in GENERAL_WORDS:
        return ""
    return " ".join(words)


def _search_case(text: str) -> str:
    """Lower case as the rule parser writes concepts, keeping abbreviations and mixed-case names ("BRCA1", "IOLs",
    "SARS-CoV-2"); the question's first letter is capitalised only for the model."""
    return " ".join(w if (sum(c.isupper() for c in w) >= 2 or any(c.isdigit() for c in w) and any(c.isupper() for c in w))
                    else w.lower() for w in text.split())


def is_common_word(low: str) -> bool:
    if " " in low or "-" in low:
        return False
    from wordfreq import zipf_frequency
    return zipf_frequency(low, "en") >= COMMON_ZIPF


def required_concepts(spans: Sequence[Span], max_concepts: int = MAX_CONCEPTS,
                      common=is_common_word) -> List[List[str]]:
    """Concepts in the order the searches require them; each is [name, synonyms...]."""
    cands = []
    for i, s in enumerate(spans):
        text = _strip_general(s.text)
        low = _norm(text)
        if not low or s.type in NEVER or low in GENERAL_WORDS:
            continue
        if s.type in ("organism", "population") and (low in HUMAN_WORDS or low in LAB_ANIMAL_WORDS):
            continue
        demoted = 1 if common and common(low) else 0  # "temperature", "primary" go after specific terms
        terms = [_search_case(text)] + [_search_case(x) for x in s.synonyms if _norm(x) != low]
        cands.append((TIER.get(s.type, 2), demoted, i, list(dict.fromkeys(terms))))
    cands.sort(key=lambda c: c[:3])
    chosen, seen = [], []
    for tier, demoted, _, terms in cands:
        key = _norm(terms[0])
        if any(key in k or k in key for k in seen):
            continue
        if len(chosen) >= 2 and (tier > 0 or demoted):
            continue  # a third concept (searched with the first) only when it names a specific topic
        seen.append(key)
        chosen.append(terms)
        if len(chosen) == max_concepts:
            break
    return chosen


_FRAMING = {"how", "what", "which", "why", "when", "does", "do", "is", "are", "can", "much", "many", "long", "take",
            "takes", "taken", "need", "needed", "happens", "someone", "best", "optimal", "any", "there"}


def is_general_concept(name: str) -> bool:
    """A concept made only of research vocabulary or question framing ("time", "wild", "steps", "dose", "side",
    "long", "take"): a sign the rule parser misread the question. Word frequency is not used here: "sleep" and
    "parents" are common English words and real concepts."""
    words = [w for w in _norm(name).replace("-", " ").split() if w]
    if not words:
        return True
    low = " ".join(words)
    return low in GENERAL_WORDS or all(w in GENERAL_WORDS or w in _FRAMING or w in _STOP for w in words)


def rules_look_wrong(concept_names: Sequence[str], n_required: int = 2) -> bool:
    """True when a concept every search requires is general: then typed concepts plan the search (protocol 2.10).
    Questions the rule parser reads well (review titles) keep the rule concepts."""
    return any(is_general_concept(n) for n in list(concept_names)[:n_required])


def concepts_for(question: str, max_concepts: int = MAX_CONCEPTS) -> List[List[str]]:
    return required_concepts(extract(question), max_concepts)


def typed_concepts(question: str) -> List[List[str]]:
    """The required concepts for a question, or [] when the models are unavailable or fail (the caller then uses
    the rule parser)."""
    if not enabled() or not (question or "").strip():
        return []
    try:
        return concepts_for(question)
    except Exception as exc:  # a model or vocabulary problem must never stop a search
        print(f"[Typed concepts Warning] {type(exc).__name__}: {exc}", flush=True)
        return []


def explain(question: str) -> str:
    spans = extract(question)
    rows = [f"  {s.type:<12} {s.source:<8} {s.score:.2f}  {s.text}"
            + (f"  (= {', '.join(s.synonyms)})" if s.synonyms else "") for s in spans]
    return "\n".join([question] + rows + [f"  required: {required_concepts(spans)}"])
