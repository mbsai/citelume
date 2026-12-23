"""
Scores question parsers on the query test set (eval/query_testset/queries.jsonl).

A parser returns the blocks every search would require: a list of blocks, each a list of terms (a concept and its
synonyms, or a constraint's spellings). For each question:
  concept recall   share of expected concepts matched by some required block
  pass             every expected concept matched and no forbidden word required on its own
  forbidden        a required block made only of a forbidden word (e.g. "time", "wild")

    PYTHONPATH=backend python -m eval.query_testset.score --parsers rules,gliner+mesh+english
    (parser names: eval/query_testset/alternatives.py; "+pairs" scores every core search the plan runs)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent / "backend"))

Blocks = List[List[str]]


def norm(t: str) -> str:
    t = (t or "").lower().replace("\u2010", "-").replace("\u2011", "-")
    t = re.sub(r"[-_/]", " ", t)
    t = re.sub(r"['\u2019]s\b", "", t)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.]", " ", t)).strip()


def _plural(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def term_match(term: str, spelling: str) -> bool:
    """Same words, either one containing the other (plural endings ignored)."""
    a = " ".join(_plural(w) for w in norm(term).split())
    b = " ".join(_plural(w) for w in norm(spelling).split())
    if not a or not b:
        return False
    return f" {a} " in f" {b} " or f" {b} " in f" {a} "


def searches_run(concepts: Blocks, constraints: Blocks, max_required: int = 2) -> List[Blocks]:
    """The core searches the plan runs (query_planning.build_search_plan): the first two concepts together, and each
    further concept with the first (protocol 2.6); every search also requires the constraints."""
    if len(concepts) <= max_required:
        return [concepts + constraints]
    out = [concepts[:max_required] + constraints]
    out += [[concepts[0], extra] + constraints for extra in concepts[max_required:]]
    return out


def score_item(item: dict, parsed) -> dict:
    """Best result over the searches run; a plain list of blocks is one search."""
    if isinstance(parsed, tuple):
        results = [score_one(item, b) for b in searches_run(*parsed)]
        best = max(results, key=lambda r: (r["pass"], r["recall"]))
        flat = parsed[0] + parsed[1]
        best = {**best, "forbidden": [b[0] for b in parsed[0] if score_one(item, [b])["forbidden"]]}
        best["pass"] = best["pass"] and not best["forbidden"]
        return {**best, "blocks": flat}
    return {**score_one(item, parsed), "blocks": parsed}


def score_one(item: dict, blocks: Blocks) -> dict:
    # Each expected concept needs its own block: two concepts joined by OR in one block are not both required
    hits = [[j for j, block in enumerate(blocks) if any(term_match(t, sp) for t in block for sp in concept)]
            for concept in item["required"]]
    owner: Dict[int, int] = {}

    def assign(i: int, seen: set) -> bool:  # augmenting path (maximum bipartite matching)
        for j in hits[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or assign(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(hits)):
        assign(i, set())
    matched = [i in owner.values() for i in range(len(hits))]
    forbidden = {norm(f) for f in item["forbidden"]}
    bad = [b[0] for b in blocks if b and all(norm(t) in forbidden for t in b)]
    recall = sum(matched) / len(matched) if matched else 1.0
    return {"recall": recall, "pass": all(matched) and not bad, "forbidden": bad, "matched": matched}


# ------------------------------------------------------------------------------------------------ parsers
def rules_parser(pairs: bool = False) -> Callable[[str], Blocks]:
    from services.query_planning import MAX_REQUIRED_CONCEPTS, concepts_from_question
    from services.query_utils import understand_research_question

    def parse(q: str):
        u = understand_research_question(q)
        concepts = concepts_from_question(u)
        if not pairs:
            concepts = concepts[:MAX_REQUIRED_CONCEPTS]
        blocks = [[c.name] + list(c.synonyms) for c in concepts]
        constraints = [list(c.spellings) or [c.name] for c in u.concepts.required_constraints]
        return (blocks, constraints) if pairs else blocks + constraints
    return parse


def hybrid_parser(pairs: bool = False) -> Callable[[str], Blocks]:
    """Protocol 2.10 as the searches use it: the rule parser's concepts, typed concepts when a required one is general."""
    import os
    from unittest import mock
    from services import concept_ner
    from services.query_planning import MAX_REQUIRED_CONCEPTS, build_search_plan
    from services.query_utils import understand_research_question

    def parse(q: str):
        u = understand_research_question(q)
        with mock.patch.dict(os.environ, {"CITELUME_TYPED_CONCEPTS": "1"}):
            build_search_plan(u, "standard", "")
        concepts = u.concepts.search_concepts if pairs else u.concepts.search_concepts[:MAX_REQUIRED_CONCEPTS]
        blocks = [[c.name] + list(c.synonyms) for c in concepts]
        constraints = [list(c.spellings) or [c.name] for c in u.concepts.required_constraints]
        return (blocks, constraints) if pairs else blocks + constraints
    return parse


def load_parser(name: str) -> Callable[[str], Blocks]:
    if name in ("rules", "rules+pairs"):
        return rules_parser(pairs=name.endswith("+pairs"))
    if name in ("hybrid", "hybrid+pairs"):
        return hybrid_parser(pairs=name.endswith("+pairs"))
    from eval.query_testset import alternatives  # optional NLP models
    return alternatives.parser(name)


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsers", default="rules")
    ap.add_argument("--queries", default=str(ROOT / "queries.jsonl"))
    ap.add_argument("--out", default=str(ROOT.parent / "results" / "query_testset"))
    ap.add_argument("--show", action="store_true", help="print every question's blocks")
    a = ap.parse_args(argv)
    items = [json.loads(l) for l in Path(a.queries).read_text().splitlines() if l.strip()]
    summary: Dict[str, dict] = {}
    rows: Dict[str, list] = {}
    for name in a.parsers.split(","):
        parse = load_parser(name)
        parse(items[0]["query"])  # warm-up (model loading) outside the timing
        res, t0 = [], time.perf_counter()
        for it in items:
            s = score_item(it, parse(it["query"]))
            blocks = s["blocks"]
            res.append({"id": it["id"], "source": it["source"], "query": it["query"], **s})
            if a.show:
                print(f"{name:>10} {it['id']} {'PASS' if s['pass'] else 'fail'} {blocks}")
        secs = (time.perf_counter() - t0) / len(items)
        by_src = {}
        for src in sorted({r["source"] for r in res}):
            sub = [r for r in res if r["source"] == src]
            by_src[src] = {"n": len(sub), "pass": sum(r["pass"] for r in sub)}
        summary[name] = {
            "n": len(res), "pass": sum(r["pass"] for r in res),
            "concept_recall": round(sum(r["recall"] for r in res) / len(res), 3),
            "forbidden_required": sum(bool(r["forbidden"]) for r in res),
            "seconds_per_question": round(secs, 3), "by_source": by_src}
        rows[name] = res
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
    lines = ["# Question parsers on the query test set", "",
             "| Parser | Pass | Concept recall | General word required | Real | Dev | Synthetic | s / question |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        bs = s["by_source"]
        cell = lambda k: f"{bs[k]['pass']}/{bs[k]['n']}" if k in bs else "-"  # noqa: E731
        lines.append(f"| {name} | {s['pass']}/{s['n']} | {s['concept_recall']:.0%} | {s['forbidden_required']} | "
                     f"{cell('real')} | {cell('dev')} | {cell('synthetic')} | {s['seconds_per_question']} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
