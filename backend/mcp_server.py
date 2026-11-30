"""
CiteLume as an MCP server (Model Context Protocol), for chat apps: a ChatGPT plugin's app, a Claude connector, or any
MCP client. Served at /mcp by the same app as the page (main.py mounts it).

The tools run CiteLume's search, selection and counts with no model of their own: planning is rule-based, and the
chat's own model reads the returned studies and writes the answer. So nothing here spends the demo's model key, and
the part of CiteLume the evaluation measured (search and selection) is what the chat receives, with its search
strings, counts and a corpus that can be audited and replayed.

Long work (a guided review's search, an evidence gap map) runs as a job: the tool waits up to WAIT_S seconds and, if
the job is still running, returns its job id for `get_result`. Chat apps call from their own servers, so limits are
per day for all MCP use together (services/demo_mode.py: mcp_search, mcp_gap_map), not per address.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from models import ApiKeysConfig, ReviewProtocol, SearchRequest
from services import corpus_store, demo_mode

WAIT_S = 50.0            # how long a tool waits for its job before handing back a job id
JOB_TTL_S = 3600.0       # finished jobs are kept this long
ABSTRACT_CHARS = 1200
MAX_JOBS_RUNNING = 4

INSTRUCTIONS = (
    "CiteLume searches the literature by fixed, published rules (PubMed, OpenAlex, Semantic Scholar, ClinicalTrials.gov, "
    "preprint servers) and returns the studies it selected, with the exact search strings and counts. Write answers only "
    "from the returned studies and cite them by their number, e.g. [3]. Say when evidence is indirect (for example a "
    "related species), and when no returned study addresses the question. A quick answer is not a review search; for "
    "a review, propose a protocol, let the user confirm it, then run the guided review. Give the corpus id so the "
    "selection can be audited and replayed."
)

mcp = MCPServer(name="CiteLume", instructions=INSTRUCTIONS)

_JOBS: Dict[str, Dict[str, Any]] = {}


def allowed_hosts() -> List[str]:
    """Host headers the endpoint answers (DNS rebinding protection): localhost, and the public hosts set in
    CITELUME_PUBLIC_HOSTS (separated by semicolons or commas, e.g. the Cloud Run address and a custom domain)."""
    extra = [h.strip() for h in re.split(r"[;,]", os.environ.get("CITELUME_PUBLIC_HOSTS", "")) if h.strip()]
    return ["127.0.0.1:*", "localhost:*", "[::1]:*"] + extra + [f"{h}:*" for h in extra]


def transport_security() -> TransportSecuritySettings:
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=allowed_hosts(),
                                     allowed_origins=["https://chatgpt.com", "https://chat.openai.com",
                                                      "https://claude.ai", "http://localhost:*", "http://127.0.0.1:*"])


def _config() -> ApiKeysConfig:
    # No model: rule-based planning and selection. The demo's literature-source keys are used where set.
    cfg = ApiKeysConfig(llm_provider="openrouter", llm_api_key="", enable_hf=False, enable_fulltext=False)
    return demo_mode.fill_source_keys(cfg) if demo_mode.demo_enabled() else cfg


def _charge(bucket: str) -> Optional[str]:
    """None if this call may run; otherwise why not (the daily MCP allowance is shared by all chat apps)."""
    if not demo_mode.demo_enabled():
        return None
    limit = demo_mode.demo_limits()[bucket]
    if demo_mode.USAGE.try_take("mcp", bucket, limit):
        return None
    return (f"CiteLume's public demo has used its {limit} {bucket.replace('mcp_', '').replace('_', ' ')}es for chat "
            "apps today (resets 00:00 UTC). Install CiteLume locally for unlimited use.")


def _study(p) -> Dict[str, Any]:
    return {
        "number": p.citation_index, "title": p.title, "authors": p.authors[:6], "year": p.year, "venue": p.venue,
        "doi": p.doi, "pmid": p.pmid, "url": p.url, "study_type": getattr(p, "study_type", "") or "",
        "score": getattr(p, "score", None), "found_in": p.all_sources or [p.source],
        "abstract": (p.abstract or "")[:ABSTRACT_CHARS],
    }


def _corpus_result(run) -> Dict[str, Any]:
    import main
    s = main._summary(run)
    report = s.selection_report
    facets = list(run.plan.search_facets or [])
    return {
        "question": s.query,
        "corpus_id": s.corpus_id,
        "corpus_hash": s.corpus_hash,
        "selection_protocol": s.protocol_version,
        "counts": {"records_found": s.records_found, "after_merging_duplicates": s.unique_records,
                   "eligible": s.eligible, "selected": len(s.included)},
        "sources": s.source_stats,
        "exclusions": dict(report.excluded) if report else {},
        "search_strings": [{"search": f.facet_name, "pubmed": f.queries.pubmed} for f in facets][:6],
        "studies": [_study(p) for p in s.included],
        "widen_suggestions": s.broaden,
        "warnings": s.warnings[:6],
        "note": ("Selected by rules; no model screened these records. Read each abstract before relying on it, cite "
                 "studies by number, and say when evidence is indirect."),
    }


async def _run_job(kind: str, coro) -> Dict[str, Any]:
    """Starts a job; waits up to WAIT_S for it."""
    now = time.time()
    for jid in [j for j, v in _JOBS.items() if v.get("done_at") and now - v["done_at"] > JOB_TTL_S]:
        _JOBS.pop(jid, None)
    if sum(1 for v in _JOBS.values() if not v.get("done_at")) >= MAX_JOBS_RUNNING:
        coro.close()
        return {"status": "busy", "message": "CiteLume is running other searches. Try again in a minute."}
    jid = uuid.uuid4().hex[:16]
    task = asyncio.create_task(coro)
    _JOBS[jid] = {"kind": kind, "task": task, "started": now}
    task.add_done_callback(lambda _t: _JOBS.get(jid, {}).__setitem__("done_at", time.time()))
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=WAIT_S)
    except asyncio.TimeoutError:
        return {"status": "running", "job_id": jid,
                "message": f"Still searching. Call get_result with job_id {jid} in about 30 seconds."}
    return _job_output(jid)


def _job_output(jid: str) -> Dict[str, Any]:
    job = _JOBS.get(jid)
    if job is None:
        return {"status": "unknown", "message": "No such job (results are kept for an hour)."}
    task = job["task"]
    if not task.done():
        return {"status": "running", "job_id": jid, "elapsed_s": round(time.time() - job["started"])}
    if task.exception() is not None:
        return {"status": "failed", "job_id": jid, "message": str(task.exception())[:300]}
    return {"status": "done", "job_id": jid, **task.result()}


async def _build(question: str, mode: str, review_type: str, protocol: Optional[ReviewProtocol],
                 year_from: Optional[int], year_to: Optional[int]) -> Dict[str, Any]:
    import main
    req = SearchRequest(query=question, mode=mode, review_framework=review_type, protocol=protocol,
                        year_from=year_from, year_to=year_to, config=_config(),
                        max_per_source=18 if mode == "deep_research" else 10)
    req, note = await main._prepare_query(req)
    async with demo_mode.search_slots() if demo_mode.demo_enabled() else _nullcontext():
        run = await main._build_corpus(req)
    out = _corpus_result(run)
    if note:
        out["warnings"].insert(0, note)
    return out


class _nullcontext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


@mcp.tool()
async def search_literature(question: str, year_from: Optional[int] = None, year_to: Optional[int] = None) -> Dict[str, Any]:
    """Quick answer: search the literature for a question and return the 20 studies CiteLume selects, with abstracts,
    the search strings used and the counts at each step. Not a review search (it holds a few per cent of what a
    systematic review includes); use propose_review_protocol and run_guided_review for a review."""
    refused = _charge("mcp_search")
    if refused:
        return {"status": "limit", "message": refused}
    return await _run_job("quick", _build(question, "standard", "narrative", None, year_from, year_to))


@mcp.tool()
async def propose_review_protocol(question: str, review_type: str = "systematic_prisma") -> Dict[str, Any]:
    """Propose a review protocol for a question (concepts with synonyms, populations, aspects, eligibility), read from
    the question's own words. Show it to the user to confirm or edit before calling run_guided_review.
    review_type: systematic_prisma, scoping or narrative."""
    import main
    from services.review_protocol import propose_protocol
    prepared, _ = await main._prepare_query(SearchRequest(query=question, mode="deep_research"))
    protocol = await propose_protocol(prepared.query, mode="deep_research", review_framework=review_type)
    return {"question": prepared.query, "protocol": protocol.model_dump()}


@mcp.tool()
async def run_guided_review(question: str, protocol: Optional[Dict[str, Any]] = None,
                            review_type: str = "systematic_prisma") -> Dict[str, Any]:
    """Run a guided review's search and selection with a confirmed protocol (from propose_review_protocol, possibly
    edited): every eligible study up to the limit, PRISMA counts, exclusions by reason, search strings and a corpus id.
    Takes one to two minutes; if it returns status 'running', call get_result with the job id."""
    refused = _charge("mcp_search")
    if refused:
        return {"status": "limit", "message": refused}
    proto = ReviewProtocol(**protocol) if protocol else None
    return await _run_job("review", _build(question, "deep_research", review_type, proto, None, None))


@mcp.tool()
async def evidence_gap_map(rows: List[str], columns: List[str], population: str = "", topic: str = "",
                           year_from: Optional[int] = None, year_to: Optional[int] = None) -> Dict[str, Any]:
    """Count the research for each row (intervention or exposure) and column (outcome), within an optional
    population, in PubMed by study design and in OpenAlex, with the exact queries and the date. Flags cells with no
    records, few records, no randomised trials, or trials but no systematic review. At most 5 x 5 on the demo."""
    from services import gap_map
    refused = _charge("mcp_gap_map")
    if refused:
        return {"status": "limit", "message": refused}
    max_axis = gap_map.DEMO_MAX_AXIS if demo_mode.demo_enabled() else gap_map.MAX_AXIS
    req = gap_map.GapMapRequest(
        topic=topic, population=gap_map.MapTerm(name=population) if population.strip() else None,
        rows=[gap_map.MapTerm(name=r) for r in rows if r.strip()], cols=[gap_map.MapTerm(name=c) for c in columns if c.strip()],
        year_from=year_from, year_to=year_to, config=_config())

    async def work() -> Dict[str, Any]:
        result = await gap_map.build_gap_map(req, max_axis)
        return {"gap_map": result.model_dump()}

    return await _run_job("gap_map", work())


@mcp.tool()
async def get_result(job_id: str) -> Dict[str, Any]:
    """The result of a search or gap map that was still running (status 'running' with a job id)."""
    out = _job_output(job_id)
    if out.get("status") == "running":
        await asyncio.sleep(min(20.0, WAIT_S))
        out = _job_output(job_id)
    return out


@mcp.tool()
async def get_corpus(corpus_id: str) -> Dict[str, Any]:
    """Audit a stored corpus: its question, selection protocol version, content hash, plan, counts and every
    selected study's id (corpora are kept for 24 hours on the demo)."""
    corpus = corpus_store.load(corpus_id) if corpus_store.valid_id(corpus_id) else None
    if corpus is None:
        return {"status": "unknown", "message": "No such corpus (the demo keeps corpora for 24 hours)."}
    return {"corpus_id": corpus.corpus_id, "question": corpus.query, "selection_protocol": corpus.protocol_version,
            "content_hash": corpus.content_hash, "created_at": corpus.created_at, "records": len(corpus.records),
            "included_ids": corpus.included_ids, "source_stats": corpus.source_stats,
            "replay": "python -m services.replay on a local install reproduces the selection from these records"}
