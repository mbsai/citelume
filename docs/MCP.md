# CiteLume for chat apps (MCP)

CiteLume serves the Model Context Protocol at **`/mcp`** (Streamable HTTP, JSON responses), from the same server as
the page. On the public demo: `https://citelume-976737283006.us-central1.run.app/mcp`. Code: `backend/mcp_server.py`.

The tools run CiteLume's search, selection and counts **without a model of their own**: the chat's model reads the
returned studies and writes the answer. What the chat receives is what the evaluation measured: rule-based search
and selection, with search strings, counts and a stored corpus that can be audited.

## Tools

| Tool | What it returns |
|---|---|
| `search_literature(question, year_from?, year_to?)` | Quick answer: the 20 selected studies with abstracts, the search strings, counts and a corpus id. Not a review search. |
| `propose_review_protocol(question, review_type?)` | A protocol read from the question (concepts and synonyms, populations, aspects, eligibility) for the user to confirm. |
| `run_guided_review(question, protocol?, review_type?)` | Every eligible study up to the limit, with counts, exclusions by reason, search strings and a corpus id. One to two minutes. |
| `evidence_gap_map(rows, columns, population?, ...)` | Database counts per cell by study design (PubMed) and in OpenAlex, with queries, date and gap flags. |
| `get_result(job_id)` | The result of a search still running when its tool returned (`status: running`). |
| `get_corpus(corpus_id)` | A stored corpus's question, protocol version, content hash, counts and included ids. |

No model screens the records in these tools; the guided review's eligibility rules apply, and the chat should read
each abstract before relying on it.

## Limits on the demo

Chat apps call from their own servers, so the demo counts their use together, per UTC day: 100 searches
(`DEMO_MCP_SEARCHES_PER_DAY`) and 10 gap maps (`DEMO_MCP_GAP_MAPS_PER_DAY`), at most 4 jobs at once. There is no
sign-in yet; per-user limits need OAuth (planned). A local install has no limits.

The endpoint answers only the hosts it is configured for (DNS rebinding protection): localhost and
`CITELUME_PUBLIC_HOSTS` (semicolon-separated), which `deploy/cloudrun.sh` fills with the service's Cloud Run
addresses and any custom domain you give it.

## Connecting

- **ChatGPT**: create a plugin with Plugin Creator (`@plugin-creator`) and add this server as its app (a custom MCP
  server, no authentication), with the skill text below. Availability of custom MCP servers depends on the plan and
  workspace settings. Public listing needs OpenAI's plugin submission.
- **Claude**: add a custom connector with the URL above (Settings > Connectors).
- **Other MCP clients** (Cursor, Gemini CLI, ...): add a remote server with the URL above.
- **Local**: run CiteLume (`uvicorn main:app --app-dir backend --port 8000`) and use `http://localhost:8000/mcp`.

## Skill text (for a ChatGPT plugin, or a Claude project)

> Use CiteLume to find studies; answer only from the studies it returns and cite them by number, e.g. [3]. Show
> the search strings and counts when asked how studies were found. A quick answer (`search_literature`) is not a
> review search: for a review, call `propose_review_protocol`, show the protocol, let the user confirm or edit it,
> then call `run_guided_review`. If no returned study addresses the exact question (for example a named species),
> say so once, then report the nearest evidence (the genus, related organisms or agents) as indirect. If a tool
> returns `status: running`, call `get_result` with its job id. Give the corpus id so the selection can be audited.
