"""Selection protocol 2.9 (post-freeze): source fixes from the independent review of the literature clients."""
import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import httpx

from models import PaperRecord, is_rxiv_preprint_doi
from services import fulltext, source_health
from services.arxiv_client import _date_clause, _with_dates
from services.corpus import _is_preprint_record
from services.source_health import begin_source_health, report_source_failure, source_failure_warnings


class TestPreprintDois(unittest.TestCase):
    def test_both_prefixes_are_preprints(self):
        for doi in ("10.1101/2020.04.01.20050112", "10.1101/123456", "10.64898/2026.12.13.773487",
                    "10.64898/2026.12.11.773391v2"):
            self.assertTrue(is_rxiv_preprint_doi(doi), doi)

    def test_cshl_journals_and_others_are_not(self):
        for doi in ("10.1101/gr.123.111", "10.1101/gad.1234567", "10.1016/j.cell.2020.01.001", "", None):
            self.assertFalse(is_rxiv_preprint_doi(doi), doi)

    def test_dedupe_sees_new_prefix_as_preprint(self):
        p = PaperRecord(id="x", title="t", source="Semantic Scholar", doi="10.64898/2026.12.13.773487")
        self.assertTrue(_is_preprint_record(p))
        g = PaperRecord(id="y", title="t", source="PubMed", doi="10.1101/gr.123.111")
        self.assertFalse(_is_preprint_record(g))


class TestFullTextMissCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [mock.patch.object(fulltext, "CACHE_DIR", Path(self.tmp.name)),
                        mock.patch.dict(os.environ, {"UNPAYWALL_EMAIL": ""}),
                        mock.patch.object(source_health, "BACKOFF_S", (0.0, 0.0))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _run(self, status=None, exc=None):
        calls = []

        def handler(request):
            calls.append(str(request.url))
            if exc:
                raise exc("boom", request=request)
            return httpx.Response(status, headers={"retry-after": "0"})

        async def go():
            paper = PaperRecord(id="pmid:1", title="t", pmid="1")
            transport = source_health.RetryingTransport(httpx.MockTransport(handler), max_retries=1)
            async with httpx.AsyncClient(transport=transport, event_hooks={"response": [fulltext._note_transient]}) as c:
                await asyncio.create_task(fulltext._fetch_one(c, asyncio.Semaphore(1), paper))
            return paper
        asyncio.run(go())
        return calls, list(Path(self.tmp.name).glob("*.json"))

    def test_definite_miss_is_cached_with_time(self):
        _, files = self._run(status=404)
        self.assertEqual(len(files), 1)
        payload = json.loads(files[0].read_text())
        self.assertEqual(payload["source"], "")
        self.assertIn("cached_at", payload)

    def test_rate_limit_is_retried_and_not_cached(self):
        calls, files = self._run(status=429)
        self.assertEqual(len(calls), 2)  # one retry
        self.assertEqual(files, [])

    def test_server_error_and_timeout_are_not_cached(self):
        self.assertEqual(self._run(status=503)[1], [])
        self.assertEqual(self._run(exc=httpx.ReadTimeout)[1], [])

    def test_old_or_expired_miss_is_tried_again(self):
        key = fulltext._cache_key(PaperRecord(id="pmid:1", title="t", pmid="1"))
        fulltext._cache_write(key, {"source": "", "sections": {}})  # written before expiry existed
        calls, _ = self._run(status=404)
        self.assertTrue(calls)
        fulltext._cache_write(key, {"source": "", "sections": {}, "cached_at": time.time()})
        calls, _ = self._run(status=404)
        self.assertEqual(calls, [])  # a fresh miss is trusted


class TestSourceFixes(unittest.TestCase):
    def test_openalex_rate_limit_shows_key_hint(self):
        begin_source_health()
        req = httpx.Request("GET", "https://api.openalex.org/works")
        report_source_failure("OpenAlex", httpx.HTTPStatusError("429", request=req,
                                                                response=httpx.Response(429, request=req)))
        self.assertIn("free API key", source_failure_warnings()[0])

    def test_openalex_client_retries(self):
        import inspect
        from services import openalex_client
        self.assertIn("retrying_transport()", inspect.getsource(openalex_client.search_openalex))

    def test_arxiv_year_limit_is_in_the_query(self):
        self.assertEqual(_date_clause(None, None), "")
        q = _with_dates("all:a OR all:b", _date_clause(2020, 2022))
        self.assertEqual(q, "(all:a OR all:b) AND submittedDate:[202001010000 TO 202212312359]")

    def test_arxiv_full_text_uses_export_mirror(self):
        seen = []

        def handler(request):
            seen.append(request.url.host)
            return httpx.Response(404)

        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
                await fulltext._arxiv(c, PaperRecord(id="arxiv:2310.06825", title="t", arxiv_id="2310.06825"))
        asyncio.run(go())
        self.assertTrue(seen)
        self.assertEqual(set(seen), {"export.arxiv.org"})


if __name__ == "__main__":
    unittest.main()
