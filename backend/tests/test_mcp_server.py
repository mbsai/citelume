"""The MCP endpoint for chat apps (mcp_server.py): served at /mcp, lists its tools, refuses unknown hosts, and
counts chat-app use against a shared daily allowance on the demo. No network."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mcp_server
from services import demo_mode

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def rpc(client, method, params=None, host="localhost:8000"):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return client.post("/mcp", headers={**HEADERS, "Host": host}, content=json.dumps(body))


class TestEndpoint(unittest.TestCase):
    def test_tools_listed_and_unknown_hosts_refused(self):
        from fastapi.testclient import TestClient
        import main
        with TestClient(main.app) as client:
            init = rpc(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                              "clientInfo": {"name": "test", "version": "1"}})
            self.assertEqual(init.status_code, 200, init.text)
            self.assertEqual(init.json()["result"]["serverInfo"]["name"], "CiteLume")
            tools = rpc(client, "tools/list")
            names = {t["name"] for t in tools.json()["result"]["tools"]}
            self.assertEqual(names, {"search_literature", "propose_review_protocol", "run_guided_review",
                                     "evidence_gap_map", "get_result", "get_corpus"})
            self.assertGreaterEqual(rpc(client, "tools/list", host="evil.example.com").status_code, 400)

    def test_public_hosts_from_the_environment(self):
        with mock.patch.dict(os.environ, {"CITELUME_PUBLIC_HOSTS": "a.run.app;b.example.org"}):
            hosts = mcp_server.allowed_hosts()
        self.assertIn("a.run.app", hosts)
        self.assertIn("b.example.org:*", hosts)


class TestAllowance(unittest.TestCase):
    def setUp(self):
        demo_mode.USAGE.reset()

    def tearDown(self):
        demo_mode.USAGE.reset()

    def test_shared_daily_allowance_on_the_demo(self):
        with mock.patch.dict(os.environ, {"CITELUME_DEMO": "1", "DEMO_MCP_SEARCHES_PER_DAY": "1"}):
            self.assertIsNone(mcp_server._charge("mcp_search"))
            refused = mcp_server._charge("mcp_search")
        self.assertIn("chat apps today", refused)
        self.assertIsNone(mcp_server._charge("mcp_search"))  # not the demo: no limit

    def test_no_model_key_is_used(self):
        with mock.patch.dict(os.environ, {"CITELUME_DEMO": "1", "DEMO_OPENROUTER_API_KEY": "sk-test"}):
            self.assertEqual(mcp_server._config().llm_api_key, "")


if __name__ == "__main__":
    unittest.main()
