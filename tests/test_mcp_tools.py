"""Tests for the agent's MCP connection (agents/mcp_tools.py, task M2-A4b).

The first tests use a fake connection. The last ones start Ala's real MCP server (they need
`pip install "mcp<2"` and the UD train file, and take about half a minute); they check that the
agent gives exactly the same lexicon with --tools mcp as with --tools direct.

    python -m unittest tests.test_mcp_tools -v
"""

import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

from agents import induce_lexicon as il
from agents import mcp_tools as mt
from agents.lexicon import form_key
from evaluation import run_baseline as rb

HAS_MCP = importlib.util.find_spec("mcp") is not None
HAS_TRAIN = mt.TRAIN.exists()


class FakeConnection:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def call(self, name, **args):
        self.calls.append((name, args))
        return self.answers[name]


class Adapters(unittest.TestCase):
    def test_corpus_matches_have_the_usual_fields(self):
        conn = FakeConnection({"corpus_search": [{"sent_id": "1", "token_id": "2", "form": "рече",
                                                  "normalized_form": "рече", "sentence_text": "и рече имъ", "translation": None}]})
        hits = mt.McpCorpus(conn).search("рече", match_mode="exact", limit=1)
        self.assertEqual(hits[0].sentence_text, "и рече имъ")
        self.assertEqual(conn.calls, [("corpus_search", {"query": "рече", "match_mode": "exact", "use_normalized": True, "limit": 1})])

    def test_none_arguments_are_left_to_the_tool(self):
        conn = FakeConnection({"add_or_update_lexicon": {"lemma_id": "L00001", "action": "insert"}, "search_lexicon": []})
        tools = mt.McpArtefactTools(conn)
        self.assertEqual(tools.add_or_update_lexicon(lemma="рещи", lemma_id=None, upos="VERB")["lemma_id"], "L00001")
        self.assertEqual(conn.calls[0], ("add_or_update_lexicon", {"lemma": "рещи", "upos": "VERB"}))
        self.assertEqual(tools.store.search_lexicon(), [])
        self.assertEqual(conn.calls[1], ("search_lexicon", {}))


def fake_transport(payload):
    """Fake Qwen: groups the listed forms that share the seed form's first 4 letters."""
    prompt = payload["messages"][-1]["content"]
    seed = re.search(r"Seed form: «(.+?)»", prompt).group(1)
    listed = re.findall(r"^\d+\. (.+?): \d+$", prompt.split("Example sentences:")[0], re.M)
    key = form_key(seed)
    chosen = [f for f in listed if form_key(f)[:4] == key[:4]][:5] or [seed]
    keys = [form_key(f) for f in chosen]
    stem = keys[0]
    for k in keys:
        while not k.startswith(stem):
            stem = stem[:-1]
    content = json.dumps({"lemma": key, "upos": "NOUN", "lemma_feats": "_", "forms": [{"form": f, "feats": "_"} for f in chosen],
                          "endings": [k[len(stem):] for k in keys], "confidence": 0.8, "note": "fake"}, ensure_ascii=False)
    return {"choices": [{"message": {"content": content}}], "usage": {}}


@unittest.skipUnless(HAS_MCP and HAS_TRAIN, 'needs  pip install "mcp<2"  and data/raw/ud/cu_proiel-ud-train.conllu')
class RealServer(unittest.TestCase):
    def test_tools_answer_over_mcp(self):
        with tempfile.TemporaryDirectory() as tmp, mt.McpConnection(Path(tmp) / "lex.db", Path(tmp) / "logs") as conn:
            self.assertIn("corpus_search", conn.tool_names)
            hits = mt.McpCorpus(conn).search("рече", match_mode="exact", limit=1)
            self.assertTrue(hits[0].sentence_text)
            tools = mt.McpArtefactTools(conn)
            saved = tools.add_or_update_lexicon(lemma="рещи", upos="VERB", confidence=0.9,
                                                form_analyses=[{"form": "рече", "key": "рече", "source": "agent"}])
            entry = tools.search_lexicon(lemma_query="рещи")[0]
            self.assertEqual((entry["lemma_id"], entry["form_analyses"][0]["source"]), (saved["lemma_id"], "agent"))
            with self.assertRaises(mt.McpError):
                conn.call("corpus_search")   # the required query is missing

    def test_server_messages_go_to_its_log_and_a_failed_start_says_why(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mt.McpConnection(Path(tmp) / "lex.db", Path(tmp) / "logs") as conn:
                conn.call("search_lexicon")
            self.assertIn("Processing request", (Path(tmp) / "logs" / "server_stderr.log").read_text(encoding="utf-8"))
            with self.assertRaises(mt.McpError) as ctx:   # the server cannot create its database there
                mt.McpConnection(Path("/proc/no/such/place/lex.db"), Path(tmp) / "logs2", startup_timeout=120).close()
            self.assertIn("did not start", str(ctx.exception))
            with self.assertRaises(mt.McpError):
                mt.McpConnection(Path(tmp) / "lex3.db", Path(tmp) / "logs3", ud_path=Path(tmp) / "missing.conllu")

    def test_same_lexicon_with_mcp_and_direct_tools(self):
        old = rb.RESULTS_DIR, rb.LOGS_DIR
        lexicons = []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rb.RESULTS_DIR, rb.LOGS_DIR = Path(tmp) / "results", Path(tmp) / "logs"
                for mode in ("direct", "mcp"):
                    self.assertEqual(il.main(["--forms", "60", "--max-groups", "3", "--shots", "0", "--tools", mode,
                                              "--seed", "data/seed/grammar_sketch_v1.txt"], transport=fake_transport), 0)
                    run = sorted(rb.RESULTS_DIR.iterdir())[-1]
                    entries = [json.loads(line) for line in (run / "lexicon.jsonl").read_text(encoding="utf-8").splitlines()]
                    lexicons.append([{k: v for k, v in e.items() if k != "updated_at"} for e in entries])
                    self.assertEqual(json.loads((run / "config.json").read_text(encoding="utf-8"))["tools"], mode)
        finally:
            rb.RESULTS_DIR, rb.LOGS_DIR = old
        self.assertTrue(lexicons[0])
        self.assertEqual(lexicons[0], lexicons[1])


if __name__ == "__main__":
    unittest.main()
