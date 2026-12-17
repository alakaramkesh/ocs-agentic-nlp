"""Tests for agent v2, the lemma check (agents/check_lexicon.py). A tiny corpus and a fake model.

    python -m unittest tests.test_check_lexicon -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from agents import check_lexicon as cl
from agents import induce_lexicon as il
from evaluation import run_baseline as rb
from tools.artefact_store import ArtefactStore
from tools.artefact_tools import ArtefactTools
from tools.corpus_search import CorpusSearch
from tools.model_client import UnifiedModelClient
from tools.ud_loader import AgentSentence, AgentToken

TEXT = ["и рече имъ иди и сътвори", "не могѫ сътворити того", "иде на лѣто и пакꙑ иде", "ити на лѣто"]


def corpus():
    return [AgentSentence(sent_id=str(100 + i), text=t, normalized_text=t,
                          tokens=[AgentToken(id=str(j), form=w, normalized_form=w) for j, w in enumerate(t.split(), 1)])
            for i, t in enumerate(TEXT)]


def checker(replies, tmp):
    calls = []

    def transport(payload):
        calls.append(payload["messages"][-1]["content"])
        return {"choices": [{"message": {"content": replies[len(calls) - 1]}}], "usage": {}}

    sents = corpus()
    tools = ArtefactTools(ArtefactStore(Path(tmp) / "lex.db"))
    client = UnifiedModelClient(model="fake", provider="local", transport=transport)
    return cl.Checker(il.FormIndex(sents), CorpusSearch(sents), tools, client, examples=[]), tools, calls


def entry(tools, lemma, upos, forms, source="agent"):
    analyses = [{"form": f, "key": f, "upos": upos, "feats": "_", "source": source} for f in forms]
    saved = tools.add_or_update_lexicon(lemma=lemma, upos=upos, feats="_", attested_forms=forms,
                                        form_analyses=analyses, confidence=0.8, evidence_ids=["ud:100"])
    return tools.get_lexicon(saved["lemma_id"])


def reply(lemma, upos):
    return json.dumps({"lemma": lemma, "upos": upos, "confidence": 0.9, "note": "test"}, ensure_ascii=False)


class Checks(unittest.TestCase):
    def setUp(self):
        self.index = il.FormIndex(corpus())

    def test_the_two_checks(self):
        self.assertEqual(cl.failed_checks(self.index, "лѣто", "NOUN"), [])
        self.assertEqual(cl.failed_checks(self.index, "летъ", "NOUN"), ["attested"])
        self.assertEqual(cl.failed_checks(self.index, "сътвори", "VERB"), ["infinitive"])
        self.assertEqual(cl.failed_checks(self.index, "идти", "VERB"), ["attested"])

    def test_candidates_put_infinitives_first_for_verbs(self):
        self.assertEqual(cl.candidates(self.index, "сътвори", "VERB", ["сътвори", "сътворити"])[0], "сътворити")
        self.assertEqual(cl.candidates(self.index, "идти", "VERB", ["иде", "иди"])[0], "ити")
        self.assertIn("лѣто", cl.candidates(self.index, "летъ", "NOUN", ["лѣто"]))

    def test_answers(self):
        self.assertEqual(cl.parse_answer(reply("ити", "verb"))["upos"], "VERB")
        with self.assertRaises(ValueError):
            cl.parse_answer('{"lemma": "", "upos": "VERB"}')


class Repair(unittest.TestCase):
    def test_a_passing_entry_is_not_sent_to_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, tools, calls = checker([], tmp)
            record = c.process(entry(tools, "лѣто", "NOUN", ["лѣто"]))
        self.assertEqual((record["decision"], calls), ("passed", []))

    def test_a_revision_that_passes_is_saved_with_the_same_forms(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, tools, calls = checker([reply("сътворити", "VERB")], tmp)
            e = entry(tools, "сътвори", "VERB", ["сътвори"])
            record = c.process(e)
            saved = tools.get_lexicon(e["lemma_id"])
        self.assertEqual(record["decision"], "revised")
        self.assertIn("not an infinitive", calls[0])
        self.assertIn("- сътворити: 1", calls[0])
        self.assertEqual((saved["lemma"], [a["key"] for a in saved["form_analyses"]]), ("сътворити", ["сътвори"]))
        self.assertIn(cl.CHECK_TAG, saved["evidence_ids"])

    def test_a_revision_that_still_fails_is_not_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, tools, _ = checker([reply("сътворь", "VERB")], tmp)
            e = entry(tools, "сътвори", "VERB", ["сътвори"])
            record = c.process(e)
            self.assertEqual(tools.get_lexicon(e["lemma_id"])["lemma"], "сътвори")
        self.assertEqual(record["decision"], "revision fails the checks too (kept)")

    def test_lucys_words_are_not_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, tools, _ = checker([], tmp)
            entry(tools, "и", "PRON", ["его"], source="seed")
            entry(tools, "летъ", "NOUN", ["лѣта"])
            self.assertEqual([e["lemma"] for e in cl.agent_entries(tools.search_lexicon())], ["летъ"])


@unittest.skipUnless((rb.UD_DIR / "cu_proiel-ud-train.conllu").exists(), "needs the UD train file")
class WholeRun(unittest.TestCase):
    def test_new_run_leaves_the_source_unchanged(self):
        old = rb.RESULTS_DIR, rb.LOGS_DIR
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rb.RESULTS_DIR, rb.LOGS_DIR = Path(tmp) / "results", Path(tmp) / "logs"
                src = rb.RESULTS_DIR / "run-source"
                src.mkdir(parents=True)
                tools = ArtefactTools(ArtefactStore(src / "lexicon.db"))
                entry(tools, "сътвори", "VERB", ["сътвори"])
                entry(tools, "рещи", "VERB", ["рече"])
                il.export_lexicon(tools, src / "lexicon.jsonl")
                tools.store.close()
                before = (src / "lexicon.jsonl").read_text(encoding="utf-8")
                self.assertEqual(cl.main(["run-source", "--tools", "direct", "--shots", "0"],
                                         transport=lambda p: {"choices": [{"message": {"content": reply("сътворити", "VERB")}}],
                                                              "usage": {}}), 0)
                run = next(d for d in rb.RESULTS_DIR.iterdir() if d.name != "run-source")
                lemmas = sorted(json.loads(line)["lemma"] for line in (run / "lexicon.jsonl").read_text(encoding="utf-8").splitlines())
                steps = [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(lemmas, ["рещи", "сътворити"])
                self.assertEqual(sorted(s["decision"] for s in steps), ["passed", "revised"])
                self.assertEqual((src / "lexicon.jsonl").read_text(encoding="utf-8"), before)
        finally:
            rb.RESULTS_DIR, rb.LOGS_DIR = old


if __name__ == "__main__":
    unittest.main()
