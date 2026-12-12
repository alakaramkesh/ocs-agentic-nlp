"""Tests for evaluation/run_baseline.py, with a fake model (no Ollama needed).
Run from the repository folder:
    python -m unittest tests.test_run_baseline -v
"""

import json
import unittest
from pathlib import Path

from evaluation import run_baseline as rb
from evaluation import score as sc
from tools.model_client import UnifiedModelClient

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "data" / "raw" / "ud" / "cu_proiel-ud-train.conllu"


def answer(n, lemma="x"):
    return json.dumps({"words": [{"id": i, "form": "w", "lemma": lemma, "upos": "NOUN", "feats": "_"}
                                 for i in range(1, n + 1)]})


def fake_client(replies):
    """A UnifiedModelClient whose 'model' gives the replies in order (str, or an exception)."""
    calls = []

    def transport(payload):
        calls.append(payload)
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        return {"choices": [{"message": {"content": reply}}], "usage": {}}

    return UnifiedModelClient(model="fake", provider="local", transport=transport), calls


class ParseAnswer(unittest.TestCase):
    def test_object_list_think_and_extra_text(self):
        for text in [answer(2), json.loads(answer(2)) and json.dumps(json.loads(answer(2))["words"]),
                     "<think>hmm</think>" + answer(2), "Here you go:\n" + answer(2) + "\nDone."]:
            words = rb.parse_answer(text, 2)
            self.assertEqual(words, [{"lemma": "x", "upos": "NOUN", "feats": "_"}] * 2)

    def test_problems_are_named(self):
        with self.assertRaisesRegex(ValueError, "expected 3 entries, got 2"):
            rb.parse_answer(answer(2), 3)
        with self.assertRaisesRegex(ValueError, "no JSON"):
            rb.parse_answer("I cannot help with that.", 1)
        with self.assertRaisesRegex(ValueError, "entry 1 has no lemma"):
            rb.parse_answer('{"words": [{"upos": "NOUN"}]}', 1)

    def test_missing_feats_means_none(self):
        self.assertEqual(rb.parse_answer('[{"lemma": "a", "upos": "ADV", "feats": null}]', 1)[0]["feats"], "_")


class Prompt(unittest.TestCase):
    def test_words_are_numbered_and_counted(self):
        p = rb.build_prompt(["не", "въ", "лъжѫ"])
        self.assertIn("Sentence (3 words):\n1. не\n2. въ\n3. лъжѫ", p)
        self.assertNotIn("Example", p)
        self.assertTrue(p.endswith("Answer:"))

    def test_examples_show_the_gold_answer(self):
        ex = {"words": [{"form": "рабъ", "lemma": "рабъ", "upos": "NOUN",
                         "feats": {"Number": "Sing", "Case": "Nom"}}]}
        p = rb.build_prompt(["не"], [ex])
        self.assertIn('"feats": "Case=Nom|Number=Sing"', p)
        self.assertLess(p.index("Example 1"), p.index("Sentence (1 words)"))

    def test_retry_explains_the_problem(self):
        p = rb.build_prompt(["а", "б"], feedback=("{bad}", "expected 2 entries, got 1"))
        self.assertIn("could not be used (expected 2 entries, got 1)", p)
        self.assertIn("exactly 2 entries", p)

    def test_schema_fixes_the_number_of_entries(self):
        s = rb.answer_schema(4)["properties"]["words"]
        self.assertEqual((s["minItems"], s["maxItems"]), (4, 4))
        self.assertIn("VERB", s["items"]["properties"]["upos"]["enum"])


class Annotate(unittest.TestCase):
    def test_good_answer_first_time(self):
        client, calls = fake_client([answer(2)])
        words, attempts = rb.annotate(client, ["а", "б"], [], False, 0.0, {})
        self.assertEqual(len(words), 2)
        self.assertEqual(len(calls), 1)
        self.assertIn("Sentence (2 words)", attempts[0]["prompt"])  # the exact prompt is saved
        self.assertEqual(calls[0]["temperature"], 0.0)
        self.assertEqual(calls[0]["format"]["properties"]["words"]["maxItems"], 2)

    def test_one_retry_then_success(self):
        client, calls = fake_client([answer(1), answer(2)])
        words, attempts = rb.annotate(client, ["а", "б"], [], False, 0.0, {})
        self.assertIsNotNone(words)
        self.assertEqual([a["attempt"] for a in attempts], [1, 2])
        self.assertIn("previous answer could not be used", calls[1]["messages"][-1]["content"])

    def test_two_bad_answers_fail_the_sentence(self):
        client, _ = fake_client(["nonsense", "still nonsense"])
        words, attempts = rb.annotate(client, ["а"], [], False, 0.0, {})
        self.assertIsNone(words)
        self.assertEqual(len(attempts), 2)

    def test_timeout_counts_as_a_failed_attempt(self):
        client, _ = fake_client([TimeoutError("timed out"), answer(1)])
        words, attempts = rb.annotate(client, ["а"], [], False, 0.0, {})
        self.assertIsNotNone(words)
        self.assertIn("timed out", attempts[0]["error"])

    def test_ollama_closed_stops_the_run(self):
        client, _ = fake_client([rb.ModelUnavailable("is the Ollama app open?")])
        with self.assertRaises(rb.ModelUnavailable):
            rb.annotate(client, ["а"], [], False, 0.0, {})


class Choices(unittest.TestCase):
    def test_spread_covers_the_whole_sample(self):
        ids = [str(i) for i in range(300)]
        picked = rb.spread(ids, 20)
        self.assertEqual(len(set(picked)), 20)
        self.assertEqual(picked[0], "0")
        self.assertGreater(int(picked[-1]), 280)
        self.assertEqual(rb.spread(ids, 0), ids)

    def test_token_budget_grows_with_thinking(self):
        self.assertGreater(rb.token_budget(10, True), rb.token_budget(10, False) + 5000)

    def test_test_split_needs_confirmation(self):
        self.assertEqual(rb.main(["--split", "test"]), 2)

    @unittest.skipUnless(TRAIN.exists(), "UD files missing: run python data/download_ud.py")
    def test_fewshot_examples_are_fixed_and_from_train(self):
        train = sc.load_gold(TRAIN)
        first, again = rb.pick_examples(train, 5), rb.pick_examples(train, 5)
        self.assertEqual(first, again)
        self.assertEqual(len(first), 5)
        self.assertTrue(all(5 <= len(train[s]["words"]) <= 10 for s in first))
        manuscripts = {train[s]["source"].split(",")[0] for s in first}
        self.assertGreaterEqual(len(manuscripts), 3)
        self.assertEqual(rb.pick_examples(train, 0), [])



DEV = REPO / "data" / "raw" / "ud" / "cu_proiel-ud-dev.conllu"


@unittest.skipUnless(DEV.exists(), "UD files missing: run python data/download_ud.py")
class ReconstructPrompts(unittest.TestCase):
    def test_old_run_prompts_are_rebuilt_exactly(self):
        import tempfile
        from evaluation import reconstruct_prompts as rp
        sid = "238191"  # a 2-word dev sentence
        forms = [w["form"] for w in sc.load_gold(DEV)[sid]["words"]]
        first = rb.build_prompt(forms)
        retry = rb.build_prompt(forms, feedback=("bad answer", "expected 2 entries, got 1"))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run-old"
            run.mkdir()
            (run / "config.json").write_text(json.dumps(
                {"prompt_version": rb.PROMPT_VERSION, "split": "dev", "fewshot_ids": []}))
            attempts = [{"attempt": 1, "output": "bad answer", "error": "expected 2 entries, got 1"},
                        {"attempt": 2, "output": answer(2)}]
            (run / "raw.jsonl").write_text(json.dumps({"sent_id": sid, "attempts": attempts}) + "\n")
            self.assertTrue(rp.needs_reconstruction(run))
            rp.reconstruct(run)
            rebuilt = [json.loads(l) for l in (run / "prompts_reconstructed.jsonl").read_text().splitlines()]
            self.assertEqual([r["prompt"] for r in rebuilt], [first, retry])
            self.assertTrue(all(r["reconstructed"] for r in rebuilt))
            self.assertFalse(rp.needs_reconstruction(run))  # never written twice


if __name__ == "__main__":
    unittest.main()
