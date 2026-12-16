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



def batch_answer(items, drop=()):
    return json.dumps({"sentences": [
        {"sent_id": sid, "words": [{"id": i, "form": f, "lemma": f, "upos": "NOUN", "feats": "_"}
                                   for i, f in enumerate(forms, 1)]}
        for sid, forms in items if sid not in drop]})


ITEMS = [("1", ["а", "б"]), ("2", ["в"]), ("3", ["г", "д", "е"])]


class Batches(unittest.TestCase):
    def test_batch_prompt_keeps_v1_instructions(self):
        p = rb.build_batch_prompt(ITEMS)
        self.assertIn("Annotate every word of each Old Church Slavonic sentence below.", p)
        self.assertIn('"lemma": its dictionary form', p)        # same word-level instructions as v1
        self.assertIn('{"sentences": [{"sent_id": "...", "words"', p)
        self.assertIn("Sentence 3 (3 words):\n1. г\n2. д\n3. е", p)
        self.assertTrue(p.endswith("Answer:"))

    def test_v1_prompt_is_unchanged(self):
        self.assertTrue(rb.build_prompt(["а"]).startswith("Annotate every word of the Old Church Slavonic sentence below."))

    def test_parse_batch_answer_checks_each_sentence(self):
        text = json.dumps({"sentences": [
            {"sent_id": "1", "words": json.loads(answer(2))["words"]},
            {"sent_id": 3, "words": json.loads(answer(2))["words"]}]})   # sentence 3 has 3 words
        ok, problems = rb.parse_batch_answer(text, ITEMS)
        self.assertEqual(list(ok), ["1"])
        self.assertEqual(problems, {"2": "missing from the answer", "3": "expected 3 entries, got 2"})
        ok, problems = rb.parse_batch_answer("no json here", ITEMS)
        self.assertEqual((ok, set(problems)), ({}, {"1", "2", "3"}))

    def test_only_unusable_sentences_are_retried(self):
        client, calls = fake_client([batch_answer(ITEMS, drop=("2",)), batch_answer([ITEMS[1]])])
        results, requests = rb.annotate_batch(client, ITEMS, [], None, {})
        self.assertTrue(all(results[sid] for sid, _ in ITEMS))
        self.assertEqual([r["sent_ids"] for r in requests], [["1", "2", "3"], ["2"]])
        self.assertIn("could not be used (2: missing from the answer)", calls[1]["messages"][-1]["content"])

    def test_a_sentence_failing_twice_counts_as_failed(self):
        client, _ = fake_client([batch_answer(ITEMS, drop=("3",)), batch_answer([])])
        results, _ = rb.annotate_batch(client, ITEMS, [], None, {})
        self.assertIsNone(results["3"])
        self.assertIsNotNone(results["1"])

    def test_an_error_retries_the_whole_batch(self):
        client, _ = fake_client([TimeoutError("timed out"), batch_answer(ITEMS)])
        results, requests = rb.annotate_batch(client, ITEMS, [], None, {})
        self.assertTrue(all(results.values()))
        self.assertIn("timed out", requests[0]["error"])


class NoAnswerIsNotWrong(unittest.TestCase):
    """A server that never answers is not the model answering badly (protocol, section 5)."""

    def test_timeouts_twice_means_unanswered(self):
        timeouts = [{"attempt": 1, "error": "TimeoutError"}, {"attempt": 2, "error": "TimeoutError"}]
        self.assertEqual(rb.unanswered(["1"], {"1": timeouts}), ["1"])

    def test_a_bad_answer_is_not_unanswered(self):
        bad = [{"attempt": 1, "output": "nonsense", "error": "no JSON found in the answer"}]
        self.assertEqual(rb.unanswered(["1"], {"1": bad}), [])

    def test_a_late_answer_counts(self):
        late = [{"attempt": 1, "error": "TimeoutError"}, {"attempt": 2, "output": "{}", "problems": {}}]
        self.assertEqual(rb.unanswered(["1"], {"1": late}), [])

    def test_batch_run_stops_and_saves_nothing_for_unanswered_sentences(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(rb, "RESULTS_DIR", Path(tmp) / "results"), \
                mock.patch.object(rb, "LOGS_DIR", Path(tmp) / "logs"), \
                mock.patch.dict("os.environ", {"FAKE_KEY_FOR_TESTS": "x"}), \
                mock.patch.object(rb, "openai_transport", lambda *a, **k: (lambda payload: (_ for _ in ()).throw(TimeoutError("timed out")))):
            if not (rb.UD_DIR / "cu_proiel-ud-dev.conllu").exists():
                self.skipTest("UD files missing")
            code = rb.main(["--backend", "gemini", "--api-key-env", "FAKE_KEY_FOR_TESTS", "--limit", "3", "--rpm", "0"])
            self.assertEqual(code, 1)
            run = next((Path(tmp) / "results").iterdir())
            self.assertFalse((run / "predictions.jsonl").exists())     # nothing counted as wrong
            self.assertEqual(len((run / "requests.jsonl").read_text().splitlines()), 2)   # but the tries are logged


class GeminiTransport(unittest.TestCase):
    """The API calls are faked: nothing is sent anywhere."""

    def setUp(self):
        self.sent, self.slept, self.replies = [], [], []
        self._post, self._sleep = rb._post_json, rb._sleep
        rb._sleep = self.slept.append

        def fake_post(url, body, headers, timeout):
            self.sent.append((url, body, headers))
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        rb._post_json = fake_post

    def tearDown(self):
        rb._post_json, rb._sleep = self._post, self._sleep

    @staticmethod
    def http_error(code, body):
        import io
        import urllib.error
        return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(json.dumps(body).encode()))

    OK = {"model": "gemini-x-001", "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 5, "completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 3}}}

    def call(self, **kw):
        sink = {}
        transport = rb.openai_transport("https://api.example/v1", "KEY", 30, sink, **kw)
        return transport({"model": "gemini-x", "messages": [{"role": "user", "content": "hi"}],
                          "temperature": 0.0, "max_tokens": 10}), sink

    def test_defaults_are_left_to_the_model(self):
        self.replies = [dict(self.OK)]
        data, sink = self.call()
        url, body, headers = self.sent[0]
        self.assertEqual(url, "https://api.example/v1/chat/completions")
        self.assertNotIn("temperature", body)
        self.assertNotIn("reasoning_effort", body)
        self.assertEqual(headers["Authorization"], "Bearer KEY")
        self.assertEqual((sink["reasoning_tokens"], sink["model"], data["cost_usd"]), (3, "gemini-x-001", 0.0))

    def test_settings_are_sent_when_chosen(self):
        self.replies = [dict(self.OK)]
        self.call(temperature=0.2, reasoning_effort="low")
        self.assertEqual((self.sent[0][1]["temperature"], self.sent[0][1]["reasoning_effort"]), (0.2, "low"))

    def test_per_minute_limit_is_waited_out(self):
        self.replies = [self.http_error(429, {"error": {"details": [{"retryDelay": "5s"}]}}), dict(self.OK)]
        self.call()
        self.assertEqual(self.slept, [6.0])
        self.assertEqual(len(self.sent), 2)

    def test_daily_quota_stops_the_run(self):
        self.replies = [self.http_error(429, {"error": {"details": [
            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})]
        with self.assertRaises(rb.QuotaExhausted):
            self.call()

    def test_overloaded_servers_get_one_long_wait(self):
        self.replies = [self.http_error(503, {"error": {"message": "high demand"}}), dict(self.OK)]
        data, sink = self.call()
        self.assertEqual(self.slept, [300])
        self.assertEqual(len(self.sent), 2)

    def test_overloaded_twice_stops_the_run_to_save_the_quota(self):
        self.replies = [self.http_error(503, {"error": {"message": "high demand"}})] * 2
        with self.assertRaises(rb.ServersBusy):
            self.call()
        self.assertEqual(len(self.sent), 2)

    def test_wrong_key_stops_the_run(self):
        self.replies = [self.http_error(401, {"error": {"message": "API key not valid"}})]
        with self.assertRaises(rb.ModelUnavailable):
            self.call()

    def test_missing_key_is_explained(self):
        self.assertEqual(rb.main(["--backend", "gemini", "--api-key-env", "NO_SUCH_KEY_FOR_TESTS"]), 2)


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
