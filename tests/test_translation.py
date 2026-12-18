"""Tests for evaluation/run_translation.py (fake model; sacreBLEU needed only for the scoring tests).

    python -m unittest tests.test_translation -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation import run_translation as rt
from tools.model_client import UnifiedModelClient


def rec(verse, ms="Codex Marianus, John 1", split="test", eligible=True, cu="и рече", ru="и сказал", book="JHN"):
    return {"verse_id": verse, "source_manuscript": ms, "split": split, "member2_test_eligible": eligible,
            "cu": cu, "ru": ru, "book_code": book}


def fake_client(replies):
    calls = []

    def transport(payload):
        calls.append(payload)
        r = replies[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r}}], "usage": {}}
    return UnifiedModelClient(model="fake", provider="local", transport=transport), calls


class TestSet(unittest.TestCase):
    def test_eligible_minus_exclusions(self):
        records = [rec("JHN.1.1"), rec("JHN.1.2"), rec("JHN.1.3", eligible=False), rec("JHN.1.4", split="dev", eligible=False)]
        chosen = rt.select(records, "test", {("Codex Marianus, John 1", "JHN.1.2")})
        self.assertEqual([r["verse_id"] for r in chosen], ["JHN.1.1"])
        self.assertEqual([r["verse_id"] for r in rt.select(records, "dev", set())], ["JHN.1.4"])

    def test_groups(self):
        self.assertEqual(rt.group_of(rec("PSA.1.1", book="PSA")), "psalms")
        self.assertEqual(rt.group_of(rec("JHN.1.1")), "gospels")

    def test_fewshot_examples_are_fixed_and_from_train(self):
        records = [rec(f"JHN.1.{i}", split="train", cu=" ".join(["слово"] * 10)) for i in range(20)]
        records += [rec("JHN.2.1", cu=" ".join(["слово"] * 10))]
        first, again = rt.pick_examples(records, 3), rt.pick_examples(records, 3)
        self.assertEqual(first, again)
        self.assertTrue(all(r["split"] == "train" for r in first))
        self.assertEqual(rt.pick_examples(records, 0), [])


class Prompts(unittest.TestCase):
    def test_prompt_shows_the_text_and_not_the_reference(self):
        p = rt.build_prompt("и рече", [rec("JHN.1.9", cu="пример", ru="пример")])
        self.assertIn("Text: и рече", p)
        self.assertIn("Example 1:\nText: пример\nTranslation: пример", p)
        self.assertNotIn("JHN", p)

    def test_prompt_versions(self):
        self.assertEqual(rt.DEFAULT_PROMPT, "tr-v2")
        self.assertIn("Do not copy", rt.PROMPTS["tr-v2"])
        self.assertNotIn("Do not copy", rt.PROMPTS["tr-v1"])
        self.assertIn("Do not copy", rt.build_prompt("и рече", instructions=rt.PROMPTS["tr-v2"]))
        self.assertIn("Translate each Old Church Slavonic text below", rt.build_batch_prompt([(1, "а")], instructions=rt.PROMPTS["tr-v2"]))

    def test_batch_prompt_numbers_the_texts(self):
        p = rt.build_batch_prompt([(1, "а"), (2, "б")])
        self.assertIn("Texts:\n1. а\n2. б", p)
        self.assertIn('"translations"', p)

    def test_parsing(self):
        self.assertEqual(rt.parse_single('{"translation": " И сказал "}'), "И сказал")
        with self.assertRaises(ValueError):
            rt.parse_single("Я не знаю")
        ok, missing = rt.parse_batch('{"translations": [{"id": 1, "translation": "а"}, {"id": "3", "translation": "в"}]}', [1, 2, 3])
        self.assertEqual((ok, missing), ({1: "а", 3: "в"}, [2]))


class Runs(unittest.TestCase):
    def test_one_retry_then_empty(self):
        client, _ = fake_client(["nonsense", "still nonsense"])
        translation, attempts = rt.translate_one(client, "и рече", [], 0.0, {}, True)
        self.assertIsNone(translation)
        self.assertEqual(len(attempts), 2)

    def test_batch_retries_only_the_missing_text(self):
        first = json.dumps({"translations": [{"id": 1, "translation": "а"}]})
        second = json.dumps({"translations": [{"id": 2, "translation": "б"}]})
        client, calls = fake_client([first, second])
        results, requests = rt.translate_batch(client, [(1, "а"), (2, "б")], [], None, {}, True)
        self.assertEqual(results, {1: "а", 2: "б"})
        self.assertEqual([r["ids"] for r in requests], [[1, 2], [2]])
        self.assertIn("these texts were missing or unusable: 2", calls[1]["messages"][-1]["content"])

    def test_test_split_needs_confirmation(self):
        self.assertEqual(rt.main(["--split", "test"]), 2)

    def test_thinking_is_for_qwen_only(self):
        self.assertEqual(rt.main(["--backend", "gemini", "--think", "on"]), 2)


class MeaningHints(unittest.TestCase):
    def lexicon(self, tmp):
        entries = [
            {"lemma": "рещи", "upos": "VERB", "meaning_ru": "говорить, сказать", "confidence": 0.8,
             "form_analyses": [{"form": "рече", "key": "рече"}, {"form": "речетъ", "key": "речетъ"}]},
            {"lemma": "и", "upos": "CCONJ", "meaning_ru": "", "confidence": 1.0, "form_analyses": [{"form": "и", "key": "и"}]},
            {"lemma": "рѣка", "upos": "NOUN", "meaning_ru": "река", "confidence": 0.3, "form_analyses": [{"form": "рече", "key": "рече"}]},
            {"lemma": "имъ", "upos": "PRON", "confidence": 0.5, "form_analyses": [{"form": "имъ", "key": "имъ"}]}]
        path = Path(tmp) / "lexicon.jsonl"
        path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
        return path

    def test_only_entries_with_a_meaning_and_the_most_confident_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = rt.load_meanings(self.lexicon(tmp))
        self.assertEqual(sorted(index), ["рече", "речетъ"])
        self.assertEqual(index["рече"]["lemma"], "рещи")

    def test_hints_in_the_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = rt.load_meanings(self.lexicon(tmp))
        hints = rt.meaning_hints("и рече имъ и рече", index)
        self.assertEqual([h["form"] for h in hints], ["рече"])
        p = rt.build_prompt("и рече имъ", hints=hints)
        self.assertIn("- рече (рещи, verb): говорить, сказать", p)
        self.assertLess(p.index(rt.MEANINGS_HEADER), p.index("Text: и рече имъ"))
        self.assertNotIn(rt.MEANINGS_HEADER, rt.build_prompt("и рече имъ"))

    def test_translate_one_sends_the_hints(self):
        client, calls = fake_client(['{"translation": "и сказал им"}'])
        hints = [{"form": "рече", "lemma": "рещи", "upos": "VERB", "meaning_ru": "сказать"}]
        rt.translate_one(client, "и рече имъ", [], 0.0, {}, True, hints=hints)
        self.assertIn("- рече (рещи, verb): сказать", calls[0]["messages"][-1]["content"])

    def test_lexicon_needs_one_verse_per_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.lexicon(tmp)
            self.assertEqual(rt.main(["--backend", "gemini", "--lexicon", str(path)]), 2)
            self.assertEqual(rt.main(["--lexicon", str(Path(tmp) / "missing.jsonl")]), 2)


class Comparison(unittest.TestCase):
    def setUp(self):
        try:
            import sacrebleu  # noqa: F401
        except ImportError:
            self.skipTest("sacrebleu not installed")

    def test_paired_difference(self):
        from evaluation import compare_translation as ct
        refs = ["И сказал им Иисус", "Благослови, душа моя, Господа", "Господи, услышь молитву мою"]
        cus = ["и рече имъ и҃съ", "бл҃си дш҃е моѣ г҃ѣ", "г҃и оуслꙑши молитвѫ моѭ"]
        good = [{"cu": c, "ref": r, "hyp": r} for c, r in zip(cus, refs)]
        bad = [{"cu": c, "ref": r, "hyp": c} for c, r in zip(cus, refs)]
        out = ct.paired(good, bad, resamples=50)
        self.assertEqual(out["chrF"]["first"], 100.0)
        self.assertGreater(out["chrF"]["difference"], 0)
        self.assertLessEqual(out["chrF"]["ci95"][0], out["chrF"]["difference"])
        self.assertEqual((out["untranslated_share"]["first"], out["untranslated_share"]["second"]), (0.0, 1.0))
        same = ct.paired(good, good, resamples=50)
        self.assertEqual((same["chrF"]["difference"], same["chrF"]["ci95"]), (0.0, [0.0, 0.0]))


class Scoring(unittest.TestCase):
    def setUp(self):
        try:
            import sacrebleu  # noqa: F401
        except ImportError:
            self.skipTest("sacrebleu not installed")

    def test_scores_and_near_verbatim(self):
        rows = [{"group": "gospels", "cu": "и рече имъ и҃съ", "ref": "И сказал им Иисус", "hyp": "И сказал им Иисус"},
                {"group": "psalms", "cu": "бл҃си дш҃е моѣ г҃ѣ", "ref": "Благослови, душа моя, Господа", "hyp": "Хвали"},
                {"group": "psalms", "cu": "г҃и оуслꙑши молитвѫ моѭ", "ref": "Господи, услышь молитву мою", "hyp": ""}]
        s = rt.score(rows)
        self.assertEqual(s["overall"]["verses"], 3)
        self.assertEqual(s["overall"]["near_verbatim"], 1)
        self.assertEqual(s["psalms"]["empty"], 1)
        self.assertEqual(s["gospels"]["chrF"], 100.0)
        self.assertIn("nc:6", s["signatures"]["chrF"])
        self.assertIn("near-verbatim", rt.report(s))
        self.assertIn("copy_chrF", s["overall"])
        self.assertEqual(s["overall"]["untranslated"], 0)

    def test_untranslated_means_closer_to_the_source(self):
        from sacrebleu.metrics import CHRF
        copied = {"cu": "и рече имъ и҃съ", "ref": "И сказал им Иисус", "hyp": "и рече имъ и҃съ"}
        translated = dict(copied, hyp="И сказал им Иисус")
        self.assertTrue(rt.untranslated(CHRF(), copied))
        self.assertFalse(rt.untranslated(CHRF(), translated))
        self.assertFalse(rt.untranslated(CHRF(), dict(copied, hyp="")))


if __name__ == "__main__":
    unittest.main()
