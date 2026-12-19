"""Tests for the meaning step (agents/induce_meanings.py, agents/score_meanings.py). Tiny corpus, fake model.

    python -m unittest tests.test_meanings -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from agents import induce_meanings as im
from agents import induce_lexicon as il
from agents import score_meanings as sm
from evaluation import run_baseline as rb
from tools.artefact_store import ArtefactStore
from tools.artefact_tools import ArtefactTools
from tools.model_client import UnifiedModelClient


def verse(vid, cu, ru, split="train", sent_split=None):
    return {"verse_id": vid, "split": split, "cu": cu, "ru": ru,
            "sentence_splits": [{"sent_id": "1", "split": sent_split or split}]}


VERSES = [verse("MAT.1.1", "и рече емоу", "И сказал ему"),
          verse("MAT.1.2", "рече же имъ", "Он же сказал им"),
          verse("MAT.1.3", "и речетъ", "и скажет"),
          verse("MAT.1.4", "речетъ богъ", "говорит Бог"),
          verse("MAT.1.5", "рече имъ", "И говорит им"),
          verse("MAT.1.6", "рече сꙑнъ", "сказал сын"),
          verse("MAT.1.7", "рече", "ответил"),
          verse("MAT.1.8", "рече", "ответил"),
          verse("MAT.2.1", "рече имъ", "говорит им", split="dev"),
          verse("MAT.2.2", "рече", "сказал", split="dev"),
          verse("MAT.2.3", "рече", "сказал", split="dev", sent_split="train"),   # mixed: not used
          verse("MAT.3.1", "рече", "сказал", split="test")]


def write_corpus(tmp):
    path = Path(tmp) / "parallel.jsonl"
    path.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in VERSES), encoding="utf-8")
    return path


def entry(tools, lemma, upos, forms):
    analyses = [{"form": f, "key": f, "upos": upos, "feats": "_", "source": "agent"} for f in forms]
    saved = tools.add_or_update_lexicon(lemma=lemma, upos=upos, feats="_", attested_forms=forms,
                                        form_analyses=analyses, confidence=0.7, evidence_ids=["ud:1"])
    return tools.get_lexicon(saved["lemma_id"])


def answer(meaning, renderings=None):
    obj = {"meaning_ru": meaning, "meaning_en": "to say", "confidence": 0.8}
    if renderings is not None:
        obj = {"renderings": renderings, **obj}
    return json.dumps(obj, ensure_ascii=False)


class Russian(unittest.TestCase):
    def test_stems_and_agreement(self):
        self.assertEqual(im.meaning_stems("сказать, говорить"), ["сказ", "говор"])
        self.assertEqual(im.meaning_stems("потому что"), ["пот"])
        self.assertTrue(im.agrees("сказать", "И сказал ему"))
        self.assertTrue(im.agrees("сын", "Сына человеческого"))
        self.assertFalse(im.agrees("сказать", "И говорит им"))
        self.assertTrue(im.agrees("не", "не верьте"))
        self.assertFalse(im.agrees("не", "небо и земля"))
        self.assertEqual(im.support("сказать, говорить", [{"ru": "сказал"}, {"ru": "говорит"}, {"ru": "ответил"}]), (2, 3))

    def test_only_verses_wholly_in_the_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_corpus(tmp)
            self.assertEqual(len(im.load_verses(path, "train")), 8)
            self.assertEqual([v["verse_id"] for v in im.load_verses(path, "dev")], ["MAT.2.1", "MAT.2.2"])

    def test_picked_verses_are_fixed_and_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = im.VerseIndex(im.load_verses(write_corpus(tmp), "train"))
        found = index.find({"рече", "речетъ"})
        shown, check = im.pick_verses(found, "lex_1", n_shown=3, n_check=8)
        self.assertEqual((shown, check), im.pick_verses(found, "lex_1", n_shown=3, n_check=8))
        self.assertFalse(set(shown) & set(check))
        self.assertEqual(len(shown) + len(check), 8)
        self.assertTrue({index.verses[i]["verse_id"] for i in shown} & {"MAT.1.3", "MAT.1.4"})  # both forms shown


class Agent(unittest.TestCase):
    def run_entry(self, replies, mode="verses"):
        calls = []

        def transport(payload):
            calls.append(payload["messages"][-1]["content"])
            return {"choices": [{"message": {"content": replies[len(calls) - 1]}}], "usage": {}}

        with tempfile.TemporaryDirectory() as tmp:
            index = im.VerseIndex(im.load_verses(write_corpus(tmp), "train"))
            tools = ArtefactTools(ArtefactStore(Path(tmp) / "lex.db"))
            e = entry(tools, "рещи", "VERB", ["рече", "речетъ"])
            agent = im.MeaningAgent(index, tools, UnifiedModelClient(model="fake", provider="local", transport=transport), mode)
            record = agent.process(e)
            saved = tools.get_lexicon(e["lemma_id"])
            tools.store.close()
        return record, saved, calls

    def test_a_meaning_that_agrees_is_saved_without_revision(self):
        record, saved, calls = self.run_entry([answer("сказать, говорить, ответить", ["сказал"] * 5)])
        self.assertEqual(len(calls), 1)
        self.assertIn("[рече]", calls[0])
        self.assertEqual(saved["meaning_ru"], "сказать, говорить, ответить")
        self.assertIn(im.MEANING_TAG, saved["evidence_ids"])
        self.assertTrue(any(x.startswith("par:MAT.1.") for x in saved["evidence_ids"]))
        self.assertEqual(record["decision"], "meaning (checked)")

    def test_a_meaning_that_disagrees_is_revised_if_the_revision_agrees_better(self):
        record, saved, calls = self.run_entry([answer("молвить", ["-"] * 5), answer("сказать, говорить, ответить")])
        self.assertEqual(len(calls), 2)
        self.assertIn("does not seem to use it", calls[1])
        self.assertEqual(saved["meaning_ru"], "сказать, говорить, ответить")
        self.assertEqual(record["decision"], "meaning (revised after the check)")

    def test_a_revision_that_does_not_agree_better_is_dropped(self):
        record, saved, _ = self.run_entry([answer("молвить", ["-"] * 5), answer("изречь")])
        self.assertEqual(saved["meaning_ru"], "молвить")
        self.assertEqual(record["decision"], "meaning (revision did not agree better; first kept)")

    def test_lemma_only_mode_shows_no_verses(self):
        record, saved, calls = self.run_entry([answer("сказать")], mode="lemma-only")
        self.assertNotIn("[рече]", calls[0])
        self.assertEqual((saved["meaning_ru"], record["decision"]), ("сказать", "meaning (no verses)"))

    def test_unusable_answers(self):
        with self.assertRaises(ValueError):
            im.parse_meaning('{"meaning_ru": "", "meaning_en": "x"}')
        self.assertEqual(im.parse_meaning(answer("а, б, в, г"))["meaning_ru"], "а, б, в")
        self.assertEqual(im.parse_meaning(answer("голова, голова, Бог, бог"))["meaning_ru"], "голова, Бог")
        self.assertEqual(im.parse_meaning(answer("так, тако, так"))["meaning_ru"], "так, тако")

    def test_prompt_forbids_descriptions(self):
        self.assertIn("Never a description", im.VERSES_TASK)
        self.assertIn("Never a description", im.REVISE_TASK)


@unittest.skipUnless((rb.UD_DIR / "cu_proiel-ud-train.conllu").exists(), "needs the UD train file")
class WholeRun(unittest.TestCase):
    def test_run_pause_resume_and_score(self):
        old = rb.RESULTS_DIR, rb.LOGS_DIR
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rb.RESULTS_DIR, rb.LOGS_DIR = Path(tmp) / "results", Path(tmp) / "logs"
                corpus = write_corpus(tmp)
                src = rb.RESULTS_DIR / "run-source"
                src.mkdir(parents=True)
                tools = ArtefactTools(ArtefactStore(src / "lexicon.db"))
                entry(tools, "рещи", "VERB", ["рече", "речетъ"])
                entry(tools, "сꙑнъ", "NOUN", ["сꙑнъ"])
                entry(tools, "и", "CCONJ", ["и"])
                il.export_lexicon(tools, src / "lexicon.jsonl")
                tools.store.close()
                fake = lambda p: {"choices": [{"message": {"content": answer("сказать", ["сказал"] * 5)}}], "usage": {}}
                self.assertEqual(im.main(["run-source", "--tools", "direct", "--parallel", str(corpus), "--max-entries", "1"],
                                         transport=fake), 0)
                run = next(d for d in rb.RESULTS_DIR.iterdir() if d.name != "run-source")
                self.assertEqual(len((run / "steps.jsonl").read_text(encoding="utf-8").splitlines()), 1)
                self.assertEqual(im.main(["--resume", run.name, "--tools", "direct"], transport=fake), 0)
                config = json.loads((run / "config.json").read_text(encoding="utf-8"))
                (run / "config.json").write_text(json.dumps(dict(config, prompt_version="meaning-v0")), encoding="utf-8")
                self.assertEqual(im.main(["--resume", run.name, "--tools", "direct"], transport=fake), 2)  # older prompt
                (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
                steps = [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(sorted(s["lemma"] for s in steps), ["рещи", "сꙑнъ"])      # not the conjunction
                meanings = [json.loads(line) for line in (run / "meanings.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(meanings), 2)
                self.assertNotIn("meaning_ru", json.loads((src / "lexicon.jsonl").read_text(encoding="utf-8").splitlines()[0])
                                 .get("meaning_ru") or "")
                self.assertEqual(sm.main([run.name, "--parallel", str(corpus)]), 0)
                scores = json.loads((run / "meaning_scores.json").read_text(encoding="utf-8"))
                self.assertEqual(scores["words"][steps[0]["lemma_id"]]["verses"] if steps[0]["lemma"] == "рещи"
                                 else scores["words"][steps[1]["lemma_id"]]["verses"], 2)
                self.assertEqual(scores["all"]["per_verse"], 50.0)     # сказать: "сказал" yes, "говорит им" no
        finally:
            rb.RESULTS_DIR, rb.LOGS_DIR = old


class Scoring(unittest.TestCase):
    def test_test_split_needs_confirmation(self):
        from agents import score_lexicon
        self.assertEqual(sm.main(["run-x", "--split", "test"]), 2)
        self.assertEqual(score_lexicon.main(["run-x", "--split", "test"]), 2)

    def test_paired_difference(self):
        a = {"1": {"agree": 2, "verses": 2}, "2": {"agree": 1, "verses": 2}}
        b = {"1": {"agree": 1, "verses": 2}, "2": {"agree": 1, "verses": 2}, "3": {"agree": 0, "verses": 1}}
        p = sm.paired(a, b)
        self.assertEqual((p["words"], p["difference"]), (2, 25.0))


if __name__ == "__main__":
    unittest.main()
