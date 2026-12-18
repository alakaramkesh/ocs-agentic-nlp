"""Tests for Lucy's seed (agents/seed.py) and the "Qwen + seed" condition of evaluation/run_baseline.py.

    python -m unittest tests.test_seed -v
"""

import tempfile
import unittest
from pathlib import Path

from agents.seed import SEED_HEADER, load_seed, seed_hints, seed_info
from evaluation import run_baseline as rb

REPO = Path(__file__).resolve().parent.parent
SKETCH = REPO / "data" / "seed" / "grammar_sketch_v1.txt"

TOY = ("Frequent function words\n"
       "Lemma\tUPOS\tExample surface forms\tExample features\n"
       "и\tCCONJ\tи҅, и\t_\n"
       "ꙗко\tSCONJ\tѣко, ꙗко\t_\n"
       "\n"
       "Pronouns\n"
       "Lemma\tUPOS\tExample surface forms\tExample features\n"
       "и\tPRON\tего, емоу\tPerson=3, PronType=Prs; Case/Gender/Number vary\n"
       "иже\tPRON\tи҅\tPronType=Rel\n")


def toy_seed(tmp, examples=True):
    path = Path(tmp) / "sketch.txt"
    path.write_text(TOY, encoding="utf-8")
    if examples:
        (Path(tmp) / "sketch_examples.tsv").write_text(
            "form\tlemma\tupos\tfeats\nего\tи\tPRON\tCase=Gen|Number=Sing|Person=3|PronType=Prs\n", encoding="utf-8")
    return path


class LoadSeed(unittest.TestCase):
    def test_rows_forms_and_clashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = load_seed(toy_seed(tmp))
        self.assertEqual([r["lemma"] for r in seed["rows"]], ["и", "ꙗко", "и", "иже"])
        self.assertEqual(seed["index"]["его"]["upos"], "PRON")
        self.assertEqual(seed["index"]["ѣко"]["lemma"], "ꙗко")
        self.assertEqual(seed["index"]["и"]["upos"], "CCONJ")          # first row keeps the form
        self.assertEqual(seed["clashes"], {"и": ["и", "иже"]})
        self.assertEqual(seed["examples"][0]["form"], "его")

    def test_lucys_sketch(self):
        if not SKETCH.exists():
            self.skipTest("data/seed/grammar_sketch_v1.txt missing")
        seed = load_seed(SKETCH)
        self.assertEqual(len(seed["rows"]), 28)
        self.assertEqual(seed["clashes"], {})
        self.assertEqual(len(seed["examples"]), 9)
        self.assertEqual(seed["index"]["сѩ"]["lemma"], "себе")
        info = seed_info(SKETCH)
        self.assertEqual(info["path"], "data/seed/grammar_sketch_v1.txt")
        self.assertEqual(len(info["sha1"]), 40)


class Hints(unittest.TestCase):
    def test_block_numbers_the_words_of_the_sentence(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = load_seed(toy_seed(tmp))
        block = seed_hints(["Ѣко", "рече", "емоу:"], seed)
        self.assertTrue(block.startswith(SEED_HEADER))
        self.assertIn("1. Ѣко → lemma ꙗко; usually SCONJ", block)
        self.assertIn("3. емоу: → lemma и; usually PRON; features: Person=3, PronType=Prs; Case/Gender/Number vary", block)
        self.assertNotIn("рече", block)
        self.assertIn("его → lemma и, PRON, Case=Gen|Number=Sing|Person=3|PronType=Prs", block)
        self.assertIsNone(seed_hints(["рече"], seed))

    def test_prompt_places_the_block_before_the_sentence(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = load_seed(toy_seed(tmp, examples=False))
        forms = ["и", "рече", "емоу"]
        prompt = rb.build_prompt(forms, hints=seed_hints(forms, seed))
        self.assertLess(prompt.index(SEED_HEADER), prompt.index("Sentence (3 words)"))
        self.assertNotIn("Example analyses", prompt)
        self.assertEqual(rb.build_prompt(forms, hints=None), rb.build_prompt(forms))


class SeedAndLexicon(unittest.TestCase):
    """v1+seed+lexicon: Lucy's hints for her words, the agent's lexicon for the others."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.seed = load_seed(toy_seed(self.tmp.name))
        self.lexicon = {"рече": {"lemma": "рещи", "upos": "VERB", "feats": "Tense=Past", "confidence": 0.9},
                        "градъ": {"lemma": "градъ", "upos": "NOUN", "feats": "Case=Nom", "confidence": 0.3},
                        "и": {"lemma": "и", "upos": "PRON", "feats": "_", "confidence": 1.0}}

    def tearDown(self):
        self.tmp.cleanup()

    def test_seed_words_get_lucys_hint_and_the_others_the_lexicon(self):
        block = rb.make_hints(["и", "рече", "градъ"], self.lexicon, self.seed)
        self.assertLess(block.index(SEED_HEADER), block.index(rb.HINTS_HEADER))
        self.assertIn("1. и → lemma и; usually CCONJ", block)
        self.assertNotIn("1. и → lemma и, PRON", block)
        self.assertIn("2. рече → lemma рещи, VERB, Tense=Past", block)
        self.assertIn("3. градъ → lemma градъ, NOUN", block)

    def test_low_confidence_entries_are_left_out(self):
        block = rb.make_hints(["и", "рече", "градъ"], self.lexicon, self.seed, min_confidence=0.5)
        self.assertNotIn("градъ →", block)

    def test_lemmas_only(self):
        block = rb.make_hints(["и", "рече", "градъ"], self.lexicon, self.seed, fields="lemma")
        self.assertIn("1. и → lemma и; usually CCONJ", block)          # Lucy's block stays whole
        self.assertIn("2. рече → lemma рещи\n", block + "\n")
        self.assertNotIn("VERB", block.split(rb.HINTS_HEADER)[1])
        alone = rb.make_hints(["рече", "домъ"], self.lexicon, fields="lemma")
        self.assertEqual(alone, rb.HINTS_HEADER + "\n1. рече → lemma рещи")
        self.assertIn(alone, rb.build_prompt(["рече"], hints=alone))

    def test_each_source_alone_is_as_before(self):
        self.assertEqual(rb.make_hints(["рече", "домъ"], self.lexicon), [(1, "рече", self.lexicon["рече"])])
        self.assertIsNone(rb.make_hints(["домъ"], self.lexicon))
        self.assertEqual(rb.make_hints(["и", "рече"], None, self.seed), seed_hints(["и", "рече"], self.seed))
        prompt = rb.build_prompt(["рече"], hints=rb.make_hints(["рече"], self.lexicon))
        self.assertIn(rb.HINTS_HEADER + "\n1. рече → lemma рещи, VERB, Tense=Past", prompt)


class Options(unittest.TestCase):
    def test_seed_is_for_qwen_one_sentence_at_a_time_without_lexicon(self):
        self.assertEqual(rb.main(["--seed", str(SKETCH), "--backend", "gemini"]), 2)
        self.assertEqual(rb.main(["--seed", str(SKETCH), "--batch", "5"]), 2)
        self.assertEqual(rb.main(["--seed", str(SKETCH), "--lexicon", "no/such/lexicon.jsonl"]), 2)
        self.assertEqual(rb.main(["--seed", "no/such/file.txt"]), 2)


if __name__ == "__main__":
    unittest.main()
