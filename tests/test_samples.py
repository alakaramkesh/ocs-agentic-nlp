"""Tests for evaluation/make_samples.py. 
"""

import unittest
from pathlib import Path

from evaluation import make_samples as ms
from evaluation.score import load_gold, load_ids

REPO = Path(__file__).resolve().parent.parent
UD_DIR = REPO / "data" / "raw" / "ud"
HAVE_UD = all((UD_DIR / f"cu_proiel-ud-{s}.conllu").exists() for s in ("dev", "test"))


def fake_corpus():
    """60 sentences: 30 from A, 20 from B, 10 from C, in file order."""
    sents = {}
    for i in range(60):
        source = "A, 1" if i < 30 else "B, 2" if i < 50 else "C, 3"
        sents[str(1000 + i)] = {"source": source, "words": [{}] * (i % 7 + 1)}
    return sents


class Allocation(unittest.TestCase):
    def test_sums_to_n_and_is_proportional(self):
        self.assertEqual(ms.allocate({"A": 30, "B": 20, "C": 10}, 6), {"A": 3, "B": 2, "C": 1})

    def test_rounding_never_overshoots(self):
        # 3 equal groups, 10 sentences: plain rounding would give 3+3+3 = 9 or 4+4+4 = 12
        counts = ms.allocate({"A": 5, "B": 5, "C": 5}, 10)
        self.assertEqual(sum(counts.values()), 10)
        self.assertEqual(counts, {"A": 4, "B": 3, "C": 3})  # tie goes to the name that sorts first

    def test_too_many_is_an_error(self):
        with self.assertRaises(ValueError):
            ms.allocate({"A": 2}, 3)


class Sampling(unittest.TestCase):
    def test_same_seed_same_sample(self):
        sents = fake_corpus()
        self.assertEqual(ms.stratified_sample(sents, 12, seed=7), ms.stratified_sample(sents, 12, seed=7))
        self.assertNotEqual(ms.stratified_sample(sents, 12, seed=7), ms.stratified_sample(sents, 12, seed=8))

    def test_stratified_and_in_file_order(self):
        sents = fake_corpus()
        ids = ms.stratified_sample(sents, 12, seed=7)
        self.assertEqual(len(ids), len(set(ids)), "no duplicates")
        self.assertEqual(ids, sorted(ids, key=list(sents).index))
        per_ms = {m: sum(ms.manuscript_of(sents[i]["source"]) == m for i in ids) for m in "ABC"}
        self.assertEqual(per_ms, {"A": 6, "B": 4, "C": 2})


@unittest.skipUnless(HAVE_UD, "UD files missing: run python data/download_ud.py")
class CommittedSamples(unittest.TestCase):
    def test_committed_files_are_reproducible(self):
        files, _ = ms.build(UD_DIR)
        for name, text in files.items():
            committed = (ms.OUT_DIR / name).read_text(encoding="utf-8")
            self.assertEqual(committed, text, f"{name} differs: rerun python -m evaluation.make_samples")

    def test_sizes_and_exclusion(self):
        for split, n in ms.SAMPLES:
            gold = load_gold(UD_DIR / f"cu_proiel-ud-{split}.conllu")
            ids = load_ids(ms.OUT_DIR / f"{split}_{n}.txt")
            self.assertEqual(len(ids), n)
            self.assertEqual(len(set(ids)), n)
            self.assertTrue(set(ids) <= set(gold), "every id exists in the gold file")
            # load_gold already drops Zographensis Matthew 6, so none of its ids can be here

    def test_dev_and_test_do_not_overlap(self):
        dev = set(load_ids(ms.OUT_DIR / "dev_300.txt"))
        test = set(load_ids(ms.OUT_DIR / "test_500.txt"))
        self.assertFalse(dev & test)


if __name__ == "__main__":
    unittest.main()
