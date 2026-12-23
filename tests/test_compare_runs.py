"""Tests for evaluation/compare_runs.py (paired comparison of two annotation runs)."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from evaluation import compare_runs as cr

GOLD = """# sent_id = 1
# source = Codex Marianus
1\tа\tа\tCCONJ\t_\t_\t0\troot\t_\t_
2\tрече\tрещи\tVERB\t_\tMood=Ind\t1\tconj\t_\t_

# sent_id = 2
# source = Codex Suprasliensis
1\tбогъ\tбогъ\tNOUN\t_\tCase=Nom\t0\troot\t_\t_

# sent_id = 3
# source = Codex Marianus
1\tи\tи\tCCONJ\t_\t_\t0\troot\t_\t_

"""


def word(lemma, upos, feats="_"):
    return {"lemma": lemma, "upos": upos, "feats": feats}


GOOD = {"1": [word("а", "CCONJ"), word("рещи", "VERB", "Mood=Ind")],
        "2": [word("богъ", "NOUN", "Case=Nom")],
        "3": [word("и", "CCONJ")]}
BAD = {"1": [word("а", "CCONJ"), word("рече", "VERB")],
       "2": [word("бога", "NOUN")]}          # sentence 3 missing: counts as wrong


class CompareRunsTest(unittest.TestCase):
    def make_runs(self, tmp, split="dev", b_ids=("1", "2", "3")):
        results, ud = Path(tmp) / "results", Path(tmp) / "ud"
        ud.mkdir()
        (ud / f"cu_proiel-ud-{split}.conllu").write_text(GOLD, encoding="utf-8")
        for run, preds, ids in (("run-a", GOOD, ["1", "2", "3"]), ("run-b", BAD, list(b_ids))):
            d = results / run
            d.mkdir(parents=True)
            (d / "config.json").write_text(json.dumps({"split": split, "sent_ids": ids}), encoding="utf-8")
            (d / "predictions.jsonl").write_text(
                "".join(json.dumps({"sent_id": s, "words": w}, ensure_ascii=False) + "\n" for s, w in preds.items()),
                encoding="utf-8")
        return ["--results", str(results), "--ud-dir", str(ud)]

    def run_main(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cr.main(argv)
        return code, buf.getvalue()

    def test_difference_and_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = self.make_runs(tmp)
            code, out = self.run_main(["run-a", "run-b"] + extra)
            self.assertEqual(code, 0)
            result = json.loads((Path(tmp) / "results" / "run-a" / "compare_run-b.json").read_text(encoding="utf-8"))
            lemma = result["metrics"]["lemma_norm"]
            self.assertEqual(result["sentences"], 3)
            self.assertEqual(lemma["first"], 1.0)
            self.assertEqual(lemma["second"], 0.25)       # only "а" right; missing sentence 3 counts as wrong
            self.assertAlmostEqual(lemma["difference"], 0.75)
            lo, hi = lemma["ci95"]
            self.assertLessEqual(lo, lemma["difference"])
            self.assertGreaterEqual(hi, lemma["difference"])
            self.assertIn("Lemma (normalized)", out)

    def test_same_run_gives_zero(self):
        gold = cr.sc.parse_conllu(GOLD)
        result = cr.compare(gold, GOOD, GOOD, ["1", "2", "3"], resamples=50)
        for m in cr.METRICS:
            self.assertEqual(result[m]["difference"], 0.0)
            self.assertEqual(result[m]["ci95"], [0.0, 0.0])

    def test_only_shared_sentences(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = self.make_runs(tmp, b_ids=("1", "2"))
            self.run_main(["run-a", "run-b"] + extra)
            result = json.loads((Path(tmp) / "results" / "run-a" / "compare_run-b.json").read_text(encoding="utf-8"))
            self.assertEqual(result["sentences"], 2)
            self.assertAlmostEqual(result["metrics"]["lemma_norm"]["second"], round(1 / 3, 4))

    def test_test_split_needs_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra = self.make_runs(tmp, split="test")
            code, _ = self.run_main(["run-a", "run-b"] + extra)
            self.assertEqual(code, 2)
            code, _ = self.run_main(["run-a", "run-b", "--confirm-test"] + extra)
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
