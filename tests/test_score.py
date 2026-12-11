"""Unit tests for evaluation/score.py. Run from the repository folder:
    python -m pytest tests/test_score.py -v
The normalization examples double as documentation for the letter mapping.
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation import score as sc

GOLD = """\
# source = Codex Marianus, Matthew 5
# sent_id = 1
# text = не въ лъжѫ
1\tне\tне\tADV\tDf\t_\t3\tadvmod\t_\tRef=MATT_5.33
2\tвъ\tвъ\tADP\tR-\t_\t3\tcase\t_\tRef=MATT_5.33
3\tлъжѫ\tлъжа\tNOUN\tNb\tCase=Acc|Gender=Fem|Number=Sing\t0\troot\t_\tRef=MATT_5.33

# source = Codex Suprasliensis, 1
# sent_id = 2
# text = рабъ
1\tрабъ\tрабъ\tNOUN\tNb\tCase=Nom|Gender=Masc|Number=Sing\t0\troot\t_\t_

# source = Codex Suprasliensis, 2
# sent_id = 3
# text = коньціхъ
1\tконьціхъ\tFIXME\tNOUN\tNb\tCase=Loc|Number=Plur\t0\troot\t_\t_
"""

PERFECT = {
    "1": [{"lemma": "не", "upos": "ADV", "feats": "_"},
          {"lemma": "въ", "upos": "ADP", "feats": None},
          {"lemma": "лъжа", "upos": "NOUN", "feats": "Number=Sing|Case=Acc|Gender=Fem"}],
    "2": [{"lemma": "рабъ", "upos": "NOUN", "feats": {"Case": "Nom", "Gender": "Masc", "Number": "Sing"}}],
    "3": [{"lemma": "конь", "upos": "NOUN", "feats": "Case=Loc|Number=Plur"}],
}


class NormalizationExamples(unittest.TestCase):
    def check(self, before, after):
        self.assertEqual(sc.normalize_lemma(before), after, before)

    def test_lowercase_and_titla(self):
        self.check("Бъ҃", "бъ")
        self.check("с҃вт", "свт")

    def test_diacritics(self):
        self.check("ѥ҅го", "ѥго")
        self.check("ї҆же", "иже")

    def test_variant_letters(self):
        self.check("ꙇмѧ", "имѧ")
        self.check("імѧ", "имѧ")
        self.check("кыи", "кꙑи")
        self.check("ꙁемлꙗ", "землꙗ")
        self.check("ꙙзꙑкъ", "ѧзꙑкъ")
        self.check("ѹчити", "оучити")

    def test_latin_lookalikes(self):
        self.check("четꙑрe", "четꙑре")   # Latin e in UD's own lemma
        self.check("дръвa", "дръва")      # Latin a

    def test_conventions(self):
        self.check("дъва.десѧти", "дъвадесѧти")
        self.check("христ(ос)ъ", "христосъ")

    def test_same_after_normalization(self):
        self.assertEqual(sc.normalize_lemma("Ꙇсоусъ"), sc.normalize_lemma("исоусъ"))


class Feats(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(sc.parse_feats("Case=Nom|Number=Sing"), {"Case": "Nom", "Number": "Sing"})
        self.assertEqual(sc.parse_feats("_"), {})
        self.assertEqual(sc.parse_feats(""), {})
        self.assertEqual(sc.parse_feats(None), {})
        self.assertEqual(sc.parse_feats({"Case": "Nom"}), {"Case": "Nom"})

    def test_order_does_not_matter(self):
        self.assertEqual(sc.parse_feats("Number=Sing|Case=Nom"), sc.parse_feats("Case=Nom|Number=Sing"))
        self.assertEqual(sc.parse_feats("Case=Nom,Acc"), sc.parse_feats("Case=Acc,Nom"))


class Scoring(unittest.TestCase):
    def setUp(self):
        self.gold = sc.parse_conllu(GOLD)

    def metric(self, result, name, subset="overall"):
        return result["subsets"][subset]["metrics"][name]

    def test_zographensis_matthew_6_left_out(self):
        text = ("# source = Codex Zographensis, Matthew 6\n# sent_id = 9\n"
                "1\tи\tи\tCCONJ\tC-\t_\t0\troot\t_\t_\n\n" + GOLD)
        gold = sc.parse_conllu(text)
        self.assertNotIn("9", gold)
        self.assertEqual(len(gold), 3)

    def test_subsets(self):
        self.assertEqual(self.gold["1"]["subset"], "biblical")
        self.assertEqual(self.gold["2"]["subset"], "non_biblical")

    def test_perfect(self):
        r = sc.score(self.gold, PERFECT)
        for m in ["lemma_strict", "lemma_norm", "upos", "feats_all", "feat_Case", "feat_Tense"]:
            self.assertEqual(self.metric(r, m)["accuracy"], 1.0, m)

    def test_fixme_lemma_left_out(self):
        r = sc.score(self.gold, PERFECT)
        self.assertEqual(self.metric(r, "lemma_strict")["total"], 4)   # 5 words, 1 FIXME
        self.assertEqual(self.metric(r, "upos")["total"], 5)           # still scored for UPOS
        self.assertEqual(r["subsets"]["overall"]["unscorable_gold_lemmas"], 1)

    def test_missing_sentence_counts_as_wrong(self):
        preds = {k: v for k, v in PERFECT.items() if k != "1"}
        r = sc.score(self.gold, preds)
        self.assertEqual(r["checks"]["missing_predictions"], 1)
        self.assertEqual(self.metric(r, "upos")["correct"], 2)
        self.assertEqual(self.metric(r, "upos")["total"], 5)

    def test_too_few_words(self):
        preds = dict(PERFECT, **{"1": PERFECT["1"][:2]})
        r = sc.score(self.gold, preds)
        self.assertEqual(r["checks"]["length_mismatches"], 1)
        self.assertEqual(self.metric(r, "upos")["correct"], 4)

    def test_strict_vs_normalized(self):
        preds = dict(PERFECT, **{"2": [{"lemma": "Рабъ", "upos": "NOUN",
                                        "feats": "Case=Nom|Gender=Masc|Number=Sing"}]})
        r = sc.score(self.gold, preds)
        self.assertEqual(self.metric(r, "lemma_strict")["correct"], 3)
        self.assertEqual(self.metric(r, "lemma_norm")["correct"], 4)

    def test_absent_feature_counts_as_correct(self):
        r = sc.score(self.gold, PERFECT)
        self.assertEqual(self.metric(r, "feat_Tense")["correct"], 5)   # no word has Tense

    def test_ids_restrict_and_unknown_ids_fail(self):
        r = sc.score(self.gold, PERFECT, ids=["2"])
        self.assertEqual(r["checks"]["sentences"], 1)
        self.assertEqual(r["checks"]["predictions_not_in_eval_set"], 2)
        with self.assertRaises(ValueError):
            sc.score(self.gold, PERFECT, ids=["999"])

    def test_prediction_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.jsonl"
            lines = [json.dumps({"sent_id": "1", "words": PERFECT["1"]}, ensure_ascii=False),
                     "not json",
                     json.dumps({"sent_id": "2", "failed": True}),
                     json.dumps({"sent_id": "1", "words": []})]
            path.write_text("\n".join(lines), encoding="utf-8")
            preds, stats = sc.load_predictions(path)
        self.assertEqual(stats, {"invalid_lines": 1, "duplicate_ids": 1})
        self.assertEqual(preds["2"], [])
        self.assertEqual(len(preds["1"]), 3)

    def test_bootstrap_is_reproducible(self):
        r1 = sc.score(self.gold, PERFECT, bootstrap=200)
        r2 = sc.score(self.gold, PERFECT, bootstrap=200)
        self.assertEqual(r1["bootstrap_95ci_overall"], r2["bootstrap_95ci_overall"])


if __name__ == "__main__":
    unittest.main()
