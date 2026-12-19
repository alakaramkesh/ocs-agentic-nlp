"""Tests for the agent v0 and v1 (agents/induce_lexicon.py), its lexicon scoring and the lexicon hints.
A tiny made-up corpus and a fake model: no Ollama and no UD files needed.

    python -m unittest tests.test_agent -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from agents import induce_lexicon as il
from agents import score_lexicon as sl
from agents.lexicon import form_key, load_lexicon
from evaluation import run_baseline as rb
from tools.artefact_store import ArtefactStore
from tools.artefact_tools import ArtefactTools
from tools.corpus_search import CorpusSearch
from tools.model_client import UnifiedModelClient
from tools.ud_loader import AgentSentence, AgentToken

TEXT = [
    "врагъ врага врагоу врагы и въ",
    "рабъ раба рабоу рабы и въ градъ",
    "града градоу грады домъ дома домоу домы",
    "врагъ и врага въ рабъ",
    "градъ врагъ домъ и",
]


def corpus():
    return [AgentSentence(sent_id=str(100 + i), text=t, normalized_text=t,
                          tokens=[AgentToken(id=str(j), form=w, normalized_form=w) for j, w in enumerate(t.split(), 1)])
            for i, t in enumerate(TEXT)]


def reply(lemma="врагъ", forms=("врагъ", "врага", "врагоу", "врагꙑ"), endings=("ъ", "а", "оу", "ꙑ"), upos="NOUN"):
    return json.dumps({"lemma": lemma, "upos": upos, "lemma_feats": "Gender=Masc",
                       "forms": [{"form": f, "feats": "Case=Nom|Number=Sing"} for f in forms],
                       "endings": list(endings), "confidence": 0.8, "note": "test"}, ensure_ascii=False)


def make_agent(replies, tmp):
    calls = []

    def transport(payload):
        calls.append(payload)
        r = replies[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r}}], "usage": {}}

    sents = corpus()
    index = il.FormIndex(sents)
    tools = ArtefactTools(ArtefactStore(Path(tmp) / "lex.db"))
    client = UnifiedModelClient(model="fake", provider="local", transport=transport)
    return il.Agent(index, CorpusSearch(sents), client, tools, None, examples=[]), tools, calls


class DataRules(unittest.TestCase):
    def test_agent_tokens_carry_no_annotations(self):
        self.assertEqual(set(AgentToken.__dataclass_fields__), {"id", "form", "normalized_form"})

    def test_form_key_keeps_letters_only(self):
        self.assertEqual(form_key("емоу-ж-е"), "емоуже")
        self.assertEqual(form_key("Бъ҃:"), "бъ")


class Grouping(unittest.TestCase):
    def setUp(self):
        self.index = il.FormIndex(corpus())

    def test_most_frequent_first(self):
        self.assertEqual(self.index.ranked[0], "и")

    def test_group_by_stem_skips_covered_forms(self):
        self.assertEqual(il.candidates(self.index, "врагъ", set())[0], "врагъ")
        self.assertEqual(set(il.candidates(self.index, "врагъ", set())), {"врагъ", "врага", "врагоу", "врагꙑ"})
        self.assertNotIn("врага", il.candidates(self.index, "врагъ", {"врага"}))

    def test_short_forms_alone(self):
        self.assertEqual(il.candidates(self.index, "въ", set()), ["въ"])

    def test_pattern_support_counts_other_stems(self):
        test = il.pattern_support(self.index, ["ъ", "а", "оу", "ꙑ"], own_stems=["враг"])
        self.assertEqual(test["support"], 3)   # раб, град, дом
        self.assertFalse(il.pattern_support(self.index, ["ъ"])["testable"])


class Proposals(unittest.TestCase):
    group = ["врагъ", "врага", "врагоу", "врагꙑ"]

    def test_forms_outside_the_group_are_dropped(self):
        p, problems = il.parse_proposal(reply(forms=("врагъ", "врага", "рабъ")), self.group)
        self.assertEqual(problems, [])
        self.assertEqual([f["key"] for f in p["forms"]], ["врагъ", "врага"])
        self.assertEqual(p["dropped_forms"], ["рабъ"])

    def test_seed_must_be_kept(self):
        _, problems = il.parse_proposal(reply(forms=("врага",)), self.group)
        self.assertIn("the seed form is missing", problems)

    def test_unusable_answers(self):
        self.assertEqual(il.parse_proposal("no idea", self.group)[0], None)
        self.assertIn("unknown part of speech 'BLAH'", il.parse_proposal(reply(upos="BLAH"), self.group)[1])

    def test_endings_with_dashes_and_fallback(self):
        p, _ = il.parse_proposal(reply(endings=("-ъ", "-а")), self.group)
        self.assertEqual(il.check_endings(p), ["а", "ъ"])
        p, _ = il.parse_proposal(reply(endings=("xyz",)), self.group)
        self.assertEqual(il.check_endings(p), ["а", "оу", "ъ", "ꙑ"])   # taken from the forms themselves


class Loop(unittest.TestCase):
    def test_accept_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent, tools, calls = make_agent([reply()], tmp)
            rec = agent.process("врагъ", set())
            self.assertEqual(rec["decision"], "accept")
            entry = tools.get_lexicon(rec["lemma_id"])
            self.assertEqual(entry["lemma"], "врагъ")
            self.assertEqual({a["key"] for a in entry["form_analyses"]}, {"врагъ", "врага", "врагоу", "врагꙑ"})
            self.assertTrue(all(e.startswith("ud:") for e in entry["evidence_ids"]))
            self.assertIn("Seed form: «врагъ»", calls[0]["messages"][-1]["content"])

    def test_weak_pattern_is_revised_once(self):
        weak = reply(forms=("врагъ", "врага"), endings=("гъ", "га"))   # "endings" that no other stem has
        with tempfile.TemporaryDirectory() as tmp:
            agent, _, calls = make_agent([weak, reply()], tmp)
            rec = agent.process("врагъ", set())
            self.assertEqual(rec["decision"], "accepted_after_revision")
            self.assertIn("Check against the corpus", calls[1]["messages"][-1]["content"])

    def test_failed_revision_keeps_the_first_answer_as_weak(self):
        weak = reply(forms=("врагъ", "врага"), endings=("гъ", "га"))
        with tempfile.TemporaryDirectory() as tmp:
            agent, _, _ = make_agent([weak, "nonsense"], tmp)
            rec = agent.process("врагъ", set())
            self.assertEqual(rec["decision"], "accept_weak")
            self.assertEqual(rec["confidence"], 0.4)

    def test_two_unusable_answers_reject_the_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent, _, _ = make_agent(["nonsense", "still nonsense"], tmp)
            self.assertEqual(agent.process("врагъ", set())["decision"], "rejected")

    def test_same_lemma_is_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent, tools, _ = make_agent([reply(forms=("врагъ", "врага")), reply(forms=("врагоу", "врагꙑ"))], tmp)
            a = agent.process("врагъ", set())["lemma_id"]
            b = agent.process("врагоу", {"врагъ", "врага"})["lemma_id"]
            self.assertEqual(a, b)
            self.assertEqual(len(tools.get_lexicon(a)["form_analyses"]), 4)


SKETCH = ("Pronouns\n"
          "Lemma\tUPOS\tExample surface forms\tExample features\n"
          "и\tCCONJ\tи\t_\n"
          "вꙑ\tPRON\tвꙑ, вамъ\tPerson=2, PronType=Prs; Number=Plur\n"
          "въ\tADP\tвъ\t_\n")


def toy_seed(tmp):
    path = Path(tmp) / "sketch.txt"
    path.write_text(SKETCH, encoding="utf-8")
    (Path(tmp) / "sketch_examples.tsv").write_text("form\tlemma\tupos\tfeats\nвамъ\tвꙑ\tPRON\tCase=Dat|Number=Plur|Person=2|PronType=Prs\n",
                                                  encoding="utf-8")
    return il.load_seed(path)


class Seeded(unittest.TestCase):
    """v1: Lucy's sketch goes into the lexicon first and into every prompt."""

    def test_seed_features_from_examples_or_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = toy_seed(tmp)
        by_key = {form_key(e["form"]): e for e in seed["examples"]}
        row = seed["rows"][1]
        self.assertEqual(il.seed_feats(row, "вамъ", by_key), "Case=Dat|Number=Plur|Person=2|PronType=Prs")
        self.assertEqual(il.seed_feats(row, "вꙑ", by_key), "Number=Plur|Person=2|PronType=Prs")
        self.assertEqual(il.seed_feats(seed["rows"][0], "и", by_key), "_")

    def test_seed_entries_are_fixed_and_covered(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = toy_seed(tmp)
            agent, tools, _ = make_agent([], tmp)
            self.assertEqual(il.save_seed(tools, agent.index, seed), 3)
            entries = tools.store.search_lexicon()
            self.assertTrue(all(e["confidence"] == 1.0 and il.SEED_TAG in e["evidence_ids"] for e in entries))
            covered = {a["key"] for e in entries for a in e["form_analyses"]}
            self.assertEqual(covered, {"и", "вꙑ", "вамъ", "въ"})
            self.assertEqual({a["source"] for e in entries for a in e["form_analyses"]}, {"seed"})
            self.assertEqual(il.candidates(agent.index, "врагъ", covered)[0], "врагъ")

    def test_sketch_is_in_every_prompt_only_when_seeded(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = toy_seed(tmp)
            agent, _, _ = make_agent([], tmp)
            group = il.candidates(agent.index, "врагъ", set())
            plain = il.build_prompt(agent.index, group, [], [])
            seeded = il.build_prompt(agent.index, group, [], [], seed_text=il.seed_block(seed))
        self.assertNotIn(il.SEED_INTRO, plain)
        self.assertIn(il.SEED_INTRO, seeded)
        self.assertIn("- вꙑ (PRON): вꙑ, вамъ; Person=2, PronType=Prs; Number=Plur", seeded)
        self.assertIn("вамъ → вꙑ, PRON, Case=Dat|Number=Plur|Person=2|PronType=Prs", seeded)

    def test_agent_forms_join_a_seed_word_and_keep_its_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = toy_seed(tmp)
            agent, tools, _ = make_agent([reply(lemma="вꙑ", upos="PRON", forms=("врагъ",), endings=())], tmp)
            agent.seed_text = il.seed_block(seed)
            il.save_seed(tools, agent.index, seed)
            agent.process("врагъ", {"и", "вꙑ", "вамъ", "въ"})
            entry = [e for e in tools.store.search_lexicon() if e["lemma"] == "вꙑ"][0]
            self.assertIn(il.SEED_TAG, entry["evidence_ids"])
            self.assertEqual({a["source"] for a in entry["form_analyses"]}, {"seed", "agent"})


class Scoring(unittest.TestCase):
    def test_lookup_homographs_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lexicon.jsonl"
            entries = [{"lemma_id": "L1", "lemma": "и", "upos": "CCONJ", "confidence": 0.9,
                        "form_analyses": [{"form": "и", "key": "и", "upos": "CCONJ", "feats": "_", "count": 50}]},
                       {"lemma_id": "L2", "lemma": "и", "upos": "PRON", "confidence": 0.5,
                        "form_analyses": [{"form": "и", "key": "и", "upos": "PRON", "feats": "Case=Acc", "count": 9}]}]
            path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
            index = load_lexicon(path)
            self.assertEqual(index["и"]["upos"], "CCONJ")    # the more confident entry wins
            gold = {"1": {"words": [{"form": "И", "lemma": "и", "upos": "CCONJ", "feats": {}},
                                    {"form": "рабъ", "lemma": "рабъ", "upos": "NOUN", "feats": {}}]}}
            preds, pairs = sl.predict(gold, ["1"], index)
            self.assertEqual([hit for _, _, hit in pairs], [True, False])
            self.assertEqual(preds["1"][1], {"lemma": "рабъ", "upos": "NOUN", "feats": "_"})   # copied
            self.assertEqual(sl.accuracy_on([(g, p) for g, p, _ in pairs])["upos"], 1.0)


class Hints(unittest.TestCase):
    def test_hints_go_before_the_sentence(self):
        h = {"lemma": "лъжа", "upos": "NOUN", "feats": "Case=Acc"}
        p = rb.build_prompt(["не", "въ", "лъжѫ"], hints=[(3, "лъжѫ", h)])
        self.assertIn(rb.HINTS_HEADER + "\n3. лъжѫ → lemma лъжа, NOUN, Case=Acc\n\nSentence (3 words):", p)
        self.assertNotIn(rb.HINTS_HEADER, rb.build_prompt(["не"]))


if __name__ == "__main__":
    unittest.main()


class ExportEndings(unittest.TestCase):
    """agents/export_endings.py: the store's ending patterns as endings.jsonl, the store unchanged."""

    def test_export(self):
        import hashlib
        from agents import export_endings
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            store = ArtefactStore(run_dir / "lexicon.db")
            store.upsert_ending(ending="е|етъ|", upos="VERB", lemma_class="like рещи", feats="",
                                examples=["рече", "речетъ"], evidence_ids=["stems:4"], confidence=0.9)
            store.close()
            before = hashlib.sha1((run_dir / "lexicon.db").read_bytes()).hexdigest()
            self.assertEqual(export_endings.export(run_dir), 1)
            row = json.loads((run_dir / "endings.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((row["endings"], row["other_stems"], row["examples"]), (["е", "етъ", ""], 4, ["рече", "речетъ"]))
            self.assertEqual(hashlib.sha1((run_dir / "lexicon.db").read_bytes()).hexdigest(), before)
