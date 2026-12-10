from pathlib import Path

from tools.ud_loader import UDLoader

SAMPLE_CONLLU = """# sent_id = train-1
# text = отъче нашь
1\tотъче\tотьць\tNOUN\t_\tCase=Voc|Gender=Masc|Number=Sing\t0\troot\t_\t_
2\tнашь\tнашь\tDET\t_\tCase=Nom|Gender=Masc|Number=Sing\t1\tdet\t_\t_

# sent_id = zog-matt_6.1
# newdoc id = Codex Zographensis
# text = вьньмѣте же не творити милостынѧ вашеѧ
1\tвьньмѣте\tвьньмѣти\tVERB\t_\tMood=Imp|Number=Plur|Person=2|Tense=Pres\t0\troot\t_\t_
2\tже\tже\tPART\t_\t_\t1\tadvmod\t_\t_

# sent_id = supr-101
# newdoc id = Codex Suprasliensis
# text = и приде вь градъ
1\tи\tи\tCCONJ\t_\t_\t2\tcc\t_\t_
2\tприде\tприти\tVERB\t_\tAspect=Perf|Mood=Ind|Number=Sing|Person=3|Tense=Aor\t0\troot\t_\t_
"""


# Verify that agent-facing sentences expose forms only and hide gold annotations.
def test_agent_view_hides_gold_annotations() -> None:
    loader = UDLoader()
    gold = loader.parse_conllu(SAMPLE_CONLLU, split="train")
    assert len(gold) == 3

    agent_view = loader.to_agent_view(gold)
    assert len(agent_view) == 3
    first_token = agent_view[0].tokens[0]
    assert first_token.form == "отъче"
    assert not hasattr(first_token, "lemma")
    assert not hasattr(first_token, "upos")
    assert not hasattr(first_token, "feats")


# Verify that Codex Zographensis Matthew 6 sentences are removed from the test split.
def test_test_split_excludes_zographensis_matthew_6() -> None:
    loader = UDLoader()
    test_gold = loader.parse_conllu(SAMPLE_CONLLU, split="test")
    sent_ids = [s.sent_id for s in test_gold]
    assert "zog-matt_6.1" not in sent_ids
    assert sent_ids == ["train-1", "supr-101"]


# Verify loading parallel pairs preserves source provenance, split role, and normalized text.
def test_load_parallel_pairs_tsv(tmp_path: Path) -> None:
    tsv_path = tmp_path / "parallel.tsv"
    tsv_path.write_text(
        "pair_id\tsource\ttarget\tsource_name\tis_biblical\n"
        "p1\t  домъ   нашь  \tнаш дом\tostromir\ttrue\n",
        encoding="utf-8",
    )

    loader = UDLoader()
    pairs = loader.load_parallel_pairs(tsv_path, role="translation_test")
    assert len(pairs) == 1
    assert pairs[0].pair_id == "p1"
    assert pairs[0].source_raw == "  домъ   нашь  "
    assert pairs[0].source_normalized == "домъ нашь"
    assert pairs[0].target_text == "наш дом"
    assert pairs[0].source_name == "ostromir"
    assert pairs[0].role == "translation_test"
    assert pairs[0].is_biblical is True