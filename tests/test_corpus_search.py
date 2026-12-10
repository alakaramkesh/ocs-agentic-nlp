from pathlib import Path

import pytest

from tools.corpus_search import CorpusSearch
from tools.run_logger import RunLogger
from tools.ud_loader import UDLoader

SAMPLE_TEXT = """# sent_id = s-1
# text = градомь и домомь
1\tградомь\tградъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t0\troot\t_\t_
2\tи\tи\tCCONJ\t_\t_\t3\tcc\t_\t_
3\tдомомь\tдомъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t1\tconj\t_\t_

# sent_id = s-2
# text = града дома
1\tграда\tградъ\tNOUN\t_\tCase=Gen|Gender=Masc|Number=Sing\t0\troot\t_\t_
2\tдома\tдомъ\tNOUN\t_\tCase=Gen|Gender=Masc|Number=Sing\t1\tnmod\t_\t_
"""


# Verify suffix search returns matching forms with aligned translations and logs the tool call.
def test_corpus_search_and_logging(tmp_path: Path) -> None:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_TEXT, split="train"))
    logger = RunLogger(run_id="run-2026-12-09-01", logs_dir=tmp_path)

    searcher = CorpusSearch(
        agent_sents,
        translations={"s-1": "с градом и домом"},
        logger=logger,
    )
    hits = searcher.search("омь", match_mode="suffix")
    assert [h.form for h in hits] == ["градомь", "домомь"]
    assert hits[0].translation == "с градом и домом"

    events = logger.read_events()
    assert len(events) == 1
    assert events[0]["tool_name"] == "corpus_search"


# Verify pattern-mining helpers group prefixes, list suffixes, and count suffix frequencies.
def test_pattern_mining_helpers() -> None:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_TEXT, split="train"))
    searcher = CorpusSearch(agent_sents)

    assert searcher.words_ending_with("омь") == ["градомь", "домомь"]

    prefix_groups = searcher.group_by_prefix(prefix_len=3)
    assert prefix_groups["гра"] == ["града", "градомь"]

    suffix_counts = searcher.count_suffixes(suffix_len=3)
    assert suffix_counts["омь"] == 2


# Verify invalid match_mode or non-positive lengths raise ValueError.
def test_invalid_search_parameters_raise() -> None:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_TEXT, split="train"))
    searcher = CorpusSearch(agent_sents)

    with pytest.raises(ValueError):
        searcher.search("дом", match_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        searcher.group_by_prefix(prefix_len=0)
    with pytest.raises(ValueError):
        searcher.count_suffixes(suffix_len=0)