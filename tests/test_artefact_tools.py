from pathlib import Path

from tools.artefact_store import ArtefactStore
from tools.artefact_tools import ArtefactTools
from tools.run_logger import RunLogger


# Verify adding, updating, and searching lexicon entries works and records log events.
def test_artefact_tools_lexicon_flow(tmp_path: Path) -> None:
    store = ArtefactStore(db_path=tmp_path / "artefacts.db")
    logger = RunLogger(run_id="run-2026-12-10-01", logs_dir=tmp_path)
    tools = ArtefactTools(store=store, logger=logger)

    try:
        created = tools.add_or_update_lexicon(
            lemma="домъ",
            upos="NOUN",
            meaning_en="house",
            attested_forms=["домомь"],
            confidence=0.8,
        )
        assert created["lemma_id"] == "L00001"
        assert created["action"] == "insert"

        updated = tools.add_or_update_lexicon(
            lemma="домъ",
            lemma_id="L00001",
            upos="NOUN",
            meaning_en="house",
            attested_forms=["домомь", "дома"],
            confidence=0.95,
        )
        assert updated["action"] == "update"

        hits = tools.search_lexicon(lemma_query="дом", upos="NOUN")
        assert len(hits) == 1
        assert hits[0]["confidence"] == 0.95

        fetched = tools.get_lexicon("L00001")
        assert fetched is not None
        assert fetched["meaning_en"] == "house"

        history = tools.get_artefact_history("L00001")
        assert len(history) == 2

        events = logger.read_events()
        event_types = [e["event_type"] for e in events]
        assert "tool_call" in event_types
        assert "artefact_change" in event_types
    finally:
        store.close()


# Verify adding, fetching, and searching endings and rules through ArtefactTools.
def test_artefact_tools_endings_and_rules(tmp_path: Path) -> None:
    store = ArtefactStore(db_path=tmp_path / "artefacts.db")
    tools = ArtefactTools(store=store)

    try:
        ending_res = tools.add_or_update_ending(ending="-омь", upos="NOUN", confidence=0.85)
        rule_res = tools.add_or_update_rule(name="strip_om", code_or_spec="w[:-3]", confidence=0.75)

        assert ending_res["ending_id"] == "E00001"
        assert rule_res["rule_id"] == "R00001"
        assert tools.get_ending("E00001")["ending"] == "-омь"
        assert len(tools.search_endings(ending_query="омь")) == 1
        assert tools.get_rule("R00001")["name"] == "strip_om"
    finally:
        store.close()