from pathlib import Path

from tools.artefact_store import ArtefactStore


# Verify inserting, updating, searching lexicon entries, and keeping stable IDs + history.
def test_lexicon_upsert_search_and_history(tmp_path: Path) -> None:
    store = ArtefactStore(db_path=tmp_path / "test_artefacts.db")
    try:
        lid = store.upsert_lexicon_entry(
            lemma="отьць",
            upos="NOUN",
            feats="Case=Nom|Gender=Masc|Number=Sing",
            meaning_ru="отец",
            meaning_en="father",
            attested_forms=["отъче"],
            confidence=0.85,
            evidence_ids=["train-1"],
            run_id="run-2026-12-09-01",
        )
        assert lid == "L00001"

        # Update lemma entry while keeping the same ID.
        store.upsert_lexicon_entry(
            lemma="отьць",
            lemma_id=lid,
            upos="NOUN",
            feats="Case=Nom|Gender=Masc|Number=Sing",
            meaning_ru="отец",
            meaning_en="father",
            attested_forms=["отъче", "отьць"],
            confidence=0.95,
            evidence_ids=["train-1", "train-2"],
            run_id="run-2026-12-09-02",
        )

        entry = store.get_lexicon_entry(lid)
        assert entry is not None
        assert entry["lemma_id"] == "L00001"
        assert entry["confidence"] == 0.95
        assert len(entry["attested_forms"]) == 2

        matches = store.search_lexicon(lemma_query="оть", upos="NOUN")
        assert len(matches) == 1

        history = store.get_history(lid)
        assert len(history) == 2
        assert history[0]["action"] == "insert"
        assert history[1]["action"] == "update"
    finally:
        store.close()


# Verify adding, fetching, and searching endings and rules with sequential IDs and history.
def test_endings_and_rules_store(tmp_path: Path) -> None:
    store = ArtefactStore(db_path=tmp_path / "test_artefacts.db")
    try:
        eid = store.upsert_ending(
            ending="-омь",
            upos="NOUN",
            lemma_class="o-stem",
            feats="Case=Ins|Number=Sing",
            examples=["градомь"],
            evidence_ids=["supr-101"],
            confidence=0.8,
            run_id="run-2026-12-09-01",
        )
        rid = store.upsert_rule(
            name="strip_ins_sg_om",
            description="Candidate rule for -омь",
            code_or_spec="def rule(w): return w[:-3] if w.endswith('омь') else w",
            confidence=0.7,
            run_id="run-2026-12-09-01",
        )
        assert eid == "E00001"
        assert rid == "R00001"
        assert store.get_ending(eid)["ending"] == "-омь"
        assert len(store.search_endings(upos="NOUN", feats="Ins")) == 1
        assert store.get_rule(rid)["name"] == "strip_ins_sg_om"
        assert len(store.get_history()) == 2
    finally:
        store.close()