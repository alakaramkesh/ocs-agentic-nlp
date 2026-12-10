from __future__ import annotations

from typing import Any

from tools.artefact_store import ArtefactStore
from tools.run_logger import RunLogger


class ArtefactTools:
    """Agent-facing wrapper around ArtefactStore with optional RunLogger tracking."""

    # Initialize the tools wrapper with an artefact store and an optional run logger.
    def __init__(
        self,
        store: ArtefactStore,
        logger: RunLogger | None = None,
    ) -> None:
        self.store = store
        self.logger = logger

    # Resolve the active run ID from the attached logger or fallback to an explicit value.
    def _resolve_run_id(self, run_id: str | None = None) -> str:
        if run_id:
            return run_id
        if self.logger:
            return self.logger.run_id
        return ""

    # Determine whether an artefact ID already exists in the given table.
    def _exists(self, table: str, id_col: str, item_id: str | None) -> bool:
        if not item_id:
            return False
        row = self.store.conn.execute(
            f"SELECT 1 FROM {table} WHERE {id_col} = ?", (item_id,)
        ).fetchone()
        return row is not None

    # Insert or update a lexicon entry and log the change if a logger is attached.
    def add_or_update_lexicon(
        self,
        lemma: str,
        lemma_id: str | None = None,
        upos: str = "",
        feats: str = "",
        meaning_ru: str = "",
        meaning_en: str = "",
        attested_forms: list[str] | None = None,
        form_analyses: list[dict[str, Any]] | None = None,
        confidence: float = 0.0,
        evidence_ids: list[str] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_run_id = self._resolve_run_id(run_id)
        inputs = {
            "lemma": lemma,
            "lemma_id": lemma_id,
            "upos": upos,
            "feats": feats,
            "confidence": confidence,
        }

        # Execute the lexicon upsert inside the underlying store.
        def _exec() -> dict[str, Any]:
            action = "update" if self._exists("lexicon", "lemma_id", lemma_id) else "insert"
            saved_id = self.store.upsert_lexicon_entry(
                lemma=lemma,
                lemma_id=lemma_id,
                upos=upos,
                feats=feats,
                meaning_ru=meaning_ru,
                meaning_en=meaning_en,
                attested_forms=attested_forms,
                form_analyses=form_analyses,
                confidence=confidence,
                evidence_ids=evidence_ids,
                run_id=resolved_run_id,
            )
            if self.logger:
                self.logger.log_artefact_change(
                    artefact_type="lexicon",
                    artefact_id=saved_id,
                    action=action,
                    details={
                        "lemma": lemma,
                        "upos": upos,
                        "feats": feats,
                        "meaning_ru": meaning_ru,
                        "meaning_en": meaning_en,
                        "confidence": confidence,
                    },
                )
            return {"lemma_id": saved_id, "action": action}

        if self.logger:
            with self.logger.track_tool("add_or_update_lexicon", inputs) as ctx:
                res = _exec()
                ctx["output"] = res
                return res
        return _exec()

    # Search lexicon entries by lemma substring and/or part-of-speech tag.
    def search_lexicon(
        self,
        lemma_query: str | None = None,
        upos: str | None = None,
    ) -> list[dict[str, Any]]:
        inputs = {"lemma_query": lemma_query, "upos": upos}
        if self.logger:
            with self.logger.track_tool("search_lexicon", inputs) as ctx:
                entries = self.store.search_lexicon(lemma_query=lemma_query, upos=upos)
                ctx["output"] = entries
                return entries
        return self.store.search_lexicon(lemma_query=lemma_query, upos=upos)

    # Fetch a single lexicon entry by its ID.
    def get_lexicon(self, lemma_id: str) -> dict[str, Any] | None:
        inputs = {"lemma_id": lemma_id}
        if self.logger:
            with self.logger.track_tool("get_lexicon", inputs) as ctx:
                entry = self.store.get_lexicon_entry(lemma_id)
                ctx["output"] = entry
                return entry
        return self.store.get_lexicon_entry(lemma_id)

    # Insert or update a morphological ending entry and log the change.
    def add_or_update_ending(
        self,
        ending: str,
        ending_id: str | None = None,
        upos: str = "",
        lemma_class: str = "",
        feats: str = "",
        examples: list[str] | None = None,
        evidence_ids: list[str] | None = None,
        confidence: float = 0.0,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_run_id = self._resolve_run_id(run_id)
        inputs = {
            "ending": ending,
            "ending_id": ending_id,
            "upos": upos,
            "feats": feats,
            "confidence": confidence,
        }

        # Execute the ending upsert inside the underlying store.
        def _exec() -> dict[str, Any]:
            action = "update" if self._exists("endings", "ending_id", ending_id) else "insert"
            saved_id = self.store.upsert_ending(
                ending=ending,
                ending_id=ending_id,
                upos=upos,
                lemma_class=lemma_class,
                feats=feats,
                examples=examples,
                evidence_ids=evidence_ids,
                confidence=confidence,
                run_id=resolved_run_id,
            )
            if self.logger:
                self.logger.log_artefact_change(
                    artefact_type="ending",
                    artefact_id=saved_id,
                    action=action,
                    details={
                        "ending": ending,
                        "upos": upos,
                        "feats": feats,
                        "confidence": confidence,
                    },
                )
            return {"ending_id": saved_id, "action": action}

        if self.logger:
            with self.logger.track_tool("add_or_update_ending", inputs) as ctx:
                res = _exec()
                ctx["output"] = res
                return res
        return _exec()

    # Fetch a single morphological ending entry by its ID.
    def get_ending(self, ending_id: str) -> dict[str, Any] | None:
        inputs = {"ending_id": ending_id}
        if self.logger:
            with self.logger.track_tool("get_ending", inputs) as ctx:
                entry = self.store.get_ending(ending_id)
                ctx["output"] = entry
                return entry
        return self.store.get_ending(ending_id)

    # Search morphological endings by ending text, UPOS tag, or features.
    def search_endings(
        self,
        ending_query: str | None = None,
        upos: str | None = None,
        feats: str | None = None,
    ) -> list[dict[str, Any]]:
        inputs = {"ending_query": ending_query, "upos": upos, "feats": feats}
        if self.logger:
            with self.logger.track_tool("search_endings", inputs) as ctx:
                entries = self.store.search_endings(
                    ending_query=ending_query, upos=upos, feats=feats
                )
                ctx["output"] = entries
                return entries
        return self.store.search_endings(ending_query=ending_query, upos=upos, feats=feats)

    # Insert or update a candidate rule entry and log the change.
    def add_or_update_rule(
        self,
        name: str,
        rule_id: str | None = None,
        description: str = "",
        code_or_spec: str = "",
        confidence: float = 0.0,
        evidence_ids: list[str] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_run_id = self._resolve_run_id(run_id)
        inputs = {
            "name": name,
            "rule_id": rule_id,
            "confidence": confidence,
        }

        # Execute the rule upsert inside the underlying store.
        def _exec() -> dict[str, Any]:
            action = "update" if self._exists("rules", "rule_id", rule_id) else "insert"
            saved_id = self.store.upsert_rule(
                name=name,
                rule_id=rule_id,
                description=description,
                code_or_spec=code_or_spec,
                confidence=confidence,
                evidence_ids=evidence_ids,
                run_id=resolved_run_id,
            )
            if self.logger:
                self.logger.log_artefact_change(
                    artefact_type="rule",
                    artefact_id=saved_id,
                    action=action,
                    details={"name": name, "confidence": confidence},
                )
            return {"rule_id": saved_id, "action": action}

        if self.logger:
            with self.logger.track_tool("add_or_update_rule", inputs) as ctx:
                res = _exec()
                ctx["output"] = res
                return res
        return _exec()

    # Fetch a single candidate rule entry by its ID.
    def get_rule(self, rule_id: str) -> dict[str, Any] | None:
        inputs = {"rule_id": rule_id}
        if self.logger:
            with self.logger.track_tool("get_rule", inputs) as ctx:
                entry = self.store.get_rule(rule_id)
                ctx["output"] = entry
                return entry
        return self.store.get_rule(rule_id)

    # Retrieve version history entries, optionally filtered by a specific artefact ID.
    def get_artefact_history(self, artefact_id: str | None = None) -> list[dict[str, Any]]:
        inputs = {"artefact_id": artefact_id}
        if self.logger:
            with self.logger.track_tool("get_artefact_history", inputs) as ctx:
                history = self.store.get_history(artefact_id=artefact_id)
                ctx["output"] = history
                return history
        return self.store.get_history(artefact_id=artefact_id)