from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ArtefactStore:
    """SQLite-backed store for lexicons, endings, rules, and version history."""

    # Initialize the SQLite connection and create tables if they do not exist.
    def __init__(self, db_path: str | Path = "data/processed/artefacts.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    # Create tables for lexicon entries, endings, rules, and change history.
    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lexicon (
                    lemma_id TEXT PRIMARY KEY,
                    lemma TEXT NOT NULL,
                    upos TEXT NOT NULL DEFAULT '',
                    feats TEXT NOT NULL DEFAULT '',
                    meaning_ru TEXT NOT NULL DEFAULT '',
                    meaning_en TEXT NOT NULL DEFAULT '',
                    attested_forms_json TEXT NOT NULL DEFAULT '[]',
                    form_analyses_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS endings (
                    ending_id TEXT PRIMARY KEY,
                    ending TEXT NOT NULL,
                    upos TEXT NOT NULL DEFAULT '',
                    lemma_class TEXT NOT NULL DEFAULT '',
                    feats TEXT NOT NULL DEFAULT '',
                    examples_json TEXT NOT NULL DEFAULT '[]',
                    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rules (
                    rule_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    code_or_spec TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS version_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    artefact_type TEXT NOT NULL,
                    artefact_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    run_id TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    # Return the current UTC timestamp in ISO format.
    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    # Generate the next sequential ID with a given prefix (e.g., L00001, E00001, R00001).
    def _next_id(self, table: str, id_col: str, prefix: str) -> str:
        row = self.conn.execute(f"SELECT {id_col} FROM {table}").fetchall()
        max_num = 0
        for r in row:
            val = str(r[id_col])
            if val.startswith(prefix):
                suffix = val[len(prefix) :]
                if suffix.isdigit():
                    max_num = max(max_num, int(suffix))
        return f"{prefix}{max_num + 1:05d}"

    # Append a snapshot entry to version_history whenever an artefact is created or updated.
    def _record_history(
        self,
        artefact_type: str,
        artefact_id: str,
        action: str,
        payload: dict[str, Any],
        run_id: str = "",
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO version_history (
                artefact_type, artefact_id, action, run_id, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                artefact_type,
                artefact_id,
                action,
                run_id,
                json.dumps(payload, ensure_ascii=False),
                self._now_iso(),
            ),
        )

    # Convert a database lexicon row into a clean Python dictionary.
    @staticmethod
    def _row_to_lexicon_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "lemma_id": row["lemma_id"],
            "lemma": row["lemma"],
            "upos": row["upos"],
            "feats": row["feats"],
            "meaning_ru": row["meaning_ru"],
            "meaning_en": row["meaning_en"],
            "attested_forms": json.loads(row["attested_forms_json"]),
            "form_analyses": json.loads(row["form_analyses_json"]),
            "confidence": row["confidence"],
            "evidence_ids": json.loads(row["evidence_ids_json"]),
            "updated_at": row["updated_at"],
        }

    # Convert a database ending row into a clean Python dictionary.
    @staticmethod
    def _row_to_ending_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "ending_id": row["ending_id"],
            "ending": row["ending"],
            "upos": row["upos"],
            "lemma_class": row["lemma_class"],
            "feats": row["feats"],
            "examples": json.loads(row["examples_json"]),
            "evidence_ids": json.loads(row["evidence_ids_json"]),
            "confidence": row["confidence"],
            "updated_at": row["updated_at"],
        }

    # Convert a database rule row into a clean Python dictionary.
    @staticmethod
    def _row_to_rule_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "rule_id": row["rule_id"],
            "name": row["name"],
            "description": row["description"],
            "code_or_spec": row["code_or_spec"],
            "confidence": row["confidence"],
            "evidence_ids": json.loads(row["evidence_ids_json"]),
            "updated_at": row["updated_at"],
        }

    # Insert a new lexicon entry or update an existing one while keeping its stable ID.
    def upsert_lexicon_entry(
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
        run_id: str = "",
    ) -> str:
        now = self._now_iso()
        with self.conn:
            if lemma_id is None:
                lemma_id = self._next_id("lexicon", "lemma_id", "L")
                action = "insert"
            else:
                existing = self.conn.execute(
                    "SELECT lemma_id FROM lexicon WHERE lemma_id = ?", (lemma_id,)
                ).fetchone()
                action = "update" if existing else "insert"

            forms_list = attested_forms or []
            analyses_list = form_analyses or []
            evidence_list = evidence_ids or []

            self.conn.execute(
                """
                INSERT INTO lexicon (
                    lemma_id, lemma, upos, feats, meaning_ru, meaning_en,
                    attested_forms_json, form_analyses_json, confidence,
                    evidence_ids_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lemma_id) DO UPDATE SET
                    lemma = excluded.lemma,
                    upos = excluded.upos,
                    feats = excluded.feats,
                    meaning_ru = excluded.meaning_ru,
                    meaning_en = excluded.meaning_en,
                    attested_forms_json = excluded.attested_forms_json,
                    form_analyses_json = excluded.form_analyses_json,
                    confidence = excluded.confidence,
                    evidence_ids_json = excluded.evidence_ids_json,
                    updated_at = excluded.updated_at
                """,
                (
                    lemma_id,
                    lemma,
                    upos,
                    feats,
                    meaning_ru,
                    meaning_en,
                    json.dumps(forms_list, ensure_ascii=False),
                    json.dumps(analyses_list, ensure_ascii=False),
                    confidence,
                    json.dumps(evidence_list, ensure_ascii=False),
                    now,
                ),
            )
            self._record_history(
                artefact_type="lexicon",
                artefact_id=lemma_id,
                action=action,
                payload={
                    "lemma_id": lemma_id,
                    "lemma": lemma,
                    "upos": upos,
                    "feats": feats,
                    "meaning_ru": meaning_ru,
                    "meaning_en": meaning_en,
                    "attested_forms": forms_list,
                    "form_analyses": analyses_list,
                    "confidence": confidence,
                    "evidence_ids": evidence_list,
                },
                run_id=run_id,
            )
        return lemma_id

    # Retrieve a single lexicon entry by its ID, or None if not found.
    def get_lexicon_entry(self, lemma_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM lexicon WHERE lemma_id = ?", (lemma_id,)).fetchone()
        return self._row_to_lexicon_dict(row) if row else None

    # Search lexicon entries by matching lemma text or part-of-speech tag.
    def search_lexicon(
        self, lemma_query: str | None = None, upos: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM lexicon WHERE 1=1"
        params: list[Any] = []
        if lemma_query:
            sql += " AND lemma LIKE ?"
            params.append(f"%{lemma_query}%")
        if upos:
            sql += " AND upos = ?"
            params.append(upos)
        sql += " ORDER BY lemma_id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_lexicon_dict(r) for r in rows]

    # Insert a new ending entry or update an existing one with a stable ID.
    def upsert_ending(
        self,
        ending: str,
        ending_id: str | None = None,
        upos: str = "",
        lemma_class: str = "",
        feats: str = "",
        examples: list[str] | None = None,
        evidence_ids: list[str] | None = None,
        confidence: float = 0.0,
        run_id: str = "",
    ) -> str:
        now = self._now_iso()
        with self.conn:
            if ending_id is None:
                ending_id = self._next_id("endings", "ending_id", "E")
                action = "insert"
            else:
                existing = self.conn.execute(
                    "SELECT ending_id FROM endings WHERE ending_id = ?", (ending_id,)
                ).fetchone()
                action = "update" if existing else "insert"

            examples_list = examples or []
            evidence_list = evidence_ids or []

            self.conn.execute(
                """
                INSERT INTO endings (
                    ending_id, ending, upos, lemma_class, feats,
                    examples_json, evidence_ids_json, confidence, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ending_id) DO UPDATE SET
                    ending = excluded.ending,
                    upos = excluded.upos,
                    lemma_class = excluded.lemma_class,
                    feats = excluded.feats,
                    examples_json = excluded.examples_json,
                    evidence_ids_json = excluded.evidence_ids_json,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at
                """,
                (
                    ending_id,
                    ending,
                    upos,
                    lemma_class,
                    feats,
                    json.dumps(examples_list, ensure_ascii=False),
                    json.dumps(evidence_list, ensure_ascii=False),
                    confidence,
                    now,
                ),
            )
            self._record_history(
                artefact_type="ending",
                artefact_id=ending_id,
                action=action,
                payload={
                    "ending_id": ending_id,
                    "ending": ending,
                    "upos": upos,
                    "lemma_class": lemma_class,
                    "feats": feats,
                    "examples": examples_list,
                    "evidence_ids": evidence_list,
                    "confidence": confidence,
                },
                run_id=run_id,
            )
        return ending_id

    # Retrieve a single ending entry by its ID, or None if not found.
    def get_ending(self, ending_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM endings WHERE ending_id = ?", (ending_id,)).fetchone()
        return self._row_to_ending_dict(row) if row else None

    # Search endings by ending text, UPOS tag, or grammatical features.
    def search_endings(
        self,
        ending_query: str | None = None,
        upos: str | None = None,
        feats: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM endings WHERE 1=1"
        params: list[Any] = []
        if ending_query:
            sql += " AND ending LIKE ?"
            params.append(f"%{ending_query}%")
        if upos:
            sql += " AND upos = ?"
            params.append(upos)
        if feats:
            sql += " AND feats LIKE ?"
            params.append(f"%{feats}%")
        sql += " ORDER BY ending_id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_ending_dict(r) for r in rows]

    # Insert a new rule entry or update an existing one with a stable ID.
    def upsert_rule(
        self,
        name: str,
        rule_id: str | None = None,
        description: str = "",
        code_or_spec: str = "",
        confidence: float = 0.0,
        evidence_ids: list[str] | None = None,
        run_id: str = "",
    ) -> str:
        now = self._now_iso()
        with self.conn:
            if rule_id is None:
                rule_id = self._next_id("rules", "rule_id", "R")
                action = "insert"
            else:
                existing = self.conn.execute(
                    "SELECT rule_id FROM rules WHERE rule_id = ?", (rule_id,)
                ).fetchone()
                action = "update" if existing else "insert"

            evidence_list = evidence_ids or []

            self.conn.execute(
                """
                INSERT INTO rules (
                    rule_id, name, description, code_or_spec,
                    confidence, evidence_ids_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    code_or_spec = excluded.code_or_spec,
                    confidence = excluded.confidence,
                    evidence_ids_json = excluded.evidence_ids_json,
                    updated_at = excluded.updated_at
                """,
                (
                    rule_id,
                    name,
                    description,
                    code_or_spec,
                    confidence,
                    json.dumps(evidence_list, ensure_ascii=False),
                    now,
                ),
            )
            self._record_history(
                artefact_type="rule",
                artefact_id=rule_id,
                action=action,
                payload={
                    "rule_id": rule_id,
                    "name": name,
                    "description": description,
                    "code_or_spec": code_or_spec,
                    "confidence": confidence,
                    "evidence_ids": evidence_list,
                },
                run_id=run_id,
            )
        return rule_id

    # Retrieve a single rule entry by its ID, or None if not found.
    def get_rule(self, rule_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
        return self._row_to_rule_dict(row) if row else None

    # Return version history records, optionally filtered by artefact ID.
    def get_history(self, artefact_id: str | None = None) -> list[dict[str, Any]]:
        if artefact_id:
            rows = self.conn.execute(
                "SELECT * FROM version_history WHERE artefact_id = ? ORDER BY history_id ASC",
                (artefact_id,),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM version_history ORDER BY history_id ASC").fetchall()

        return [
            {
                "history_id": r["history_id"],
                "artefact_type": r["artefact_type"],
                "artefact_id": r["artefact_id"],
                "action": r["action"],
                "run_id": r["run_id"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # Close the underlying SQLite connection cleanly.
    def close(self) -> None:
        self.conn.close()