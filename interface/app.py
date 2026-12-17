from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import streamlit as st

RESULTS_ROOT = Path("results")
DEFAULT_DB_PATH = Path("data/artefacts.db")
TRACKED_ARTIFACTS = [
    "predictions.jsonl",
    "lexicon.jsonl",
    "endings.jsonl",
    "steps.jsonl",
    "translations.jsonl",
    "config.json",
    "scores.json",
]


# Read a JSONL file safely even if non-UTF-8 bytes or malformed lines appear.
def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                rows.append(parsed)
            else:
                rows.append({"_line": line_no, "value": parsed})
        except json.JSONDecodeError as exc:
            rows.append({"_line": line_no, "_parse_error": str(exc), "_raw": stripped})
    return rows


# Read a JSON file safely even if non-UTF-8 bytes are present.
def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        return {}
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw_text)
        return data if isinstance(data, dict) else {"value": data}
    except Exception as exc:
        return {"_error": str(exc)}


# Discover available run directories inside the results root folder, newest first.
def _list_runs(results_dir: Path = RESULTS_ROOT) -> list[str]:
    if not results_dir.exists() or not results_dir.is_dir():
        return []
    return sorted([p.name for p in results_dir.iterdir() if p.is_dir()], reverse=True)


# Inspect files inside a run directory and report which expected or extra files exist.
def _inspect_run_files(run_dir: Path) -> dict[str, Any]:
    present_files = sorted([p.name for p in run_dir.iterdir() if p.is_file()]) if run_dir.exists() else []
    non_empty: list[str] = []
    empty_files: list[str] = []
    for fname in present_files:
        fpath = run_dir / fname
        try:
            if fpath.stat().st_size > 0:
                non_empty.append(fname)
            else:
                empty_files.append(fname)
        except OSError:
            empty_files.append(fname)

    tracked_status = {
        name: (name in non_empty, name in empty_files)
        for name in TRACKED_ARTIFACTS
    }
    extra_files = [name for name in present_files if name not in TRACKED_ARTIFACTS]
    return {
        "all_files": present_files,
        "non_empty": non_empty,
        "empty_files": empty_files,
        "tracked_status": tracked_status,
        "extra_files": extra_files,
    }


# Render a compact file-availability summary for the selected run directory.
def _render_run_files_banner(run_dir: Path) -> None:
    info = _inspect_run_files(run_dir)
    tracked = info["tracked_status"]
    available_tracked = [name for name, (has_data, _) in tracked.items() if has_data]
    missing_tracked = [name for name, (has_data, is_empty) in tracked.items() if not has_data and not is_empty]
    empty_tracked = [name for name, (_, is_empty) in tracked.items() if is_empty]

    with st.container(border=True):
        st.markdown(f"**Files in `{run_dir}`** — {len(info['non_empty'])} non-empty file(s)")
        if available_tracked:
            st.markdown("Available: " + ", ".join(f"`{f}`" for f in available_tracked))
        else:
            st.markdown("Available: *none of the standard result files*")
        if empty_tracked:
            st.caption("Empty (0 bytes): " + ", ".join(f"`{f}`" for f in empty_tracked))
        if missing_tracked:
            st.caption("Not in this run: " + ", ".join(f"`{f}`" for f in missing_tracked))
        if info["extra_files"]:
            st.caption("Other files in folder: " + ", ".join(f"`{f}`" for f in info["extra_files"]))


# Extract a concise meaning or gloss string from candidate token/entry fields.
def _extract_meaning(item_dict: dict[str, Any]) -> str:
    for key in ("meaning_en", "meaning_ru", "meaning", "gloss", "translation"):
        val = item_dict.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


# Load endings rows from endings.jsonl or extract nested endings from lexicon entries.
def _load_endings(run_dir: Path, lexicon_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    direct_endings = _load_jsonl(run_dir / "endings.jsonl")
    if direct_endings:
        return direct_endings
    extracted: list[dict[str, Any]] = []
    for entry in lexicon_rows:
        if isinstance(entry.get("endings"), list):
            for item in entry["endings"]:
                if isinstance(item, dict):
                    extracted.append({"parent_lemma": entry.get("lemma", ""), **item})
    return extracted


# Query a SQLite table safely as an optional fallback when JSONL rows are absent.
def _query_sqlite_table(db_path: Path, table_name: str) -> list[dict[str, Any]]:
    if not db_path.exists() or not db_path.is_file():
        return []
    try:
        with sqlite3.connect(str(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(f"SELECT * FROM {table_name}")
            return [dict(row) for row in cursor.fetchall()]
    except sqlite3.Error:
        return []


# Render word-by-word sentence analysis from predictions.jsonl.
def _render_sentence_page(run_dir: Path) -> None:
    st.subheader("Word-by-Word Sentence Analysis (`predictions.jsonl`)")
    rows = _load_jsonl(run_dir / "predictions.jsonl")
    if not rows:
        st.info(f"No `predictions.jsonl` records found in `{run_dir}`.")
        return

    sentence_labels: list[str] = []
    for idx, row in enumerate(rows):
        sid = row.get("sent_id") or row.get("id") or f"sent_{idx}"
        words_list = row.get("words") if isinstance(row.get("words"), list) else []
        preview = " ".join(
            str(w.get("form") or w.get("token") or w.get("word") or "")
            for w in words_list
            if isinstance(w, dict)
        ).strip()
        snippet = preview[:70] + ("..." if len(preview) > 70 else "")
        sentence_labels.append(f"{sid} — {snippet}" if snippet else str(sid))

    selected_idx = st.selectbox(
        "Select a sentence",
        options=list(range(len(rows))),
        format_func=lambda i: sentence_labels[i],
    )
    record = rows[selected_idx]

    words_list = record.get("words") if isinstance(record.get("words"), list) else []
    if words_list:
        table_rows: list[dict[str, Any]] = []
        for word_idx, item in enumerate(words_list, start=1):
            if isinstance(item, dict):
                table_rows.append(
                    {
                        "word_#": word_idx,
                        "form": item.get("form") or item.get("token") or item.get("word") or "",
                        "lemma": item.get("lemma", ""),
                        "upos": item.get("upos", ""),
                        "feats": item.get("feats", ""),
                        "meaning_en": item.get("meaning_en", ""),
                        "meaning_ru": item.get("meaning_ru", ""),
                    }
                )
            else:
                table_rows.append({"word_#": word_idx, "form": str(item)})
        st.dataframe(table_rows, use_container_width=True)
    else:
        st.info("No `words` list found in this record; showing raw JSON.")
        st.json(record)


# Render lexicon and endings tables with search and supporting evidence inspection.
def _render_lexicon_and_endings_page(run_dir: Path) -> None:
    st.subheader("Lexicon, Endings & Evidence")
    lex_rows = _load_jsonl(run_dir / "lexicon.jsonl")
    if not lex_rows and DEFAULT_DB_PATH.exists():
        lex_rows = _query_sqlite_table(DEFAULT_DB_PATH, "lexicon")

    tab_lex, tab_end = st.tabs(["Lexicon (`lexicon.jsonl`)", "Endings & Evidence"])

    with tab_lex:
        if not lex_rows:
            st.info(f"No `lexicon.jsonl` records found in `{run_dir}`.")
        else:
            search_text = st.text_input("Search lemma, form, meaning, or evidence", value="").strip().lower()

            filtered_lex: list[dict[str, Any]] = [
                entry
                for entry in lex_rows
                if not search_text or search_text in json.dumps(entry, ensure_ascii=False).lower()
            ]

            st.caption(f"Showing {len(filtered_lex)} of {len(lex_rows)} lexicon entries.")
            table_data: list[dict[str, Any]] = []
            for entry in filtered_lex:
                evidence = entry.get("evidence_ids") or entry.get("evidence") or []
                forms = entry.get("attested_forms") or entry.get("forms") or []
                table_data.append(
                    {
                        "lemma_id": entry.get("lemma_id") or entry.get("id") or "",
                        "lemma": entry.get("lemma", ""),
                        "upos": entry.get("upos", ""),
                        "feats": entry.get("feats", ""),
                        "meaning_en": entry.get("meaning_en", ""),
                        "meaning_ru": entry.get("meaning_ru", ""),
                        "confidence": entry.get("confidence", ""),
                        "attested_forms": ", ".join(str(x) for x in forms) if isinstance(forms, list) else str(forms),
                        "evidence_ids": (
                            json.dumps(evidence, ensure_ascii=False)
                            if isinstance(evidence, (list, dict))
                            else str(evidence)
                        ),
                    }
                )
            st.dataframe(table_data, use_container_width=True)

            if filtered_lex:
                st.markdown("**Inspect Full Entry & Evidence**")
                labels = [
                    f"{i + 1}. {r.get('lemma', '')} ({r.get('upos', '')})"
                    for i, r in enumerate(filtered_lex)
                ]
                pick = st.selectbox(
                    "Select a lexicon entry",
                    options=list(range(len(filtered_lex))),
                    format_func=lambda idx: labels[idx],
                )
                st.json(filtered_lex[pick])

    with tab_end:
        endings_rows = _load_endings(run_dir, lex_rows)
        if not endings_rows and DEFAULT_DB_PATH.exists():
            endings_rows = _query_sqlite_table(DEFAULT_DB_PATH, "endings")

        if not endings_rows:
            st.info(f"No standalone `endings.jsonl` or embedded endings found in `{run_dir}`.")
        else:
            ending_query = st.text_input("Filter endings by ending, tags, or evidence", value="").strip().lower()
            filtered_end = [
                e
                for e in endings_rows
                if not ending_query or ending_query in json.dumps(e, ensure_ascii=False).lower()
            ]
            st.caption(f"Showing {len(filtered_end)} of {len(endings_rows)} ending records.")
            st.dataframe(filtered_end, use_container_width=True)


# Render agent steps (group, decision, lemma, attempts, note, etc.) and tool call traces.
def _render_steps_and_tools_page(run_dir: Path) -> None:
    st.subheader("Agent Steps & Tool Calls (`steps.jsonl`)")
    step_rows = _load_jsonl(run_dir / "steps.jsonl")
    if not step_rows:
        st.info(f"No `steps.jsonl` records found in `{run_dir}`.")
        return

    groups = sorted({str(r.get("group")) for r in step_rows if r.get("group") is not None})
    decisions = sorted({str(r.get("decision")) for r in step_rows if r.get("decision") is not None})

    c1, c2, c3 = st.columns(3)
    with c1:
        selected_groups = st.multiselect("Filter by `group`", options=groups, default=groups)
    with c2:
        selected_decisions = st.multiselect("Filter by `decision`", options=decisions, default=decisions)
    with c3:
        keyword = st.text_input("Search seed, lemma, note, or decision", value="").strip().lower()

    matched_steps: list[tuple[int, dict[str, Any]]] = []
    for idx, step in enumerate(step_rows, start=1):
        g_val = str(step.get("group", ""))
        d_val = str(step.get("decision", ""))
        if groups and selected_groups and g_val not in selected_groups:
            continue
        if decisions and selected_decisions and d_val not in selected_decisions:
            continue
        if keyword and keyword not in json.dumps(step, ensure_ascii=False).lower():
            continue
        matched_steps.append((idx, step))

    st.caption(f"Showing {len(matched_steps)} of {len(step_rows)} steps.")

    for step_num, step in matched_steps:
        seed_label = step.get("seed", "—")
        group_label = step.get("group", "—")
        decision_label = step.get("decision", "—")
        header = f"Step {step_num} | seed: `{seed_label}` | group: `{group_label}` | decision: `{decision_label}`"
        with st.expander(header, expanded=False):
            st.json(step)


# Render sentence translations side by side (id, verse_id, source_manuscript, group, cu, ref, hyp).
def _render_translations_page(run_dir: Path) -> None:
    st.subheader("Translations (`translations.jsonl`)")
    trans_rows = _load_jsonl(run_dir / "translations.jsonl")
    if not trans_rows:
        st.info(f"No `translations.jsonl` records found in `{run_dir}`.")
        return

    filter_query = st.text_input("Filter by id, verse_id, manuscript, cu, ref, or hyp", value="").strip().lower()
    formatted_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(trans_rows):
        if filter_query and filter_query not in json.dumps(row, ensure_ascii=False).lower():
            continue
        formatted_rows.append(
            {
                "id": row.get("id") or row.get("sent_id") or f"row_{idx}",
                "verse_id": row.get("verse_id", ""),
                "source_manuscript": row.get("source_manuscript", ""),
                "group": row.get("group", ""),
                "cu": row.get("cu", ""),
                "ref": row.get("ref", ""),
                "hyp": row.get("hyp", ""),
            }
        )

    st.caption(f"Showing {len(formatted_rows)} of {len(trans_rows)} translations.")
    st.dataframe(formatted_rows, use_container_width=True)
    if formatted_rows:
        st.markdown("**Inspect Full Translation Row**")
        row_labels = [
            f"{i + 1}. {r.get('verse_id') or r.get('id')} [{r.get('group', '')}]"
            for i, r in enumerate(formatted_rows)
        ]
        selected_row_idx = st.selectbox(
            "Select a row to read full texts",
            options=list(range(len(formatted_rows))),
            format_func=lambda idx: row_labels[idx],
        )
        chosen = formatted_rows[selected_row_idx]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**`cu` (Source)**")
            st.write(chosen.get("cu", ""))
        with c2:
            st.markdown("**`ref` (Reference)**")
            st.write(chosen.get("ref", ""))
        with c3:
            st.markdown("**`hyp` (Hypothesis)**")
            st.write(chosen.get("hyp", ""))


# Main Streamlit application entrypoint reading saved run files without running models.
def main() -> None:
    st.set_page_config(page_title="OCS Agentic NLP — Results Explorer", layout="wide")
    st.title("OCS Agentic NLP — Saved Results Explorer")
    st.caption("Reads saved artifacts from `results/<run>/` without running models or requiring a GPU.")

    runs = _list_runs(RESULTS_ROOT)
    if not runs:
        st.warning(f"No run folders found under `{RESULTS_ROOT}/`.")
        return

    with st.sidebar:
        st.header("Run & Navigation")
        selected_run = st.selectbox("Select run (`results/<run>`)", options=runs, index=0)
        run_dir = RESULTS_ROOT / selected_run

        cfg = _load_json(run_dir / "config.json")
        cfg_status = "present" if cfg else "empty/missing"
        with st.expander(f"Run Configuration (`config.json`) — {cfg_status}", expanded=False):
            if cfg:
                st.json(cfg)
            else:
                st.caption("No `config.json` data in this run.")

        scores = _load_json(run_dir / "scores.json")
        scores_status = "present" if scores else "empty/missing"
        with st.expander(f"Scores Summary (`scores.json`) — {scores_status}", expanded=False):
            if scores:
                st.json(scores)
            else:
                st.caption("No `scores.json` data in this run.")

        page = st.radio(
            "View",
            options=[
                "Sentence Analysis",
                "Lexicon, Endings & Evidence",
                "Agent Steps & Tool Calls",
                "Translations",
            ],
        )

    _render_run_files_banner(run_dir)

    if page == "Sentence Analysis":
        _render_sentence_page(run_dir)
    elif page == "Lexicon, Endings & Evidence":
        _render_lexicon_and_endings_page(run_dir)
    elif page == "Agent Steps & Tool Calls":
        _render_steps_and_tools_page(run_dir)
    elif page == "Translations":
        _render_translations_page(run_dir)


if __name__ == "__main__":
    main()