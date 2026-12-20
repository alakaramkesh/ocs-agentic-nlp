from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path
from typing import Any

import streamlit as st

RESULTS_ROOT = Path("results")
DEFAULT_DB_PATH = Path("data/artefacts.db")
SCORE_MODULE_PATH = Path("evaluation/score.py")
UD_RAW_DIR = Path("data/raw/ud")
TRACKED_ARTIFACTS = [
    "predictions.jsonl",
    "lexicon_predictions.jsonl",
    "lexicon.jsonl",
    "endings.jsonl",
    "meanings.jsonl",
    "steps.jsonl",
    "translations.jsonl",
    "config.json",
    "scores.json",
    "lexicon_scores.json",
    "lexicon_scores_test.json",
    "meaning_scores.json",
    "meaning_scores_test.json",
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


# Normalize UD morphological features (dict or pipe-separated string) to a sorted set of pairs.
def _parse_feats_items(feats: Any) -> set[tuple[str, str]]:
    if feats is None:
        return set()
    if isinstance(feats, dict):
        items: set[tuple[str, str]] = set()
        for k, v in feats.items():
            key = str(k).strip()
            if not key or v is None:
                continue
            val = str(v).strip()
            if not val or val == "_":
                continue
            items.add((key, val))
        return items
    text = str(feats).strip()
    if not text or text == "_":
        return set()
    items = set()
    for part in text.split("|"):
        part = part.strip()
        if not part or part == "_":
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            items.add((k.strip(), v.strip()))
        else:
            items.add((part, ""))
    return items


# Format UD features consistently as "Key=Val|Key2=Val2" (or "_" when empty).
def _format_feats(feats: Any) -> str:
    items = sorted(_parse_feats_items(feats))
    if not items:
        return "_"
    return "|".join(f"{k}={v}" if v else k for k, v in items)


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

    tracked_status = {name: (name in non_empty, name in empty_files) for name in TRACKED_ARTIFACTS}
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


# Optionally load UD gold/forms via evaluation/score.py:load_gold without failing if unavailable.
@st.cache_data(show_spinner=False)
def _try_load_ud_gold(split: str) -> tuple[dict[str, Any], str | None]:
    if not split or not SCORE_MODULE_PATH.exists():
        return {}, None
    ud_path = UD_RAW_DIR / f"cu_proiel-ud-{split}.conllu"
    if not ud_path.exists():
        return {}, f"UD file not found (`{ud_path}`). Run `python data/download_ud.py` first."
    try:
        spec = importlib.util.spec_from_file_location("ocs_score_module", SCORE_MODULE_PATH)
        if spec is None or spec.loader is None:
            return {}, "Could not load evaluation/score.py spec."
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        load_gold = getattr(module, "load_gold", None)
        if not callable(load_gold):
            return {}, "load_gold() not found in evaluation/score.py."
        gold_map = load_gold(ud_path)
        if isinstance(gold_map, dict):
            return gold_map, None
        return {}, "load_gold() did not return a dict."
    except Exception as exc:
        return {}, f"UD gold join skipped: {exc}"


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


def _render_interpretation_guide(view_key: str) -> None:
    guides = {
        "sentence_analysis": (
            "- **`word_#`, `lemma`, `upos`, `feats`:** Token-level order, predicted lemma, Universal POS tag, and morphological features for the selected sentence.\n"
            "- **UD / gold join:** Toggle *Join UD forms & gold* when available to compare predictions against reference annotations (both `feats` and `gold_feats` are normalized to `Key=Val|...`, and `diff` highlights mismatches).\n"
            "- **Missing columns:** Runs only expose fields present in their `predictions.jsonl` / `lexicon_predictions.jsonl` artifacts."
        ),
        "lexicon_endings_meanings": (
            "- **Artifact scope:** `lexicon.jsonl`, `endings.jsonl`, and `meanings.jsonl` reflect the specific run's task (e.g., `meaning-v1` may only populate content lemmas without verse examples).\n"
            "- **Evidence & scores:** Use summary metrics for quick comparison, then open the collapsible JSON blocks for full evidence and provenance.\n"
            "- **Absence is not always an error:** Check *Not in this run* before treating a missing table as a failure."
        ),
        "steps_and_tools": (
            "- **Each `Step`:** Represents an agent decision/trace entry from `steps.jsonl`, including metadata (`lemma_id`, `lemma`, `mode`) and `attempts`.\n"
            "- **Labels like `no answer` or `meaning (no verses)`:** Reflect recorded outcomes/fallbacks in that run—inspect the expanded JSON to verify whether a tool returned empty output or was skipped.\n"
            "- **Pagination:** Use *Steps per page* and *Page* to keep large runs responsive; counts in the caption show matched vs. total steps."
        ),
        "translations": (
            "- **Columns (`id`, `verse_id`, `source_manuscript`, `group`, `cu`, `ref`, `hyp`):** Identify the verse/witness, condition grouping, Church Slavonic source (`cu`), and reference/model outputs when present.\n"
            "- **Repair step:** Runs that include `hyp_first`, `not_russian_first`, and `not_russian_left` display the initial draft alongside the post-repair output.\n"
            "- **Config hints:** Confirm `prompt_version` and `lexicon` settings before comparing two runs side by side."
        ),
    }
    body = guides.get(view_key)
    if not body:
        return
    with st.expander("How to interpret this view", expanded=False):
        st.markdown(body)


# Render word-by-word sentence analysis from predictions.jsonl or lexicon_predictions.jsonl.
def _render_sentence_page(run_dir: Path, cfg: dict[str, Any]) -> None:
    pred_file = run_dir / "predictions.jsonl"
    source_name = "predictions.jsonl"
    if not pred_file.exists() and (run_dir / "lexicon_predictions.jsonl").exists():
        pred_file = run_dir / "lexicon_predictions.jsonl"
        source_name = "lexicon_predictions.jsonl"

    st.subheader(f"Word-by-Word Sentence Analysis (`{source_name}`)")
    _render_interpretation_guide("sentence_analysis")
    rows = _load_jsonl(pred_file)
    if not rows:
        st.info(f"No `predictions.jsonl` or `lexicon_predictions.jsonl` records found in `{run_dir}`.")
        return

    failed_count = sum(1 for r in rows if bool(r.get("failed")))
    if failed_count:
        st.warning(f"{failed_count} of {len(rows)} sentences marked `failed: true` (no `words` output).")

    split = str(cfg.get("split") or "")
    join_gold = False
    gold_map: dict[str, Any] = {}
    if split:
        join_gold = st.checkbox(f"Join UD forms & gold from `evaluation/score.py` (split: `{split}`)", value=False)
        if join_gold:
            gold_map, gold_err = _try_load_ud_gold(split)
            if gold_err:
                st.caption(gold_err)
                gold_map = {}

    sentence_labels: list[str] = []
    for idx, row in enumerate(rows):
        sid = str(row.get("sent_id") or row.get("id") or f"sent_{idx}")
        if row.get("failed"):
            sentence_labels.append(f"{sid} — [FAILED]")
            continue
        preview = ""
        if join_gold and sid in gold_map and isinstance(gold_map[sid], dict):
            gw = gold_map[sid].get("words")
            if isinstance(gw, list):
                preview = " ".join(str(g.get("form") or "") for g in gw if isinstance(g, dict)).strip()
        if not preview:
            words_list = row.get("words") if isinstance(row.get("words"), list) else []
            preview = " ".join(
                str(w.get("lemma") or w.get("form") or "")
                for w in words_list
                if isinstance(w, dict)
            ).strip()
        snippet = preview[:70] + ("..." if len(preview) > 70 else "")
        sentence_labels.append(f"{sid} — {snippet}" if snippet else sid)

    selected_idx = st.selectbox(
        "Select a sentence",
        options=list(range(len(rows))),
        format_func=lambda i: sentence_labels[i],
    )
    record = rows[selected_idx]
    sid = str(record.get("sent_id") or record.get("id") or "")

    if record.get("failed"):
        st.error("Model produced no answer for this sentence (`failed: true`).")
        st.json(record)
        return

    words_list = record.get("words") if isinstance(record.get("words"), list) else []
    gold_words: list[dict[str, Any]] = []
    if join_gold and sid in gold_map and isinstance(gold_map[sid], dict):
        gw = gold_map[sid].get("words")
        if isinstance(gw, list):
            gold_words = [g for g in gw if isinstance(g, dict)]

    if words_list:
        has_gold_words = bool(gold_words)
        only_diffs = False
        if join_gold and has_gold_words:
            only_diffs = st.checkbox("Show only rows with lemma / UPOS / FEATS differences", value=False)
        elif join_gold:
            st.caption("No gold words available for this sentence; diff comparison skipped.")

        total = max(len(words_list), len(gold_words))
        table_rows: list[dict[str, Any]] = []
        lemma_matches = 0
        upos_matches = 0
        feats_matches = 0
        compared_count = 0

        for word_idx in range(total):
            pred_item = words_list[word_idx] if word_idx < len(words_list) and isinstance(words_list[word_idx], dict) else {}
            gold_item = gold_words[word_idx] if word_idx < len(gold_words) else {}

            pred_lemma = str(pred_item.get("lemma") or "")
            pred_upos = str(pred_item.get("upos") or "")
            pred_feats_fmt = _format_feats(pred_item.get("feats"))

            gold_lemma = str(gold_item.get("lemma") or "")
            gold_upos = str(gold_item.get("upos") or "")
            gold_feats_fmt = _format_feats(gold_item.get("feats"))

            diffs: list[str] = []
            if join_gold and has_gold_words:
                compared_count += 1
                if pred_lemma == gold_lemma:
                    lemma_matches += 1
                else:
                    diffs.append("lemma")
                if pred_upos == gold_upos:
                    upos_matches += 1
                else:
                    diffs.append("upos")
                if _parse_feats_items(pred_item.get("feats")) == _parse_feats_items(gold_item.get("feats")):
                    feats_matches += 1
                else:
                    diffs.append("feats")
                if only_diffs and not diffs:
                    continue

            row_out: dict[str, Any] = {"word_#": word_idx + 1}
            if join_gold:
                row_out["gold_form"] = gold_item.get("form", "")
            row_out["lemma"] = pred_lemma
            row_out["upos"] = pred_upos
            row_out["feats"] = pred_feats_fmt
            if join_gold:
                row_out["gold_lemma"] = gold_lemma
                row_out["gold_upos"] = gold_upos
                row_out["gold_feats"] = gold_feats_fmt
                if not has_gold_words:
                    row_out["diff"] = "—"
                else:
                    row_out["diff"] = ", ".join(diffs) if diffs else "✓"
            table_rows.append(row_out)

        if join_gold and has_gold_words and compared_count:
            m1, m2, m3 = st.columns(3)
            m1.metric("Lemma match", f"{lemma_matches}/{compared_count}")
            m2.metric("UPOS match", f"{upos_matches}/{compared_count}")
            m3.metric("FEATS match", f"{feats_matches}/{compared_count}")

        st.dataframe(table_rows, use_container_width=True)
    else:
        st.info("No `words` list found in this record; showing raw JSON.")
        st.json(record)


# Render lexicon, endings, and optional meanings.jsonl with search and evidence inspection.
def _render_lexicon_and_endings_page(run_dir: Path) -> None:
    st.subheader("Lexicon, Endings & Meanings")
    _render_interpretation_guide("lexicon_endings_meanings")
    lex_rows = _load_jsonl(run_dir / "lexicon.jsonl")
    if not lex_rows and DEFAULT_DB_PATH.exists():
        lex_rows = _query_sqlite_table(DEFAULT_DB_PATH, "lexicon")

    meanings_rows = _load_jsonl(run_dir / "meanings.jsonl")
    tab_lex, tab_end, tab_mean = st.tabs(
        ["Lexicon (`lexicon.jsonl`)", "Endings & Evidence", "Meanings (`meanings.jsonl`)"]
    )

    with tab_lex:
        if not lex_rows:
            st.info(f"No `lexicon.jsonl` records found in `{run_dir}`.")
        else:
            search_text = st.text_input("Search lemma, form, meaning, or evidence", value="").strip().lower()
            filtered_lex = [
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
                        "lemma_id": entry.get("lemma_id", ""),
                        "lemma": entry.get("lemma", ""),
                        "upos": entry.get("upos", ""),
                        "feats": _format_feats(entry.get("feats")),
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
                st.markdown("**Inspect Full Entry & `form_analyses`**")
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

    with tab_mean:
        if not meanings_rows:
            st.info(f"No `meanings.jsonl` records found in `{run_dir}`.")
        else:
            q = st.text_input("Filter meanings", value="").strip().lower()
            filtered_m = [m for m in meanings_rows if not q or q in json.dumps(m, ensure_ascii=False).lower()]
            st.caption(f"Showing {len(filtered_m)} of {len(meanings_rows)} meaning records.")
            st.dataframe(filtered_m, use_container_width=True)


# Render agent steps (schema varies by task/agent_version; decision is always shown).
def _render_steps_and_tools_page(run_dir: Path, cfg: dict[str, Any]) -> None:
    st.subheader("Agent Steps & Tool Calls (`steps.jsonl`)")
    _render_interpretation_guide("steps_and_tools")
    step_rows = _load_jsonl(run_dir / "steps.jsonl")
    if not step_rows:
        st.info(f"No `steps.jsonl` records found in `{run_dir}`.")
        return

    task_info = " / ".join(str(x) for x in (cfg.get("task"), cfg.get("agent_version")) if x)
    if task_info:
        st.caption(f"Run task / agent_version: `{task_info}`")

    decisions = sorted({str(r.get("decision")) for r in step_rows if r.get("decision") is not None})
    c1, c2 = st.columns(2)
    with c1:
        selected_decisions = st.multiselect("Filter by `decision`", options=decisions, default=decisions)
    with c2:
        keyword = st.text_input("Search lemma, lemma_id, seed, mode, or note", value="").strip().lower()

    matched_steps: list[tuple[int, dict[str, Any]]] = []
    for idx, step in enumerate(step_rows, start=1):
        d_val = str(step.get("decision", ""))
        if decisions and selected_decisions and d_val not in selected_decisions:
            continue
        if keyword and keyword not in json.dumps(step, ensure_ascii=False).lower():
            continue
        matched_steps.append((idx, step))

    if not matched_steps:
        st.caption(f"Showing 0 of {len(step_rows)} steps.")
        return

    page_size_options = list(dict.fromkeys([50, 100, 250, len(matched_steps)]))
    page_size = st.selectbox(
        "Steps per page",
        options=page_size_options,
        index=0 if len(matched_steps) > 50 else len(page_size_options) - 1,
        format_func=lambda n: f"All ({len(matched_steps)})" if n == len(matched_steps) else str(n),
    )
    total_pages = max(1, (len(matched_steps) + page_size - 1) // page_size)
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)

    start_idx = (page_num - 1) * page_size
    end_idx = min(start_idx + page_size, len(matched_steps))
    visible_steps = matched_steps[start_idx:end_idx]

    st.caption(
        f"Showing {start_idx + 1}–{end_idx} of {len(matched_steps)} matched steps "
        f"({len(step_rows)} total)."
    )

    for step_num, step in visible_steps:
        parts = [f"Step {step_num}", f"decision: `{step.get('decision', '—')}`"]
        for key in ("lemma_id", "lemma", "seed", "mode", "group"):
            if step.get(key) is not None and step.get(key) != "":
                parts.append(f"{key}: `{step.get(key)}`")
        with st.expander(" | ".join(parts), expanded=False):
            st.json(step)


# Render sentence translations side by side (including repair fields when present).
def _render_translations_page(run_dir: Path, cfg: dict[str, Any]) -> None:
    st.subheader("Translations (`translations.jsonl`)")
    _render_interpretation_guide("translations")
    trans_rows = _load_jsonl(run_dir / "translations.jsonl")
    if not trans_rows:
        st.info(f"No `translations.jsonl` records found in `{run_dir}`.")
        return

    prompt_ver = cfg.get("prompt_version")
    has_lex = cfg.get("lexicon")
    if prompt_ver or has_lex is not None:
        st.caption(f"Config hints — `prompt_version`: `{prompt_ver}`, `lexicon`: `{has_lex}`")

    has_repair = any(
        any(k in r for k in ("hyp_first", "not_russian_first", "not_russian_left"))
        for r in trans_rows
    )

    empty_hyp_count = sum(1 for r in trans_rows if not str(r.get("hyp") or "").strip())
    if empty_hyp_count:
        st.warning(f"{empty_hyp_count} of {len(trans_rows)} rows have empty `hyp`.")

    filter_query = st.text_input("Filter by id, verse_id, manuscript, cu, ref, or hyp", value="").strip().lower()
    formatted_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(trans_rows):
        if filter_query and filter_query not in json.dumps(row, ensure_ascii=False).lower():
            continue
        item: dict[str, Any] = {
            "id": row.get("id", f"row_{idx}"),
            "verse_id": row.get("verse_id", ""),
            "source_manuscript": row.get("source_manuscript", ""),
            "group": row.get("group", ""),
            "cu": row.get("cu", ""),
            "ref": row.get("ref", ""),
        }
        if has_repair:
            item["hyp_first"] = row.get("hyp_first", "")
            item["not_russian_first"] = row.get("not_russian_first", "")
            item["not_russian_left"] = row.get("not_russian_left", "")
        item["hyp"] = row.get("hyp", "")
        formatted_rows.append(item)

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
        if has_repair:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown("**`cu` (Source)**")
                st.write(chosen.get("cu", ""))
            with c2:
                st.markdown("**`ref` (Reference)**")
                st.write(chosen.get("ref", ""))
            with c3:
                st.markdown("**`hyp_first` (Before repair)**")
                st.write(chosen.get("hyp_first", "") or "*empty*")
                if chosen.get("not_russian_first") != "":
                    st.caption(f"not_russian_first: `{chosen.get('not_russian_first')}`")
            with c4:
                st.markdown("**`hyp` (After repair)**")
                st.write(chosen.get("hyp", "") or "*empty*")
                if chosen.get("not_russian_left") != "":
                    st.caption(f"not_russian_left: `{chosen.get('not_russian_left')}`")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**`cu` (Source)**")
                st.write(chosen.get("cu", ""))
            with c2:
                st.markdown("**`ref` (Reference)**")
                st.write(chosen.get("ref", ""))
            with c3:
                st.markdown("**`hyp` (Hypothesis)**")
                st.write(chosen.get("hyp", "") or "*empty*")


# Render optional reports and comparison JSON files if present in the run directory.
def _render_extra_reports(run_dir: Path) -> None:
    report_path = run_dir / "report.txt"
    compare_files = sorted(run_dir.glob("compare_*.json"))
    score_extras = [
        name
        for name in (
            "lexicon_scores.json",
            "lexicon_scores_test.json",
            "meaning_scores.json",
            "meaning_scores_test.json",
        )
        if (run_dir / name).exists() and (run_dir / name).stat().st_size > 0
    ]
    if not report_path.exists() and not compare_files and not score_extras:
        return

    with st.expander("Reports, Score Files & Comparisons", expanded=False):
        for name in score_extras:
            payload = _load_json(run_dir / name)
            st.markdown(f"**`{name}`**")
            if "meaning_scores" in name and isinstance(payload, dict):
                all_stats = payload.get("all") if isinstance(payload.get("all"), dict) else {}
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("content_words", payload.get("content_words", "—"))
                m2.metric("with_meaning", payload.get("with_meaning", "—"))
                m3.metric("per_word", all_stats.get("per_word", "—"))
                m4.metric("per_verse", all_stats.get("per_verse", "—"))
            with st.expander(f"Full JSON: {name}", expanded=False):
                st.json(payload)
        for cmp_path in compare_files:
            payload = _load_json(cmp_path)
            st.markdown(f"**`{cmp_path.name}`**")
            with st.expander(f"Full JSON: {cmp_path.name}", expanded=False):
                st.json(payload)
        if report_path.exists() and report_path.stat().st_size > 0:
            st.markdown("**`report.txt`**")
            st.text(report_path.read_text(encoding="utf-8", errors="replace"))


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
        fallback_scores = {}
        if not scores:
            for alt_name in (
                "lexicon_scores.json",
                "lexicon_scores_test.json",
                "meaning_scores.json",
                "meaning_scores_test.json",
            ):
                alt_data = _load_json(run_dir / alt_name)
                if alt_data:
                    fallback_scores[alt_name] = alt_data

        if scores:
            scores_label = "Scores Summary (`scores.json`) — present"
        elif fallback_scores:
            names = ", ".join(fallback_scores.keys())
            scores_label = f"Scores Summary ({names}) — present"
        else:
            scores_label = "Scores Summary (`scores.json`) — empty/missing"

        with st.expander(scores_label, expanded=False):
            if scores:
                st.json(scores)
            elif fallback_scores:
                for alt_name, alt_data in fallback_scores.items():
                    st.markdown(f"**`{alt_name}`**")
                    st.json(alt_data)
            else:
                st.caption("No `scores.json`, `lexicon_scores.json`, or `meaning_scores.json` data in this run.")

        page = st.radio(
            "View",
            options=[
                "Sentence Analysis",
                "Lexicon, Endings & Meanings",
                "Agent Steps & Tool Calls",
                "Translations",
            ],
        )

    _render_run_files_banner(run_dir)
    _render_extra_reports(run_dir)

    if page == "Sentence Analysis":
        _render_sentence_page(run_dir, cfg)
    elif page == "Lexicon, Endings & Meanings":
        _render_lexicon_and_endings_page(run_dir)
    elif page == "Agent Steps & Tool Calls":
        _render_steps_and_tools_page(run_dir, cfg)
    elif page == "Translations":
        _render_translations_page(run_dir, cfg)


if __name__ == "__main__":
    main()