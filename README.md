# OCS Agentic NLP

An interactive Streamlit explorer and reproducible Docker packaging for inspecting saved Old Church Slavonic (OCS) agentic NLP outputs from `results/<run>/` without running models or requiring a GPU.

## What the Interface Covers

The web UI reads precomputed run artifacts (`JSONL`, `JSON`, optional `report.txt`, and optional SQLite fallback in `data/artefacts.db`) and provides four main views, each with a collapsible **How to interpret this view** guide:

- **Sentence Analysis:** Word-by-word inspection (`word_#`, `lemma`, `upos`, `feats`) from `predictions.jsonl` or `lexicon_predictions.jsonl`, with optional UD/gold joining via `evaluation/score.py` when a `split` is configured.
- **Lexicon, Endings & Meanings:** Searchable tabs for `lexicon.jsonl` (including full entry & `form_analyses` inspection), `endings.jsonl` (or embedded endings), and `meanings.jsonl`.
- **Agent Steps & Tool Calls:** Paginated trace viewer for `steps.jsonl` with `decision` filtering and keyword search.
- **Translations:** Side-by-side inspection of `translations.jsonl` (`id`, `verse_id`, `source_manuscript`, `group`, `cu`, `ref`, `hyp`) with filtering and full-text comparison.
- **Run Metadata & Reports:** Sidebar selectors for run folders, `config.json`, `scores.json`, file-availability banners, and an expandable **Reports, Score Files & Comparisons** panel (`report.txt`, `compare_*.json`, `lexicon_scores.json`, `meaning_scores.json`).

## Repository Layout (Explorer & Packaging)

- `interface/app.py` — Streamlit explorer application.
- `interface/requirements.txt` — Minimal runtime dependencies for the UI (`streamlit`, `pandas`).
- `evaluation/score.py` — Optional UD/gold loader used when joining reference annotations.
- `results/` — Saved run directories (e.g., `run-2026-12-17-04`, `run-2026-12-17-05`, `run-2026-12-15-01`).
- `Dockerfile` — Slim Python image serving Streamlit on port `8501`.
- `docker-compose.yml` — Compose service mounting `./results` read-only at `/app/results:ro`.
- `.dockerignore` — Excludes virtual environments, caches, Git metadata, and large raw inputs from the build context.

## Quick Start (Docker Compose — Recommended)

```bash
git clone <REPO_URL>
cd ocs-agentic-nlp
docker compose up --build
```

Then open http://localhost:8501 in your browser.
To stop and remove the container:

```bash
docker compose down
```

Local fallback (without Docker)

```bash
uv run --with streamlit streamlit run interface/app.py
```

## Team & Contributions

- **Ala [@alakaramkesh](https://github.com/alakaramkesh) — Engineering Lead:**
  - Set up the project structure, dependencies, and data pipeline, including normalization, tokenization, and UD loading.
  - Implemented the artefact storage system, agent tools, MCP server, and structured logging for tracking agent runs and outputs.
  - Built the Streamlit results explorer and packaged the project with Docker, verifying execution on WSL/Ubuntu.
- **Weronika [@wbiegowska](https://github.com/wbiegowska) —  Agents, Experiments & Evaluation Lead:**
  - Built the evaluation harness (fixed dev and test samples; lemma, UPOS and feature scoring with bootstrap confidence intervals; chrF/BLEU translation scoring) and ran the baselines: Qwen3-8B zero- and few-shot and Gemini 4 Hydrogen on the test set, for annotation and translation into Russian.
  - Designed and ran the agent: lexicon induction (v0; v1 seeded with the grammar sketch; v2 with a lemma check and repair), meaning induction from the parallel corpus, and a translation repair step, all calling the tools through the MCP server.
  - Kept the iteration log of every experiment and decision, analysed the errors, and wrote Deliverable 1 (baseline evaluation).
- **Liudmila (@luchia0602) — OCS Linguistic & Data Lead:**
  - Researched and assessed Old Church Slavonic linguistic resources, prepared the seed grammar sketch covering major inflectional patterns and frequent function words, and developed the orthographic normalization specification, documenting variant characters, diacritics, and differences between data sources.
  - Selected, prepared and examined the OCS datasets, contributing to parallel-data cleaning and alignment, source tracking, and the distinction between biblical and non-biblical material for evaluation.
  - Conducted a systematic audit of the agent-generated lexicon and all 193 inflectional-ending patterns against the UD OCS PROIEL treebank, checking lemmas, parts of speech, attested forms, and morphological analyses, and documenting errors, inconsistencies, and ambiguous cases.
