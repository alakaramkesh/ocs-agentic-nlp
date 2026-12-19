"""Export the ending patterns that an agent run saved in its store (lexicon.db) to endings.jsonl, so that
they can be read without the database (lexicon.db is not in git): by the results explorer
(interface/app.py) and by anyone reading the repository.

    python -m agents.export_endings run-2026-12-16-03 run-2026-12-17-01
    python -m agents.export_endings --all          # every run in results/ that has a lexicon.db

One line per pattern: ending_id, endings (the list; "" is the zero ending), ending (as stored, "|"-separated),
upos, lemma_class (the paradigm, "like рещи"), feats, examples, other_stems (how many other stems take at
least 60% of these endings, from the evidence), evidence_ids, confidence, updated_at.
The database is opened read-only; nothing in it changes.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python agents/export_endings.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import run_baseline as rb  # noqa: E402


def read_endings(db_path):
    db = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute("SELECT * FROM endings ORDER BY ending_id").fetchall()
    except sqlite3.OperationalError:          # a store without an endings table
        rows = []
    out = []
    for r in rows:
        evidence = json.loads(r["evidence_ids_json"] or "[]")
        stems = next((e.split(":", 1)[1] for e in evidence if str(e).startswith("stems:")), None)
        out.append({"ending_id": r["ending_id"], "endings": r["ending"].split("|"), "ending": r["ending"],
                    "upos": r["upos"], "lemma_class": r["lemma_class"], "feats": r["feats"],
                    "examples": json.loads(r["examples_json"] or "[]"),
                    "other_stems": int(stems) if stems and stems.isdigit() else stems,
                    "evidence_ids": evidence, "confidence": r["confidence"], "updated_at": r["updated_at"]})
    db.close()
    return out


def export(run_dir):
    rows = read_endings(run_dir / "lexicon.db")
    (run_dir / "endings.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8")
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export an agent run's ending patterns to endings.jsonl.")
    ap.add_argument("run_ids", nargs="*", help="agent runs, e.g. run-2026-12-16-03")
    ap.add_argument("--all", action="store_true", help="every run in results/ that has a lexicon.db")
    args = ap.parse_args(argv)
    runs = sorted(d.name for d in rb.RESULTS_DIR.iterdir() if (d / "lexicon.db").exists()) if args.all else args.run_ids
    if not runs:
        print("Give one or more run IDs, or --all.")
        return 2
    status = 0
    for run in runs:
        run_dir = rb.RESULTS_DIR / run
        if not (run_dir / "lexicon.db").exists():
            print(f"{run}: no lexicon.db (the store is not in git; it is only on the laptop that ran the agent).")
            status = 2
            continue
        print(f"{run}: {export(run_dir)} ending patterns -> results/{run}/endings.jsonl")
    return status


if __name__ == "__main__":
    sys.exit(main())
