"""Lucy's audit of the agent's artefacts (task M1-A9): a fixed sample of lexicon entries and the
whole endings table, as two tables she can read and label.

    python -m agents.audit_sheet run-2026-12-16-03            # 100 entries, seed 42

Writes, in results/<run ID>/:
    audit_entries.csv   100 random entries the agent decided on (entries that are only Lucy's
                        own sketch are left out), with their forms, features, the agent's decision
                        and note, and example sentences; then empty columns for Lucy's labels
    audit_endings.csv   every row of the endings table, with empty columns for her labels
    audit_lucy.xlsx     the same two tables for Lucy, ready to fill in: a "How to audit" tab,
                        dropdowns in the label columns (yellow), wrapped text, frozen headers
                        (needs  pip install openpyxl; without it only the two .csv files are written)

The sample is fixed (seed 42, entries sorted by lemma ID before sampling), so the same entries
come out every time and the audit can be compared across agent versions that keep the entries.
"""

import argparse
import csv
import json
import random
import sqlite3
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python agents/audit_sheet.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import run_baseline as rb  # noqa: E402
from tools.ud_loader import UDLoader  # noqa: E402

SEED = 42
ENTRY_LABELS = ["Grouping OK?", "Lemma OK?", "POS OK?", "Features OK?", "Main error", "Correct lemma / POS", "Comment"]
ENDING_LABELS = ["Pattern OK?", "Main error", "Comment"]
DECISIONS = {"accept": "accepted", "accepted_after_revision": "accepted after revision",
             "accept_weak": "kept as weak", "rejected": "rejected"}


def sentence_texts(ids):
    """Text of the training sentences an entry cites as evidence (words only)."""
    loader = UDLoader()
    sents = loader.to_agent_view(loader.load_file(rb.UD_DIR / "cu_proiel-ud-train.conllu", split="train"))
    wanted = set(ids)
    return {s.sent_id: s.text for s in sents if s.sent_id in wanted}


def shorten(text, form, width=14):
    """The words around the first occurrence of the form."""
    words = text.split()
    pos = next((i for i, w in enumerate(words) if form in w), 0)
    lo, hi = max(0, pos - width // 2), pos + width // 2
    return ("… " if lo else "") + " ".join(words[lo:hi]) + (" …" if hi < len(words) else "")


def entry_rows(run_dir, n=100, seed=SEED):
    lexicon = [json.loads(line) for line in (run_dir / "lexicon.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = [json.loads(line) for line in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {}
    for s in steps:
        if s.get("lemma_id"):
            by_id.setdefault(s["lemma_id"], []).append(s)
    decided = sorted((e for e in lexicon if any(a.get("source", "agent") == "agent" for a in e["form_analyses"])),
                     key=lambda e: e["lemma_id"])
    sample = sorted(random.Random(seed).sample(decided, min(n, len(decided))), key=lambda e: e["lemma_id"])
    evidence = [a["evidence"][0].split(":", 1)[1] for e in sample for a in e["form_analyses"][:3] if a.get("evidence")]
    texts = sentence_texts(evidence)
    rows = []
    for i, e in enumerate(sample, 1):
        forms = [a for a in e["form_analyses"]]
        agent_forms = [a for a in forms if a.get("source", "agent") == "agent"]
        seed_forms = [a for a in forms if a.get("source") == "seed"]
        examples = []
        for a in agent_forms[:3]:
            if a.get("evidence"):
                sid = a["evidence"][0].split(":", 1)[1]
                if sid in texts:
                    examples.append(f"{a['form']}: {shorten(texts[sid], a['form'])}")
        decisions = [DECISIONS.get(s["decision"], s["decision"]) for s in by_id.get(e["lemma_id"], [])]
        notes = [s.get("note", "") for s in by_id.get(e["lemma_id"], []) if s.get("note")]
        rows.append({
            "#": i, "Lemma ID": e["lemma_id"], "Lemma": e["lemma"], "POS": e["upos"],
            "Forms the agent put here (features)": "\n".join(f"{a['form']}  {a.get('feats') or '_'}" for a in agent_forms),
            "Forms from Lucy's sketch": ", ".join(a["form"] for a in seed_forms),
            "Agent's decision": "; ".join(decisions) or "(merged)", "Confidence": round(float(e.get("confidence", 0)), 2),
            "Agent's note": " / ".join(notes)[:300],
            "Example sentences (train)": "\n".join(examples),
            **{label: "" for label in ENTRY_LABELS}})
    return rows, len(decided)


def ending_rows(run_dir):
    db = sqlite3.connect(run_dir / "lexicon.db")
    db.row_factory = sqlite3.Row
    rows = []
    for i, r in enumerate(db.execute("SELECT * FROM endings ORDER BY ending_id"), 1):
        support = next((x.split(":", 1)[1] for x in json.loads(r["evidence_ids_json"] or "[]") if x.startswith("stems:")), "")
        support = int(support) if support.isdigit() else support
        rows.append({"#": i, "Ending ID": r["ending_id"], "Endings": "  ".join("-" + e if e else "-∅" for e in r["ending"].split("|")),
                     "POS": r["upos"], "Paradigm": r["lemma_class"],
                     "Example forms": ", ".join(json.loads(r["examples_json"] or "[]")),
                     "Other stems with this pattern": support, "Confidence": round(float(r["confidence"] or 0), 2),
                     **{label: "" for label in ENDING_LABELS}})
    db.close()
    return rows


HOW_TO = [
    "Audit of the agent's lexicon {run} (task M1-A9)",
    "",
    "Entries: {n} random entries that the agent decided on (seed 42; entries that are only your own sketch are left out).",
    "For each entry, read the forms the agent put together and their example sentences, then fill the yellow columns:",
    "  • Grouping OK? — are all these forms forms of the same word? (no = a form belongs to another word)",
    "  • Lemma OK? — is the lemma the treebank's citation form (nominative singular, infinitive)?",
    "  • POS OK? and Features OK? — are the part of speech and each form's features right?",
    "  • Main error — the most important problem, if any; Correct lemma / POS and Comment — free text.",
    "Endings: every ending pattern the agent saved. Pattern OK? — do these endings belong together in one paradigm like the one named?",
    "",
    "Source: results/{run} (lexicon.jsonl, steps.jsonl, lexicon.db), made with agents/audit_sheet.py.",
]
ENTRY_ORDER = ["#", "Lemma", "POS", "Forms the agent put here (features)", "Example sentences (train)", *ENTRY_LABELS,
               "Forms from Lucy's sketch", "Agent's decision", "Confidence", "Agent's note", "Lemma ID"]
ENDING_ORDER = ["#", "Endings", "POS", "Paradigm", "Example forms", *ENDING_LABELS,
                "Other stems with this pattern", "Confidence", "Ending ID"]
WIDTHS = {"#": 5, "Lemma": 14, "POS": 8, "Forms the agent put here (features)": 46, "Example sentences (train)": 52,
          "Main error": 22, "Correct lemma / POS": 18, "Comment": 34, "Forms from Lucy's sketch": 22,
          "Agent's decision": 20, "Agent's note": 50, "Endings": 34, "Paradigm": 18, "Example forms": 46,
          "Other stems with this pattern": 14}
YES_NO = '"yes,no,partly"'
ENTRY_ERRORS = '"wrong grouping,wrong lemma (spelling or citation form),wrong ending analysis,wrong POS,wrong features,other"'
ENDING_ERRORS = '"wrong grouping,endings of different paradigms,wrong POS,other"'


def write_xlsx(path, run_id, entries, endings):
    """Both tables in one workbook for Lucy. -> False if openpyxl is not installed."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        from openpyxl.worksheet.datavalidation import DataValidation
        from openpyxl.worksheet.table import Table, TableStyleInfo
    except ImportError:
        return False
    wb = Workbook()
    ws = wb.active
    ws.title = "How to audit"
    for i, line in enumerate(HOW_TO, 1):
        cell = ws.cell(row=i, column=1, value=line.format(run=run_id, n=len(entries)))
        cell.font = Font(bold=i == 1, size=12 if i == 1 else 10)
    ws.column_dimensions["A"].width = 120
    yellow = PatternFill("solid", fgColor="FFF6D5")

    def table(name, rows, order, labels, lists):
        ws = wb.create_sheet(name)
        ws.append(order)
        for r in rows:
            ws.append([r[k] for k in order])
        last = len(rows) + 1
        for j, col in enumerate(order, 1):
            letter = get_column_letter(j)
            ws.column_dimensions[letter].width = WIDTHS.get(col, 11)
            for i in range(2, last + 1):
                cell = ws.cell(row=i, column=j)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if col in labels:
                    cell.fill = yellow
        for col, options in lists.items():
            letter = get_column_letter(order.index(col) + 1)
            dv = DataValidation(type="list", formula1=options, allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{letter}2:{letter}{last}")
        ws.freeze_panes = "B2"
        t = Table(displayName=name, ref=f"A1:{get_column_letter(len(order))}{last}")
        t.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=False)
        ws.add_table(t)

    table("Entries", entries, ENTRY_ORDER, set(ENTRY_LABELS),
          {"Grouping OK?": YES_NO, "Lemma OK?": YES_NO, "POS OK?": YES_NO, "Features OK?": YES_NO, "Main error": ENTRY_ERRORS})
    if endings:
        table("Endings", endings, ENDING_ORDER, set(ENDING_LABELS), {"Pattern OK?": YES_NO, "Main error": ENDING_ERRORS})
    wb.save(path)
    return True


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit sample of an agent lexicon for Lucy (M1-A9).")
    ap.add_argument("run_id")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args(argv)
    run_dir = rb.RESULTS_DIR / args.run_id
    if not (run_dir / "lexicon.jsonl").exists():
        print(f"No lexicon in results/{args.run_id}/.")
        return 2
    entries, pool = entry_rows(run_dir, args.n)
    write_csv(run_dir / "audit_entries.csv", entries)
    endings = ending_rows(run_dir) if (run_dir / "lexicon.db").exists() else []
    if endings:
        write_csv(run_dir / "audit_endings.csv", endings)
    print(f"{len(entries)} of the {pool} entries the agent decided on (seed {SEED}) -> results/{args.run_id}/audit_entries.csv")
    print(f"{len(endings)} ending patterns -> results/{args.run_id}/audit_endings.csv")
    if write_xlsx(run_dir / "audit_lucy.xlsx", args.run_id, entries, endings):
        print(f"Both, ready for Lucy to fill in -> results/{args.run_id}/audit_lucy.xlsx")
    else:
        print('For the Excel file for Lucy, run  pip install openpyxl  and run this again.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
