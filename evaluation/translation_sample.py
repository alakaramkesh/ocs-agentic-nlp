"""A fixed sample of test translations, side by side, for Lucy's qualitative analysis.

    python -m evaluation.translation_sample

For a reproducible sample of test verses (25 Gospels and 25 Psalms, drawn with seed 42 from the verses
that every run translated), one row per verse:
  the Old Church Slavonic text, the Russian Synodal reference,
  Qwen's first translation and Qwen's translation after the repair step (final agent, run-2026-12-19-01),
  Gemini's translation (5 examples, run-2026-12-18-03),
  the sentence chrF of each against the reference, and the words the repair check finds not to be
  modern Russian (needs pymorphy3),
  and empty columns for the labels and comments.

Writes analysis/translation_sample_test.csv, .xlsx (if openpyxl is installed) and .json (the settings:
runs, seed, checksums of the input files, so the same sample can be made again). Equal numbers of Gospels
and Psalms, not proportional ones, so that the two can be compared. The runs and sizes can be changed:

    python -m evaluation.translation_sample --per-group 10 --qwen run-2026-12-19-01 --gemini run-2026-12-18-03
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python evaluation/translation_sample.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import run_baseline as rb  # noqa: E402
from evaluation import run_translation as rt  # noqa: E402

OUT_DIR = rb.REPO / "analysis"
SEED = 42
LABELS = ["Qwen: main problem", "Did the repair help?", "Gemini: main problem", "Comment"]
COLUMNS = ["#", "verse_id", "manuscript", "group", "Old Church Slavonic", "Russian reference (Synodal)",
           "Qwen, first translation", "Qwen after repair (final agent)", "Gemini (5 examples)",
           "chrF Qwen first", "chrF Qwen after repair", "chrF Gemini",
           "Not modern Russian (Qwen first)", "Not modern Russian (after repair)"] + LABELS


def load_rows(run):
    path = rb.RESULTS_DIR / run / "translations.jsonl"
    if not path.exists():
        raise SystemExit(f"No translations in results/{run}/.")
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def pick(ids_by_group, per_group, seed=SEED):
    """A fixed random sample of per_group ids from each group (sorted ids, seeded), in a stable order."""
    rng = random.Random(seed)
    chosen = []
    for group in sorted(ids_by_group):
        ids = sorted(ids_by_group[group])
        chosen += sorted(rng.sample(ids, min(per_group, len(ids))))
    return chosen


def sentence_chrf():
    try:
        from sacrebleu.metrics import CHRF
    except ImportError:
        raise SystemExit("sacreBLEU is missing: run  pip install sacrebleu  (with the .venv on).")
    metric = CHRF()
    return lambda hyp, ref: round(metric.sentence_score(hyp or "", [ref]).score, 1)


def build(qwen_run, gemini_run, per_group=25, seed=SEED, known=None):
    qwen, gemini = load_rows(qwen_run), load_rows(gemini_run)
    if not any("hyp_first" in r for r in qwen.values()):
        raise SystemExit(f"{qwen_run} has no first translations (hyp_first): give a run made with --repair.")
    shared = sorted(set(qwen) & set(gemini))
    by_group = {}
    for i in shared:
        by_group.setdefault(qwen[i]["group"], []).append(i)
    chrf = sentence_chrf()
    rows = []
    for n, i in enumerate(pick(by_group, per_group, seed), 1):
        q, g = qwen[i], gemini[i]
        row = {"#": n, "verse_id": q["verse_id"], "manuscript": q["source_manuscript"], "group": q["group"],
               "Old Church Slavonic": q["cu"], "Russian reference (Synodal)": q["ref"],
               "Qwen, first translation": q.get("hyp_first", ""), "Qwen after repair (final agent)": q["hyp"],
               "Gemini (5 examples)": g["hyp"],
               "chrF Qwen first": chrf(q.get("hyp_first", ""), q["ref"]), "chrF Qwen after repair": chrf(q["hyp"], q["ref"]),
               "chrF Gemini": chrf(g["hyp"], q["ref"]),
               "Not modern Russian (Qwen first)": "", "Not modern Russian (after repair)": ""}
        if known is not None:
            row["Not modern Russian (Qwen first)"] = ", ".join(rt.copied_words(q.get("hyp_first", ""), known))
            row["Not modern Russian (after repair)"] = ", ".join(rt.copied_words(q["hyp"], known))
        row.update({label: "" for label in LABELS})
        rows.append(row)
    return rows, by_group


HOW_TO = [
    "Qualitative sample of the final test translations",
    "",
    "Each row is one test verse, translated three ways: Qwen's first translation, Qwen after the agent's repair step",
    "(the final agent: it finds words that are not modern Russian and asks Qwen to translate them), and Gemini with 5 examples.",
    "chrF columns: the sentence score of each translation against the Synodal reference (0-100, higher is closer).",
    "'Not modern Russian': the words the repair check flags (old letters, or unknown to a Russian dictionary).",
    "",
    "Please fill the yellow columns where something is worth saying, for example: words copied from Old Church Slavonic,",
    "a wrong meaning, a word left out or added, grammar, a free but correct translation, or a translation recalled from the Bible.",
    "The sample is fixed (seed 42; see translation_sample_test.json) and can be made again with",
    "python -m evaluation.translation_sample",
]


def write_xlsx(path, rows):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        return False
    wb = Workbook()
    ws = wb.active
    ws.title = "How to read"
    for i, line in enumerate(HOW_TO, 1):
        ws.cell(row=i, column=1, value=line)
    ws["A1"].font = Font(bold=True, size=13)
    ws.column_dimensions["A"].width = 120
    ws = wb.create_sheet("Sample")
    ws.append(COLUMNS)
    for r in rows:
        ws.append([r[c] for c in COLUMNS])
    yellow = PatternFill("solid", fgColor="FFF2CC")
    widths = {"#": 5, "verse_id": 12, "manuscript": 22, "group": 9}
    for j, name in enumerate(COLUMNS, 1):
        letter = ws.cell(row=1, column=j).column_letter
        ws.column_dimensions[letter].width = widths.get(name, 12 if name.startswith("chrF") else 40)
        ws.cell(row=1, column=j).font = Font(bold=True)
        for i in range(1, len(rows) + 2):
            ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True, vertical="top")
            if name in LABELS and i > 1:
                ws.cell(row=i, column=j).fill = yellow
    ws.freeze_panes = "F2"
    wb.save(path)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="A fixed sample of test translations, side by side, for qualitative analysis.")
    ap.add_argument("--qwen", default="run-2026-12-19-01", help="a Qwen translation run made with --repair")
    ap.add_argument("--gemini", default="run-2026-12-18-03")
    ap.add_argument("--per-group", type=int, default=25, help="verses per group (Gospels, Psalms)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(OUT_DIR / "translation_sample_test"), help="output path without extension")
    args = ap.parse_args(argv)
    try:
        known = rt.russian_dictionary()[0].word_is_known
    except SystemExit:
        known = None
        print("pymorphy3 is not installed: the 'Not modern Russian' columns stay empty (pip install pymorphy3).")
    rows, by_group = build(args.qwen, args.gemini, args.per_group, args.seed, known)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    sha = lambda run: hashlib.sha1((rb.RESULTS_DIR / run / "translations.jsonl").read_bytes()).hexdigest()  # noqa: E731
    settings = {"qwen_run": args.qwen, "gemini_run": args.gemini, "per_group": args.per_group, "seed": args.seed,
                "verses_available": {g: len(v) for g, v in sorted(by_group.items())},
                "translations_sha1": {args.qwen: sha(args.qwen), args.gemini: sha(args.gemini)},
                "not_russian_check": "pymorphy3" if known is not None else None,
                "verse_ids": [r["verse_id"] + " @ " + r["manuscript"] for r in rows]}
    out.with_suffix(".json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    xlsx = write_xlsx(out.with_suffix(".xlsx"), rows)
    groups = {g: sum(1 for r in rows if r["group"] == g) for g in sorted(by_group)}
    print(f"{len(rows)} verses ({', '.join(f'{n} {g}' for g, n in groups.items())}) -> {out.with_suffix('.csv')}"
          + (f" and {out.with_suffix('.xlsx')}" if xlsx else " (pip install openpyxl for the .xlsx)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
