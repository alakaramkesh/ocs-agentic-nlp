"""Score an agent's lexicon on the dev sample: the "lexicon alone" row of the results table.

    python -m agents.score_lexicon run-2026-12-14-01
    python -m agents.score_lexicon run-2026-12-17-01 --split test --confirm-test     # the final test run

Each word of the 300 dev sentences is looked up (by its cleaned form) in the run's lexicon.jsonl:
- found: the lexicon's lemma, part of speech and features are the answer;
- not found: the word is copied (lemma = word, UPOS = NOUN, no features), as in the reference floor.

It reports the coverage (share of dev words found), the accuracy on the words found, and the
accuracy on all words, comparable with every other run. Writes results/<run ID>/lexicon_scores.json
and lexicon_predictions.jsonl (with --split test: lexicon_scores_test.json, lexicon_predictions_test.jsonl).
Only this evaluation code reads the dev (or test) annotations.
"""

import argparse
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

if __package__ in (None, ""):  # allow `python agents/score_lexicon.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.lexicon import form_key, load_lexicon  # noqa: E402
from evaluation import run_baseline as rb  # noqa: E402
from evaluation import score as sc  # noqa: E402

LABELS = {"lemma_norm": "Lemma (normalized)", "lemma_strict": "Lemma (strict)",
          "upos": "UPOS", "feats_all": "FEATS, all correct"}


def copy_word(form):
    return {"lemma": form, "upos": "NOUN", "feats": "_"}


def predict(gold, ids, index):
    """-> ({sent_id: words}, [(gold word, predicted word, found?)])"""
    preds, pairs = {}, []
    for sid in ids:
        words = []
        for g in gold[sid]["words"]:
            hit = index.get(form_key(g["form"]))
            p = {"lemma": hit["lemma"], "upos": hit["upos"], "feats": hit["feats"]} if hit else copy_word(g["form"])
            words.append(p)
            pairs.append((g, p, hit is not None))
        preds[sid] = words
    return preds, pairs


def accuracy_on(pairs):
    """Accuracy of the main metrics over a list of (gold word, predicted word) pairs."""
    totals = {m: [0, 0] for m in sc.MAIN_METRICS}
    for g, p in pairs:
        counts = sc.score_sentence([g], [p])
        for m in sc.MAIN_METRICS:
            totals[m][0] += counts[m][0]
            totals[m][1] += counts[m][1]
    return {m: (c / t if t else None) for m, (c, t) in totals.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score an agent lexicon on the dev sample (lexicon alone).")
    ap.add_argument("run_id", help="the agent run, e.g. run-2026-12-14-01 (or a path to a lexicon.jsonl)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--confirm-test", action="store_true", help="needed with --split test (used once, at the end)")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.confirm_test:
        print("The test sample is used once for the baselines and once for the final run.\n"
              "If that is what you are doing, add --confirm-test.")
        return 2
    path = Path(args.run_id)
    if not path.suffix == ".jsonl":
        path = rb.RESULTS_DIR / args.run_id / "lexicon.jsonl"
    if not path.exists():
        print(f"No lexicon at {path}.")
        return 2
    out_dir = path.parent

    index = load_lexicon(path)
    gold = sc.load_gold(rb.UD_DIR / f"cu_proiel-ud-{args.split}.conllu")
    ids = sc.load_ids(rb.SAMPLES_DIR / rb.SAMPLE_FILES[args.split])
    suffix = "" if args.split == "dev" else f"_{args.split}"
    preds, pairs = predict(gold, ids, index)
    floor = sc.score(gold, {s: [copy_word(w["form"]) for w in gold[s]["words"]] for s in ids}, ids=ids)
    result = sc.score(gold, preds, ids=ids)
    found = [(g, p) for g, p, hit in pairs if hit]
    coverage = len(found) / len(pairs)
    on_found = accuracy_on(found)
    copy_on_found = accuracy_on([(g, copy_word(g["form"])) for g, _ in found])

    summary = {"lexicon": str(path), "split": args.split, "entries_forms": len(index), "dev_words": len(pairs),
               "dev_words_found": len(found), "coverage": round(coverage, 4),
               "accuracy_on_found_words": on_found, "copy_floor_on_found_words": copy_on_found,
               "overall": {m: result["subsets"]["overall"]["metrics"][m]["accuracy"] for m in sc.MAIN_METRICS},
               "copy_floor_overall": {m: floor["subsets"]["overall"]["metrics"][m]["accuracy"] for m in sc.MAIN_METRICS},
               "full_report": result}
    (out_dir / f"lexicon_scores{suffix}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"lexicon_predictions{suffix}.jsonl").write_text(
        "".join(json.dumps({"sent_id": s, "words": preds[s]}, ensure_ascii=False) + "\n" for s in ids), encoding="utf-8")

    pct = lambda x: f"{100 * x:.1f}%" if x is not None else "-"  # noqa: E731
    print(f"Lexicon: {path}  ({len(index)} forms)")
    print(f"{args.split.capitalize()} sample: {len(pairs)} words, {len(found)} found in the lexicon = coverage {pct(coverage)}\n")
    print(f"{'':24}{'on words found':>18}{'(copying them)':>16}{'all words':>12}{'(copy floor)':>14}")
    for m in sc.MAIN_METRICS:
        print(f"{LABELS[m]:24}{pct(on_found[m]):>18}{pct(copy_on_found[m]):>16}"
              f"{pct(summary['overall'][m]):>12}{pct(summary['copy_floor_overall'][m]):>14}")
    buf = StringIO()
    with redirect_stdout(buf):
        sc.print_report(result)
    print("\nFull report, all words (words not found are copied):\n" + buf.getvalue())
    print(f"Saved to {out_dir}/lexicon_scores{suffix}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
