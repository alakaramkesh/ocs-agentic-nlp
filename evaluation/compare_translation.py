"""Compare two translation runs on the verses they share: corpus chrF and BLEU of each, the difference
(first run minus second) with a paired bootstrap 95% interval (1,000 resamples of verses, seed 12345),
and the share of verses left untranslated.

    python -m evaluation.compare_translation run-2026-12-18-02 run-2026-12-18-01

Writes results/<first run>/compare_<second run>.json.
"""

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python evaluation/compare_translation.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import run_baseline as rb  # noqa: E402
from evaluation import run_translation as rt  # noqa: E402


def load_rows(run):
    path = rb.RESULTS_DIR / run / "translations.jsonl"
    if not path.exists():
        raise SystemExit(f"No translations in results/{run}/.")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.setdefault(row["id"], row)
    return rows


def paired(a_rows, b_rows, resamples=1000, seed=12345):
    """a_rows, b_rows: lists of rows for the same verses, in the same order -> dict of scores and differences."""
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except ImportError:
        raise SystemExit("sacreBLEU is missing: run  pip install sacrebleu  (with the .venv on).")
    refs = [[r["ref"] for r in a_rows]]
    out = {"verses": len(a_rows)}
    rng = random.Random(seed)
    picks = [[rng.randrange(len(a_rows)) for _ in a_rows] for _ in range(resamples)]
    for name, metric in (("chrF", CHRF()), ("BLEU", BLEU())):
        stats_a = metric._extract_corpus_statistics([r["hyp"] for r in a_rows], refs)
        stats_b = metric._extract_corpus_statistics([r["hyp"] for r in b_rows], refs)

        def corpus(stats, idx):
            return metric._compute_score_from_stats([sum(col) for col in zip(*(stats[i] for i in idx))]).score

        whole = range(len(a_rows))
        a, b = corpus(stats_a, whole), corpus(stats_b, whole)
        diffs = sorted(corpus(stats_a, idx) - corpus(stats_b, idx) for idx in picks)
        out[name] = {"first": round(a, 2), "second": round(b, 2), "difference": round(a - b, 2),
                     "ci95": [round(diffs[int(0.025 * resamples)], 2), round(diffs[int(0.975 * resamples) - 1], 2)]}
    chrf = CHRF()
    out["untranslated_share"] = {
        "first": round(sum(rt.untranslated(chrf, r) for r in a_rows) / len(a_rows), 4),
        "second": round(sum(rt.untranslated(chrf, r) for r in b_rows) / len(b_rows), 4)}
    try:   # words that are not modern Russian, as the repair step counts them (needs pymorphy3)
        known = rt.russian_dictionary()[0].word_is_known
    except SystemExit:
        known = None
    if known is not None:
        out["not_russian_per_verse"] = {
            "first": round(sum(len(rt.copied_words(r["hyp"], known)) for r in a_rows) / len(a_rows), 2),
            "second": round(sum(len(rt.copied_words(r["hyp"], known)) for r in b_rows) / len(b_rows), 2)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired comparison of two translation runs (first minus second).")
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args(argv)
    a, b = load_rows(args.first), load_rows(args.second)
    shared = sorted(set(a) & set(b))
    if not shared:
        print("The two runs have no verse in common.")
        return 2
    result = {"first": args.first, "second": args.second,
              "only_in_first": len(set(a) - set(b)), "only_in_second": len(set(b) - set(a)),
              **paired([a[i] for i in shared], [b[i] for i in shared], args.resamples)}
    print(f"{args.first} minus {args.second}, on the {len(shared)} verses both translated:")
    for name in ("chrF", "BLEU"):
        s = result[name]
        print(f"  {name:<5} {s['first']:6.1f} vs {s['second']:6.1f}   difference {s['difference']:+.1f} "
              f"(95% CI {s['ci95'][0]:+.1f} to {s['ci95'][1]:+.1f})")
    u = result["untranslated_share"]
    print(f"  untranslated {100 * u['first']:.1f}% vs {100 * u['second']:.1f}%")
    if "not_russian_per_verse" in result:
        n = result["not_russian_per_verse"]
        print(f"  words that are not modern Russian, per verse: {n['first']} vs {n['second']}")
    if result["only_in_first"] or result["only_in_second"]:
        print(f"  (left out: {result['only_in_first']} verses only in the first run, {result['only_in_second']} only in the second)")
    out = rb.RESULTS_DIR / args.first / f"compare_{args.second}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
