"""Compare two annotation runs on the sentences they share: lemma (normalized and strict), UPOS and
FEATS of each, and the difference (first run minus second) with a paired bootstrap 95% interval
(1,000 resamples of whole sentences, seed 12345, the same resampling as score.py's intervals).

    python -m evaluation.compare_runs run-2026-12-23-01 run-2026-12-16-04 --confirm-test

Both runs must be on the same split. Writes results/<first run>/compare_<second run>.json.
"""

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python evaluation/compare_runs.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import score as sc  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
UD_DIR = REPO / "data" / "raw" / "ud"
RESULTS_DIR = REPO / "results"
METRICS = ["lemma_norm", "lemma_strict", "upos", "feats_all"]


def load_run(run, results_dir):
    run_dir = Path(results_dir) / run
    config_path, pred_path = run_dir / "config.json", run_dir / "predictions.jsonl"
    if not config_path.exists() or not pred_path.exists():
        raise SystemExit(f"No annotation run {run} in {results_dir}/ (config.json and predictions.jsonl needed).")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    preds, _ = sc.load_predictions(pred_path)
    return config, preds


def per_sentence_counts(gold, preds, ids):
    """{sent_id: {metric: [correct, total]}}; a sentence without a prediction counts as all wrong."""
    return {sid: sc.score_sentence(gold[sid]["words"], preds.get(sid, [])) for sid in ids}


def accuracy(counts, ids, metric):
    c = sum(counts[s][metric][0] for s in ids)
    t = sum(counts[s][metric][1] for s in ids)
    return c / t if t else 0.0


def paired(a_counts, b_counts, ids, metric, resamples=1000, seed=12345):
    """Difference a - b on `ids` and its 95% percentile interval, resampling whole sentences."""
    rng = random.Random(seed)
    pairs = [(a_counts[s][metric], b_counts[s][metric]) for s in ids]
    diffs = []
    for _ in range(resamples):
        ca = cb = ta = tb = 0
        for _ in range(len(pairs)):
            (pca, pta), (pcb, ptb) = pairs[rng.randrange(len(pairs))]
            ca, ta, cb, tb = ca + pca, ta + pta, cb + pcb, tb + ptb
        diffs.append((ca / ta if ta else 0.0) - (cb / tb if tb else 0.0))
    diffs.sort()
    return [diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]]


def compare(gold, a_preds, b_preds, ids, resamples=1000):
    a_counts = per_sentence_counts(gold, a_preds, ids)
    b_counts = per_sentence_counts(gold, b_preds, ids)
    out = {}
    for m in METRICS:
        a, b = accuracy(a_counts, ids, m), accuracy(b_counts, ids, m)
        lo, hi = paired(a_counts, b_counts, ids, m, resamples)
        out[m] = {"first": round(a, 4), "second": round(b, 4), "difference": round(a - b, 4),
                  "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("first", help="run ID, e.g. run-2026-12-23-01")
    ap.add_argument("second", help="run ID to subtract")
    ap.add_argument("--confirm-test", action="store_true", help="needed when the runs are on the test split")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--results", default=str(RESULTS_DIR), help=argparse.SUPPRESS)
    ap.add_argument("--ud-dir", default=str(UD_DIR), help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    a_config, a_preds = load_run(args.first, args.results)
    b_config, b_preds = load_run(args.second, args.results)
    split = a_config.get("split", "dev")
    if b_config.get("split", "dev") != split:
        raise SystemExit("The two runs are on different splits.")
    if split == "test" and not args.confirm_test:
        print("Both runs are on the test sample. If you only compare finished runs, add --confirm-test.")
        return 2
    gold = sc.load_gold(Path(args.ud_dir) / f"cu_proiel-ud-{split}.conllu")
    b_ids = set(b_config["sent_ids"])
    ids = [s for s in a_config["sent_ids"] if s in b_ids]
    if not ids:
        raise SystemExit("The two runs share no sentences.")
    result = {"first": args.first, "second": args.second, "split": split, "sentences": len(ids),
              "words": sum(len(gold[s]["words"]) for s in ids), "resamples": args.resamples, "seed": 12345,
              "metrics": compare(gold, a_preds, b_preds, ids, args.resamples)}

    print(f"{args.first} minus {args.second}: {split}, {result['sentences']} shared sentences, "
          f"{result['words']} words")
    print(f"{'':22}{'first':>8}{'second':>8}{'diff':>8}   95% interval")
    for m, r in result["metrics"].items():
        lo, hi = r["ci95"]
        print(f"{sc.LABELS[m]:22}{100 * r['first']:8.2f}{100 * r['second']:8.2f}{100 * r['difference']:+8.2f}"
              f"   {100 * lo:+.2f} to {100 * hi:+.2f}")
    out = Path(args.results) / args.first / f"compare_{args.second}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten to results/{args.first}/compare_{args.second}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
