"""Score the meanings in an agent lexicon on the dev verses of the parallel corpus (which the agent never sees).

For every content word with a meaning, take the dev verses where one of its forms occurs, and check whether the
verse's Russian translation uses the meaning (a word starting like one of the meaning's Russian words, the same
rough check as the agent's: agents/induce_meanings.py). It is a proxy: a free translation can miss a right
meaning, and a short stem can match by chance; Lucy's audit is the check by hand.

    python -m agents.score_meanings run-2026-12-17-02
    python -m agents.score_meanings run-2026-12-17-02 --compare run-2026-12-17-03     # paired difference, same words
    python -m agents.score_meanings run-2026-12-17-03 --split test --confirm-test      # the final test run

Prints and writes results/<run>/meaning_scores.json:
  per word  (main score)  the average, over words, of the share of their dev verses that agree
  per verse               all agreeing verses / all verses (frequent words weigh more)
and both by part of speech. With --compare: the difference on the words both runs gave a meaning, with a
95% bootstrap interval over words (1,000 resamples).
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):  # allow `python agents/score_meanings.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import induce_meanings as im  # noqa: E402
from evaluation import run_baseline as rb  # noqa: E402


def lexicon_path(run):
    p = Path(run)
    return p if p.suffix == ".jsonl" else rb.RESULTS_DIR / run / "lexicon.jsonl"


def score_words(entries, index):
    """-> {lemma_id: {"lemma", "upos", "agree", "verses"}} for content words with a meaning and dev verses."""
    out = {}
    for e in entries:
        if e.get("upos") not in im.CONTENT_UPOS or not im.meaning_stems(e.get("meaning_ru") or ""):
            continue
        found = index.find({a["key"] for a in e.get("form_analyses", [])})
        verses = sorted({i for ids in found.values() for i in ids})
        if not verses:
            continue
        hits, n = im.support(e["meaning_ru"], [index.verses[i] for i in verses])
        out[e["lemma_id"]] = {"lemma": e["lemma"], "upos": e["upos"], "meaning_ru": e["meaning_ru"], "agree": hits, "verses": n}
    return out


def summary(words):
    def block(ws):
        if not ws:
            return {"words": 0}
        return {"words": len(ws), "verses": sum(w["verses"] for w in ws),
                "per_word": round(100 * sum(w["agree"] / w["verses"] for w in ws) / len(ws), 1),
                "per_verse": round(100 * sum(w["agree"] for w in ws) / sum(w["verses"] for w in ws), 1)}
    by_upos = defaultdict(list)
    for w in words.values():
        by_upos[w["upos"]].append(w)
    return {"all": block(list(words.values())), "by_upos": {u: block(ws) for u, ws in sorted(by_upos.items())}}


def paired(a, b, resamples=1000):
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    diffs = [a[i]["agree"] / a[i]["verses"] - b[i]["agree"] / b[i]["verses"] for i in shared]
    rng = random.Random(12345)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(resamples))
    return {"words": len(shared), "difference": round(100 * sum(diffs) / len(diffs), 1),
            "ci95": [round(100 * boots[int(0.025 * resamples)], 1), round(100 * boots[int(0.975 * resamples) - 1], 1)]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score lexicon meanings on the dev verses of the parallel corpus.")
    ap.add_argument("run_id", help="an agent run with meanings, or a path to a lexicon.jsonl")
    ap.add_argument("--compare", metavar="RUN_ID", help="another run, for a paired difference on shared words")
    ap.add_argument("--parallel", default=str(im.PARALLEL))
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--confirm-test", action="store_true", help="needed with --split test (used once, at the end)")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.confirm_test:
        print("The test verses are used once, for the final run. If that is what you are doing, add --confirm-test.")
        return 2
    index = im.VerseIndex(im.load_verses(args.parallel, args.split))
    runs = [args.run_id] + ([args.compare] if args.compare else [])
    scored = {}
    for run in runs:
        path = lexicon_path(run)
        if not path.exists():
            print(f"No lexicon at {path}.")
            return 2
        entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        scored[run] = (entries, score_words(entries, index))
    entries, words = scored[args.run_id]
    content = [e for e in entries if e.get("upos") in im.CONTENT_UPOS]
    result = {"run": args.run_id, "split": args.split, "dev_verses": len(index.verses), "content_words": len(content),
              "with_meaning": sum(1 for e in content if im.meaning_stems(e.get("meaning_ru") or "")),
              **summary(words), "words": words}
    s = result["all"]
    print(f"{args.run_id}: {result['with_meaning']} of {result['content_words']} content words have a meaning; "
          f"{s['words']} of them occur in the {result['dev_verses']} {args.split} verses.")
    if s["words"]:
        print(f"{args.split.capitalize()} verses whose Russian translation uses the meaning: {s['per_word']}% per word "
              f"(main score), {s['per_verse']}% per verse ({s['verses']} verse occurrences).")
        for upos, b in result["by_upos"].items():
            print(f"  {upos:<6} {b['words']:>4} words   {b['per_word']:>5}% per word   {b['per_verse']:>5}% per verse")
    if args.compare:
        p = paired(words, scored[args.compare][1])
        result["compare"] = {"run": args.compare, **(p or {})}
        if p:
            print(f"\n{args.run_id} minus {args.compare}, on the {p['words']} words both gave a meaning: "
                  f"{p['difference']:+} points per word (95% CI {p['ci95'][0]:+} to {p['ci95'][1]:+}).")
    out_dir = lexicon_path(args.run_id).parent
    if out_dir.is_dir():
        name = "meaning_scores.json" if args.split == "dev" else f"meaning_scores_{args.split}.json"
        (out_dir / name).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved in {out_dir / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
