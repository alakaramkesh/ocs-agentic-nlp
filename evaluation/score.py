"""Score lemmas, part-of-speech tags and grammatical features against UD.

Implements the evaluation protocol (S-2), sections 2-5:
- lemma accuracy, strict (exact match) and normalized (both lemmas cleaned first)
- UPOS accuracy
- FEATS accuracy: all features correct, and accuracy per feature (Case, Number, ...)
- every score overall, on the biblical subset and on the non-biblical subset
- a sentence without a usable prediction counts as all wrong; it is never dropped
- Codex Zographensis, Matthew 6 is left out (near-copy of Marianus Matthew 6 in train),
  the same rule as tools/ud_loader.py

Usage (from the repository folder, with the .venv activated):
    python evaluation/score.py --gold data/raw/ud/cu_proiel-ud-dev.conllu --pred runs/my_run.jsonl
    python evaluation/score.py --gold ... --pred ... --ids samples/dev_300.txt \
        --bootstrap 1000 --out results/my_run.json

Prediction file: JSON Lines, one sentence per line, words in the gold order:
    {"sent_id": "50671", "words": [{"lemma": "не", "upos": "ADV", "feats": "_"}, ...]}
"feats" may be a UD string ("Case=Nom|Number=Sing"), a dict, or "_" / "" / null.

Only the Python standard library is used, so other scripts (the evaluation
harness, the baselines, the agent) can import this module directly:
    from evaluation.score import load_gold, load_predictions, score
"""

import argparse
import datetime as dt
import json
import random
import sys
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------------------
# Lemma normalization (protocol section 3)
# Applied to BOTH the predicted and the gold lemma before the "normalized"
# comparison. The strict score ignores it. Letter mapping to be confirmed by
# Member 1; see evaluation/README.md for examples and open questions.
# ---------------------------------------------------------------------------
NORMALIZATION_VERSION = "v1-draft"

LETTER_MAP = {
    # variant letters -> the spelling UD lemmas use (confirmed by Member 1, 12 Dec 2026: see evaluation/README.md)
    "і": "и", "ꙇ": "и",          # ї becomes і once its diaeresis is removed
    "ꙙ": "ѧ",
    "ꙁ": "з",
    "ы": "ꙑ",
    "ѹ": "оу", "ꙋ": "оу",
    # Latin look-alikes -> Cyrillic (a few UD lemmas contain them by mistake, e.g. "четꙑрe")
    "a": "а", "c": "с", "e": "е", "i": "и", "k": "к", "o": "о",
    "p": "р", "s": "ѕ", "x": "х", "y": "у",
}

# Characters dropped after mapping: compound separators "дъва.десѧти",
# abbreviation brackets "христ(ос)ъ", apostrophe-like signs and the payerok.
DROP_CHARS = set(".()'ʼꙿ")

# Gold lemmas that are unfinished annotations: those words are left out of the
# lemma scores (and counted in the report), but still count for UPOS and FEATS.
UNSCORABLE_GOLD_LEMMAS = {"FIXME"}

# Features scored one by one (protocol section 4).
FEATURES = ["Case", "Number", "Gender", "Person", "Tense", "Mood", "Voice", "VerbForm"]

# Subsets (protocol section 2), by the manuscript named in the "# source" comment.
BIBLICAL = {"Codex Marianus", "Codex Zographensis", "Psalterium Sinaiticum"}
NON_BIBLICAL = {"Codex Suprasliensis", "Kiev Missal"}

# Sentences never scored (protocol section 1). Only in the test file, so the rule is safe everywhere.
EXCLUDED_SOURCES = {"Codex Zographensis, Matthew 6"}

MAIN_METRICS = ["lemma_norm", "lemma_strict", "upos", "feats_all"]


def normalize_lemma(lemma):
    """Lowercase, remove titla and other diacritics, map variant letters, drop conventions."""
    text = unicodedata.normalize("NFD", (lemma or "").strip().casefold())
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("M"))
    text = "".join(LETTER_MAP.get(ch, ch) for ch in text)
    return "".join(ch for ch in text if ch not in DROP_CHARS)


def gold_lemma_is_scorable(lemma):
    return lemma not in UNSCORABLE_GOLD_LEMMAS and "?" not in lemma


def parse_feats(value):
    """UD FEATS (string, dict, "_", "" or None) -> {feature: value}, values sorted if several."""
    if value is None:
        return {}
    if isinstance(value, dict):
        items = value.items()
    else:
        value = str(value).strip()
        if value in ("", "_"):
            return {}
        items = (part.split("=", 1) for part in value.split("|") if "=" in part)
    feats = {}
    for name, val in items:
        name, val = str(name).strip(), str(val).strip()
        if name and val not in ("", "_"):
            feats[name] = ",".join(sorted(val.split(",")))
    return feats


def subset_of(source):
    manuscript = (source or "").split(",")[0].strip()
    if manuscript in BIBLICAL:
        return "biblical"
    if manuscript in NON_BIBLICAL:
        return "non_biblical"
    return "other"


# ---------------------------------------------------------------------------
# Reading files
# ---------------------------------------------------------------------------
def parse_conllu(text):
    """CoNLL-U text -> {sent_id: {"source", "subset", "words": [{form, lemma, upos, feats}]}}."""
    sentences, meta, words = {}, {}, []

    def flush():
        if words:
            sid = meta.get("sent_id")
            if meta.get("source", "").strip() in EXCLUDED_SOURCES:
                return
            if sid is None:
                raise ValueError("a sentence has no '# sent_id' comment")
            sentences[sid] = {"source": meta.get("source", ""),
                              "subset": subset_of(meta.get("source", "")),
                              "words": list(words)}

    for line in text.splitlines():
        line = line.rstrip("\n")
        if not line.strip():
            flush()
            meta, words = {}, []
        elif line.startswith("#"):
            if "=" in line:
                key, val = line[1:].split("=", 1)
                meta[key.strip()] = val.strip()
        else:
            cols = line.split("\t")
            if len(cols) < 6 or "-" in cols[0] or "." in cols[0]:
                continue  # multiword tokens and empty nodes are not scored
            words.append({"form": cols[1], "lemma": cols[2], "upos": cols[3],
                          "feats": parse_feats(cols[5])})
    flush()
    return sentences


def load_gold(path):
    return parse_conllu(Path(path).read_text(encoding="utf-8"))


def load_predictions(path):
    """JSON Lines -> ({sent_id: [word dicts]}, stats). Unusable lines are counted, not fatal."""
    preds, stats = {}, {"invalid_lines": 0, "duplicate_ids": 0}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            sid = str(obj["sent_id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            stats["invalid_lines"] += 1
            continue
        if sid in preds:
            stats["duplicate_ids"] += 1  # the first prediction for a sentence is kept
            continue
        words = obj.get("words")
        if obj.get("failed") or not isinstance(words, list):
            words = []  # a failed answer: every word of the sentence counts as wrong
        preds[sid] = words
    return preds, stats


def load_ids(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_sentence(gold_words, pred_words):
    """Counts {metric: [correct, total]} for one sentence. Missing words count as wrong."""
    counts = {m: [0, 0] for m in ["lemma_strict", "lemma_norm", "upos", "feats_all"]}
    counts.update({"feat_" + f: [0, 0] for f in FEATURES})
    counts["unscorable_lemmas"] = [0, 0]
    for i, gold in enumerate(gold_words):
        pred = pred_words[i] if i < len(pred_words) and isinstance(pred_words[i], dict) else {}
        p_lemma = str(pred.get("lemma") or "")
        p_upos = str(pred.get("upos") or "").strip().upper()
        p_feats = parse_feats(pred.get("feats"))

        if gold_lemma_is_scorable(gold["lemma"]):
            counts["lemma_strict"][1] += 1
            counts["lemma_norm"][1] += 1
            if p_lemma.strip() == gold["lemma"]:
                counts["lemma_strict"][0] += 1
            if normalize_lemma(p_lemma) == normalize_lemma(gold["lemma"]):
                counts["lemma_norm"][0] += 1
        else:
            counts["unscorable_lemmas"][0] += 1

        counts["upos"][1] += 1
        counts["upos"][0] += p_upos == gold["upos"]
        counts["feats_all"][1] += 1
        counts["feats_all"][0] += p_feats == gold["feats"]
        for f in FEATURES:
            counts["feat_" + f][1] += 1
            counts["feat_" + f][0] += p_feats.get(f) == gold["feats"].get(f)
    return counts


def _accuracy(correct, total):
    return round(correct / total, 4) if total else None


def _aggregate(per_sentence, sids):
    totals = {}
    for sid in sids:
        for metric, (c, t) in per_sentence[sid].items():
            acc = totals.setdefault(metric, [0, 0])
            acc[0] += c
            acc[1] += t
    unscorable = totals.pop("unscorable_lemmas", [0, 0])[0]
    out = {m: {"accuracy": _accuracy(c, t), "correct": c, "total": t} for m, (c, t) in totals.items()}
    return out, unscorable


def bootstrap_ci(per_sentence, sids, metric, n_resamples=1000, seed=12345):
    """95% percentile interval for one metric, resampling whole sentences."""
    rng = random.Random(seed)
    pairs = [per_sentence[s][metric] for s in sids]
    values = []
    for _ in range(n_resamples):
        c = t = 0
        for _ in range(len(pairs)):
            pc, pt = pairs[rng.randrange(len(pairs))]
            c += pc
            t += pt
        values.append(c / t if t else 0.0)
    values.sort()
    return [round(values[int(0.025 * n_resamples)], 4), round(values[int(0.975 * n_resamples) - 1], 4)]


def score(gold, predictions, ids=None, bootstrap=0):
    """Score predictions against gold sentences. Returns a JSON-ready dict."""
    if ids is None:
        ids = list(gold)
    unknown = [sid for sid in ids if sid not in gold]
    if unknown:
        raise ValueError(f"{len(unknown)} ids are not in the gold file, e.g. {unknown[:3]}")
    id_set = set(ids)

    per_sentence, missing, length_mismatch = {}, 0, 0
    for sid in ids:
        gold_words = gold[sid]["words"]
        pred_words = predictions.get(sid)
        if pred_words is None:
            missing += 1
            pred_words = []
        elif len(pred_words) != len(gold_words):
            length_mismatch += 1
        per_sentence[sid] = score_sentence(gold_words, pred_words)

    subsets = {"overall": ids,
               "biblical": [s for s in ids if gold[s]["subset"] == "biblical"],
               "non_biblical": [s for s in ids if gold[s]["subset"] == "non_biblical"]}
    result = {"subsets": {}, "checks": {
        "sentences": len(ids),
        "words": sum(len(gold[s]["words"]) for s in ids),
        "missing_predictions": missing,
        "length_mismatches": length_mismatch,
        "predictions_not_in_eval_set": len([s for s in predictions if s not in id_set]),
    }}
    for name, sids in subsets.items():
        if not sids:
            continue
        metrics, unscorable = _aggregate(per_sentence, sids)
        result["subsets"][name] = {"sentences": len(sids),
                                   "words": sum(len(gold[s]["words"]) for s in sids),
                                   "unscorable_gold_lemmas": unscorable,
                                   "metrics": metrics}
    if bootstrap:
        result["bootstrap_95ci_overall"] = {
            m: bootstrap_ci(per_sentence, ids, m, bootstrap) for m in MAIN_METRICS}
    return result


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
LABELS = {"lemma_norm": "Lemma (normalized)", "lemma_strict": "Lemma (strict)",
          "upos": "UPOS", "feats_all": "FEATS, all correct"}


def print_report(result):
    names = [n for n in ["overall", "biblical", "non_biblical"] if n in result["subsets"]]
    subs = result["subsets"]
    print(f"{'':24}" + "".join(f"{n:>16}" for n in names))
    print(f"{'Sentences / words':24}" + "".join(
        f"{str(subs[n]['sentences']) + ' / ' + str(subs[n]['words']):>16}" for n in names))
    metrics = MAIN_METRICS + ["feat_" + f for f in FEATURES]
    for m in metrics:
        label = LABELS.get(m, "  " + m[5:] if m.startswith("feat_") else m)
        row = ""
        for n in names:
            acc = subs[n]["metrics"][m]["accuracy"]
            row += f"{(f'{acc:.2%}' if acc is not None else '-'):>16}"
        print(f"{label:24}{row}")
        if m == "feats_all":
            print("Per feature:")
    if "bootstrap_95ci_overall" in result:
        print("\n95% confidence intervals (overall, bootstrap over sentences):")
        for m, (lo, hi) in result["bootstrap_95ci_overall"].items():
            print(f"  {LABELS[m]:22} {lo:.2%} – {hi:.2%}")
    c = result["checks"]
    print(f"\nChecks: {c['missing_predictions']} sentences without a prediction (scored as wrong), "
          f"{c['length_mismatches']} with the wrong number of words, "
          f"{c['predictions_not_in_eval_set']} predictions outside the evaluation set, "
          f"{subs['overall']['unscorable_gold_lemmas']} gold lemmas left out (FIXME or '?').")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gold", required=True, help="UD CoNLL-U file with the correct answers")
    ap.add_argument("--pred", required=True, help="predictions, JSON Lines")
    ap.add_argument("--ids", help="file with the sent_ids to evaluate, one per line (default: all)")
    ap.add_argument("--bootstrap", type=int, default=0, help="resamples for 95%% intervals, e.g. 1000")
    ap.add_argument("--out", help="write the full results as JSON to this file")
    args = ap.parse_args(argv)

    gold = load_gold(args.gold)
    predictions, read_stats = load_predictions(args.pred)
    ids = load_ids(args.ids) if args.ids else None
    result = score(gold, predictions, ids, args.bootstrap)
    result["checks"].update(read_stats)
    result["meta"] = {"gold": args.gold, "pred": args.pred, "ids": args.ids,
                      "normalization": NORMALIZATION_VERSION,
                      "scored_at": dt.datetime.now().isoformat(timespec="seconds")}
    print_report(result)
    if read_stats["invalid_lines"] or read_stats["duplicate_ids"]:
        print(f"Prediction file: {read_stats['invalid_lines']} unreadable lines, "
              f"{read_stats['duplicate_ids']} duplicate sent_ids (first kept).")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Results written to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
