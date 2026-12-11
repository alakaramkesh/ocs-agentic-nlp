"""Make the fixed evaluation samples .

Every model, and every iteration of the agent, is scored on the same sentences:

    evaluation/samples/dev_300.txt    300 dev sentences, scored after each iteration
    evaluation/samples/test_500.txt   500 test sentences, scored only twice (baselines, final run)

Each sample is stratified by manuscript: every manuscript gets the same share of
the sample as it has in the split, so the biblical / non-biblical balance is kept.
Codex Zographensis, Matthew 6 is left out of test (same rule as score.py).

"""

import argparse
import random
import sys
from collections import OrderedDict
from pathlib import Path

if __package__ in (None, ""):  
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.score import load_gold  

REPO = Path(__file__).resolve().parent.parent
UD_DIR = REPO / "data" / "raw" / "ud"
OUT_DIR = REPO / "evaluation" / "samples"
SEED = 42
SAMPLES = [  # (split, number of sentences)
    ("dev", 300),
    ("test", 500),
]


def manuscript_of(source):
    return (source or "").split(",")[0].strip() or "unknown"


def allocate(group_sizes, n):
    """Split n between groups in proportion to their sizes (largest remainder method).

    The result always sums to exactly n. Ties go to the group whose name sorts first.
    """
    total = sum(group_sizes.values())
    if not 0 < n <= total:
        raise ValueError(f"cannot draw {n} sentences from {total}")
    exact = {g: n * size / total for g, size in group_sizes.items()}
    counts = {g: int(x) for g, x in exact.items()}
    leftover = n - sum(counts.values())
    by_remainder = sorted(exact, key=lambda g: (-(exact[g] - counts[g]), g))
    for g in by_remainder[:leftover]:
        counts[g] += 1
    return counts


def stratified_sample(sentences, n, seed=SEED):
    """sentences: {sent_id: {"source": ...}} in file order -> list of n sent_ids in file order."""
    groups = OrderedDict()
    for sid, sent in sentences.items():
        groups.setdefault(manuscript_of(sent["source"]), []).append(sid)
    counts = allocate({g: len(ids) for g, ids in groups.items()}, n)
    rng = random.Random(seed)
    chosen = set()
    for g in sorted(groups):  # fixed order, so the result never depends on dict order
        chosen.update(rng.sample(groups[g], counts[g]))
    return [sid for sid in sentences if sid in chosen]


def summary(sentences, ids):
    """{manuscript: (sentences, words)} for the chosen ids, plus totals."""
    rows = OrderedDict()
    for sid in ids:
        ms = manuscript_of(sentences[sid]["source"])
        s, w = rows.get(ms, (0, 0))
        rows[ms] = (s + 1, w + len(sentences[sid]["words"]))
    return rows


def render(split, n, gold_file, sentences, ids, seed=SEED):
    rows = summary(sentences, ids)
    words = sum(w for _, w in rows.values())
    lines = [
        f"# Fixed evaluation sample: {n} sentences ({words} words) from UD {split} ({gold_file})",
        f"# Stratified by manuscript, seed {seed}. Made with evaluation/make_samples.py; do not edit by hand.",
    ]
    if split == "test":
        lines.append("# Codex Zographensis, Matthew 6 is left out (near-copy of a training chapter).")
    for ms, (s, w) in sorted(rows.items()):
        lines.append(f"#   {ms}: {s} sentences, {w} words")
    return "\n".join(lines + list(ids)) + "\n"


def build(ud_dir=UD_DIR, seed=SEED):
    """-> {filename: file text} for every sample, plus printable summaries."""
    files, reports = {}, []
    for split, n in SAMPLES:
        gold_file = f"cu_proiel-ud-{split}.conllu"
        path = Path(ud_dir) / gold_file
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: python data/download_ud.py")
        sentences = load_gold(path)
        ids = stratified_sample(sentences, n, seed)
        files[f"{split}_{n}.txt"] = render(split, n, gold_file, sentences, ids, seed)
        reports.append((split, n, summary(sentences, ids)))
    return files, reports


def print_reports(reports):
    for split, n, rows in reports:
        words = sum(w for _, w in rows.values())
        print(f"\n{split}: {n} sentences, {words} words")
        for ms, (s, w) in sorted(rows.items()):
            print(f"  {ms:<24} {s:>4} sentences {w:>6} words")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="don't write anything; check the files in evaluation/samples match")
    args = ap.parse_args(argv)

    files, reports = build()
    print_reports(reports)

    if args.check:
        bad = [name for name, text in files.items()
               if not (OUT_DIR / name).exists()
               or (OUT_DIR / name).read_text(encoding="utf-8") != text]
        if bad:
            print(f"\nNOT reproducible: {', '.join(bad)} differ from what the script makes.")
            return 1
        print("\nOK: the committed samples are exactly what the script makes.")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (OUT_DIR / name).write_text(text, encoding="utf-8")
        print(f"\nWrote {(OUT_DIR / name).relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
