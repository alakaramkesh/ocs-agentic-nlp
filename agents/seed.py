"""Lucy's seed (task M1-A7): a grammar sketch of the most frequent function words, written by the linguist.

    data/seed/grammar_sketch_v1.txt            Lucy's sketch, unchanged: lemma, UPOS, example forms, features
    data/seed/grammar_sketch_v1_examples.tsv   her 9 example analyses (form, lemma, UPOS, full FEATS)

The sketch is human knowledge given to the system on purpose: it is what makes the "seeded"
condition different from the "pure" one (comparison M2-A7b). Used by evaluation/run_baseline.py
--seed (the "Qwen + seed" condition, prompt v1+seed) and, later, by the seeded agent.

Lucy's note: the same lemma can have different parts of speech, so the hints give the UPOS as the
usual one and the model decides from the sentence.
"""

import hashlib
from pathlib import Path

from agents.lexicon import form_key

REPO = Path(__file__).resolve().parent.parent

SEED_HEADER = ("Some words of this sentence are in a grammar sketch that a linguist wrote for the most frequent "
               "words. Its lemmas follow the treebank's conventions and are reliable. The part of speech it gives "
               "is the usual one: decide from the sentence, because the same word can be another part of speech "
               "in context.")


def examples_path(path):
    path = Path(path)
    return path.with_name(path.stem + "_examples.tsv")


def load_seed(path):
    """-> {"rows": [row], "index": {form key: row}, "examples": [example], "clashes": {key: [lemmas]}}
    row: {"lemma", "upos", "forms", "feats_note"}; example: {"form", "lemma", "upos", "feats"}."""
    rows, index, clashes = [], {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < 4 or parts[0] == "Lemma" or not parts[0]:
            continue  # section titles, column headers, empty lines
        row = {"lemma": parts[0], "upos": parts[1], "forms": [f.strip() for f in parts[2].split(",") if f.strip()],
               "feats_note": parts[3]}
        rows.append(row)
        for form in row["forms"]:
            key = form_key(form)
            if key in index and index[key] is not row:
                clashes.setdefault(key, [index[key]["lemma"]]).append(row["lemma"])
                continue  # the first row keeps the form
            index[key] = row
    examples = []
    ex_path = examples_path(path)
    if ex_path.exists():
        lines = ex_path.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) >= 4:
                examples.append(dict(zip(["form", "lemma", "upos", "feats"], [p.strip() for p in parts[:4]])))
    return {"rows": rows, "index": index, "examples": examples, "clashes": clashes}


def seed_info(path):
    """What config.json records about the seed."""
    path = Path(path).resolve()
    seed = load_seed(path)
    ex = examples_path(path)

    def show(q):
        return str(q.relative_to(REPO)) if REPO in q.parents else str(q)
    return {"path": show(path), "sha1": hashlib.sha1(path.read_bytes()).hexdigest(),
            "examples_path": show(ex) if ex.exists() else None,
            "examples_sha1": hashlib.sha1(ex.read_bytes()).hexdigest() if ex.exists() else None,
            "rows": len(seed["rows"]), "forms": len(seed["index"]), "examples": len(seed["examples"])}


def seed_hints(forms, seed):
    """The hint block for one sentence (numbered like the sentence), or None if no word is in the sketch."""
    lines = []
    for i, form in enumerate(forms, 1):
        row = seed["index"].get(form_key(form))
        if row is None:
            continue
        line = f"{i}. {form} → lemma {row['lemma']}; usually {row['upos']}"
        if row["feats_note"] and row["feats_note"] != "_":
            line += f"; features: {row['feats_note']}"
        lines.append(line)
    if not lines:
        return None
    parts = [SEED_HEADER]
    if seed["examples"]:
        parts.append("Example analyses from the sketch:\n" + "\n".join(
            f"{e['form']} → lemma {e['lemma']}, {e['upos']}, {e['feats']}" for e in seed["examples"]))
    parts.append("Words of this sentence in the sketch:\n" + "\n".join(lines))
    return "\n\n".join(parts)
