"""Reading an exported lexicon (lexicon.jsonl) and looking words up in it.

Used by the scoring of the agent's lexicon (agents/score_lexicon.py) and by the
"Qwen + lexicon" condition of the baseline runner (evaluation/run_baseline.py --lexicon).
"""

import json
from pathlib import Path

from evaluation.score import normalize_lemma


def form_key(form):
    """How the agent groups and looks up word forms: lowercase, no titla or other marks,
    Lucy's letter merges (the scorer's cleaning, applied to forms; no annotations involved),
    and letters only, so that "емоу:" and "емоу-ж-е" count as "емоу" and "емоуже"."""
    return "".join(ch for ch in normalize_lemma(form) if ch.isalpha())


def load_lexicon(path):
    """lexicon.jsonl -> {form key: analysis}. When several entries claim the same form
    (homographs such as и 'and' / и 'him'), the one with the highest confidence wins,
    then the one that saw the form most often. A form analysis with its own confidence
    (agent v1: seed forms 1.0, agent forms their own) uses it instead of the entry's."""
    index = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        for a in entry.get("form_analyses", []):
            key = a.get("key") or form_key(a["form"])
            candidate = {"lemma": entry["lemma"], "upos": a.get("upos") or entry["upos"],
                         "feats": a.get("feats") or "_",
                         "confidence": float(a.get("confidence", entry.get("confidence", 0))),
                         "count": int(a.get("count", 0)), "lemma_id": entry.get("lemma_id"),
                         "source": a.get("source", "agent")}
            old = index.get(key)
            if old is None or (candidate["confidence"], candidate["count"]) > (old["confidence"], old["count"]):
                index[key] = candidate
    return index
