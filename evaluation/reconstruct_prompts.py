"""Rebuild the exact prompts of baseline runs made before prompts were saved in raw.jsonl.

The prompt of a baseline run depends only on the prompt version, the sentence's words,
the few-shot example IDs and, for a retry, the previous answer and its error. All of
these are in config.json and raw.jsonl, so the prompts can be rebuilt exactly as long
as the run used the prompt version that is in run_baseline.py now.

    python -m evaluation.reconstruct_prompts            # every run that needs it
    python -m evaluation.reconstruct_prompts run-2026-12-11-03

Writes results/<run ID>/prompts_reconstructed.jsonl. Existing files are never changed.
"""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python evaluation/reconstruct_prompts.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import run_baseline as rb  # noqa: E402
from evaluation import score as sc  # noqa: E402


def needs_reconstruction(run_dir):
    raw = run_dir / "raw.jsonl"
    if not raw.exists() or (run_dir / "prompts_reconstructed.jsonl").exists():
        return False
    first = json.loads(raw.read_text(encoding="utf-8").splitlines()[0])
    return "prompt" not in first["attempts"][0]


def reconstruct(run_dir, train=None):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config["prompt_version"] != rb.PROMPT_VERSION:
        raise SystemExit(f"{run_dir.name} used prompt {config['prompt_version']}, "
                         f"but run_baseline.py now has {rb.PROMPT_VERSION}: cannot rebuild it exactly.")
    gold = sc.load_gold(rb.UD_DIR / f"cu_proiel-ud-{config['split']}.conllu")
    if config["fewshot_ids"] and train is None:
        train = sc.load_gold(rb.UD_DIR / "cu_proiel-ud-train.conllu")
    examples = [train[sid] for sid in config["fewshot_ids"]]
    lines = []
    for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        forms = [w["form"] for w in gold[rec["sent_id"]]["words"]]
        feedback = None
        for attempt in rec["attempts"]:
            prompt = rb.build_prompt(forms, examples, feedback)
            lines.append({"sent_id": rec["sent_id"], "attempt": attempt["attempt"],
                          "system_prompt": rb.SYSTEM_PROMPT, "prompt": prompt, "reconstructed": True})
            # a retry prompt quotes the previous answer and what was wrong with it
            feedback = (attempt.get("output", ""), attempt["error"]) if attempt.get("error") and "output" in attempt else None
    out = run_dir / "prompts_reconstructed.jsonl"
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    return out, len(lines), train


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    runs = [rb.RESULTS_DIR / r for r in argv] if argv else sorted(rb.RESULTS_DIR.glob("run-*"))
    train = None
    for run_dir in runs:
        if not needs_reconstruction(run_dir):
            print(f"{run_dir.name}: nothing to do (prompts already saved, or already rebuilt)")
            continue
        out, n, train = reconstruct(run_dir, train)
        print(f"{run_dir.name}: {n} prompts written to {out.relative_to(rb.REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
