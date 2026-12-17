"""Agent v2: check the lemmas of an agent lexicon against the corpus, and let Qwen repair them.

v2 changes one thing from v1: after the lexicon is built, every entry the agent made (not Lucy's
own sketch) goes through two checks:

  1. attested   the lemma is a word of the training corpus (a dictionary form such as дьнь, ити
                or обрѣсти occurs in the text; день or идти do not)
  2. infinitive a verb's lemma ends in -ти or -щи, the treebank's convention for verbs

When a check fails, the agent gathers evidence (the corpus words closest to the lemma, with their
counts and an example sentence through Ala's MCP corpus search) and asks Qwen to give the lemma
again or keep it. A new lemma is saved only if it passes the checks; the store keeps the history.

    python -m agents.check_lexicon run-2026-12-16-03                 # checks v1's lexicon -> new run
    python -m agents.check_lexicon --resume run-2026-12-17-05         # after a stop

Writes results/<new run ID>/: config.json, steps.jsonl (one line per checked entry: the checks,
the evidence, the prompt, the answer, the decision), lexicon.db (a copy of the source lexicon,
then repaired) and lexicon.jsonl (score it with agents/score_lexicon.py, use it as hints with
evaluation/run_baseline.py --lexicon). The grouping of forms stays exactly the source's.

Data rules: as the agent's: the words of UD train, the 5 fixed annotated examples; and the
infinitive rule, general Old Church Slavonic grammar that the agent's prompt already states.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # allow `python agents/check_lexicon.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import induce_lexicon as il  # noqa: E402
from agents.lexicon import form_key  # noqa: E402
from agents.mcp_tools import McpArtefactTools, McpConnection, McpCorpus  # noqa: E402
from evaluation import run_baseline as rb  # noqa: E402
from tools.artefact_store import ArtefactStore  # noqa: E402
from tools.artefact_tools import ArtefactTools  # noqa: E402
from tools.corpus_search import CorpusSearch  # noqa: E402
from tools.model_client import UnifiedModelClient  # noqa: E402
from tools.run_logger import RunLogger  # noqa: E402
from tools.ud_loader import UDLoader  # noqa: E402

AGENT_VERSION = "v2-checked"
PROMPT_VERSION = "check-v1"
CHECK_TAG = "check:v2"
MAX_CANDIDATES = 12
EXAMPLES_SHOWN = 4
VERB_ENDINGS = ("ти", "щи")


# ---------------------------------------------------------------------------
# The checks and the evidence (training words only)
# ---------------------------------------------------------------------------
def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def failed_checks(index, lemma, upos):
    """-> list of the checks the lemma fails: "attested", "infinitive"."""
    key = form_key(lemma)
    failed = []
    if key not in index.count:
        failed.append("attested")
    if upos in ("VERB", "AUX") and not key.endswith(VERB_ENDINGS):
        failed.append("infinitive")
    return failed


def candidates(index, lemma, upos, form_keys, max_n=MAX_CANDIDATES):
    """Corpus words that could be the lemma: close spellings of it (1-2 letters off, closest and most
    frequent first), and, for a verb, infinitives that start like its forms, listed first. -> [key]"""
    key = form_key(lemma)
    near = []
    if len(key) >= 2:
        near = [k for k in index.starting_with(key[:1]) if k != key and abs(len(k) - len(key)) <= 2]
        near = [k for d, _, k in sorted((edit_distance(key, k), -index.count[k], k) for k in near) if d <= 2]
    if upos in ("VERB", "AUX"):
        stem = il._common_prefix(form_keys) if len(form_keys) > 1 else (form_keys[0] if form_keys else key)
        stem = stem[:max(3, len(stem) - 1)] if len(stem) >= 3 else key[:3]
        infinitives = sorted((k for k in index.starting_with(stem) if k.endswith(VERB_ENDINGS)),
                             key=lambda k: (-index.count[k], k))
        ordered = [k for k in near if k.endswith(VERB_ENDINGS)] + infinitives + [k for k in near if not k.endswith(VERB_ENDINGS)]
    else:
        ordered = near
    seen, result = set(), []
    for k in ordered:
        if k not in seen:
            seen.add(k)
            result.append(k)
    return result[:max_n]


CHECK_TEXT = {
    "attested": "your lemma «{lemma}» does not occur anywhere in the corpus. Dictionary forms usually do, "
                "spelled as the manuscripts spell them.",
    "infinitive": "your lemma «{lemma}» is not an infinitive, but the part of speech is {upos}: "
                  "the lemma of a verb is its infinitive, ending in -ти or -щи.",
}

TASK = """You built this entry of an Old Church Slavonic lexicon from a corpus without annotations:

Lemma: «{lemma}» ({upos})
Forms: {forms}

A check against the corpus failed: {problems}

Words of the corpus that could be the lemma (word: occurrences; example):
{candidates}

Give the lemma of these forms as the treebank writes it: the dictionary form (nouns: nominative singular;
verbs, including participles: infinitive), in lowercase, without titla or other diacritics, spelled as the
corpus spells it. It may be one of the words above, or another one. If you are sure your lemma is right,
keep it. You may also correct the part of speech."""

FORMAT = """Answer with one JSON object of this form:
{"lemma": "...", "upos": "...", "confidence": 0.0, "note": "..."}"""


def build_prompt(entry, problems, cand_lines, examples):
    forms = ", ".join(f"{a['form']} ({a.get('feats') or '_'})" for a in entry["form_analyses"])
    parts = [TASK.format(lemma=entry["lemma"], upos=entry["upos"], forms=forms, problems=" Also, ".join(problems),
                         candidates="\n".join(cand_lines) or "(none found)")]
    block = il.examples_block(examples)
    if block:
        parts.append(block)
    parts.append(FORMAT)
    return "\n\n".join(parts)


def answer_schema():
    return {"type": "object", "properties": {"lemma": {"type": "string"}, "upos": {"type": "string", "enum": rb.UPOS_TAGS},
                                             "confidence": {"type": "number"}, "note": {"type": "string"}},
            "required": ["lemma", "upos", "confidence", "note"]}


def parse_answer(text):
    data = rb.extract_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("lemma"), str) or not data["lemma"].strip():
        raise ValueError("no lemma in the answer")
    upos = str(data.get("upos", "")).strip().upper()
    if upos not in rb.UPOS_TAGS:
        raise ValueError(f"unknown part of speech {upos!r}")
    return {"lemma": data["lemma"].strip(), "upos": upos, "note": str(data.get("note", ""))[:300]}


# ---------------------------------------------------------------------------
# One entry
# ---------------------------------------------------------------------------
def agent_entries(entries):
    """Entries the agent made alone: Lucy's words (and forms the agent added to them) keep her lemma."""
    return [e for e in entries if e["form_analyses"]
            and all(a.get("source", "agent") == "agent" for a in e["form_analyses"])]


class Checker:
    def __init__(self, index, corpus, tools, client, examples, logger=None):
        self.index, self.corpus, self.tools, self.client = index, corpus, tools, client
        self.examples, self.logger = examples, logger

    def evidence(self, keys):
        lines = []
        for i, k in enumerate(keys):
            spelling = self.index.spelling(k)
            line = f"- {spelling}: {self.index.count[k]}"
            if i < EXAMPLES_SHOWN:
                hits = self.corpus.search(spelling, match_mode="exact", use_normalized=True, limit=1)
                if hits:
                    words = hits[0].sentence_text.split()
                    pos = next((j for j, w in enumerate(words) if form_key(w) == k), 0)
                    line += "; «" + " ".join(words[max(0, pos - 6): pos + 6]) + "»"
            lines.append(line)
        return lines

    def ask(self, prompt):
        resp = self.client.generate(prompt, system_prompt=il.SYSTEM_PROMPT, temperature=0.0, max_tokens=800,
                                    extra_params={"format": answer_schema()})
        return resp.text

    def process(self, entry):
        record = {"lemma_id": entry["lemma_id"], "lemma": entry["lemma"], "upos": entry["upos"],
                  "forms": [a["key"] for a in entry["form_analyses"]]}
        problems = failed_checks(self.index, entry["lemma"], entry["upos"])
        record["failed"] = problems
        if not problems:
            record["decision"] = "passed"
            return record
        keys = candidates(self.index, entry["lemma"], entry["upos"], record["forms"])
        cand_lines = self.evidence(keys)
        prompt = build_prompt(entry, [CHECK_TEXT[p].format(lemma=entry["lemma"], upos=entry["upos"]) for p in problems],
                              cand_lines, self.examples)
        record.update(candidates=[self.index.spelling(k) for k in keys], prompt=prompt, attempts=[])
        answer = None
        for attempt in (1, 2):
            started = time.perf_counter()
            try:
                text = self.ask(prompt)
                answer = parse_answer(text)
                record["attempts"].append({"attempt": attempt, "output": text, "seconds": round(time.perf_counter() - started, 1)})
                break
            except rb.ModelUnavailable:
                raise
            except Exception as exc:  # unusable answer or server error: one more try
                record["attempts"].append({"attempt": attempt, "error": f"{type(exc).__name__}: {exc}",
                                           "seconds": round(time.perf_counter() - started, 1)})
        if answer is None:
            record["decision"] = "no answer (kept)"
            return record
        record.update(new_lemma=answer["lemma"], new_upos=answer["upos"], note=answer["note"])
        if form_key(answer["lemma"]) == form_key(entry["lemma"]) and answer["upos"] == entry["upos"]:
            record["decision"] = "kept by the model"
            return record
        still = failed_checks(self.index, answer["lemma"], answer["upos"])
        if still:
            record.update(decision="revision fails the checks too (kept)", still_failed=still)
            return record
        self.save(entry, answer)
        record["decision"] = "revised"
        return record

    def save(self, entry, answer):
        analyses = [dict(a, upos=answer["upos"]) for a in entry["form_analyses"]]
        evidence = sorted(set(entry.get("evidence_ids") or []) | {CHECK_TAG})
        self.tools.add_or_update_lexicon(
            lemma=answer["lemma"], lemma_id=entry["lemma_id"], upos=answer["upos"], feats=entry.get("feats") or "_",
            meaning_ru=entry.get("meaning_ru") or "", meaning_en=entry.get("meaning_en") or "",
            attested_forms=[a["form"] for a in analyses], form_analyses=analyses,
            confidence=float(entry.get("confidence") or 0), evidence_ids=evidence)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def parse_args(argv):
    ap = argparse.ArgumentParser(description="Agent v2: check and repair the lemmas of an agent lexicon.")
    ap.add_argument("source", nargs="?", help="the agent run whose lexicon is checked, e.g. run-2026-12-16-03")
    ap.add_argument("--resume", metavar="RUN_ID")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--tools", choices=["mcp", "direct"], default="mcp")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--max-entries", type=int, default=0, help="stop after N checked entries (quick test)")
    return ap.parse_args(argv)


def main(argv=None, transport=None):
    args = parse_args(argv)
    if not args.resume and not args.source:
        print("Give the agent run to check, e.g.  python -m agents.check_lexicon run-2026-12-16-03")
        return 2
    logger = RunLogger(run_id=args.resume, logs_dir=rb.LOGS_DIR)
    run_dir = rb.RESULTS_DIR / logger.run_id
    if args.resume:
        if not (run_dir / "config.json").exists():
            print(f"No run {args.resume} in results/.")
            return 2
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        print(f"Resuming {logger.run_id}; its settings come from config.json.")
    else:
        source = rb.RESULTS_DIR / args.source
        if not (source / "lexicon.db").exists():
            print(f"No lexicon.db in results/{args.source}/ (the agent's store; it is not in git, only on the laptop that ran it).")
            return 2
        example_ids, _ = il.fixed_examples(args.shots)
        config = {"run_id": logger.run_id, "task": "lexicon check and repair (agent v2)", "agent_version": AGENT_VERSION,
                  "prompt_version": PROMPT_VERSION, "system_prompt": il.SYSTEM_PROMPT,
                  "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "source_run": args.source, "source_lexicon_sha1": hashlib.sha1((source / "lexicon.jsonl").read_bytes()).hexdigest(),
                  "checks": ["attested", "infinitive"], "max_candidates": MAX_CANDIDATES,
                  "model": args.model, "host": args.host.rstrip("/"), "think": False, "temperature": 0.0, "seed": rb.SEED,
                  "num_ctx": 16384, "shots": args.shots, "fewshot_ids": example_ids, "tools": args.tools,
                  "data": "UD train, words only (UDLoader.to_agent_view)",
                  "model_info": rb.ollama_info(args.host.rstrip("/"), args.model) if transport is None else {}}
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / "lexicon.db", run_dir / "lexicon.db")    # the source run stays as it was
        (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.log_run_start(config)

    loader = UDLoader()
    sentences = loader.to_agent_view(loader.load_file(rb.UD_DIR / "cu_proiel-ud-train.conllu", split="train"))
    index = il.FormIndex(sentences)
    _, examples = il.fixed_examples(config["shots"])
    conn = store = None
    if config.get("tools") == "mcp":
        print("Starting Ala's MCP tool server (it loads the training words; a few seconds)...")
        conn = McpConnection(db_path=run_dir / "lexicon.db", logs_dir=rb.LOGS_DIR / "mcp" / logger.run_id)
        corpus, tools = McpCorpus(conn, logger), McpArtefactTools(conn, logger)
    else:
        corpus = CorpusSearch(sentences, logger=logger)
        store = ArtefactStore(run_dir / "lexicon.db")
        tools = ArtefactTools(store, logger=logger)
    sink = {}
    client = UnifiedModelClient(model=config["model"], provider="local", timeout_seconds=args.timeout, logger=logger,
                                transport=transport or rb.ollama_transport(config["host"], False, config["num_ctx"],
                                                                           rb.SEED, args.timeout, sink))
    checker = Checker(index, corpus, tools, client, examples, logger)
    try:
        return _run(args, config, logger, run_dir, checker, tools)
    finally:
        if conn is not None:
            conn.close()
        if store is not None:
            store.close()


def _run(args, config, logger, run_dir, checker, tools):
    steps_path = run_dir / "steps.jsonl"
    done = {json.loads(line)["lemma_id"] for line in steps_path.read_text(encoding="utf-8").splitlines()} if steps_path.exists() else set()
    todo = [e for e in agent_entries(tools.search_lexicon()) if e["lemma_id"] not in done]
    to_ask = sum(1 for e in todo if failed_checks(checker.index, e["lemma"], e["upos"]))
    print(f"{logger.run_id}: agent {AGENT_VERSION}, checking the lexicon of {config['source_run']}: "
          f"{len(todo)} agent entries to check, {to_ask} fail a check and go back to {config['model']}.\n")
    started, n = time.perf_counter(), 0
    try:
        for entry in todo:
            if args.max_entries and n >= args.max_entries:
                break
            t0 = time.perf_counter()
            record = checker.process(entry)
            record["seconds"] = round(time.perf_counter() - t0, 1)
            rb.append_jsonl(steps_path, record)
            n += 1
            if record["decision"] != "passed":
                change = f"→ {record.get('new_lemma')} ({record.get('new_upos')})" if record.get("new_lemma") else ""
                print(f"  {entry['lemma']:<14} {entry['upos']:<5} fails: {', '.join(record['failed']):<21} "
                      f"{change:<24} {record['decision']}   {record['seconds']:.0f} s", flush=True)
    except rb.ModelUnavailable as exc:
        il.export_lexicon(tools, run_dir / "lexicon.jsonl")
        print(f"\nStopped: {exc}\nNothing is lost. Continue with:  python -m agents.check_lexicon --resume {logger.run_id}")
        logger.log_run_end(status="stopped", summary={"reason": str(exc)})
        return 1
    except KeyboardInterrupt:
        il.export_lexicon(tools, run_dir / "lexicon.jsonl")
        print(f"\nStopped by you. Continue with:  python -m agents.check_lexicon --resume {logger.run_id}")
        logger.log_run_end(status="interrupted")
        return 1
    entries = il.export_lexicon(tools, run_dir / "lexicon.jsonl")
    steps = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines()]
    from collections import Counter
    decisions = Counter(r["decision"] for r in steps)
    elapsed = time.perf_counter() - started
    print(f"\nDone: {len(steps)} agent entries checked, {entries} entries in the lexicon.")
    print("Decisions: " + ", ".join(f"{d} {c}" for d, c in decisions.most_common()))
    print(f"Time: {elapsed / 60:.1f} min. Everything is in results/{logger.run_id}/. "
          f"Score it with:  python -m agents.score_lexicon {logger.run_id}")
    logger.log_run_end(status="completed", total_duration_ms=elapsed * 1000, summary={"decisions": dict(decisions)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
