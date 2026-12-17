"""Agent step 2: give the lexicon's content words a meaning, from the Old Church Slavonic–Russian parallel corpus.

For each entry (nouns, verbs, adjectives, adverbs, proper nouns, numerals) the agent finds the training verses
where its forms occur (Lucy's parallel corpus v3, only verses whose sentences are all in UD train). It shows
Qwen a few of them with their Russian translation and asks for the meaning (meaning_ru, meaning_en). Then it
checks the meaning on the other verses, which Qwen has not seen: does their Russian translation use it?
If it does in fewer than half of them, the agent shows Qwen those verses and asks again; the revision is kept
only if more verses agree with it. The meaning is saved in the lexicon (through Ala's MCP tools), with the
verses it came from as evidence.

    python -m agents.induce_meanings run-2026-12-17-01                      # lexicon of that run -> new run
    python -m agents.induce_meanings run-2026-12-17-01 --max-entries 15     # a short pilot
    python -m agents.induce_meanings --resume run-2026-12-17-02             # continue (after a pilot or a stop)
    python -m agents.induce_meanings run-2026-12-17-01 --mode lemma-only    # comparison: no verses, no check

Writes results/<new run ID>/: config.json, steps.jsonl (per entry: the verses, prompts, answers, the check),
lexicon.db (a copy of the source lexicon, with meanings added), lexicon.jsonl, meanings.jsonl (one line per
entry: the meaning and how many held-out training verses agree with it). Score with agents/score_meanings.py,
on the dev verses, which the agent never sees.

Data rules: the agent reads only training verses (OCS text and Russian translation) and the lexicon's forms.
"""

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # allow `python agents/induce_meanings.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import induce_lexicon as il  # noqa: E402
from agents.lexicon import form_key  # noqa: E402
from agents.mcp_tools import McpArtefactTools, McpConnection  # noqa: E402
from evaluation import run_baseline as rb  # noqa: E402
from tools.artefact_store import ArtefactStore  # noqa: E402
from tools.artefact_tools import ArtefactTools  # noqa: E402
from tools.model_client import UnifiedModelClient  # noqa: E402
from tools.run_logger import RunLogger  # noqa: E402

AGENT_VERSION = "meanings-v1"
PROMPT_VERSION = "meaning-v2"   # v1 (pilot run-2026-12-17-02) gave descriptions such as "отрицательная частица"
MEANING_TAG = "meaning:v1"
PARALLEL = rb.REPO / "data" / "parallel_ocs_ru_v3.jsonl"
CONTENT_UPOS = ("NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM")
UPOS_NAMES = {"NOUN": "noun", "VERB": "verb", "ADJ": "adjective", "ADV": "adverb", "PROPN": "proper noun",
              "NUM": "numeral"}
N_SHOWN = 5        # verses shown to the model
N_CHECK = 8        # held-out verses the meaning is checked on
N_REVISE = 4       # disagreeing verses shown in a revision
REVISE_BELOW = 0.5
MAX_MEANING_WORDS = 3


# ---------------------------------------------------------------------------
# The parallel corpus
# ---------------------------------------------------------------------------
def load_verses(path, split):
    """Verses of one split whose sentences are all in that split -> list of dicts with "keys" (form keys)."""
    verses = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        v = json.loads(line)
        if v.get("split") != split or any(s.get("split") != split for s in v.get("sentence_splits", [])):
            continue
        if not v.get("cu") or not v.get("ru"):
            continue
        verses.append({"verse_id": v["verse_id"], "cu": v["cu"], "ru": v["ru"],
                       "keys": [form_key(w) for w in v["cu"].split()]})
    return verses


class VerseIndex:
    def __init__(self, verses):
        self.verses = verses
        self.by_key = defaultdict(list)
        for i, v in enumerate(verses):
            for k in set(v["keys"]):
                self.by_key[k].append(i)

    def find(self, keys):
        """-> {form key: [verse index]} for the keys that occur."""
        return {k: self.by_key[k] for k in keys if self.by_key.get(k)}


def pick_verses(found, lemma_id, n_shown=N_SHOWN, n_check=N_CHECK):
    """Shown verses spread over the forms (one per form in turn, most frequent form first), then held-out
    check verses from the rest. Fixed for a given entry (seeded by its ID). -> (shown, check) verse indexes."""
    rng = random.Random(f"{rb.SEED}:{lemma_id}")
    pools = []
    for k in sorted(found, key=lambda k: (-len(found[k]), k)):
        pool = list(found[k])
        rng.shuffle(pool)
        pools.append(pool)
    shown, used = [], set()
    while len(shown) < n_shown and any(pools):
        for pool in pools:
            while pool and pool[0] in used:
                pool.pop(0)
            if pool and len(shown) < n_shown:
                used.add(pool[0])
                shown.append(pool.pop(0))
    rest = sorted({i for pool in found.values() for i in pool} - used)
    rng.shuffle(rest)
    return shown, rest[:n_check]


def marked(verse, keys):
    return " ".join(f"[{w}]" if k in keys else w for w, k in zip(verse["cu"].split(), verse["keys"]))


# ---------------------------------------------------------------------------
# Does a Russian translation use the meaning?
# ---------------------------------------------------------------------------
RU_WORD = re.compile(r"[а-яё]+")


def ru_words(text):
    return RU_WORD.findall(text.lower().replace("ё", "е"))


def stem(word):
    """A rough Russian stem, enough to find inflected forms: говорить -> говор, человек -> чело, сын -> сын."""
    word = word.lower().replace("ё", "е")
    if len(word) > 5:
        return word[:max(3, len(word) - 3)]
    return word[:3] if len(word) >= 3 else word


def meaning_stems(meaning_ru):
    """'сказать, говорить' -> ['сказ', 'говор']; for several words in one meaning ('потому что') the longest."""
    stems = []
    for part in str(meaning_ru).split(",")[:MAX_MEANING_WORDS]:
        words = ru_words(part)
        if words:
            stems.append(stem(max(words, key=len)))
    return [s for s in dict.fromkeys(stems) if s]


def agrees(meaning_ru, ru_text):
    """Does the Russian text use the meaning? A word must start with one of its stems (a stem of one or two
    letters, such as не, must be the whole word)."""
    stems = meaning_stems(meaning_ru)
    return any(w.startswith(s) if len(s) >= 3 else w == s for w in ru_words(ru_text) for s in stems)


def support(meaning_ru, verses):
    """-> (number of verses whose Russian uses the meaning, number of verses)."""
    return sum(agrees(meaning_ru, v["ru"]) for v in verses), len(verses)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = ("You are an expert in Old Church Slavonic and in Russian. You give the meanings of Old Church "
                 "Slavonic words. You answer with JSON only.")

ENTRY = """An entry of an Old Church Slavonic lexicon:

Lemma: «{lemma}» ({upos})
Forms: {forms}"""

MEANING_SPEC = """- meaning_ru: the Russian word a translator would write for it, in dictionary form (nouns: nominative \
singular; verbs: infinitive). Never a description or a grammatical term (not "отрицательная частица", not \
"вводное слово"): for a particle or a conjunction, give the Russian particle or conjunction. One word; two or \
three, separated by commas, only if the translations use different words, the most usual first; no repeats;
- meaning_en: a short English gloss, one to three words separated by commas."""

VERSES_TASK = """Here are verses where it occurs (the word is in [brackets]), each with its Russian translation:

{verses}

For each verse, write the Russian word or words of the translation that render the bracketed word, as they \
appear in the translation ("-" if the translation leaves it out). Then give the meaning of the lemma:
""" + MEANING_SPEC

LEMMA_TASK = "Give the meaning of the lemma:\n" + MEANING_SPEC

REVISE_TASK = """You gave the meaning «{meaning}». But in these other verses, the Russian translation does not seem to use it:

{verses}

Give the meaning again. Keep it if these translations are free; otherwise change it or add Russian words \
(at most three in all) so that it covers how the word is usually translated:
""" + MEANING_SPEC

FORMAT_VERSES = """Answer with one JSON object of this form, with one rendering per verse, in order:
{"renderings": ["...", "..."], "meaning_ru": "...", "meaning_en": "...", "confidence": 0.0}"""

FORMAT_MEANING = """Answer with one JSON object of this form:
{"meaning_ru": "...", "meaning_en": "...", "confidence": 0.0}"""


def schema(with_renderings):
    props = {"meaning_ru": {"type": "string"}, "meaning_en": {"type": "string"}, "confidence": {"type": "number"}}
    if with_renderings:
        props = {"renderings": {"type": "array", "items": {"type": "string"}}, **props}
    return {"type": "object", "properties": props, "required": list(props)}


def verses_text(verses, keys):
    return "\n".join(f"{i}. {marked(v, keys)}\n   {v['ru']}" for i, v in enumerate(verses, 1))


def entry_text(entry):
    forms = ", ".join(dict.fromkeys(a["form"] for a in entry["form_analyses"]))
    return ENTRY.format(lemma=entry["lemma"], upos=UPOS_NAMES.get(entry["upos"], entry["upos"].lower()), forms=forms)


def parse_meaning(text):
    data = rb.extract_json(text)
    if not isinstance(data, dict):
        raise ValueError("no JSON object in the answer")
    parts = [p.strip() for p in str(data.get("meaning_ru", "")).split(",") if p.strip()]
    seen, unique = set(), []
    for part in parts:                      # no repeats ("голова, голова"), first spelling kept
        if part.lower() not in seen:
            seen.add(part.lower())
            unique.append(part)
    parts = unique
    meaning_ru = ", ".join(parts[:MAX_MEANING_WORDS])
    if not meaning_stems(meaning_ru):
        raise ValueError("no Russian meaning in the answer")
    out = {"meaning_ru": meaning_ru, "meaning_en": str(data.get("meaning_en", "")).strip()[:80]}
    try:
        out["confidence"] = max(0.0, min(1.0, float(data.get("confidence", 0))))
    except (TypeError, ValueError):
        out["confidence"] = 0.0
    if isinstance(data.get("renderings"), list):
        out["renderings"] = [str(r) for r in data["renderings"]]
    return out


# ---------------------------------------------------------------------------
# One entry
# ---------------------------------------------------------------------------
def content_entries(entries):
    return [e for e in entries if e["upos"] in CONTENT_UPOS and e["form_analyses"]]


class MeaningAgent:
    def __init__(self, index, tools, client, mode="verses"):
        self.index, self.tools, self.client, self.mode = index, tools, client, mode

    def ask(self, prompt, with_renderings, record):
        for attempt in (1, 2):
            started = time.perf_counter()
            try:
                resp = self.client.generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.0, max_tokens=1200,
                                            extra_params={"format": schema(with_renderings)})
                answer = parse_meaning(resp.text)
                record.append({"attempt": attempt, "output": resp.text, "seconds": round(time.perf_counter() - started, 1)})
                return answer
            except rb.ModelUnavailable:
                raise
            except Exception as exc:  # unusable answer or server error: one more try
                record.append({"attempt": attempt, "error": f"{type(exc).__name__}: {exc}",
                               "seconds": round(time.perf_counter() - started, 1)})
        return None

    def process(self, entry):
        keys = {a["key"] for a in entry["form_analyses"]}
        record = {"lemma_id": entry["lemma_id"], "lemma": entry["lemma"], "upos": entry["upos"], "forms": sorted(keys),
                  "mode": self.mode, "attempts": []}
        if self.mode == "lemma-only":
            record["prompt"] = "\n\n".join([entry_text(entry), LEMMA_TASK, FORMAT_MEANING])
            answer = self.ask(record["prompt"], False, record["attempts"])
            if answer is None:
                record["decision"] = "no answer"
                return record
            record.update(answer, decision="meaning (no verses)")
            self.save(entry, answer, [])
            return record

        found = self.index.find(keys)
        record["n_verses"] = len({i for ids in found.values() for i in ids})
        if not found:
            record["decision"] = "no training verses"
            return record
        shown_ids, check_ids = pick_verses(found, entry["lemma_id"])
        shown = [self.index.verses[i] for i in shown_ids]
        check = [self.index.verses[i] for i in check_ids]
        record.update(shown=[v["verse_id"] for v in shown], check=[v["verse_id"] for v in check])
        record["prompt"] = "\n\n".join([entry_text(entry), VERSES_TASK.format(verses=verses_text(shown, keys)), FORMAT_VERSES])
        answer = self.ask(record["prompt"], True, record["attempts"])
        if answer is None:
            record["decision"] = "no answer"
            return record
        record.update(answer)
        hits, n = support(answer["meaning_ru"], check)
        record["check_support"] = [hits, n]
        evidence = [v["verse_id"] for v in shown]
        decision = "meaning (checked)" if n else "meaning (no verses left to check)"
        if n >= 2 and hits / n < REVISE_BELOW:
            missed = [v for v in check if not agrees(answer["meaning_ru"], v["ru"])][:N_REVISE]
            record["revision_prompt"] = "\n\n".join([
                entry_text(entry), REVISE_TASK.format(meaning=answer["meaning_ru"], verses=verses_text(missed, keys)),
                FORMAT_MEANING])
            record["revision_attempts"] = []
            revised = self.ask(record["revision_prompt"], False, record["revision_attempts"])
            if revised is not None:
                new_hits, _ = support(revised["meaning_ru"], check)
                record.update(revised_meaning_ru=revised["meaning_ru"], revised_meaning_en=revised["meaning_en"],
                              revised_support=[new_hits, n])
                if new_hits > hits:
                    answer = dict(answer, meaning_ru=revised["meaning_ru"], meaning_en=revised["meaning_en"],
                                  confidence=revised["confidence"])
                    evidence += [v["verse_id"] for v in missed]
                    decision = "meaning (revised after the check)"
                else:
                    decision = "meaning (revision did not agree better; first kept)"
            else:
                decision = "meaning (revision gave no answer; first kept)"
        record.update(final_meaning_ru=answer["meaning_ru"], final_meaning_en=answer["meaning_en"], decision=decision)
        self.save(entry, answer, evidence)
        return record

    def save(self, entry, answer, verse_ids):
        evidence = sorted(set(entry.get("evidence_ids") or []) | {MEANING_TAG} | {f"par:{v}" for v in verse_ids})
        self.tools.add_or_update_lexicon(
            lemma=entry["lemma"], lemma_id=entry["lemma_id"], upos=entry["upos"], feats=entry.get("feats") or "_",
            meaning_ru=answer["meaning_ru"], meaning_en=answer["meaning_en"],
            attested_forms=entry.get("attested_forms") or [a["form"] for a in entry["form_analyses"]],
            form_analyses=entry["form_analyses"], confidence=float(entry.get("confidence") or 0), evidence_ids=evidence)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def parse_args(argv):
    ap = argparse.ArgumentParser(description="Agent step 2: meanings for the lexicon, from the parallel corpus.")
    ap.add_argument("source", nargs="?", help="the run whose lexicon gets meanings, e.g. run-2026-12-17-01")
    ap.add_argument("--resume", metavar="RUN_ID")
    ap.add_argument("--mode", choices=["verses", "lemma-only"], default="verses",
                    help="lemma-only: the model's own knowledge, no verses and no check (for comparison)")
    ap.add_argument("--parallel", default=str(PARALLEL), help="Lucy's parallel corpus (default: v3)")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--tools", choices=["mcp", "direct"], default="mcp")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--max-entries", type=int, default=0, help="stop after N entries (a pilot); --resume continues")
    return ap.parse_args(argv)


def main(argv=None, transport=None):
    args = parse_args(argv)
    if not args.resume and not args.source:
        print("Give the run whose lexicon gets meanings, e.g.  python -m agents.induce_meanings run-2026-12-17-01")
        return 2
    logger = RunLogger(run_id=args.resume, logs_dir=rb.LOGS_DIR)
    run_dir = rb.RESULTS_DIR / logger.run_id
    if args.resume:
        if not (run_dir / "config.json").exists():
            print(f"No run {args.resume} in results/.")
            return 2
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if config.get("prompt_version") != PROMPT_VERSION:
            print(f"{args.resume} used prompt {config.get('prompt_version')}, and the code is now at {PROMPT_VERSION}: "
                  f"resuming would mix the two. Start a new run from the same lexicon instead.")
            return 2
        print(f"Resuming {logger.run_id}; its settings come from config.json.")
    else:
        source = rb.RESULTS_DIR / args.source
        if not (source / "lexicon.db").exists():
            print(f"No lexicon.db in results/{args.source}/ (the agent's store; it is not in git, only on the laptop that ran it).")
            return 2
        parallel = Path(args.parallel)
        if not parallel.exists():
            print(f"No parallel corpus at {parallel} (Lucy's data/parallel_ocs_ru_v3.jsonl).")
            return 2
        config = {"run_id": logger.run_id, "task": "meaning induction (agent step 2)", "agent_version": AGENT_VERSION,
                  "prompt_version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT, "mode": args.mode,
                  "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "source_run": args.source,
                  "source_lexicon_sha1": hashlib.sha1((source / "lexicon.jsonl").read_bytes()).hexdigest(),
                  "parallel": str(parallel.relative_to(rb.REPO)) if parallel.is_relative_to(rb.REPO) else str(parallel),
                  "parallel_sha1": hashlib.sha1(parallel.read_bytes()).hexdigest(),
                  "verses_split": "train", "n_shown": N_SHOWN, "n_check": N_CHECK, "revise_below": REVISE_BELOW,
                  "content_upos": list(CONTENT_UPOS),
                  "model": args.model, "host": args.host.rstrip("/"), "think": False, "temperature": 0.0, "seed": rb.SEED,
                  "num_ctx": 16384, "tools": args.tools,
                  "model_info": rb.ollama_info(args.host.rstrip("/"), args.model) if transport is None else {}}
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / "lexicon.db", run_dir / "lexicon.db")    # the source run stays as it was
        (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.log_run_start(config)

    parallel = rb.REPO / config["parallel"] if not Path(config["parallel"]).is_absolute() else Path(config["parallel"])
    if hashlib.sha1(parallel.read_bytes()).hexdigest() != config["parallel_sha1"]:
        print(f"The parallel corpus {parallel} changed since this run started; start a new run instead.")
        return 2
    index = VerseIndex(load_verses(parallel, "train"))
    conn = store = None
    if config.get("tools") == "mcp":
        print("Starting Ala's MCP tool server (it loads the training words; a few seconds)...")
        conn = McpConnection(db_path=run_dir / "lexicon.db", logs_dir=rb.LOGS_DIR / "mcp" / logger.run_id)
        tools = McpArtefactTools(conn, logger)
    else:
        store = ArtefactStore(run_dir / "lexicon.db")
        tools = ArtefactTools(store, logger=logger)
    client = UnifiedModelClient(model=config["model"], provider="local", timeout_seconds=args.timeout, logger=logger,
                                transport=transport or rb.ollama_transport(config["host"], False, config["num_ctx"],
                                                                           rb.SEED, args.timeout, {}))
    agent = MeaningAgent(index, tools, client, config["mode"])
    try:
        return _run(args, config, logger, run_dir, agent, tools)
    finally:
        if conn is not None:
            conn.close()
        if store is not None:
            store.close()


def write_meanings(run_dir, steps):
    lines = []
    for r in steps:
        if "final_meaning_ru" not in r and "meaning_ru" not in r:
            continue
        hits, n = r.get("check_support", [0, 0])
        if r.get("revised_support") and r["decision"].startswith("meaning (revised"):
            hits, n = r["revised_support"]
        lines.append({"lemma_id": r["lemma_id"], "lemma": r["lemma"], "upos": r["upos"],
                      "meaning_ru": r.get("final_meaning_ru", r.get("meaning_ru")),
                      "meaning_en": r.get("final_meaning_en", r.get("meaning_en")),
                      "train_verses": r.get("n_verses"), "check_agree": hits, "check_verses": n,
                      "decision": r["decision"]})
    (run_dir / "meanings.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines),
                                            encoding="utf-8")
    return lines


def _run(args, config, logger, run_dir, agent, tools):
    steps_path = run_dir / "steps.jsonl"
    done = {json.loads(line)["lemma_id"] for line in steps_path.read_text(encoding="utf-8").splitlines()} if steps_path.exists() else set()
    todo = [e for e in content_entries(tools.search_lexicon()) if e["lemma_id"] not in done]
    print(f"{logger.run_id}: {AGENT_VERSION} ({config['mode']}), meanings for the lexicon of {config['source_run']}: "
          f"{len(todo)} content words to do ({len(done)} done before).\n")
    started, n = time.perf_counter(), 0
    try:
        for entry in todo:
            if args.max_entries and n >= args.max_entries:
                break
            t0 = time.perf_counter()
            record = agent.process(entry)
            record["seconds"] = round(time.perf_counter() - t0, 1)
            rb.append_jsonl(steps_path, record)
            n += 1
            meaning = record.get("final_meaning_ru", record.get("meaning_ru", ""))
            check = "{}/{}".format(*record["check_support"]) if record.get("check_support") else ""
            if record.get("revised_support"):
                check += " → {}/{}".format(*record["revised_support"])
            print(f"  {entry['lemma']:<14} {entry['upos']:<5} {meaning:<32} {check:<12} {record['decision']}   "
                  f"{record['seconds']:.0f} s", flush=True)
    except rb.ModelUnavailable as exc:
        il.export_lexicon(tools, run_dir / "lexicon.jsonl")
        print(f"\nStopped: {exc}\nNothing is lost. Continue with:  python -m agents.induce_meanings --resume {logger.run_id}")
        logger.log_run_end(status="stopped", summary={"reason": str(exc)})
        return 1
    except KeyboardInterrupt:
        il.export_lexicon(tools, run_dir / "lexicon.jsonl")
        print(f"\nStopped by you. Continue with:  python -m agents.induce_meanings --resume {logger.run_id}")
        logger.log_run_end(status="interrupted")
        return 1
    il.export_lexicon(tools, run_dir / "lexicon.jsonl")
    steps = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines()] if steps_path.exists() else []
    meanings = write_meanings(run_dir, steps)
    left = len(content_entries(tools.search_lexicon())) - len(steps)
    decisions = Counter(r["decision"] for r in steps)
    elapsed = time.perf_counter() - started
    print(f"\n{'Paused' if left else 'Done'}: {len(steps)} content words processed, {len(meanings)} with a meaning"
          + (f", {left} left (continue with:  python -m agents.induce_meanings --resume {logger.run_id})" if left else "") + ".")
    print("Decisions: " + ", ".join(f"{d} {c}" for d, c in decisions.most_common()))
    checked = [m for m in meanings if m["check_verses"]]
    if checked:
        agree = sum(m["check_agree"] for m in checked) / sum(m["check_verses"] for m in checked)
        print(f"Held-out training verses whose Russian uses the meaning: {100 * agree:.1f}% "
              f"(over {len(checked)} words; revisions saw some of them, so the real test is the dev score).")
    print(f"Time: {elapsed / 60:.1f} min. Everything is in results/{logger.run_id}/. "
          f"Score it with:  python -m agents.score_meanings {logger.run_id}")
    logger.log_run_end(status="completed" if not left else "paused", total_duration_ms=elapsed * 1000,
                       summary={"decisions": dict(decisions)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
