"""Translation baselines, Old Church Slavonic -> Russian (protocol S-2, section 7; task M2-A1b).

A model translates each verse of Lucy's parallel corpus (data/parallel_ocs_ru_v3.jsonl) on its
own, with no lexicon. The translations are scored against the Russian Synodal Bible with chrF
(main score) and BLEU, computed with sacreBLEU, overall and for the Gospels and the Psalms.

    pip install sacrebleu                                                   # once
    python -m evaluation.run_translation --split dev --limit 20             # quick check (dev verses)
    python -m evaluation.run_translation --split dev --limit 20 --think on  # Qwen with thinking
    python -m evaluation.run_translation --split test --confirm-test --shots 0
    python -m evaluation.run_translation --split test --confirm-test --shots 5
    python -m evaluation.run_translation --backend gemini --split test --confirm-test --shots 0
    python -m evaluation.run_translation --resume run-2026-12-15-02
    python -m evaluation.run_translation --split dev --shots 5 --lexicon results/run-2026-12-17-03/lexicon.jsonl

With --lexicon (task M2-A9a), each verse's prompt also lists the Russian meanings that an agent lexicon
(agents/induce_meanings.py) gives for its words, one verse per request. Compare two runs on the same
verses with evaluation/compare_translation.py.

Test set: the records Lucy's script marks member2_test_eligible (all their UD sentences are from
the test split, no Codex Zographensis Matthew 6), minus data/translation_test_exclusions.csv:
653 verses. Dev: the records of Lucy's dev split, for quick checks. Few-shot examples come from
her train split. The model never sees the verse reference, only the Old Church Slavonic text.

Each run writes results/<run ID>/: config.json, translations.jsonl, raw.jsonl (prompts and raw
answers), requests.jsonl (batches, Gemini), scores.json and report.txt. Unusable answers are
retried once, then count as an empty translation; answers that never arrive stop the run
(resume later). Memorization check: the share of verses whose translation is a near-verbatim
copy of the Synodal text (sentence chrF of 90 or more), which a model that has memorized the
Russian Bible would produce. Two more checks: "copy chrF", the score of the Old Church Slavonic
text copied unchanged (the floor), and "untranslated", the share of translations that are closer to
the Old Church Slavonic text than to the Russian reference (the model copied instead of translating).
An old run can be rescored with the current scorer by resuming it: nothing is translated again.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # allow `python evaluation/run_translation.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.lexicon import form_key  # noqa: E402
from evaluation import run_baseline as rb  # noqa: E402
from tools.model_client import UnifiedModelClient  # noqa: E402
from tools.run_logger import RunLogger  # noqa: E402

REPO = rb.REPO
CORPUS = REPO / "data" / "parallel_ocs_ru_v3.jsonl"
EXCLUSIONS = REPO / "data" / "translation_test_exclusions.csv"
DEFAULT_PROMPT = "tr-v2"
NEAR_VERBATIM = 90.0       # sentence chrF at or above this counts as a near-verbatim copy

SYSTEM_PROMPT = ("You are an expert in Old Church Slavonic and in Russian. You translate Old Church "
                 "Slavonic into modern Russian. You answer with JSON only.")
INSTRUCTIONS = ("Translate the Old Church Slavonic text below into modern Russian. Translate exactly what "
                "the text says: do not add or leave out anything. Abbreviations marked with a titlo "
                "(for example г҃ь, и҃съ) are words written short: translate them as the full words.")
# tr-v1 was the first dev check (run-2026-12-15-01): qwen3:8b copied the Old Church Slavonic text in 19 of
# 20 verses. tr-v2 says plainly that the answer must be modern Russian, not a copy.
PROMPTS = {
    "tr-v1": INSTRUCTIONS,
    "tr-v2": INSTRUCTIONS + (" Write the translation in modern Russian words and modern Russian spelling "
                             "(no letters such as ѣ, ѧ, ѫ, і, and no ъ at the end of words). Do not copy "
                             "the Old Church Slavonic text: translate every word."),
}


MEANINGS_SUFFIX = "+meanings"
MEANINGS_HEADER = ("Meanings of some of these words, from a lexicon that our agent built automatically (the word "
                   "as written in the text, its dictionary form and part of speech, then Russian words that "
                   "translate it). The lexicon can be wrong: use a meaning only where it fits the text.")
UPOS_NAMES = {"NOUN": "noun", "VERB": "verb", "ADJ": "adjective", "ADV": "adverb", "PROPN": "proper noun",
              "NUM": "numeral"}


def load_meanings(path):
    """An agent lexicon with meanings -> {form key: {"lemma", "upos", "meaning_ru"}}. Entries without a Russian
    meaning are left out; a form claimed by several entries keeps the one with the highest confidence."""
    index = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        meaning = (entry.get("meaning_ru") or "").strip()
        if not meaning:
            continue
        candidate = {"lemma": entry["lemma"], "upos": entry.get("upos", ""), "meaning_ru": meaning,
                     "confidence": float(entry.get("confidence") or 0)}
        for a in entry.get("form_analyses", []):
            key = a.get("key") or form_key(a["form"])
            if key not in index or candidate["confidence"] > index[key]["confidence"]:
                index[key] = candidate
    return index


def meaning_hints(text, index):
    """The words of one verse that the lexicon gives a meaning for, in order, each once."""
    hints, seen = [], set()
    for word in text.split():
        key = form_key(word)
        if key in index and key not in seen:
            seen.add(key)
            hints.append({"form": word, **{k: index[key][k] for k in ("lemma", "upos", "meaning_ru")}})
    return hints


def hints_block(hints):
    if not hints:
        return ""
    return "\n".join([MEANINGS_HEADER] + [
        f"- {h['form']} ({h['lemma']}, {UPOS_NAMES.get(h['upos'], h['upos'].lower())}): {h['meaning_ru']}" for h in hints])


def group_of(record):
    """Gospels or Psalms: the two kinds of text in the test set (all of it is biblical)."""
    return "psalms" if record["book_code"] == "PSA" else "gospels"


def record_id(record):
    return f"{record['verse_id']}@{record['source_manuscript'].split(',')[0]}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_corpus(path=CORPUS):
    if not Path(path).exists():
        raise SystemExit(f"Missing {path}: Lucy's parallel corpus (data/parallel_ocs_ru_v3.jsonl).")
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_exclusions(path=EXCLUSIONS):
    if not Path(path).exists():
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        return {(row["source_manuscript"].strip(), row["verse_id"].strip()) for row in csv.DictReader(f)}


def select(records, split, exclusions):
    """The verses of a split. Test = eligible records minus the exclusions; dev = Lucy's dev split."""
    if split == "test":
        def eligible(r):
            return r.get("translation_test_eligible", r.get("member2_test_eligible"))
        chosen = [r for r in records if eligible(r) and (r["source_manuscript"], r["verse_id"]) not in exclusions]
    else:
        chosen = [r for r in records if r["split"] == "dev"]
    return sorted(chosen, key=record_id)


def pick_examples(records, k, seed=rb.FEWSHOT_SEED):
    """k fixed train pairs of 8 to 20 words, spread over the three manuscripts (seed 42)."""
    if not k:
        return []
    groups = {}
    for r in records:
        if r["split"] == "train" and 8 <= len(r["cu"].split()) <= 20:
            groups.setdefault(r["source_manuscript"].split(",")[0], []).append(r)
    counts = rb.allocate({g: len(v) for g, v in groups.items()}, k)
    rng = random.Random(seed)
    chosen = []
    for g in sorted(groups):
        chosen += rng.sample(sorted(groups[g], key=record_id), counts[g])
    return sorted(chosen, key=record_id)


# ---------------------------------------------------------------------------
# Prompts and answers
# ---------------------------------------------------------------------------
def examples_block(examples):
    if not examples:
        return ""
    lines = ["Examples:"]
    for i, ex in enumerate(examples, 1):
        lines.append(f"Example {i}:\nText: {ex['cu']}\nTranslation: {ex['ru']}")
    return "\n\n".join(lines)


def build_prompt(text, examples=(), feedback=None, instructions=INSTRUCTIONS, hints=None):
    parts = [instructions]
    block = examples_block(examples)
    if block:
        parts.append(block)
    if hints:
        parts.append(hints_block(hints))
    parts.append(f"Text: {text}")
    if feedback:
        parts.append(f"Your previous answer could not be used ({feedback[1]}):\n{feedback[0][:1500]}\n\nAnswer again.")
    parts.append('Answer with one JSON object: {"translation": "..."}')
    return "\n\n".join(parts)


def build_batch_prompt(items, examples=(), feedback=None, instructions=INSTRUCTIONS):
    """items: [(id, text)]. The ids are plain numbers, so no verse reference is shown."""
    parts = [instructions.replace("the Old Church Slavonic text below", "each Old Church Slavonic text below")]
    block = examples_block(examples)
    if block:
        parts.append(block)
    parts.append("Texts:\n" + "\n".join(f"{i}. {text}" for i, text in items))
    if feedback:
        parts.append("In your previous answer these texts were missing or unusable: "
                     + ", ".join(str(i) for i in feedback) + ". Answer again for exactly the texts above.")
    parts.append('Answer with one JSON object, one item per text, with its number:\n'
                 '{"translations": [{"id": 1, "translation": "..."}, ...]}')
    return "\n\n".join(parts)


def single_schema():
    return {"type": "object", "properties": {"translation": {"type": "string"}}, "required": ["translation"]}


def batch_schema():
    item = {"type": "object", "properties": {"id": {"type": "integer"}, "translation": {"type": "string"}},
            "required": ["id", "translation"]}
    return {"type": "object", "properties": {"translations": {"type": "array", "items": item}},
            "required": ["translations"]}


def parse_single(text):
    data = rb.extract_json(text)
    value = data.get("translation") if isinstance(data, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError('no "translation" in the answer')
    return value.strip()


def parse_batch(text, ids):
    """-> ({id: translation}, [ids missing or unusable])"""
    try:
        data = rb.extract_json(text)
    except ValueError:
        return {}, list(ids)
    entries = data.get("translations") if isinstance(data, dict) else data
    found = {}
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, dict) and isinstance(e.get("translation"), str) and e["translation"].strip():
            try:
                found.setdefault(int(e.get("id")), e["translation"].strip())
            except (TypeError, ValueError):
                continue
    ok = {i: found[i] for i in ids if i in found}
    return ok, [i for i in ids if i not in found]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def untranslated(chrf, row):
    """True when the translation is closer to the Old Church Slavonic text than to the Russian reference."""
    return bool(row["hyp"]) and chrf.sentence_score(row["hyp"], [row["cu"]]).score > chrf.sentence_score(row["hyp"], [row["ref"]]).score


def score(rows):
    """rows: [{"group", "cu", "hyp", "ref"}] -> scores overall and per group, with sacreBLEU signatures.
    copy_chrF / copy_BLEU: the floor, i.e. the score of the Old Church Slavonic text copied unchanged."""
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except ImportError:
        raise SystemExit("sacreBLEU is missing: run  pip install sacrebleu  (with the .venv on), then score again.")
    chrf, bleu = CHRF(), BLEU()
    out = {}
    for name in ["overall", "gospels", "psalms"]:
        sel = [r for r in rows if name == "overall" or r["group"] == name]
        if not sel:
            continue
        hyps, refs = [r["hyp"] for r in sel], [[r["ref"] for r in sel]]
        sentence = [chrf.sentence_score(r["hyp"], [r["ref"]]).score for r in sel]
        out[name] = {"verses": len(sel), "chrF": round(chrf.corpus_score(hyps, refs).score, 2),
                     "BLEU": round(bleu.corpus_score(hyps, refs).score, 2),
                     "copy_chrF": round(chrf.corpus_score([r["cu"] for r in sel], refs).score, 2),
                     "copy_BLEU": round(bleu.corpus_score([r["cu"] for r in sel], refs).score, 2),
                     "untranslated": sum(1 for r in sel if untranslated(chrf, r)),
                     "untranslated_share": round(sum(1 for r in sel if untranslated(chrf, r)) / len(sel), 4),
                     "empty": sum(1 for r in sel if not r["hyp"]),
                     "near_verbatim": sum(1 for s in sentence if s >= NEAR_VERBATIM),
                     "near_verbatim_share": round(sum(1 for s in sentence if s >= NEAR_VERBATIM) / len(sel), 4)}
    out["signatures"] = {"chrF": str(chrf.get_signature()), "BLEU": str(bleu.get_signature())}
    return out


def report(scores):
    names = [n for n in ["overall", "gospels", "psalms"] if n in scores]
    lines = [f"{'':14}{'verses':>8}{'chrF':>8}{'BLEU':>8}{'copy chrF':>11}{'untranslated':>14}{'near-verbatim':>15}{'empty':>7}"]
    for name in names:
        s = scores[name]
        lines.append(f"{name:14}{s['verses']:>8}{s['chrF']:>8.1f}{s['BLEU']:>8.1f}{s['copy_chrF']:>11.1f}"
                     f"{100 * s['untranslated_share']:>13.1f}%{100 * s['near_verbatim_share']:>14.1f}%{s['empty']:>7}")
    lines.append("")
    lines.append("copy chrF     = the floor: the score of the Old Church Slavonic text copied unchanged")
    lines.append("untranslated  = translations closer to the Old Church Slavonic text than to the Russian reference")
    lines.append(f"near-verbatim = sentence chrF of {NEAR_VERBATIM:.0f} or more against the Synodal text "
                 "(a sign of a memorized Bible translation)")
    lines.append("chrF: " + scores["signatures"]["chrF"])
    lines.append("BLEU: " + scores["signatures"]["BLEU"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def translate_one(client, text, examples, temperature, sink, use_schema, instructions=INSTRUCTIONS, think=False,
                  hints=None):
    attempts, feedback = [], None
    for attempt in (1, 2):
        sink.clear()
        prompt = build_prompt(text, examples, feedback, instructions, hints)
        record = {"attempt": attempt, "prompt": prompt}
        started = time.perf_counter()
        try:
            resp = client.generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=temperature or 0.0,
                                   max_tokens=1024 + (8000 if think else 0),
                                   extra_params={"format": single_schema()} if use_schema else {})
        except rb.ModelUnavailable:
            raise
        except Exception as exc:
            record.update(error=f"{type(exc).__name__}: {exc}", seconds=round(time.perf_counter() - started, 2))
            attempts.append(record)
            feedback = None
            continue
        record.update(output=resp.text, seconds=round(resp.duration_ms / 1000, 2),
                      prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens)
        if sink.get("thinking"):
            record["thinking"] = sink["thinking"]
        try:
            translation = parse_single(resp.text)
            attempts.append(record)
            return translation, attempts
        except ValueError as exc:
            record["error"] = str(exc)
            attempts.append(record)
            feedback = (resp.text, str(exc))
    return None, attempts


def translate_batch(client, items, examples, temperature, sink, use_schema, instructions=INSTRUCTIONS):
    """items: [(number, text)] -> ({number: translation or None}, request records)"""
    results, requests, todo, feedback = {}, [], list(items), None
    schema = {"response_format": {"type": "json_schema", "json_schema": {"name": "translations", "schema": batch_schema()}}}
    for attempt in (1, 2):
        if not todo:
            break
        sink.clear()
        prompt = build_batch_prompt(todo, examples, feedback, instructions)
        record = {"attempt": attempt, "ids": [i for i, _ in todo], "prompt": prompt}
        started = time.perf_counter()
        try:
            resp = client.generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=temperature or 0.0,
                                   max_tokens=24000, extra_params=schema if use_schema else {})
        except rb.ModelUnavailable:
            raise
        except Exception as exc:
            record.update(error=f"{type(exc).__name__}: {exc}", seconds=round(time.perf_counter() - started, 2))
            requests.append(record)
            feedback = None
            continue
        ok, missing = parse_batch(resp.text, [i for i, _ in todo])
        record.update(output=resp.text, seconds=round(resp.duration_ms / 1000, 2), missing=missing,
                      prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                      model=sink.get("model") or resp.model, waited_seconds=sink.get("waited", 0))
        requests.append(record)
        results.update(ok)
        todo = [(i, t) for i, t in todo if i in missing]
        feedback = missing
    for i, _ in items:
        results.setdefault(i, None)
    return results, requests


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Translation baselines OCS -> Russian (chrF, BLEU).")
    ap.add_argument("--backend", choices=["ollama", "gemini"], default="ollama")
    ap.add_argument("--model", default=None, help="default qwen3:8b (ollama) or gemini-4-hydrogen (gemini)")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--base-url", default=rb.GEMINI_BASE_URL)
    ap.add_argument("--api-key-env", default="GEMINI_API_KEY")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--confirm-test", action="store_true", help="needed for --split test")
    ap.add_argument("--limit", type=int, default=0, help="only N verses, spread over the set (quick check)")
    ap.add_argument("--shots", type=int, default=0, help="few-shot example pairs from the train split")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default=DEFAULT_PROMPT, help="prompt version (default %(default)s)")
    ap.add_argument("--think", choices=["on", "off"], default="off", help="Qwen3 thinking mode (ollama only)")
    ap.add_argument("--batch", type=int, default=None, help="verses per request (default 1 ollama, 60 gemini)")
    ap.add_argument("--rpm", type=float, default=None, help="requests per minute (default: none ollama, 4 gemini)")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds before one request is given up")
    ap.add_argument("--no-schema", action="store_true")
    ap.add_argument("--lexicon", metavar="LEXICON_JSONL",
                    help="add the Russian meanings of an agent lexicon (agents/induce_meanings.py) as hints, "
                         "one verse per request")
    ap.add_argument("--resume", metavar="RUN_ID")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.split == "test" and not args.confirm_test and not args.resume:
        print("The translation test set is used once for the baselines and once for the final run.\n"
              "If that is what you are doing, add --confirm-test. For a quick check use --split dev.")
        return 2
    if args.backend == "gemini" and args.think == "on" and not args.resume:
        print("--think is for Qwen (ollama) only; Gemini always reasons.")
        return 2
    logger = RunLogger(run_id=args.resume, logs_dir=rb.LOGS_DIR)
    run_dir = rb.RESULTS_DIR / logger.run_id
    records = load_corpus()
    if args.resume:
        if not (run_dir / "config.json").exists():
            print(f"No run {args.resume} in results/.")
            return 2
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        print(f"Resuming {logger.run_id}; its settings come from config.json.")
    else:
        is_api = args.backend == "gemini"
        think = None if is_api else args.think == "on"
        lexicon = Path(args.lexicon) if args.lexicon else None
        if lexicon is not None:
            if not lexicon.exists():
                print(f"No lexicon at {lexicon}.")
                return 2
            if (args.batch or (60 if is_api else 1)) != 1:
                print("--lexicon gives each verse its own hints, so it works one verse per request: add --batch 1.")
                return 2
            if not load_meanings(lexicon):
                print(f"{lexicon} has no Russian meanings (run agents/induce_meanings.py on it first).")
                return 2
        chosen = select(records, args.split, load_exclusions())
        if args.limit:
            chosen = rb.spread(chosen, args.limit)
        config = {"run_id": logger.run_id, "task": "translation OCS -> Russian (no lexicon)",
                  "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "backend_name": args.backend, "model": args.model or ("gemini-4-hydrogen" if is_api else "qwen3:8b"),
                  "host": args.base_url.rstrip("/") if is_api else args.host.rstrip("/"),
                  "api_key_env": args.api_key_env if is_api else None,
                  "temperature": None if is_api else (0.6 if think else 0.0), "think": think, "num_ctx": 16384,
                  "top_p": 0.95 if think else None, "top_k": 20 if think else None,
                  "batch": args.batch or (60 if is_api else 1), "rpm": args.rpm if args.rpm is not None else (4 if is_api else 0),
                  "json_schema": not args.no_schema, "prompt_version": args.prompt,
                  "system_prompt": SYSTEM_PROMPT, "instructions": PROMPTS[args.prompt],
                  "corpus": str(CORPUS.relative_to(REPO)), "corpus_sha1": hashlib.sha1(CORPUS.read_bytes()).hexdigest(),
                  "exclusions": str(EXCLUSIONS.relative_to(REPO)) if EXCLUSIONS.exists() else None,
                  "split": args.split, "limit": args.limit, "n_verses": len(chosen),
                  "record_ids": [record_id(r) for r in chosen],
                  "shots": args.shots, "fewshot_ids": [record_id(r) for r in pick_examples(records, args.shots)],
                  "near_verbatim_threshold": NEAR_VERBATIM}
        if lexicon is not None:
            lex = lexicon.resolve()
            config.update(task="translation OCS -> Russian (meaning hints from an agent lexicon)",
                          prompt_version=args.prompt + MEANINGS_SUFFIX, hints_header=MEANINGS_HEADER,
                          lexicon=str(lex.relative_to(REPO)) if lex.is_relative_to(REPO) else str(lex),
                          lexicon_sha1=hashlib.sha1(lex.read_bytes()).hexdigest())
        if not is_api:
            config["model_info"] = rb.ollama_info(config["host"], config["model"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.log_run_start({k: v for k, v in config.items() if k != "record_ids"})

    by_id = {record_id(r): r for r in records}
    chosen = [by_id[i] for i in config["record_ids"]]
    examples = [by_id[i] for i in config["fewshot_ids"]]
    meanings = None
    if config.get("lexicon"):
        lex = REPO / config["lexicon"] if not Path(config["lexicon"]).is_absolute() else Path(config["lexicon"])
        if not lex.exists() or hashlib.sha1(lex.read_bytes()).hexdigest() != config["lexicon_sha1"]:
            print(f"The lexicon {config['lexicon']} is missing or changed since this run started; start a new run.")
            return 2
        meanings = load_meanings(lex)
        counts = [len(meaning_hints(r["cu"], meanings)) for r in chosen]
        print(f"Meaning hints from {config['lexicon']}: {len(meanings)} word forms; {sum(1 for c in counts if c)} of "
              f"{len(chosen)} verses get at least one, {sum(counts) / max(1, len(chosen)):.1f} per verse on average.")
    sink = {}
    if config["backend_name"] == "gemini":
        rb.load_dotenv(REPO, REPO.parent)
        key = os.environ.get(config["api_key_env"])
        if not key:
            print(f"No API key: add  {config['api_key_env']}=<your key>  to the .env file in your project folder.")
            return 2
        transport = rb.openai_transport(config["host"], key, args.timeout, sink, temperature=config["temperature"],
                                        rpm=config["rpm"])
        provider = "openai"
    else:
        transport = rb.ollama_transport(config["host"], bool(config.get("think")), config["num_ctx"], rb.SEED,
                                        args.timeout, sink, top_p=config.get("top_p"), top_k=config.get("top_k"))
        provider = "local"
    client = UnifiedModelClient(model=config["model"], provider=provider, timeout_seconds=args.timeout,
                                logger=logger, transport=transport)

    out_path, raw_path, req_path = run_dir / "translations.jsonl", run_dir / "raw.jsonl", run_dir / "requests.jsonl"
    done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines()} if out_path.exists() else set()
    todo = [r for r in chosen if record_id(r) not in done]
    instructions = config.get("instructions", INSTRUCTIONS)
    shots = f"few-shot ({len(examples)})" if examples else "zero-shot"
    thinking = ", thinking on" if config.get("think") else ""
    print(f"{logger.run_id}: translation, {config['model']}, {shots}{thinking}, prompt {config['prompt_version']}, "
          f"{len(todo)} of {len(chosen)} {config['split']} verses to do.\n")

    def save(r, translation, attempts_or_requests):
        rb.append_jsonl(raw_path, {"id": record_id(r), "ok": translation is not None, "attempts": attempts_or_requests})
        rb.append_jsonl(out_path, {"id": record_id(r), "verse_id": r["verse_id"], "source_manuscript": r["source_manuscript"],
                                   "group": group_of(r), "cu": r["cu"], "ref": r["ru"], "hyp": translation or ""})

    started = time.perf_counter()
    try:
        if config["batch"] == 1:
            for i, r in enumerate(todo, 1):
                translation, attempts = translate_one(client, r["cu"], examples, config["temperature"], sink,
                                                      config["json_schema"], instructions, bool(config.get("think")),
                                                      meaning_hints(r["cu"], meanings) if meanings else None)
                if translation is None and rb.unanswered(["x"], {"x": attempts}):
                    raise rb.NoAnswer(f"no answer for {record_id(r)} after two tries ({attempts[-1]['error']})")
                save(r, translation, attempts)
                secs = sum(a.get("seconds", 0) for a in attempts)
                counter = f"[{i}/{len(todo)}]"
                shown = (translation or "(no usable answer: counts as empty)")[:70]
                print(f"  {counter:>9} {r['verse_id']:<11} {secs:5.1f} s  {shown}", flush=True)
        else:
            chunks = [todo[i:i + config["batch"]] for i in range(0, len(todo), config["batch"])]
            n_req = sum(1 for _ in req_path.open(encoding="utf-8")) if req_path.exists() else 0
            for b, chunk in enumerate(chunks, 1):
                items = [(k, r["cu"]) for k, r in enumerate(chunk, 1)]
                results, requests = translate_batch(client, items, examples, config["temperature"], sink,
                                                    config["json_schema"], instructions)
                for rec in requests:
                    n_req += 1
                    rec["request_id"] = n_req
                    rec["record_ids"] = [record_id(chunk[k - 1]) for k in rec["ids"]]
                    rb.append_jsonl(req_path, rec)
                missing = set()
                for k, r in enumerate(chunk, 1):
                    tries = [q for q in requests if k in q["ids"]]
                    if tries and "error" in tries[-1] and "output" not in tries[-1]:
                        missing.add(k)
                        continue
                    save(r, results[k], [{"attempt": q["attempt"], "request_id": q["request_id"]} for q in tries])
                n_ok = sum(1 for k, _ in items if results[k] is not None)
                counter = f"[{b}/{len(chunks)}]"
                print(f"  {counter:>9} {len(items):>2} verses  {sum(q.get('seconds', 0) for q in requests):6.1f} s  "
                      f"{n_ok}/{len(items)} translated" + (f", {len(missing)} without an answer" if missing else ""), flush=True)
                if missing:
                    raise rb.NoAnswer(f"the API gave no answer for {len(missing)} verses after two tries")
    except rb.QuotaExhausted as exc:
        print(f"\nStopped: {exc}. Nothing is lost: continue after 9:00 (Paris) with:  "
              f"python -m evaluation.run_translation --resume {logger.run_id}")
        logger.log_run_end(status="stopped", summary={"reason": str(exc)})
        return 1
    except rb.ModelUnavailable as exc:
        print(f"\nStopped: {exc}\nNothing is lost. Continue with:  python -m evaluation.run_translation --resume {logger.run_id}")
        logger.log_run_end(status="stopped", summary={"reason": str(exc)})
        return 1
    except KeyboardInterrupt:
        print(f"\nStopped by you. Continue with:  python -m evaluation.run_translation --resume {logger.run_id}")
        logger.log_run_end(status="interrupted")
        return 1

    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    scores = score(rows)
    scores["run"] = {"run_id": logger.run_id, "seconds_this_session": round(time.perf_counter() - started, 1)}
    (run_dir / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    text = report(scores)
    (run_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    elapsed = time.perf_counter() - started
    if todo:
        print(f"\nTime: {elapsed / 60:.1f} min, {elapsed / len(todo):.1f} s per verse.")
    print(f"Everything is in results/{logger.run_id}/")
    logger.log_run_end(status="completed", total_duration_ms=elapsed * 1000,
                       summary={k: scores["overall"][k] for k in ["chrF", "BLEU", "untranslated_share", "near_verbatim_share"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
