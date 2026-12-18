"""Run a model directly on the fixed samples, without the agent: the lemma/tag baselines.

The model gets each sentence already split into words and must answer with a lemma,
a part-of-speech tag (UPOS) and features (FEATS) for every word, as JSON. Answers are
saved, then scored against the hidden UD gold with evaluation/score.py.

Quick test on your Mac (Ollama must be open):

    python -m evaluation.run_baseline --limit 20 --think off
    python -m evaluation.run_baseline --limit 20 --think on

Full runs on the 300 dev sentences, zero-shot then few-shot:

    python -m evaluation.run_baseline --shots 0
    python -m evaluation.run_baseline --shots 5
    python -m evaluation.run_baseline --shots 5 --seed data/seed/grammar_sketch_v1.txt   # Qwen + Lucy's seed
    python -m evaluation.run_baseline --shots 5 --seed data/seed/grammar_sketch_v1.txt --lexicon results/<agent run>/lexicon.jsonl

The big-model baseline uses Gemini through Google's free API (key in .env as GEMINI_API_KEY).
It sends 10 sentences per request and waits between requests, to stay inside the free limits:

    python -m evaluation.run_baseline --backend gemini --limit 20     # quick test
    python -m evaluation.run_baseline --backend gemini --shots 5

Each run gets an ID (run-YYYY-MM-DD-NN) and a folder results/<run ID>/ with:
    config.json        every setting, so the run can be repeated
    predictions.jsonl  the model's answers, in the format score.py reads
    raw.jsonl          per sentence: the exact prompt, raw output, thinking, tokens and time
    scores.json        all scores, report.txt the same as a table
If a run stops halfway (laptop asleep, Ctrl+C), continue it with --resume <run ID>.

Protocol rules applied here (S-2, sections 1, 5 and 6): the model only sees the words;
few-shot examples come from the training set only, are fixed and logged; an invalid
answer is retried once, then the sentence counts as wrong; nothing is dropped.
The test sample is scored only twice in the whole project, so --split test also
needs --confirm-test.
"""

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

if __package__ in (None, ""):  # allow `python evaluation/run_baseline.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import score as sc  # noqa: E402
from evaluation.make_samples import allocate, manuscript_of  # noqa: E402
from agents.lexicon import form_key, load_lexicon  # noqa: E402
from agents.seed import load_seed, seed_hints, seed_info  # noqa: E402
from tools.model_client import UnifiedModelClient  # noqa: E402
from tools.run_logger import RunLogger  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
UD_DIR = REPO / "data" / "raw" / "ud"
SAMPLES_DIR = REPO / "evaluation" / "samples"
RESULTS_DIR = REPO / "results"
LOGS_DIR = REPO / "logs"

PROMPT_VERSION = "v1"
SEED = 42
FEWSHOT_SEED = 42
SAMPLE_FILES = {"dev": "dev_300.txt", "test": "test_500.txt"}

# Tags and features used in the UD training set (see evaluation/README.md).
UPOS_TAGS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
             "PRON", "PROPN", "SCONJ", "VERB", "X"]
FEATURE_VALUES = {
    "Aspect": "Imp, Perf", "Case": "Acc, Dat, Gen, Ins, Loc, Nom, Voc", "Degree": "Cmp, Pos, Sup",
    "Gender": "Fem, Masc, Neut", "Mood": "Imp, Ind, Sub", "Number": "Dual, Plur, Sing",
    "Person": "1, 2, 3", "Polarity": "Neg", "Poss": "Yes", "PronType": "Int, Prs, Rcp, Rel",
    "Reflex": "Yes", "Tense": "Fut, Past, Pres", "Variant": "Short",
    "VerbForm": "Fin, Inf, Part, PartRes, Sup", "Voice": "Act, Pass",
}

# ---------------------------------------------------------------------------
# Prompt (version v1). Change PROMPT_VERSION whenever you change any text here.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an expert in Old Church Slavonic and in Universal Dependencies (UD) annotation. "
    "You annotate every word of a sentence with its lemma, part of speech and morphological "
    "features, following the conventions of the UD Old Church Slavonic PROIEL treebank. "
    "You answer with JSON only."
)

INSTRUCTIONS = """Annotate every word of the Old Church Slavonic sentence below.

For each word give:
- "lemma": its dictionary form (nouns: nominative singular; verbs, including participles: infinitive), in lowercase, without titla or other diacritics.
- "upos": one UD part-of-speech tag from: {upos}.
- "feats": its UD features as Name=Value pairs joined by "|", names in alphabetical order, or "_" if it has none. Possible features: {feats}.

Answer with one JSON object of this form, with exactly one entry per word, in the same order:
{{"words": [{{"id": 1, "form": "...", "lemma": "...", "upos": "...", "feats": "..."}}, ...]}}"""


def feats_to_string(feats):
    return "|".join(f"{k}={v}" for k, v in sorted(feats.items())) or "_"


def numbered(forms):
    return "\n".join(f"{i}. {form}" for i, form in enumerate(forms, 1))


def gold_answer(sentence):
    """The JSON answer for a training sentence, used in few-shot examples."""
    words = [{"id": i, "form": w["form"], "lemma": w["lemma"], "upos": w["upos"],
              "feats": feats_to_string(w["feats"])} for i, w in enumerate(sentence["words"], 1)]
    return json.dumps({"words": words}, ensure_ascii=False)


LEXICON_PROMPT_VERSION = "v1+lexicon"
SEED_PROMPT_VERSION = "v1+seed"
SEED_LEXICON_PROMPT_VERSION = "v1+seed+lexicon"
HINTS_HEADER = ("Entries for some of these words from a lexicon that our agent built automatically from the "
                "corpus. They may contain errors: use them as hints, not as answers.")


def lexicon_block(hints, fields="all"):
    """The agent-lexicon hints for one sentence: [(word number, form, lexicon entry)] -> text.
    fields="lemma": the lemma only, without the part of speech and features."""
    if fields == "lemma":
        return HINTS_HEADER + "\n" + "\n".join(f"{i}. {form} → lemma {h['lemma']}" for i, form, h in hints)
    return HINTS_HEADER + "\n" + "\n".join(
        f"{i}. {form} → lemma {h['lemma']}, {h['upos']}, {h['feats']}" for i, form, h in hints)


def make_hints(forms, lexicon=None, seed=None, min_confidence=0.0, fields="all"):
    """The hints for one sentence. Lexicon alone: [(number, form, entry)] for the words it knows
    (v1+lexicon). Seed alone: Lucy's block (v1+seed). Both (v1+seed+lexicon): Lucy's block for the
    words in her sketch, then the lexicon's entries for the other words. Lexicon entries below
    min_confidence are left out. fields="lemma": the lexicon's lemmas only (Lucy's block stays whole)."""
    lex = []
    if lexicon is not None:
        for i, f in enumerate(forms, 1):
            key = form_key(f)
            if seed is not None and key in seed["index"]:
                continue
            entry = lexicon.get(key)
            if entry is not None and entry["confidence"] >= min_confidence:
                lex.append((i, f, entry))
    if seed is None:
        if fields == "lemma":
            return lexicon_block(lex, fields) if lex else None
        return lex or None
    blocks = [b for b in (seed_hints(forms, seed), lexicon_block(lex, fields) if lex else None) if b]
    return "\n\n".join(blocks) or None


def build_prompt(forms, examples=(), feedback=None, hints=None):
    """examples: list of training sentences (gold); feedback: (previous answer, what was wrong);
    hints: [(word number, form, lexicon entry)] for the "Qwen + lexicon" condition (v1+lexicon),
    or a ready block of text for the "Qwen + seed" condition (v1+seed, agents/seed.py)."""
    parts = [INSTRUCTIONS.format(
        upos=", ".join(UPOS_TAGS),
        feats="; ".join(f"{name}={vals}" for name, vals in FEATURE_VALUES.items()))]
    if examples:
        parts.append("Annotated examples:")
        for i, ex in enumerate(examples, 1):
            ex_forms = [w["form"] for w in ex["words"]]
            parts.append(f"Example {i} ({len(ex_forms)} words):\n{numbered(ex_forms)}\n"
                         f"Answer:\n{gold_answer(ex)}")
    if isinstance(hints, str):
        parts.append(hints)
    elif hints:
        parts.append(lexicon_block(hints))
    parts.append(f"Sentence ({len(forms)} words):\n{numbered(forms)}")
    if feedback:
        previous, problem = feedback
        parts.append(f"Your previous answer could not be used ({problem}):\n{previous[:3000]}\n\n"
                     f"Answer again, with exactly {len(forms)} entries.")
    else:
        parts.append("Answer:")
    return "\n\n".join(parts)


def answer_schema(n_words):
    """JSON schema for structured output: exactly n_words entries, valid UPOS tags."""
    item = {"type": "object",
            "properties": {"id": {"type": "integer"}, "form": {"type": "string"},
                           "lemma": {"type": "string"},
                           "upos": {"type": "string", "enum": UPOS_TAGS},
                           "feats": {"type": "string"}},
            "required": ["id", "form", "lemma", "upos", "feats"]}
    return {"type": "object",
            "properties": {"words": {"type": "array", "items": item,
                                     "minItems": n_words, "maxItems": n_words}},
            "required": ["words"]}


# ---------------------------------------------------------------------------
# Reading the model's answer
# ---------------------------------------------------------------------------
def extract_json(text):
    """First JSON object or list in the text (ignores <think> blocks and text around it)."""
    text = text or ""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return decoder.raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in the answer")


def parse_answer(text, n_words):
    """-> list of n_words {lemma, upos, feats} dicts. Raises ValueError saying what is wrong."""
    data = extract_json(text)
    if isinstance(data, dict):
        data = data.get("words")
    return check_words(data, n_words)


def check_words(data, n_words):
    """data: the model's list of word entries -> list of n_words {lemma, upos, feats} dicts."""
    if not isinstance(data, list):
        raise ValueError('the JSON has no "words" list')
    if len(data) != n_words:
        raise ValueError(f"expected {n_words} entries, got {len(data)}")
    words = []
    for i, entry in enumerate(data, 1):
        if not isinstance(entry, dict) or not isinstance(entry.get("lemma"), str) \
                or not isinstance(entry.get("upos"), str):
            raise ValueError(f"entry {i} has no lemma or upos")
        feats = entry.get("feats")
        if not (feats is None or isinstance(feats, (str, dict))):
            raise ValueError(f"entry {i} has unreadable feats")
        words.append({"lemma": entry["lemma"], "upos": entry["upos"], "feats": feats or "_"})
    return words


# ---------------------------------------------------------------------------
# Several sentences per request (API models with a daily request limit).
# Same instructions and examples as v1; only the sentence list and the answer shape differ.
# ---------------------------------------------------------------------------
BATCH_PROMPT_VERSION = "v1-batch"
_ANSWER_FORMAT_V1 = """Answer with one JSON object of this form, with exactly one entry per word, in the same order:
{{"words": [{{"id": 1, "form": "...", "lemma": "...", "upos": "...", "feats": "..."}}, ...]}}"""
_ANSWER_FORMAT_BATCH = """Answer with one JSON object of this form: one item per sentence, with its sent_id, and exactly one entry per word, in the same order:
{{"sentences": [{{"sent_id": "...", "words": [{{"id": 1, "form": "...", "lemma": "...", "upos": "...", "feats": "..."}}, ...]}}, ...]}}"""
assert _ANSWER_FORMAT_V1 in INSTRUCTIONS
BATCH_INSTRUCTIONS = INSTRUCTIONS.replace(
    "Annotate every word of the Old Church Slavonic sentence below.",
    "Annotate every word of each Old Church Slavonic sentence below.").replace(_ANSWER_FORMAT_V1, _ANSWER_FORMAT_BATCH)


def build_batch_prompt(items, examples=(), feedback=None):
    """items: [(sent_id, forms)]; feedback: {sent_id: what was wrong}, for the retry."""
    parts = [BATCH_INSTRUCTIONS.format(
        upos=", ".join(UPOS_TAGS),
        feats="; ".join(f"{name}={vals}" for name, vals in FEATURE_VALUES.items()))]
    if examples:
        parts.append("Annotated examples:")
        for i, ex in enumerate(examples, 1):
            ex_forms = [w["form"] for w in ex["words"]]
            parts.append(f"Example {i} ({len(ex_forms)} words):\n{numbered(ex_forms)}\n"
                         f"Answer:\n{gold_answer(ex)}")
    blocks = [f"Sentence {sid} ({len(forms)} words):\n{numbered(forms)}" for sid, forms in items]
    parts.append(f"Sentences to annotate ({len(items)}):\n\n" + "\n\n".join(blocks))
    if feedback:
        problems = "; ".join(f"{sid}: {why}" for sid, why in feedback.items())
        parts.append(f"In your previous answer, these sentences could not be used ({problems}). "
                     "Answer again for exactly the sentences above.")
    else:
        parts.append("Answer:")
    return "\n\n".join(parts)


def batch_schema():
    """JSON schema for a batch answer (the number of words per sentence is checked afterwards)."""
    word = answer_schema(1)["properties"]["words"]["items"]
    sentence = {"type": "object",
                "properties": {"sent_id": {"type": "string"},
                               "words": {"type": "array", "items": word}},
                "required": ["sent_id", "words"]}
    return {"type": "object",
            "properties": {"sentences": {"type": "array", "items": sentence}},
            "required": ["sentences"]}


def parse_batch_answer(text, items):
    """-> ({sent_id: words}, {sent_id: what is wrong}) for the sentences of one request."""
    try:
        data = extract_json(text)
    except ValueError as exc:
        return {}, {sid: str(exc) for sid, _ in items}
    entries = data.get("sentences") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return {}, {sid: 'the JSON has no "sentences" list' for sid, _ in items}
    by_id = {}
    for entry in entries:
        if isinstance(entry, dict) and "sent_id" in entry:
            by_id.setdefault(str(entry["sent_id"]).strip(), entry)
    ok, problems = {}, {}
    for sid, forms in items:
        entry = by_id.get(sid)
        if entry is None:
            problems[sid] = "missing from the answer"
            continue
        try:
            ok[sid] = check_words(entry.get("words"), len(forms))
        except ValueError as exc:
            problems[sid] = str(exc)
    return ok, problems


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def pick_examples(train, k, seed=FEWSHOT_SEED):
    """k fixed training sentences of 5-10 words, spread over the manuscripts in proportion
    to the training set (like the samples). Same train file + seed = same examples."""
    if k == 0:
        return []
    groups = {}
    for sid, s in train.items():
        if 5 <= len(s["words"]) <= 10 and all(sc.gold_lemma_is_scorable(w["lemma"]) for w in s["words"]):
            groups.setdefault(manuscript_of(s["source"]), []).append(sid)
    counts = allocate({g: len(ids) for g, ids in groups.items()}, k)
    rng = random.Random(seed)
    chosen = set()
    for g in sorted(groups):
        chosen.update(rng.sample(groups[g], counts[g]))
    return [sid for sid in train if sid in chosen]


def load_dotenv(*folders):
    """Read KEY=value lines from .env files (repo, then project folder) without overriding."""
    for folder in folders:
        path = Path(folder) / ".env"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, val = line.split("=", 1)
                    os.environ.setdefault(key.strip(), val.strip().strip("'\""))


def spread(ids, limit):
    """limit ids spread evenly over the sample, so a short test still covers every manuscript."""
    if not limit or limit >= len(ids):
        return list(ids)
    return [ids[i * len(ids) // limit] for i in range(limit)]


# ---------------------------------------------------------------------------
# Talking to the model
# ---------------------------------------------------------------------------
class ModelUnavailable(RuntimeError):
    """The model server cannot be reached: stop the run instead of failing every sentence."""


def http_json(url, body=None, timeout=10):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_transport(host, think, num_ctx, seed, timeout, sink, top_p=None, top_k=None):
    """Lets Ala's UnifiedModelClient talk to Ollama's own /api/chat, which (unlike the
    OpenAI-style /v1 endpoint) can switch Qwen3's thinking on and off and set the context size.
    Thinking text and stop reason are put in `sink` for the logs."""
    def transport(payload):
        options = {"temperature": payload["temperature"], "num_predict": payload["max_tokens"],
                   "num_ctx": num_ctx, "seed": seed}
        if top_p is not None:
            options["top_p"] = top_p
        if top_k is not None:
            options["top_k"] = top_k
        body = {"model": payload["model"], "messages": payload["messages"], "stream": False,
                "think": think, "options": options}
        if payload.get("format"):
            body["format"] = payload["format"]
        try:
            data = http_json(f"{host}/api/chat", body, timeout=timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code == 404 and "not found" in detail:
                raise ModelUnavailable(f"Ollama has no model {payload['model']}: run  ollama pull {payload['model']}")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}")
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ConnectionRefusedError):
                raise ModelUnavailable(f"cannot reach Ollama at {host}: is the Ollama app open?")
            raise RuntimeError(f"Ollama connection error: {exc.reason}")
        message = data.get("message") or {}
        sink["thinking"] = message.get("thinking") or ""
        sink["done_reason"] = data.get("done_reason")
        return {"model": data.get("model"),
                "choices": [{"message": {"content": message.get("content") or ""}}],
                "usage": {"prompt_tokens": data.get("prompt_eval_count") or 0,
                          "completion_tokens": data.get("eval_count") or 0}}
    return transport


def ollama_info(host, model):
    """Ollama version and the model's exact digest and quantization, for config.json."""
    info = {}
    try:
        info["ollama_version"] = http_json(f"{host}/api/version").get("version")
        for m in http_json(f"{host}/api/tags").get("models", []):
            if m.get("name") == model or m.get("model") == model:
                details = m.get("details") or {}
                info.update(digest=m.get("digest"), quantization=details.get("quantization_level"),
                            parameter_size=details.get("parameter_size"))
    except Exception as exc:  # only metadata: never stop a run for it
        info["error"] = str(exc)
    return info


def lexicon_info(path):
    """What config.json records about the lexicon used for hints."""
    import hashlib
    path = Path(path).resolve()
    data = path.read_bytes()
    return {"path": str(path.relative_to(REPO)) if REPO in path.parents else str(path),
            "run": path.parent.name, "sha1": hashlib.sha1(data).hexdigest(),
            "entries": sum(1 for line in data.decode("utf-8").splitlines() if line.strip())}


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class QuotaExhausted(ModelUnavailable):
    """The API's free daily quota is used up: resume the run the next day."""


class ServersBusy(ModelUnavailable):
    """Google's servers stayed overloaded ("high demand"). Failed tries count against the free
    daily quota (20 requests a day for gemini-4-hydrogen), so the run stops instead of retrying."""


_sleep = time.sleep  # replaced in the tests


def _post_json(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _retry_delay(detail, default):
    """Seconds to wait after a 429, from the API's own "retryDelay" when it gives one."""
    match = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', detail)
    return float(match.group(1)) + 1 if match else default


def openai_transport(base_url, api_key, timeout, sink, temperature=None, reasoning_effort=None,
                     rpm=0, max_waits=5, wait_seconds=60, overload_tries=2, overload_wait=300):
    """Lets Ala's UnifiedModelClient call an OpenAI-compatible API (Gemini) with the run's settings.
    Temperature and reasoning effort are sent only when set, so the model's defaults apply otherwise.
    Requests are spaced to stay under `rpm` per minute; per-minute limits and busy servers are
    waited out; a used-up daily quota, a wrong key or a wrong model name stop the run.
    Overloaded servers (503 "high demand") get only `overload_tries` tries, `overload_wait` seconds
    apart, because failed tries also use up the free daily quota; then the run stops (ServersBusy)."""
    state = {"last": 0.0, "overloaded": 0}

    def transport(payload):
        body = {"model": payload["model"], "messages": payload["messages"]}
        if temperature is not None:
            body["temperature"] = temperature
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if payload.get("response_format"):
            body["response_format"] = payload["response_format"]
        headers = {"Authorization": f"Bearer {api_key}"}
        for attempt in range(max_waits + 1):
            if rpm:
                gap = 60.0 / rpm - (time.monotonic() - state["last"])
                if gap > 0:
                    _sleep(gap)
            state["last"] = time.monotonic()
            try:
                data = _post_json(f"{base_url}/chat/completions", body, headers, timeout)
                state["overloaded"] = 0
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                if exc.code == 429 and ("PerDay" in detail or "per day" in detail.lower()):
                    raise QuotaExhausted("the free daily quota of the API is used up for today")
                if exc.code == 503:
                    state["overloaded"] += 1
                    if state["overloaded"] >= overload_tries:
                        state["overloaded"] = 0
                        raise ServersBusy(
                            f"Google's servers are overloaded (\"high demand\"), {overload_tries} tries in a row. "
                            "Failed tries also count against the 20 requests a day, so the run stops here "
                            "instead of retrying. Try again in an hour or two")
                    print(f"      (Google's servers are overloaded (\"high demand\"): waiting {overload_wait / 60:.0f} min, "
                          f"try {state['overloaded']} of {overload_tries})", flush=True)
                    sink["waited"] = sink.get("waited", 0) + overload_wait
                    _sleep(overload_wait)
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < max_waits:
                    delay = _retry_delay(detail, wait_seconds)
                    sink["waited"] = sink.get("waited", 0) + delay
                    why = "your per-minute limit was reached" if exc.code == 429 else f"server error {exc.code}"
                    print(f"      ({why}: waiting {delay:.0f} s, try {attempt + 1} of {max_waits})", flush=True)
                    _sleep(delay)
                    continue
                if exc.code in (400, 401, 403, 404):
                    raise ModelUnavailable(f"API error {exc.code}: {detail[:400]}")
                raise RuntimeError(f"API error {exc.code}: {detail[:300]}")
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, TimeoutError):
                    raise RuntimeError(f"API timeout: {exc.reason}")
                raise ModelUnavailable(f"cannot reach {base_url}: {exc.reason}")
        usage = data.get("usage") or {}
        sink["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        sink["done_reason"] = ((data.get("choices") or [{}])[0]).get("finish_reason")
        sink["model"] = data.get("model")
        data["cost_usd"] = 0.0  # free tier: stops the client from logging an estimated price
        return data
    return transport


def token_budget(n_words, think):
    """max_tokens for one answer: about 100 per word, plus room for thinking."""
    return 256 + 100 * n_words + (8000 if think else 0)


def annotate(client, forms, examples, think, temperature, sink, use_schema=True, hints=None):
    """Ask the model about one sentence; retry once if the answer is unusable.
    -> (words or None, list of attempt records)."""
    attempts, feedback = [], None
    for attempt in (1, 2):
        sink.clear()
        prompt = build_prompt(forms, examples, feedback, hints)
        extra = {"format": answer_schema(len(forms))} if use_schema else {}
        record = {"attempt": attempt, "prompt": prompt}
        started = time.perf_counter()
        try:
            resp = client.generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=temperature,
                                   max_tokens=token_budget(len(forms), think), extra_params=extra)
        except ModelUnavailable:
            raise
        except Exception as exc:  # timeout, HTTP error: counts as a failed attempt
            record.update(error=f"{type(exc).__name__}: {exc}",
                          seconds=round(time.perf_counter() - started, 2))
            attempts.append(record)
            feedback = None
            continue
        record.update(seconds=round(resp.duration_ms / 1000, 2), prompt_tokens=resp.prompt_tokens,
                      completion_tokens=resp.completion_tokens, done_reason=sink.get("done_reason"),
                      thinking_chars=len(sink.get("thinking", "")), thinking=sink.get("thinking", ""),
                      output=resp.text)
        try:
            words = parse_answer(resp.text, len(forms))
            attempts.append(record)
            return words, attempts
        except ValueError as exc:
            record["error"] = str(exc)
            attempts.append(record)
            feedback = (resp.text, str(exc))
    return None, attempts


def annotate_batch(client, items, examples, temperature, sink, schema_param=None):
    """Ask about several sentences in one request; retry once, in one request, the sentences
    whose answer is unusable (or the whole batch after an error).
    -> ({sent_id: words or None}, list of request records)."""
    results, requests, todo, feedback = {}, [], list(items), None
    for attempt in (1, 2):
        if not todo:
            break
        sink.clear()
        prompt = build_batch_prompt(todo, examples, feedback)
        extra = schema_param(batch_schema()) if schema_param else {}
        record = {"attempt": attempt, "sent_ids": [sid for sid, _ in todo], "prompt": prompt}
        started = time.perf_counter()
        try:
            resp = client.generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=temperature or 0.0,
                                   max_tokens=1000 + 150 * sum(len(f) for _, f in todo), extra_params=extra)
        except ModelUnavailable:
            raise
        except Exception as exc:  # timeout, server error: the whole batch is tried again
            record.update(error=f"{type(exc).__name__}: {exc}",
                          seconds=round(time.perf_counter() - started, 2))
            requests.append(record)
            feedback = None
            continue
        ok, problems = parse_batch_answer(resp.text, todo)
        record.update(seconds=round(resp.duration_ms / 1000, 2), waited_seconds=sink.get("waited", 0),
                      prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                      reasoning_tokens=sink.get("reasoning_tokens"), done_reason=sink.get("done_reason"),
                      model=sink.get("model") or resp.model, output=resp.text, problems=problems)
        requests.append(record)
        results.update(ok)
        todo = [(sid, forms) for sid, forms in todo if sid in problems]
        feedback = problems
    for sid, _ in items:
        results.setdefault(sid, None)
    return results, requests


def unanswered(sent_ids, attempts_by_sid):
    """Sentences whose last attempt got no answer at all (timeout, server error). They are not
    counted as wrong (the protocol counts unusable answers, not missing ones): the run stops and
    asks for them again on --resume."""
    return [sid for sid in sent_ids if attempts_by_sid.get(sid) and "error" in attempts_by_sid[sid][-1]
            and "output" not in attempts_by_sid[sid][-1]]


class NoAnswer(ModelUnavailable):
    """The model server gave no answer twice: stop, and ask again on --resume."""


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def read_done(path):
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(str(json.loads(line)["sent_id"]))
    return done


def append_jsonl(path, obj):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Lemma/UPOS/FEATS baseline: a model alone on the fixed samples.")
    ap.add_argument("--backend", choices=["ollama", "gemini"], default="ollama",
                    help="ollama: local model (default); gemini: Google's API, key in .env")
    ap.add_argument("--model", default=None, help="default qwen3:8b (ollama) or gemini-4-hydrogen (gemini)")
    ap.add_argument("--host", default=None, help="Ollama address (default http://localhost:11434)")
    ap.add_argument("--base-url", default=GEMINI_BASE_URL, help="OpenAI-compatible API address (gemini backend)")
    ap.add_argument("--api-key-env", default="GEMINI_API_KEY", help="name of the .env variable holding the API key")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--confirm-test", action="store_true",
                    help="needed for --split test: the test sample is scored only twice in the project")
    ap.add_argument("--limit", type=int, default=0, help="only N sentences, spread over the sample (quick test)")
    ap.add_argument("--shots", type=int, default=0, help="few-shot examples from train (0 = zero-shot)")
    ap.add_argument("--batch", type=int, default=None,
                    help="sentences per request (default 1 for ollama, 25 for gemini)")
    ap.add_argument("--rpm", type=float, default=None,
                    help="at most this many requests per minute (default: no limit for ollama, 4 for gemini)")
    ap.add_argument("--think", choices=["on", "off"], default="off", help="Qwen3 thinking mode (ollama only)")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None,
                    help="gemini only; default: the model's own setting (Gemini 3+ always thinks)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="ollama: 0 without thinking, 0.6 with (Qwen's advice); gemini: the model's default")
    ap.add_argument("--num-ctx", type=int, default=16384, help="context window in tokens (ollama)")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds before one request is given up (Gemini batches can take 10+ min)")
    ap.add_argument("--no-schema", action="store_true", help="don't force the JSON shape (structured output)")
    ap.add_argument("--lexicon", metavar="LEXICON_JSONL",
                    help="Qwen + lexicon: add the entries of an agent lexicon as hints (ollama, one sentence per request)")
    ap.add_argument("--seed", metavar="SKETCH",
                    help="Qwen + seed: add Lucy's grammar sketch (data/seed/grammar_sketch_v1.txt) as hints "
                         "(ollama, one sentence per request)")
    ap.add_argument("--hint-fields", choices=["all", "lemma"], default="all",
                    help="with --lexicon: give the agent lexicon's lemma, part of speech and features (all), or "
                         "its lemma only (lemma)")
    ap.add_argument("--hint-min-confidence", type=float, default=0.0, metavar="X",
                    help="with --lexicon: leave out lexicon entries below this confidence (default 0: all)")
    ap.add_argument("--resume", metavar="RUN_ID", help="continue a run that stopped halfway")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.split == "test" and not args.confirm_test:
        print("The test sample is scored only twice in the whole project (baselines, final run).\n"
              "If that is what you are doing, add --confirm-test.")
        return 2

    if args.lexicon and not args.resume:
        if args.backend != "ollama" or (args.batch or 1) != 1:
            print("--lexicon works with the local model, one sentence per request (the Qwen + lexicon condition).")
            return 2
        if not Path(args.lexicon).exists():
            print(f"No lexicon at {args.lexicon}.")
            return 2
    if args.seed and not args.resume:
        if args.backend != "ollama" or (args.batch or 1) != 1:
            print("--seed works with the local model, one sentence per request (the Qwen + seed condition).")
            return 2
        if not Path(args.seed).exists():
            print(f"No grammar sketch at {args.seed}.")
            return 2

    logger = RunLogger(run_id=args.resume, logs_dir=LOGS_DIR)
    run_dir = RESULTS_DIR / logger.run_id
    if args.resume and not (run_dir / "config.json").exists():
        print(f"No run {args.resume} in results/.")
        return 2
    if args.resume:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        print(f"Resuming {logger.run_id}; its settings come from config.json.")
        backend = config.get("backend_name", "ollama")
    else:
        config, backend = None, args.backend
    api_key = None
    if backend == "gemini":
        load_dotenv(REPO, REPO.parent)
        key_env = config.get("api_key_env", args.api_key_env) if config else args.api_key_env
        api_key = os.environ.get(key_env)
        if not api_key:
            print(f"No API key: add a line  {key_env}=<your key>  to the .env file in your project folder\n"
                  "(the folder that contains ocs-agentic-nlp). Never paste the key into code or chats.")
            return 2

    if config is None:
        is_api = backend == "gemini"
        think = (args.think == "on") if not is_api else None
        temperature = args.temperature if args.temperature is not None else (
            None if is_api else (0.6 if think else 0.0))
        batch = args.batch or (25 if is_api else 1)
        rpm = args.rpm if args.rpm is not None else (4 if is_api else 0)
        model = args.model or ("gemini-4-hydrogen" if is_api else "qwen3:8b")
        host = (args.host or "http://localhost:11434").rstrip("/")
        host = host[:-3] if host.endswith("/v1") else host
        sample_file = SAMPLES_DIR / SAMPLE_FILES[args.split]
        ids = spread(sc.load_ids(sample_file), args.limit)
        train = sc.load_gold(UD_DIR / "cu_proiel-ud-train.conllu") if args.shots else {}
        example_ids = pick_examples(train, args.shots)
        config = {
            "run_id": logger.run_id, "task": "lemma+upos+feats baseline (no agent)",
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": model, "backend_name": backend,
            "backend": "OpenAI-compatible API" if is_api else "ollama /api/chat",
            "host": args.base_url.rstrip("/") if is_api else host,
            "api_key_env": args.api_key_env if is_api else None,
            "think": think, "temperature": temperature,
            "reasoning_effort": args.reasoning_effort if is_api else None,
            "seed": SEED, "num_ctx": None if is_api else args.num_ctx,
            "top_p": 0.95 if think else None, "top_k": 20 if think else None,
            "batch": batch, "rpm": rpm,
            "json_schema": not args.no_schema,
            "prompt_version": (SEED_LEXICON_PROMPT_VERSION if args.lexicon and args.seed else
                               LEXICON_PROMPT_VERSION if args.lexicon else SEED_PROMPT_VERSION if args.seed else
                               BATCH_PROMPT_VERSION if batch > 1 else PROMPT_VERSION),
            "lexicon": lexicon_info(args.lexicon) if args.lexicon else None,
            "hint_min_confidence": args.hint_min_confidence if args.lexicon else None,
            "hint_fields": args.hint_fields if args.lexicon else None,
            "seed_sketch": seed_info(args.seed) if args.seed else None,
            "system_prompt": SYSTEM_PROMPT,
            "shots": args.shots, "fewshot_ids": example_ids, "fewshot_seed": FEWSHOT_SEED,
            "split": args.split, "sample_file": str(sample_file.relative_to(REPO)),
            "limit": args.limit, "n_sentences": len(ids), "sent_ids": ids,
            "model_info": {} if is_api else ollama_info(host, model),
        }
        if args.lexicon and args.hint_fields == "lemma":
            config["prompt_version"] += "-lemma"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.log_run_start({k: v for k, v in config.items() if k != "sent_ids"})

    # every setting comes from config.json from here on, so a resumed run continues unchanged
    model, think, temperature = config["model"], config["think"], config["temperature"]
    batch, ids, example_ids = config.get("batch", 1), config["sent_ids"], config["fewshot_ids"]
    use_schema = config["json_schema"]
    if backend == "ollama" and args.host and args.resume:
        config["host"] = args.host.rstrip("/")
    split = config["split"]
    gold = sc.load_gold(UD_DIR / f"cu_proiel-ud-{split}.conllu")
    sample_file = REPO / config["sample_file"]
    examples = ([sc.load_gold(UD_DIR / "cu_proiel-ud-train.conllu")[s] for s in example_ids]
                if example_ids else [])
    pred_path, raw_path, req_path = run_dir / "predictions.jsonl", run_dir / "raw.jsonl", run_dir / "requests.jsonl"
    lexicon = load_lexicon(REPO / config["lexicon"]["path"]) if config.get("lexicon") else None
    seed = None
    if config.get("seed_sketch"):
        now = seed_info(REPO / config["seed_sketch"]["path"])
        if (now["sha1"], now["examples_sha1"]) != (config["seed_sketch"]["sha1"], config["seed_sketch"]["examples_sha1"]):
            print("The grammar sketch changed since this run started; start a new run instead of resuming.")
            return 2
        seed = load_seed(REPO / config["seed_sketch"]["path"])

    sink = {}
    if backend == "gemini":
        transport = openai_transport(config["host"], api_key, args.timeout, sink, temperature=temperature,
                                     reasoning_effort=config["reasoning_effort"], rpm=config["rpm"])
        provider = "openai"
        schema_param = (lambda s: {"response_format": {"type": "json_schema", "json_schema":
                                                       {"name": "annotation", "schema": s}}}) if use_schema else None
    else:
        transport = ollama_transport(config["host"], think, config["num_ctx"], SEED, args.timeout, sink,
                                     top_p=config.get("top_p"), top_k=config.get("top_k"))
        provider = "local"
        schema_param = (lambda s: {"format": s}) if use_schema else None
    client = UnifiedModelClient(model=model, provider=provider, timeout_seconds=args.timeout,
                                logger=logger, transport=transport)

    done = read_done(pred_path)
    todo = [sid for sid in ids if sid not in done]
    shots = f"few-shot ({len(examples)})" if examples else "zero-shot"
    min_conf = config.get("hint_min_confidence") or 0.0
    if lexicon is not None:
        shots += (f" + lexicon hints ({config['lexicon']['run']}" + (", lemmas only" if config.get("hint_fields") == "lemma" else "")
                  + (f", confidence ≥ {min_conf:g})" if min_conf else ")"))
    if seed is not None:
        shots += f" + Lucy's seed as hints ({config['seed_sketch']['rows']} lines)"
    mode = (f"{shots}, thinking {'on' if think else 'off'}" if backend == "ollama"
            else f"{shots}, {batch} sentences per request, at most {config['rpm']:g} requests per minute")
    print(f"{logger.run_id}: {model}, {mode}, {len(todo)} of {len(ids)} {split} sentences to do.")
    print("(The first request also loads the model, so it is slower.)\n" if backend == "ollama" else "")

    started = time.perf_counter()
    try:
        if batch == 1 and backend == "ollama":
            for i, sid in enumerate(todo, 1):
                forms = [w["form"] for w in gold[sid]["words"]]
                hints = make_hints(forms, lexicon, seed, min_conf, config.get("hint_fields") or "all")
                words, attempts = annotate(client, forms, examples, think, temperature, sink,
                                           use_schema=use_schema, hints=hints)
                if words is None and unanswered([sid], {sid: attempts}):
                    raise NoAnswer(f"no answer for sentence {sid} after two tries ({attempts[-1]['error']})")
                append_jsonl(raw_path, {"sent_id": sid, "n_words": len(forms), "ok": words is not None,
                                        "attempts": attempts})
                append_jsonl(pred_path, {"sent_id": sid, "words": words} if words else {"sent_id": sid, "failed": True})
                secs = sum(a.get("seconds", 0) for a in attempts)
                status = "ok" if words else f"FAILED ({attempts[-1].get('error', '?')})"
                retry = " after a retry" if words and len(attempts) == 2 else ""
                counter = f"[{i}/{len(todo)}]"
                print(f"  {counter:>9} {sid:>7}  {len(forms):>2} words  {secs:6.1f} s  {status}{retry}")
        else:
            chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
            first_request = sum(1 for _ in req_path.open(encoding="utf-8")) if req_path.exists() else 0
            for b, chunk in enumerate(chunks, 1):
                items = [(sid, [w["form"] for w in gold[sid]["words"]]) for sid in chunk]
                results, requests = annotate_batch(client, items, examples, temperature, sink, schema_param)
                for rec in requests:
                    first_request += 1
                    rec["request_id"] = first_request
                    append_jsonl(req_path, rec)
                by_sid = {sid: [r for r in requests if sid in r["sent_ids"]] for sid, _ in items}
                missing = set(unanswered([sid for sid, _ in items], by_sid))
                for sid, forms in items:
                    if sid in missing:
                        continue                      # not saved: asked again on --resume
                    attempts = []
                    for rec in requests:
                        if sid in rec["sent_ids"]:
                            problem = rec.get("error") or rec.get("problems", {}).get(sid)
                            attempts.append({"attempt": rec["attempt"], "request_id": rec["request_id"],
                                             **({"error": problem} if problem else {})})
                    words = results[sid]
                    append_jsonl(raw_path, {"sent_id": sid, "n_words": len(forms), "ok": words is not None,
                                            "attempts": attempts})
                    append_jsonl(pred_path, {"sent_id": sid, "words": words} if words else {"sent_id": sid, "failed": True})
                n_ok = sum(1 for sid, _ in items if results[sid] is not None)
                secs = sum(r.get("seconds", 0) for r in requests)
                retried = sum(1 for r in requests if r["attempt"] == 2 and "error" not in r)
                note = f", {len(requests[-1]['sent_ids'])} retried" if retried else ""
                note += f", {len(missing)} without an answer (asked again on --resume)" if missing else ""
                counter = f"[{b}/{len(chunks)}]"
                print(f"  {counter:>9} {len(items):>2} sentences {sum(len(f) for _, f in items):>4} words "
                      f"{secs:6.1f} s  {n_ok}/{len(items)} ok{note}", flush=True)
                if missing:
                    raise NoAnswer(f"the API gave no answer for {len(missing)} sentences after two tries "
                                   "(timeouts or server errors). They are not counted as wrong")
    except QuotaExhausted as exc:
        print(f"\nStopped: {exc}. Nothing is lost: the quota resets at midnight Pacific time (9:00 in Paris).\n"
              f"Continue then with:  python -m evaluation.run_baseline --resume {logger.run_id}")
        logger.log_run_end(status="stopped", summary={"reason": str(exc)})
        return 1
    except ModelUnavailable as exc:
        later = " later (the server may be busy)" if isinstance(exc, NoAnswer) else ""
        print(f"\nStopped: {exc}\nNothing is lost. Continue{later} with:  python -m evaluation.run_baseline --resume {logger.run_id}")
        logger.log_run_end(status="stopped", summary={"reason": str(exc)})
        return 1
    except KeyboardInterrupt:
        print(f"\nStopped by you. Continue with:  python -m evaluation.run_baseline --resume {logger.run_id}")
        logger.log_run_end(status="interrupted")
        return 1

    elapsed = time.perf_counter() - started
    preds, read_stats = sc.load_predictions(pred_path)
    result = sc.score(gold, preds, ids=ids)
    failed_ids = sorted({str(json.loads(line)["sent_id"]) for line in raw_path.read_text(encoding="utf-8").splitlines()
                         if line.strip() and not json.loads(line)["ok"]})
    result["run"] = {"run_id": logger.run_id, "failed_sentences": len(failed_ids),
                     "failed_ids": failed_ids, "seconds_this_session": round(elapsed, 1)}
    (run_dir / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    buf = StringIO()
    with redirect_stdout(buf):
        sc.print_report(result)
    (run_dir / "report.txt").write_text(buf.getvalue(), encoding="utf-8")

    print("\n" + buf.getvalue())
    if todo:
        per = elapsed / len(todo)
        full = len(sc.load_ids(sample_file))
        print(f"Time: {elapsed / 60:.1f} min, {per:.1f} s per sentence on average. "
              f"The whole {split} sample ({full} sentences) would take about {per * full / 3600:.1f} h.")
    print(f"Failed sentences (scored as wrong): {len(failed_ids)}.  Everything is in results/{logger.run_id}/")
    overall = result["subsets"]["overall"]["metrics"]
    logger.log_run_end(status="completed", total_duration_ms=elapsed * 1000,
                       summary={m: overall[m]["accuracy"] for m in sc.MAIN_METRICS})
    return 0


if __name__ == "__main__":
    sys.exit(main())
