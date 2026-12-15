"""Morphology-induction agent, version 0 (design: agents/DESIGN.md).

Builds a lexicon of Old Church Slavonic from the UNANNOTATED training words, one group of
related forms at a time:

  1. pick     the most frequent training form not yet in the lexicon
  2. group    it with forms that start like it, with their counts and example sentences
  3. propose  Qwen decides which forms belong to the same word, the lemma, part of speech,
              the features of each form and the ending pattern
  4. test     how many other stems in the corpus take (most of) the same endings
  5. accept   or let Qwen revise once with that evidence
  6. save     the entry in Ala's lexicon store, with its confidence and evidence sentences

In v0 the code decides the order of the steps and Qwen makes the linguistic decisions.

Run on your Mac (the Ollama app must be open), best overnight:

    python -m agents.induce_lexicon --forms 500
    python -m agents.induce_lexicon --resume run-2026-12-14-01     # after a stop

Writes results/<run ID>/:
    config.json     every setting
    steps.jsonl     one line per group: candidates, prompts, answers, test, decision, time
    lexicon.db      Ala's artefact store (SQLite; not in git)
    lexicon.jsonl   the same entries as text: committed, and read by the scoring
Every model call, tool call and lexicon change is also logged in logs/<run ID>.jsonl.

Data rules: the agent reads only the WORDS of UD train (Ala's UDLoader.to_agent_view), plus
the same 5 fixed annotated training sentences as the few-shot baseline. It never sees dev
or test sentences.
"""

import argparse
import bisect
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # allow `python agents/induce_lexicon.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.lexicon import form_key  # noqa: E402
from evaluation import run_baseline as rb  # noqa: E402
from evaluation import score as sc  # noqa: E402
from tools.artefact_store import ArtefactStore  # noqa: E402
from tools.artefact_tools import ArtefactTools  # noqa: E402
from tools.corpus_search import CorpusSearch  # noqa: E402
from tools.model_client import UnifiedModelClient  # noqa: E402
from tools.run_logger import RunLogger  # noqa: E402
from tools.ud_loader import UDLoader  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
AGENT_VERSION = "v0"
PROMPT_VERSION = "agent-v0"
MAX_CANDIDATES = 25        # forms shown to Qwen per group
CONTEXT_FORMS = 6          # forms (seed first) shown with an example sentence
SUPPORT_NEEDED = 3         # other stems that must share the ending pattern
ENDING_SHARE = 0.6         # ... sharing at least this share of the endings


# ---------------------------------------------------------------------------
# Words of the training set (no annotations)
# ---------------------------------------------------------------------------
class FormIndex:
    """Counts and example sentence IDs of every training form, by cleaned form key."""

    def __init__(self, sentences):
        self.count = Counter()
        self.surface = defaultdict(Counter)   # key -> spellings as they appear
        self.where = defaultdict(list)        # key -> first sentence IDs
        for sent in sentences:
            for tok in sent.tokens:
                key = form_key(tok.form)
                if not key:
                    continue
                self.count[key] += 1
                self.surface[key][tok.normalized_form] += 1
                if len(self.where[key]) < 20:
                    self.where[key].append(sent.sent_id)
        self.ranked = [k for k, _ in self.count.most_common()]
        self.sorted_keys = sorted(self.count)
        self._stems_by_ending = {}

    def spelling(self, key):
        """The most frequent spelling of a form key, as it appears in the manuscripts."""
        return self.surface[key].most_common(1)[0][0]

    def starting_with(self, prefix):
        i = bisect.bisect_left(self.sorted_keys, prefix)
        out = []
        while i < len(self.sorted_keys) and self.sorted_keys[i].startswith(prefix):
            out.append(self.sorted_keys[i])
            i += 1
        return out

    def stems_with_ending(self, ending):
        """Every stem (of at least 2 letters) that occurs with this ending."""
        if ending not in self._stems_by_ending:
            cut = len(ending)
            self._stems_by_ending[ending] = {k[:len(k) - cut] for k in self.count
                                             if k.endswith(ending) and len(k) - cut >= 2}
        return self._stems_by_ending[ending]


def candidates(index, seed, covered, max_forms=MAX_CANDIDATES):
    """Step 2: the seed and up to max_forms-1 uncovered forms that start like it.
    Short forms (3 letters or fewer: mostly function words) are analysed alone."""
    if len(seed) <= 3:
        return [seed]
    stem = seed[:max(3, len(seed) - 3)]
    others = [k for k in index.starting_with(stem)
              if k != seed and k not in covered and len(k) <= len(seed) + 4]
    others.sort(key=lambda k: (-index.count[k], k))
    return [seed] + others[:max_forms - 1]


def pattern_support(index, endings, own_stems=()):
    """Step 4: how many other stems take at least ENDING_SHARE of these endings?
    -> {"testable", "support", "need", "examples"}"""
    endings = sorted({e for e in endings if isinstance(e, str)})
    if len(endings) < 2:
        return {"testable": False, "support": None, "need": None, "examples": []}
    need = max(2, math.ceil(ENDING_SHARE * len(endings)))
    hits = Counter()
    for e in endings:
        hits.update(index.stems_with_ending(e))
    stems = [s for s, n in hits.items() if n >= need and s not in set(own_stems)]
    stems.sort(key=lambda s: (-hits[s], s))
    examples = [[s + e for e in endings if s in index.stems_with_ending(e)] for s in stems[:3]]
    return {"testable": True, "support": len(stems), "need": need, "examples": examples}


# ---------------------------------------------------------------------------
# Talking to Qwen
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an expert in Old Church Slavonic morphology and in Universal Dependencies (UD) "
    "annotation, following the conventions of the UD Old Church Slavonic PROIEL treebank. "
    "You answer with JSON only."
)

TASK = """You are building a lexicon of Old Church Slavonic from a corpus that has no annotations.

Seed form: «{seed}» ({count} occurrences in the corpus)

Forms in the corpus that start like it (form: occurrences):
{forms}

Example sentences:
{contexts}

Decide which of the listed forms are forms of the same word as the seed form. Use only forms from the list, and always include the seed form. Then give:
- "lemma": the dictionary form (nouns: nominative singular; verbs, including participles: infinitive), in lowercase, without titla or other diacritics.
- "upos": one UD part-of-speech tag from: {upos}.
- "lemma_feats": the features shared by all forms of the word (for example the gender of a noun), as Name=Value pairs joined by "|", or "_".
- "forms": for each form of this word, its most likely UD features: {{"form": "...", "feats": "..."}}, with "_" if it has none.
- "endings": the endings that distinguish these forms, as written (for example ["ъ", "а", "оу", "ꙑ"]).
- "confidence": a number from 0 to 1: how sure you are.
- "note": one short sentence explaining your decision.
Possible features: {feats}."""

FORMAT = """Answer with one JSON object of this form:
{"lemma": "...", "upos": "...", "lemma_feats": "...", "forms": [{"form": "...", "feats": "..."}], "endings": ["..."], "confidence": 0.0, "note": "..."}"""


def examples_block(examples):
    """The fixed annotated training sentences (the same 5 as the few-shot baseline)."""
    if not examples:
        return ""
    lines = ["Annotated example sentences from the treebank, to show its conventions (form → lemma, UPOS, features):"]
    for i, ex in enumerate(examples, 1):
        lines.append(f"Example {i}:")
        lines += [f"  {w['form']} → {w['lemma']}, {w['upos']}, {rb.feats_to_string(w['feats'])}" for w in ex["words"]]
    return "\n".join(lines)


def build_prompt(index, group, contexts, examples, revision=None):
    forms = "\n".join(f"{i}. {index.spelling(k)}: {index.count[k]}" for i, k in enumerate(group, 1))
    ctx = "\n".join(f"- «{form}»: {text}" for form, text in contexts) or "(none)"
    parts = [TASK.format(seed=index.spelling(group[0]), count=index.count[group[0]], forms=forms, contexts=ctx,
                         upos=", ".join(rb.UPOS_TAGS),
                         feats="; ".join(f"{n}={v}" for n, v in rb.FEATURE_VALUES.items()))]
    block = examples_block(examples)
    if block:
        parts.append(block)
    if revision:
        previous, evidence = revision
        parts.append(f"Your previous answer:\n{previous}\n\nCheck against the corpus: {evidence}\n"
                     "Revise your answer if needed; keep it if you are sure it is right.")
    parts.append(FORMAT)
    return "\n\n".join(parts)


def proposal_schema():
    return {"type": "object",
            "properties": {
                "lemma": {"type": "string"},
                "upos": {"type": "string", "enum": rb.UPOS_TAGS},
                "lemma_feats": {"type": "string"},
                "forms": {"type": "array", "items": {
                    "type": "object", "properties": {"form": {"type": "string"}, "feats": {"type": "string"}},
                    "required": ["form", "feats"]}},
                "endings": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "number"},
                "note": {"type": "string"}},
            "required": ["lemma", "upos", "lemma_feats", "forms", "endings", "confidence", "note"]}


def parse_proposal(text, group):
    """-> (proposal, problems). Forms not in the group are dropped; the seed must be kept."""
    try:
        data = rb.extract_json(text)
    except ValueError as exc:
        return None, [str(exc)]
    if not isinstance(data, dict):
        return None, ["the answer is not a JSON object"]
    problems = []
    lemma = data.get("lemma")
    if not isinstance(lemma, str) or not lemma.strip():
        return None, ["no lemma"]
    upos = str(data.get("upos", "")).strip().upper()
    if upos not in rb.UPOS_TAGS:
        problems.append(f"unknown part of speech {upos!r}")
    allowed = set(group)
    forms, dropped = [], []
    for f in data.get("forms") or []:
        if not isinstance(f, dict) or not isinstance(f.get("form"), str):
            continue
        key = form_key(f["form"])
        if key in allowed and key not in {x["key"] for x in forms}:
            feats = f.get("feats")
            forms.append({"key": key, "feats": feats if isinstance(feats, str) and feats.strip() else "_"})
        elif key not in allowed:
            dropped.append(f["form"])
    if group[0] not in {f["key"] for f in forms}:
        problems.append("the seed form is missing")
    try:
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0.0
    endings = [e.strip().lstrip("-–") for e in (data.get("endings") or []) if isinstance(e, str)]
    proposal = {"lemma": lemma.strip(), "upos": upos, "lemma_feats": str(data.get("lemma_feats") or "_"),
                "forms": forms, "endings": [form_key(e) if e else "" for e in endings],
                "confidence": confidence, "note": str(data.get("note", ""))[:300], "dropped_forms": dropped}
    return proposal, problems


def check_endings(proposal):
    """Keep only endings that end at least one of the chosen forms (else use the forms' own endings)."""
    keys = [f["key"] for f in proposal["forms"]]
    endings = [e for e in proposal["endings"] if any(k.endswith(e) for k in keys)]
    if len(set(endings)) < 2 and len(keys) >= 2:
        stem = _common_prefix(keys)
        endings = [k[len(stem):] for k in keys]
    return sorted(set(endings))


def _common_prefix(keys):
    first, last = min(keys), max(keys)
    i = 0
    while i < min(len(first), len(last)) and first[i] == last[i]:
        i += 1
    return first[:i]


def evidence_text(test, endings):
    if test["support"] == 0:
        return (f"no other stem in the corpus takes at least {test['need']} of the endings "
                f"{', '.join('-' + e if e else '(none)' for e in endings)}. "
                "This suggests the grouping or the endings may be wrong.")
    shown = "; ".join(", ".join(ex) for ex in test["examples"])
    return (f"only {test['support']} other stem(s) in the corpus take at least {test['need']} of the endings "
            f"{', '.join('-' + e if e else '(none)' for e in endings)} (for example: {shown}). "
            "This suggests the grouping or the endings may be wrong.")


# ---------------------------------------------------------------------------
# One group, steps 2 to 6
# ---------------------------------------------------------------------------
class Agent:
    def __init__(self, index, corpus, client, tools, logger, examples, use_schema=True):
        self.index, self.corpus, self.client, self.tools = index, corpus, client, tools
        self.logger, self.examples, self.use_schema = logger, examples, use_schema

    def contexts(self, group):
        """Example sentences for the first forms of the group, through Ala's corpus search."""
        out = []
        for key in group[:CONTEXT_FORMS]:
            spelling = self.index.spelling(key)
            limit = 2 if key == group[0] else 1
            for m in self.corpus.search(spelling, match_mode="exact", use_normalized=True, limit=limit):
                words = m.sentence_text.split()
                if len(words) > 25:
                    pos = next((i for i, w in enumerate(words) if form_key(w) == key), 0)
                    words = words[max(0, pos - 12): pos + 12]
                out.append((spelling, " ".join(words)))
        return out

    def ask(self, prompt):
        extra = {"format": proposal_schema()} if self.use_schema else {}
        started = time.perf_counter()
        resp = self.client.generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.0,
                                    max_tokens=3000, extra_params=extra)
        return resp.text, round(time.perf_counter() - started, 2)

    def process(self, seed, covered):
        """Steps 2-6 for one seed form. -> step record (also what is printed and saved)."""
        index = self.index
        if self.logger:
            with self.logger.track_tool("group_forms", {"seed": seed}) as ctx:
                group = candidates(index, seed, covered)
                ctx["output"] = group
        else:
            group = candidates(index, seed, covered)
        contexts = self.contexts(group)
        record = {"seed": seed, "seed_spelling": index.spelling(seed), "group": group, "attempts": []}

        revision, proposal, fallback = None, None, None   # fallback: a valid first answer that failed the test
        for attempt in (1, 2):
            prompt = build_prompt(index, group, contexts, self.examples, revision)
            try:
                text, secs = self.ask(prompt)
            except rb.ModelUnavailable:
                raise
            except Exception as exc:  # timeout, server error: one more try
                record["attempts"].append({"attempt": attempt, "prompt": prompt, "error": f"{type(exc).__name__}: {exc}"})
                revision = None
                proposal = None
                if fallback and attempt == 2:      # the revision failed: keep the first answer, as weak
                    proposal, kept = fallback
                    kept["decision"] = "accept_weak"
                continue
            proposal, problems = parse_proposal(text, group)
            step = {"attempt": attempt, "prompt": prompt, "output": text, "seconds": secs, "problems": problems}
            if proposal is None or problems:
                step["decision"] = "invalid"
                record["attempts"].append(step)
                revision = (text[:2000], "your answer could not be used (" + "; ".join(problems) + ").")
                proposal = None
                if fallback and attempt == 2:      # the revision failed: keep the first answer, as weak
                    proposal, kept = fallback
                    kept["decision"] = "accept_weak"
                continue
            endings = check_endings(proposal)
            own = [f["key"][:len(f["key"]) - len(e)] for f in proposal["forms"] for e in endings if f["key"].endswith(e)]
            if self.logger:
                with self.logger.track_tool("pattern_support", {"endings": endings}) as ctx:
                    test = pattern_support(index, endings, own)
                    ctx["output"] = test
            else:
                test = pattern_support(index, endings, own)
            step.update(endings=endings, test=test)
            weak = test["testable"] and test["support"] < SUPPORT_NEEDED
            record["attempts"].append(step)
            if weak and attempt == 1:
                step["decision"] = "revise"
                revision = (text[:2000], evidence_text(test, endings))
                fallback = (proposal, step)
                continue
            step["decision"] = "accept_weak" if weak else "accept"
            break

        if proposal is None:
            record.update(decision="rejected", lemma_id=None)
            if self.logger:
                self.logger.log_hypothesis(f"group of «{index.spelling(seed)}»", "rejected", 0.0, [])
            return record

        last = next(s for s in reversed(record["attempts"]) if s.get("decision", "").startswith("accept"))
        weak = last["decision"] == "accept_weak"
        confidence = round(proposal["confidence"] * (0.5 if weak else 1.0), 3)
        record.update(decision="accepted_after_revision" if last["attempt"] == 2 and not weak else last["decision"],
                      lemma=proposal["lemma"], upos=proposal["upos"], confidence=confidence,
                      forms=[f["key"] for f in proposal["forms"]], note=proposal["note"])
        record["lemma_id"] = self.save(proposal, last.get("endings", []), last.get("test", {}), confidence)
        if self.logger:
            self.logger.log_hypothesis(
                f"{proposal['lemma']} ({proposal['upos']}): {', '.join(index.spelling(f['key']) for f in proposal['forms'])}",
                record["decision"], confidence, [f"ud:{s}" for f in proposal["forms"] for s in index.where[f["key"]][:2]])
        return record

    def save(self, proposal, endings, test, confidence):
        """Step 6: lexicon entry (merged with an existing entry of the same lemma) and ending pattern."""
        index = self.index
        analyses = [{"form": index.spelling(f["key"]), "key": f["key"], "upos": proposal["upos"], "feats": f["feats"],
                     "count": index.count[f["key"]], "evidence": [f"ud:{s}" for s in index.where[f["key"]][:3]]}
                    for f in proposal["forms"]]
        same = [e for e in self.tools.search_lexicon(lemma_query=proposal["lemma"], upos=proposal["upos"])
                if e["lemma"] == proposal["lemma"]]
        lemma_id = None
        if same:
            old = same[0]
            lemma_id = old["lemma_id"]
            known = {a.get("key") for a in analyses}
            analyses = [a for a in old["form_analyses"] if a.get("key") not in known] + analyses
            confidence = max(confidence, old["confidence"])
        evidence = sorted({e for a in analyses for e in a["evidence"]})
        saved = self.tools.add_or_update_lexicon(
            lemma=proposal["lemma"], lemma_id=lemma_id, upos=proposal["upos"], feats=proposal["lemma_feats"],
            attested_forms=[a["form"] for a in analyses], form_analyses=analyses,
            confidence=confidence, evidence_ids=evidence)
        if len(endings) >= 2:
            self.tools.add_or_update_ending(
                ending="|".join(endings), upos=proposal["upos"], lemma_class=f"like {proposal['lemma']}",
                examples=[a["form"] for a in analyses][:8], confidence=confidence,
                evidence_ids=[f"stems:{test.get('support')}"])
        return saved["lemma_id"]


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def export_lexicon(tools, path):
    entries = tools.store.search_lexicon()
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
    return len(entries)


def fixed_examples(shots):
    """The few-shot baseline's fixed annotated training sentences, and nothing else from train's annotations."""
    if not shots:
        return [], []
    train = sc.load_gold(rb.UD_DIR / "cu_proiel-ud-train.conllu")
    ids = rb.pick_examples(train, shots)
    return ids, [train[s] for s in ids]


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Morphology-induction agent v0: builds a lexicon from the training words.")
    ap.add_argument("--forms", type=int, default=500, help="cover the N most frequent training forms (default 500)")
    ap.add_argument("--max-groups", type=int, default=0, help="stop after N groups (quick test)")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--shots", type=int, default=5, help="fixed annotated examples shown to Qwen (default 5, as the baseline)")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--resume", metavar="RUN_ID")
    return ap.parse_args(argv)


def main(argv=None, transport=None):
    args = parse_args(argv)
    logger = RunLogger(run_id=args.resume, logs_dir=rb.LOGS_DIR)
    run_dir = rb.RESULTS_DIR / logger.run_id
    if args.resume:
        if not (run_dir / "config.json").exists():
            print(f"No run {args.resume} in results/.")
            return 2
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        print(f"Resuming {logger.run_id}; its settings come from config.json.")
    else:
        example_ids, _ = fixed_examples(args.shots)
        config = {"run_id": logger.run_id, "task": "lexicon induction (agent)", "agent_version": AGENT_VERSION,
                  "prompt_version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT,
                  "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "model": args.model, "backend": "ollama /api/chat", "host": args.host.rstrip("/"),
                  "think": False, "temperature": 0.0, "seed": rb.SEED, "num_ctx": 16384, "json_schema": True,
                  "forms_target": args.forms, "max_candidates": MAX_CANDIDATES, "support_needed": SUPPORT_NEEDED,
                  "ending_share": ENDING_SHARE, "shots": args.shots, "fewshot_ids": example_ids,
                  "data": "UD train, words only (UDLoader.to_agent_view)",
                  "model_info": rb.ollama_info(args.host.rstrip("/"), args.model) if transport is None else {}}
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.log_run_start(config)

    # the agent's data: words only
    loader = UDLoader()
    sentences = loader.to_agent_view(loader.load_file(rb.UD_DIR / "cu_proiel-ud-train.conllu", split="train"))
    index = FormIndex(sentences)
    corpus = CorpusSearch(sentences, logger=logger)
    _, examples = fixed_examples(config["shots"])

    store = ArtefactStore(run_dir / "lexicon.db")
    tools = ArtefactTools(store, logger=logger)
    sink = {}
    client = UnifiedModelClient(model=config["model"], provider="local", timeout_seconds=args.timeout, logger=logger,
                                transport=transport or rb.ollama_transport(config["host"], False, config["num_ctx"],
                                                                           rb.SEED, args.timeout, sink))
    agent = Agent(index, corpus, client, tools, logger, examples, use_schema=config["json_schema"])

    steps_path = run_dir / "steps.jsonl"
    done = [json.loads(l) for l in steps_path.read_text(encoding="utf-8").splitlines()] if steps_path.exists() else []
    processed = {r["seed"] for r in done}
    covered = {a.get("key") for e in store.search_lexicon() for a in e["form_analyses"]}
    target = index.ranked[:config["forms_target"]]
    todo = [k for k in target if k not in covered and k not in processed]
    print(f"{logger.run_id}: agent {AGENT_VERSION}, {config['model']}, the {len(target)} most frequent training forms; "
          f"{len(target) - len(todo)} already covered or tried, {len(todo)} to go.\n")

    started, n = time.perf_counter(), 0
    try:
        for seed in target:
            if seed in covered or seed in processed:
                continue
            if args.max_groups and n >= args.max_groups:
                break
            t0 = time.perf_counter()
            record = agent.process(seed, covered)
            record["seconds"] = round(time.perf_counter() - t0, 1)
            n += 1
            processed.add(seed)
            covered.update(record.get("forms", []))
            rb.append_jsonl(steps_path, record)
            left = sum(1 for k in target if k not in covered and k not in processed)
            if record["decision"] == "rejected":
                what = "rejected (no usable answer)"
            else:
                test = record["attempts"][-1].get("test", {})
                support = f"pattern shared by {test['support']} stems" if test.get("testable") else "pattern not testable"
                what = (f"→ {record['lemma']} {record['upos']}, {len(record['forms'])} form(s), {support}, "
                        f"{record['decision'].replace('_', ' ')} ({record['confidence']:.2f})")
            print(f"  [{n:>3}] {record['seed_spelling']:<14} {what}   {record['seconds']:.0f} s   ({left} forms to go)", flush=True)
            if n % 10 == 0:
                export_lexicon(tools, run_dir / "lexicon.jsonl")
    except rb.ModelUnavailable as exc:
        export_lexicon(tools, run_dir / "lexicon.jsonl")
        print(f"\nStopped: {exc}\nNothing is lost. Continue with:  python -m agents.induce_lexicon --resume {logger.run_id}")
        logger.log_run_end(status="stopped", summary={"reason": str(exc)})
        return 1
    except KeyboardInterrupt:
        export_lexicon(tools, run_dir / "lexicon.jsonl")
        print(f"\nStopped by you. Continue with:  python -m agents.induce_lexicon --resume {logger.run_id}")
        logger.log_run_end(status="interrupted")
        return 1

    entries = export_lexicon(tools, run_dir / "lexicon.jsonl")
    elapsed = time.perf_counter() - started
    all_steps = [json.loads(l) for l in steps_path.read_text(encoding="utf-8").splitlines()] if steps_path.exists() else []
    decisions = Counter(r["decision"] for r in all_steps)
    covered_target = sum(1 for k in target if k in covered)
    print(f"\nDone: {entries} lexicon entries from {len(all_steps)} groups; {covered_target} of the {len(target)} target forms covered.")
    print("Decisions: " + ", ".join(f"{d.replace('_', ' ')} {c}" for d, c in decisions.most_common()))
    if n:
        print(f"Time this session: {elapsed / 60:.1f} min, {elapsed / n:.0f} s per group.")
    print(f"Everything is in results/{logger.run_id}/. Score it with:  python -m agents.score_lexicon {logger.run_id}")
    logger.log_run_end(status="completed", total_duration_ms=elapsed * 1000,
                       summary={"entries": entries, "groups": len(all_steps), "decisions": dict(decisions)})
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
