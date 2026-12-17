# Morphology-induction agent: design v0

Draft for the group, 12 Dec 2026. Task M2-A4a, due Wed 16 Dec.

The agent builds a lexicon of Old Church Slavonic from the **unannotated** UD training words: for each word, its lemma, part of speech, the features of each attested form and, later, a meaning. It uses Qwen3-8B and the team's tools. It is judged by how much the lexicon improves the annotation of the 300 dev sentences over the few-shot baseline (46.4% lemma accuracy).

## Rules it follows

- It reads only the **words** of UD train. `UDLoader.to_agent_view` removes all annotations before the agent sees them.
- The only annotated examples it sees are the 5 fixed few-shot sentences, the same as in the baseline.
- It never sees dev or test sentences. Only the evaluation code reads them.

## The loop: one word group at a time

| Step | What happens | Tool |
|---|---|---|
| 1. Pick | Take the most frequent training form not yet in the lexicon | Frequency list built from the agent view |
| 2. Group | Collect forms that may belong to the same word (same stem), with their counts and two example sentences each | `CorpusSearch.search` (prefix), `group_by_prefix` |
| 3. Propose | Qwen sees the group, the contexts and the conventions (few-shot examples) and answers in JSON: which forms belong together, the lemma, the part of speech, the features of each form, the ending pattern, a confidence | `UnifiedModelClient` (Ollama) |
| 4. Test | Check the proposal against the corpus: how many other stems take the same set of endings (e.g. -а, -ѫ, -ꙑ, -ѣ for a feminine noun)? Few or none means the pattern is suspect | `words_ending_with`, `count_suffixes`; later `RuleValidator` |
| 5. Accept or revise | Enough support: keep it with its confidence. Too little: Qwen sees the evidence and revises once. Still weak: keep it with low confidence and a flag | Qwen |
| 6. Save | Lexicon entry (lemma, part of speech, forms, analysis of each form, confidence, IDs of the evidence sentences), ending pattern, rule. Every call is logged | `ArtefactTools` (SQLite store), `RunLogger` |

In v0 the **code decides the order of the steps** and **Qwen makes the linguistic decisions**. Letting Qwen choose its own tool calls is a later iteration, so the two can be compared.

Forms are grouped and looked up with the scorer's cleaning (lowercase, no diacritics, Lucy's letter merges). This is applied to word forms only and uses no annotations.

## How each version is scored (300 dev sentences)

1. **Lexicon alone:** look up each dev word in the lexicon. Report coverage (the share of words found) and lemma, part-of-speech and feature accuracy. Words not found are copied as their own lemma.
2. **Qwen + lexicon:** the few-shot baseline prompt, plus the lexicon entry of every word found, given as a hint. This is compared with the few-shot baseline: it is the result the paper is about.

Each version gets a row in `ITERATION_LOG.md`.

## Size and time

| Most frequent training forms processed | Share of dev-sample words covered |
|---|---|
| 500 | 56% |
| 1,000 | 63% |
| 2,000 | 70% |
| 5,000 | 78% |
| all 29,581 | 88% |

Qwen takes about 20–40 s per call, with 1–2 calls per group. So v0 processes the **500 most frequent forms** (a few hours) and later runs extend to 2,000 (overnight). Ending patterns and rules are how later versions reach forms that were never processed.

## v0 scope (Wednesday 16 Dec)

- **In:** steps 1–6 in a fixed order; Ala's Python classes called directly (M2-A4b moves them to the MCP server); the 500 most frequent forms; both scoring conditions on dev.
- **Later, one change per version:** revision step on or off; Qwen choosing its own tools versus the fixed order; ending patterns applied to unprocessed forms; 2,000 forms; meanings from the training part of Lucy's parallel corpus (M2-A6).

## Questions for the group

1. **Lucy:** does the lexicon format in the store (lemma, part of speech, features, attested forms, analysis per form, Russian and English meaning, confidence, evidence) match your format (M1-A5)?
2. **Everyone:** is a fixed step order fine for v0, with Qwen choosing its own tools as a later version to compare against?
3. **Ala:** `CorpusSearch` matches forms that still carry titla and diacritics (the normalizer only applies NFC). The agent groups forms with the scorer's cleaning instead. Should that cleaning move into `tools/normalizer.py`, so all tools use it?

## Running v0

The code is in `agents/induce_lexicon.py` (the loop), `agents/score_lexicon.py` (lexicon alone) and `agents/lexicon.py` (reading and looking up a lexicon). Run from the repository folder, with the `.venv` on and the Ollama app open:

```
python -m agents.induce_lexicon --forms 500 --max-groups 5      # quick check: 5 groups, a few minutes
python -m agents.induce_lexicon --forms 500                     # the real run: a few hours, best overnight
python -m agents.induce_lexicon --resume <run ID>               # after a stop (Ctrl+C, sleep): nothing is lost
python -m agents.score_lexicon <run ID>                         # condition 1: lexicon alone
python -m evaluation.run_baseline --shots 5 --lexicon results/<run ID>/lexicon.jsonl   # condition 2: Qwen + lexicon (about 2 h)
```

Condition 2 is compared with the few-shot baseline (`run-2026-12-12-01`, 46.4% lemma accuracy). Each result gets a row in `ITERATION_LOG.md`.

A run writes `results/<run ID>/`: `config.json`, `steps.jsonl` (for every group: the forms shown, each prompt and answer, the ending test, the decision), `lexicon.db` (Ala's store; not in git), `lexicon.jsonl` (the same entries as text) and, after scoring, `lexicon_scores.json`. Model calls, tool calls, hypotheses and lexicon changes are also logged in `logs/<run ID>.jsonl`.

Details of v0, beyond the plan above:
- Forms are compared with letters only, after the scorer's cleaning, so `емоу:` and `емоу` are one form. Forms of 3 letters or fewer (mostly function words) are analysed alone. A group shows at most 25 forms.
- Each form gets one analysis, its most likely one; the lexicon keeps the evidence sentences of each form.
- The ending test passes when at least 3 other stems take at least 60% of the proposed endings. If the revised answer still fails, the entry is kept with half its confidence; if Qwen gives no usable answer twice, the group is rejected and logged.
- An entry with the same lemma and part of speech as an existing one is merged into it.

## v1: seeded with Lucy's grammar sketch (16 Dec)

One change from v0, so that the pure and seeded lexicons can be compared (M2-A7b):

- **Before the first group**, every word of Lucy's sketch (`data/seed/grammar_sketch_v1.txt`, 28 words, 76 form keys) is written to the lexicon with confidence 1. Each form analysis is marked `"source": "seed"`; its features are Lucy's full example analysis where she gave one, otherwise the `Name=Value` pairs of her note (`Person=1|PronType=Prs`). These forms count as covered, so the agent never analyses them again.
- **In every prompt**, Qwen sees the sketch (each word, its usual part of speech, its forms and Lucy's note, plus her 9 example analyses) and is told to use its lemma and part of speech for forms of those words, including forms the sketch does not list (ѥ҅го, моѥго, сѫть). An agent entry with the same lemma and part of speech as a seed word is merged into it; its analyses are marked `"source": "agent"` with their own confidence.
- **Data rule:** the sketch is a linguist's knowledge, written by Lucy from the UD train file. The agent still sees no dev or test sentence and no other annotations than the 5 fixed examples.

```
python -m agents.induce_lexicon --forms 500 --seed data/seed/grammar_sketch_v1.txt
```

Evaluation: the lexicon alone (`agents/score_lexicon.py`), and as hints for Qwen, against Qwen + the seed alone (55.7% lemma, entry 9 of the iteration log): the agent has to add something on top of the seed.

## Tools through MCP (17 Dec, task M2-A4b)

From 17 Dec the agent calls Ala's tools through Ala's MCP server instead of as Python objects in its own process (`agents/mcp_tools.py`). It starts `python -m tools.mcp_server` as a separate process (stdio) on the train words and the run's `lexicon.db`, and calls `corpus_search`, `search_lexicon`, `add_or_update_lexicon` and `add_or_update_ending` like any MCP client. Nothing else changes: on the same groups, the lexicon, the steps and the prompts are identical with `--tools mcp` and `--tools direct` (`tests/test_mcp_tools.py`).

- **Default:** `--tools mcp` for new runs; runs before 17 Dec (v0, v1) called the tools directly and resume that way.
- **Needs:** `pip install "mcp<2"` (version 2 renamed the server class Ala's code uses).
- **Logs:** every call is in the agent's run log as `mcp:<tool>`; the server writes its own log to `logs/mcp/<run ID>/` (not in git).
- **Still local:** the frequency index of the train words (`FormIndex`, built once from the words, as the server's corpus is) and the ending-pattern test, which reads that index.

## v2: a lemma check after the lexicon is built (17 Dec)

One change from v1 (`agents/check_lexicon.py`): every entry the agent made alone (not Lucy's words) goes through two checks, and Qwen repairs the lemmas that fail.

1. **Attested:** the lemma is a word of the training corpus. Dictionary forms usually occur in the text (дьнь, ити, обрѣсти); the agent's wrong spellings often do not (день is an exception: it occurs).
2. **Infinitive:** a verb's lemma ends in -ти or -щи, the treebank's convention, already stated in the agent's prompt.

When a check fails, the agent lists the corpus words closest to the lemma (1–2 letters off; for a verb, the infinitives that start like its forms come first), with their counts and an example sentence from Ala's MCP corpus search, and asks Qwen for the lemma again. The new lemma is saved only if it passes the checks; the store keeps the history. The grouping of forms stays v1's, so the effect of the checks is measured alone.

Why: on dev, 787 words are covered by the agent's own v1 entries; 461 of them get a wrong lemma. The checks flag 132 of those 461 and only 7 of the 326 right ones. It runs as a pass over a finished lexicon, into a new run folder:

```
python -m agents.check_lexicon run-2026-12-16-03
```

## Meanings from the parallel corpus (17 Dec, task M2-A6)

A second agent step (`agents/induce_meanings.py`) gives each content word of a finished lexicon (nouns, verbs, adjectives, adverbs, proper nouns, numerals) a meaning in Russian and English, from Lucy's parallel corpus v3 (only verses whose sentences are all in UD train).

1. **Find:** the training verses where one of the entry's forms occurs (by form key).
2. **Propose:** Qwen sees up to 5 of them (spread over the forms, the word in [brackets]) with their Russian translation. It writes how each verse renders the word, then the meaning: `meaning_ru` (one to three Russian dictionary forms) and `meaning_en`.
3. **Check:** up to 8 other training verses, held out from the prompt. Does their Russian translation use the meaning (a word starting like one of its Russian words)?
4. **Revise:** if fewer than half agree, Qwen sees up to 4 of the verses that disagree and gives the meaning again. The revision is kept only if more held-out verses agree with it.
5. **Persist:** the meaning goes into the lexicon through the MCP tool `add_or_update_lexicon`, with the verses it came from as evidence (`par:<verse>`, `meaning:v1`).

The parallel corpus is read by the agent's own code, not through MCP: Ala's server has no parallel-corpus tool yet.

`--mode lemma-only` is the comparison: the same model gives the meaning from the lemma and its forms alone, with no verses and no check. `agents/score_meanings.py` scores both on the dev verses, which the agent never sees: the share of a word's dev verses whose Russian translation uses the meaning, averaged over words. It is a rough proxy (a free translation can miss a right meaning; a short stem can match by chance), so Lucy's audit is the check by hand.

```
python -m agents.induce_meanings run-2026-12-17-01 --max-entries 15     # pilot
python -m agents.induce_meanings --resume <run>                          # the rest
python -m agents.score_meanings <run>
```
