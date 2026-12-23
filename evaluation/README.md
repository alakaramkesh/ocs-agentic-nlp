# Scoring lemmas, part of speech and features

`score.py` compares a model's or the agent's answers with the correct UD annotations, following the evaluation protocol (S-2, sections 2–5). It uses only the Python standard library.

## Run it

From the repository folder, with the `.venv` activated:

```
python evaluation/score.py --gold data/raw/ud/cu_proiel-ud-dev.conllu --pred runs/my_run.jsonl
```

Options:

| Option | What it does |
|---|---|
| `--ids FILE` | Score only these sentences (one `sent_id` per line), e.g. the fixed 300-sentence dev sample. Default: every sentence in the gold file |
| `--bootstrap 1000` | Add 95% confidence intervals for the main scores (resampling whole sentences, fixed seed) |
| `--out results/my_run.json` | Save every number as JSON, for the iteration log and the paper's tables |

Tests: `python -m pytest tests/test_score.py tests/test_samples.py -v`

## Fixed samples

Every model and every agent iteration is scored on the same sentences (protocol, section 6):

| File | Sentences | Words | Biblical / non-biblical words | Used for |
|---|---|---|---|---|
| `samples/dev_300.txt` | 300 | 2,593 | 1,575 / 1,018 | Scoring after each iteration |
| `samples/test_500.txt` | 500 | 4,675 | 2,384 / 2,291 | Baselines (once) and the final run (once) |

Both are stratified by manuscript (each manuscript keeps its share of the split), with seed 42; test leaves out Codex Zographensis, Matthew 6. The ID lists are committed, so everyone uses the same sentences. To check they are reproducible from the UD files, or to remake them:

```
python -m evaluation.make_samples --check
python -m evaluation.make_samples
```

Score a run on the dev sample:

```
python evaluation/score.py --gold data/raw/ud/cu_proiel-ud-dev.conllu --pred runs/my_run.jsonl --ids evaluation/samples/dev_300.txt
```

Only send the model the sentences in the sample: predictions for other sentences are ignored (the report counts them).

## Baselines: a model alone, without the agent

`run_baseline.py` gives a model each sample sentence (already split into words), saves its lemma, UPOS and FEATS answers, and scores them. It uses Ollama's own API (`http://localhost:11434/api/chat`), so Qwen3's thinking can be switched on or off, through Ala's `UnifiedModelClient` and `RunLogger`. The Ollama app must be open.

```
python -m evaluation.run_baseline --limit 20 --think off     # quick test: 20 dev sentences spread over the sample
python -m evaluation.run_baseline --shots 0                  # zero-shot, all 300 dev sentences
python -m evaluation.run_baseline --shots 5                  # few-shot: 5 fixed training sentences as examples
python -m evaluation.run_baseline --resume run-2026-12-11-03 # continue a run that stopped
```

| Option | Default | What it does |
|---|---|---|
| `--model` | `qwen3:8b` | Ollama model |
| `--think on/off` | `off` | Qwen3 thinking. With thinking, temperature 0.6, top_p 0.95, top_k 20 (Qwen's advice); without, temperature 0 |
| `--shots N` | `0` | Few-shot examples: N training sentences of 5–10 words, spread over the manuscripts, fixed by seed 42 |
| `--limit N` | all | Only N sentences, spread over the sample |
| `--split test --confirm-test` | dev | The test sample, which is scored only twice in the project |
| `--no-schema` | off | Don't force the JSON shape (by default Ollama's structured output fixes the number of entries and the UPOS tags) |
| `--backend gemini` | ollama | The big-model baseline: Gemini through Google's free API (see below) |
| `--batch N` | 1 (ollama), 25 (gemini) | Sentences per request |
| `--rpm N` | none (ollama), 4 (gemini) | At most N requests per minute |
| `--reasoning-effort low/medium/high` | the model's own | Gemini only |

Each run writes `results/<run ID>/`: `config.json` (every setting, the system prompt, the few-shot IDs, Ollama version and model digest), `predictions.jsonl`, `raw.jsonl` (per sentence and attempt: the exact prompt sent, the raw answer, thinking, tokens and seconds), `scores.json` and `report.txt`.

Runs made before 12 Dec 2026 did not save the prompt text. `python -m evaluation.reconstruct_prompts` rebuilds it exactly from `config.json` and `raw.jsonl` (same prompt version, words, few-shot IDs and retry feedback) into `prompts_reconstructed.jsonl`, marked `"reconstructed": true`. It never changes existing files. The run's events also go to `logs/<run ID>.jsonl`. An answer that isn't valid JSON with one entry per word is retried once with the problem explained; if it fails again, the sentence counts as wrong (protocol, section 5).

### The big model: Gemini

The teacher agreed (13 Dec 2026) to a strong commercial model instead of GPT-5, so the big-model baseline uses **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) through Google's free API. `gemini-3.8-flash` is also free and can be chosen with `--model`.

1. Create a free API key in Google AI Studio (aistudio.google.com, "Get API key").
2. Put it in the `.env` file of your **project folder** (the folder that contains `ocs-agentic-nlp`, outside the repository): one line `GEMINI_API_KEY=<your key>`. Never put the key in code, chats or shared documents.
3. Run, for example:

```
python -m evaluation.run_baseline --backend gemini --limit 20     # quick test
python -m evaluation.run_baseline --backend gemini --shots 0
python -m evaluation.run_baseline --backend gemini --shots 5
```

The free tier allows few requests (gemini-4-hydrogen: 5 per minute, 20 per day), so the script sends 25 sentences per request (prompt `v1-batch`: the same instructions and examples as `v1`, with the sentences listed by ID; run-2026-12-13-03 used 10) and waits between requests. A 500-sentence run is 20 requests. When Google's servers are overloaded ("high demand"), the script waits 5 minutes once, then stops: failed tries also count against the 20 a day. Continue later with `--resume`. If the daily quota runs out, the run stops and says so; continue it the next day with `--resume` (the quota resets at midnight Pacific time, 9:00 in Paris). Gemini's temperature and thinking are left at the model's defaults (Gemini 3 and later models always think), and the exact model version that answered is saved with every request in `requests.jsonl`. On the free tier, Google may use prompts to improve its products; the texts here are public.

Prompt version `v1` is in `run_baseline.py` (`SYSTEM_PROMPT`, `INSTRUCTIONS`). If you change the prompt, change `PROMPT_VERSION` too.

Tests: `python -m unittest tests.test_run_baseline -v` (a fake model, no Ollama needed).

## Qwen with hints (lexicon or Lucy's seed)

Two conditions add hints to the few-shot prompt, for the local model, one sentence per request:

```
python -m evaluation.run_baseline --shots 5 --lexicon results/run-2026-12-13-04/lexicon.jsonl   # agent's lexicon (prompt v1+lexicon)
python -m evaluation.run_baseline --shots 5 --seed data/seed/grammar_sketch_v1.txt              # Lucy's seed (prompt v1+seed)
```

- **Lexicon hints:** for each word of the sentence that the agent's lexicon knows, its lemma, UPOS and features. `--hint-fields lemma` gives the lemma only (prompt version ending in `-lemma`); with `--seed`, Lucy's block stays whole.
- **Seed hints:** Lucy's grammar sketch of the most frequent function words (`data/seed/grammar_sketch_v1.txt`, 28 lines) and her 9 example analyses (`data/seed/grammar_sketch_v1_examples.tsv`), read by `agents/seed.py`. For each word of the sentence in the sketch: its lemma, its usual part of speech ("decide from the sentence"), and Lucy's note on its features. The sketch is human knowledge, given on purpose: it is the "seeded" condition. `config.json` records the checksums of both files, and a resumed run stops if they changed.

### Comparing two annotation runs

`compare_runs.py` compares two runs on the sentences they share: lemma (normalized and strict), UPOS and FEATS of each, and the difference (first minus second) with a paired bootstrap 95% interval (1,000 resamples of whole sentences, seed 12345). It writes `results/<first run>/compare_<second run>.json`. On the test split it needs `--confirm-test`; it only reads finished runs.

```
python -m evaluation.compare_runs run-2026-12-18-11 run-2026-12-17-05
python -m evaluation.compare_runs run-2026-12-23-01 run-2026-12-16-04 --confirm-test
```

## Translation baselines (OCS → Russian)

`run_translation.py` has a model translate each verse of Lucy's parallel corpus (`data/parallel_ocs_ru_v3.jsonl`) with no lexicon, and scores the translations against the Russian Synodal Bible with **chrF** (main score) and **BLEU**, computed with sacreBLEU (protocol, section 7). Install it once, with the `.venv` on: `pip install sacrebleu`.

```
python -m evaluation.run_translation --split dev --limit 20                     # quick check on dev verses
python -m evaluation.run_translation --split test --confirm-test --shots 0      # Qwen, zero-shot
python -m evaluation.run_translation --split test --confirm-test --shots 5      # Qwen, few-shot
python -m evaluation.run_translation --backend gemini --split test --confirm-test --shots 0
```

- **Test set:** the 660 records that Lucy's script marks as eligible (only UD test sentences, no Codex Zographensis Matthew 6), minus the 7 length mismatches in `data/translation_test_exclusions.csv`: **653 verses** (390 Codex Marianus, 34 Codex Zographensis, 229 Psalterium Sinaiticum). All are biblical, so the scores are reported for the Gospels and the Psalms separately. There is no non-biblical test set yet.
- **Few-shot examples:** fixed pairs from Lucy's train split (8–20 words, spread over the manuscripts, seed 42).
- **The model sees only the Old Church Slavonic text**, never the verse reference. Gemini gets 60 verses per request, numbered 1, 2, 3…
- **Memorization check:** the share of verses whose translation is a near-verbatim copy of the Synodal text (sentence chrF of 90 or more). A model that has memorized the Russian Bible produces many of these.
- **Copy checks:** `copy chrF` is the floor, the score of the Old Church Slavonic text copied unchanged (the two languages share many letters, so copying alone gets about 18 chrF). `untranslated` is the share of translations closer to the Old Church Slavonic text than to the Russian reference. In the first dev check (prompt `tr-v1`, run-2026-12-15-01) qwen3:8b copied 19 of 20 verses; the default prompt `tr-v2` says plainly to write modern Russian and not copy. `--prompt tr-v1` keeps the old one; `--think on` switches on Qwen's thinking.
- To rescore an old run with the current scorer, resume it: `--resume <run ID>` translates nothing again.
- An unusable answer is retried once, then counts as an empty translation. An answer that never arrives stops the run; continue it with `--resume <run ID>`.

Each run writes `results/<run ID>/`: `config.json` (settings, corpus checksum, verse IDs), `translations.jsonl` (source, reference, translation), `raw.jsonl` (prompts and raw answers), `requests.jsonl` (Gemini batches), `scores.json` and `report.txt` (with the sacreBLEU signatures).

### Translation with the agent's meanings (task M2-A9a)

`--lexicon` adds, for each verse, the Russian meanings that an agent lexicon gives for its words (from `agents/induce_meanings.py`), one verse per request (prompt `tr-v2+meanings`). The model is told the lexicon was built automatically and can be wrong. Compare two runs on the same verses with `compare_translation.py`: chrF and BLEU of each, the difference with a paired bootstrap 95% interval (1,000 resamples of verses), and the untranslated share.

```
python -m evaluation.run_translation --split dev --shots 5                                                        # no hints
python -m evaluation.run_translation --split dev --shots 5 --lexicon results/run-2026-12-17-03/lexicon.jsonl     # meanings from verses
python -m evaluation.run_translation --split dev --shots 5 --lexicon results/run-2026-12-17-04/lexicon.jsonl     # meanings without verses
python -m evaluation.compare_translation <run with hints> <run without>
```

Two agent options on top (18 Dec):

- `--hint-min-agree 0.25` leaves out meanings that fewer than a quarter of their held-out training verses agreed with (read from the `meanings.jsonl` next to the lexicon), such as г҃ла → голова.
- `--hints-in repair` (with `--lexicon` and `--repair`) gives the meanings only in the repair step, for the words that were not translated, instead of in the first prompt (prompt `tr-v2+repair+meanings-in-repair`).
- `--repair` (needs `pip install pymorphy3`) checks each translation, without the reference, for words that are not modern Russian: letters or marks modern Russian does not use, or words a Russian dictionary (pymorphy3, OpenCorpora) does not know, such as рече, немь, будетъ. A capitalised word inside the sentence is taken for a name. The model then rewrites the translation and is told which words to translate, with their lexicon meanings. A rewrite is kept only if fewer such words remain (2 rounds at most). `translations.jsonl` then also has `hyp_first`, `not_russian_first` and `not_russian_left`, and the report counts the repairs. `compare_translation.py` reports these words per verse for both runs when pymorphy3 is installed.

## Prediction format

JSON Lines, one sentence per line, with the words in the same order as in UD:

```
{"sent_id": "50671", "words": [{"lemma": "не", "upos": "ADV", "feats": "_"}, {"lemma": "въ", "upos": "ADP", "feats": "_"}]}
```

- `feats` can be a UD string (`"Case=Acc|Number=Sing"`), a dict, or `"_"`, `""` or `null` for no features. Order doesn't matter.
- A failed answer can be written as `{"sent_id": "50671", "failed": true}`.

## What it reports

Every score is given overall, for the biblical subset (Codex Marianus, Codex Zographensis, Psalterium Sinaiticum) and for the non-biblical subset (Codex Suprasliensis, Kiev Missal).

| Score | Counts as correct when |
|---|---|
| Lemma (strict) | the predicted lemma is exactly the UD lemma |
| Lemma (normalized), main number | the two lemmas are equal after the cleaning below |
| UPOS | the part-of-speech tag is the same |
| FEATS, all correct | the whole set of features is the same, including "no features" |
| Per feature (Case, Number, Gender, Person, Tense, Mood, Voice, VerbForm) | that one feature has the same value, or is absent in both |

Rules from the protocol:

- **Nothing is dropped.** A sentence with no prediction, or a failed one, counts as all wrong.
- **Missing words count as wrong.** If a prediction has too few words, the missing ones are wrong; extra words are ignored. Both cases are counted in the report.
- **Codex Zographensis, Matthew 6 is never scored**, the same rule as `tools/ud_loader.py`: it has a near-copy (Codex Marianus, Matthew 6) in the training set.
- **Unfinished gold lemmas are left out.** A few UD lemmas are annotation placeholders (`FIXME`, or containing `?`). Those words are left out of the lemma scores only, and the report says how many.

## Lemma cleaning (normalized score)

The same cleaning is applied to the predicted and the gold lemma:

| Step | Example |
|---|---|
| Lowercase | `Бъ` → `бъ` |
| Remove titla and other diacritics | `Бъ҃` → `бъ`, `ѥ҅го` → `ѥго` |
| Variant letters: і ї ꙇ → и, ꙙ → ѧ, ꙁ → з, ы → ꙑ, ѹ ꙋ → оу | `ꙇмѧ` → `имѧ`, `кыи` → `кꙑи`, `ѹчити` → `оучити` |
| Latin look-alike letters → Cyrillic (UD itself has a few) | `четꙑрe` (Latin e) → `четꙑре` |
| Drop `.` `(` `)` and apostrophe-like signs | `дъва.десѧти` → `дъвадесѧти`, `христ(ос)ъ` → `христосъ` |

The rules are the `LETTER_MAP` and `DROP_CHARS` settings at the top of `score.py`. Change them there, then add a test example.

**Confirmed by Member 1 (Lucy), 12 Dec 2026.** The rule: letters that are variants of one sound are merged; letters for different sounds stay apart.

- Merged: і, ꙇ → и (orthographic variants); ы → ꙑ (historical spelling variants); ꙁ → з (older graphic form of zemlya); ꙙ → ѧ (orthographic variants); ѹ, ꙋ → оу (the same /u/ sound; UD lemmas write оу).
- Not merged: ⱕ (equivalence to ѧ not established), ѡ (historically distinct from о), ѕ (/dz/, not /z/), ꙃ (equivalence to з not established).

## Reference point

A "copy the word" baseline (lemma = the word itself, UPOS always NOUN, no features) on the full dev set scores 34.2% normalized lemma accuracy, 22.7% strict, 20.8% UPOS and 25.7% all-features-correct. On the 300-sentence dev sample it scores 34.0%, 22.6%, 20.2% and 26.6%, so the sample behaves like the full dev set. Any real model should beat this.

## Using it from Python

```
from evaluation.score import load_gold, load_predictions, score
gold = load_gold("data/raw/ud/cu_proiel-ud-dev.conllu")
preds, read_stats = load_predictions("runs/my_run.jsonl")
result = score(gold, preds, ids=None, bootstrap=0)   # a JSON-ready dict
```
