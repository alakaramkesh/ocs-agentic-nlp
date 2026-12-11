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

**Open questions for Member 1 (letter mapping, draft v1):**

1. ѹ and ꙋ → оу: UD lemmas write оу almost everywhere. OK?
2. ⱕ appears in some words and a few lemmas (e.g. `сⱕ`). Map it to ѧ? Not mapped yet.
3. ѡ → о, ѕ → з, ꙃ → з: not mapped yet, because UD lemmas keep ѡ and ѕ. Should they count as the same letter?
4. Anything else that should count as the same spelling.

## Reference point

A "copy the word" baseline (lemma = the word itself, UPOS always NOUN, no features) on the full dev set scores 34.2% normalized lemma accuracy, 22.7% strict, 20.8% UPOS and 25.7% all-features-correct. On the 300-sentence dev sample it scores 34.0%, 22.6%, 20.2% and 26.6%, so the sample behaves like the full dev set. Any real model should beat this.

## Using it from Python

```
from evaluation.score import load_gold, load_predictions, score
gold = load_gold("data/raw/ud/cu_proiel-ud-dev.conllu")
preds, read_stats = load_predictions("runs/my_run.jsonl")
result = score(gold, preds, ids=None, bootstrap=0)   # a JSON-ready dict
```
