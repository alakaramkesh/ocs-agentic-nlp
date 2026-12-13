# Iteration log

Every experiment and every decision that changes results, in order. Scores are on the fixed 300-sentence dev sample (`evaluation/samples/dev_300.txt`) unless noted, computed with `evaluation/score.py`. Each run's settings, answers and scores are in `results/<run ID>/`.

Common setup for the runs below: `qwen3:8b` (Q4_K_M, digest `500a1f067a9f`) on Ollama 0.40.21, MacBook Air M5 16 GB; prompt v1; structured JSON output; seed 42.

## Summary

| # | Date | Run | What changed | Lemma (norm.) | Lemma (strict) | UPOS | FEATS all | s / sentence |
|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-11 | — | Reference floor: copy the word (lemma = word, UPOS = NOUN, no features) | 34.0 | 22.6 | 20.2 | 26.6 | — |
| 1 | 2026-12-11 | run-2026-12-11-01 | Qwen3-8B zero-shot, thinking off. Pilot, 20 sentences | 35.0 | 30.0 | 64.4 | 18.8 | 21.9 |
| 2 | 2026-12-11 | run-2026-12-11-02 | Same 20 sentences, thinking on | 36.3 | 33.8 | 64.4 | 24.4 | 123.2 |
| 3 | 2026-12-11 | run-2026-12-11-03 | Qwen3-8B zero-shot, thinking off | 35.6 | 31.0 | 62.7 | 18.2 | 23.0 |
| 4 | 2026-12-12 | run-2026-12-12-01 | + 5 fixed few-shot examples from train | **46.4** | **44.7** | **73.2** | **31.2** | 25.4 |

## Entries

### 0 · 2026-12-11 · Reference floor

A "copy the word" answer scored on the dev sample. Any real model should beat it. Predicting "no features" is right for about a quarter of words, so FEATS starts at 26.6%.

### 1–2 · 2026-12-11 · Thinking on or off (pilot)

- **Setup:** 20 dev sentences spread over the sample (`--limit 20`), zero-shot. Thinking on uses temperature 0.6, top_p 0.95, top_k 20 (Qwen's advice: greedy decoding loops when thinking); thinking off uses temperature 0.
- **Result:** with thinking, lemma +1.3 points (2 of 160 words), UPOS identical, FEATS +5.6, but 5.6× slower: 123 s against 22 s per sentence, about 10 h against 2 h for the dev sample.
- **Decision:** thinking off for the baselines and the agent. Proposed to the group on 11 Dec.

### 3 · 2026-12-11 · Zero-shot baseline

- **Result:** lemma 35.6% (95% bootstrap CI 33.5–37.7), which cannot be told apart from the copy floor. UPOS is far above the floor (62.7%); FEATS is below "no features" (18.2%), with Case right only half the time.
- **Errors (lemmas, pilot run 1):** a quarter of the words are copied unchanged as their lemma; modern Russian spellings without the final ъ (от for отъ, враг for врагъ, над for надъ); treebank conventions the model does not know (ѥго, ѥмоу, нимъ → и; сѧ → себе).
- **Biblical vs non-biblical:** the same lemma score (35.5% vs 35.8%), so no visible advantage from knowing the Bible.

### 4 · 2026-12-12 · Few-shot baseline

- **Change:** 5 annotated training sentences added to the prompt: 306906, 307149 (Psalterium Sinaiticum), 244862, 252838 (Codex Suprasliensis), 39239 (Codex Marianus). They are 5–10 words long, spread over the manuscripts and chosen once with seed 42.
- **Result:** lemma +10.8 points (paired bootstrap 95% CI +8.8 to +12.9), UPOS +10.5 (+8.5 to +12.8), FEATS +13.0 (+10.8 to +15.2), at the same speed.
- **Takeaway:** showing the model the treebank's conventions is the biggest gain so far. Few-shot is the baseline the agent has to beat: **46.4% lemma accuracy**.

## Decisions

| Date | Decision | Who |
|---|---|---|
| 2026-12-11 | Fixed samples: 300 dev and 500 test sentences, stratified by manuscript, seed 42 (`evaluation/samples/`) | Weronika |
| 2026-12-11 | Codex Zographensis Matthew 6 is never scored: near-copy of Codex Marianus Matthew 6 in train | Protocol |
| 2026-12-11 | Qwen3 thinking off (entries 1–2) | Proposed by Weronika to the group |
| 2026-12-12 | Letter mapping for the normalized lemma score: variants of one sound merged (і/ꙇ → и, ы → ꙑ, ꙁ → з, ꙙ → ѧ, ѹ/ꙋ → оу), different sounds kept apart (ⱕ, ѡ, ѕ, ꙃ) | Lucy |
| 2026-12-12 | Translation test set: `parallel_ocs_ru_v3`, 660 eligible records minus 7 length mismatches (`data/translation_test_exclusions.csv`) | Lucy, Weronika |
| 2026-12-13 | Big-model baseline: Gemini 4 Hydrogen (`gemini-4-hydrogen`) through Google's free API, instead of GPT-5 (no free access). The teacher approved a strong commercial model (Gemini or ChatGPT by hand) and advised against gpt-oss-120b | Teacher, Weronika |

## Adding an entry

Add a row to the summary table and a short entry below it:

```
### <number> · <date> · <short title>

- **Change:** what is different from the previous run, and why.
- **Result:** scores on the dev sample, and the difference to the run it is compared with.
- **Decision:** what you keep, drop or try next.
```
