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
| 5 | 2026-12-14 | run-2026-12-13-04 | Agent v0 lexicon alone (words not in the lexicon are copied) | 37.5 | 35.6 | 49.0 | 12.3 | — |
| 6 | 2026-12-15 | run-2026-12-14-01 | Qwen few-shot + agent v0 lexicon as hints | 43.3 | 42.3 | 64.0 | 18.7 | 29.3 |
| 7 | 2026-12-15 | — (estimated from runs 4 and 6) | Safer hints: accepted entries only (confidence ≥ 0.5), lemma only | 45.4 | 44.3 | 73.2 | 31.2 | — |
| 8 | 2026-12-15 | run-2026-12-13-03 | Gemini 4 Hydrogen zero-shot, 10 sentences per request. **Only the first 160 dev sentences** (1,195 words): stopped to save the free quota | 87.0 | 80.9 | 93.6 | 72.5 | — |
| 9 | 2026-12-15 | run-2026-12-15-07 | Qwen few-shot + Lucy's seed (grammar sketch v1) as hints | **55.7** | **54.5** | **77.7** | **40.5** | 31.5 |
| 10 | 2026-12-16 | run-2026-12-16-02 | Gemini 4 Hydrogen few-shot, 25 sentences per request. **Check on 50 dev sentences** (365 words) before the test runs | 92.6 | 92.6 | 93.7 | 88.8 | 5.0 |
| 11 | 2026-12-16 | run-2026-12-16-03 | Agent v1 (seeded with Lucy's sketch) lexicon alone (words not in the lexicon are copied) | 49.6 | 48.0 | 62.2 | 32.6 | — |
| 12 | 2026-12-16 | run-2026-12-16-05 | Qwen few-shot + Lucy's seed + agent v1 lexicon as hints (v1+seed+lexicon) | 54.4 | 53.7 | 76.1 | 37.1 | 27.1 |
| 13 | 2026-12-17 | run-2026-12-17-01 | Agent v2 (lemma check and repair over v1) lexicon alone (words not in the lexicon are copied) | 50.9 | 49.4 | 62.2 | 32.6 | — |
| 14 | 2026-12-17 | run-2026-12-17-05 | Qwen few-shot + Lucy's seed + agent v2 lexicon as hints (v1+seed+lexicon) | 55.7 | 55.0 | 75.9 | 37.0 | 30.2 |
| 16 | 2026-12-18 | run-2026-12-18-11 | Qwen few-shot + Lucy's seed + agent v2 lexicon, **lemmas only** (v1+seed+lexicon-lemma) | **56.1** | **55.5** | 77.3 | 39.8 | 27.6 |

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

### 5–6 · 2026-12-14/15 · Agent v0: the lexicon alone and as hints

- **Agent run** (run-2026-12-13-04): 356 groups covering the 500 most frequent training forms gave 321 entries (3,116 forms). Decisions: 240 accepted, 22 accepted after revision, 94 kept as weak, none rejected. 5.6 h of Qwen time, 57 s per group.
- **Lexicon alone:** it covers 64.0% of the dev-sample words. On those words: lemma 52.1% (copying them: 46.6%), UPOS 58.1%, FEATS 16.7%. On all words (the others copied): lemma 37.5%.
- **Qwen + lexicon hints:** lemma 43.3%, 3.1 points below the few-shot baseline (paired bootstrap 95% CI −4.5 to −1.7); UPOS −9.2, FEATS −12.5.
- **Why the hints hurt:** Qwen follows them almost blindly. When a hint's lemma is right, Qwen gets 99.9% of those words (88.1% without hints); when it is wrong, Qwen copies it 96% of the time (0.9% right, 22.3% without hints). On the words it covers, the lexicon is less accurate than Qwen alone (lemma 52.1% vs 56.6%, UPOS 58.1% vs 73.7%, FEATS 16.7% vs 39.2%). Entries kept as weak (confidence below 0.5) are much worse than accepted ones (lemma 28.3% vs 57.6%).
- **Errors:** mostly treebank conventions for irregular function words, which raw text cannot teach: forms of the pronoun и (его, емоу, имъ, ихъ, ѩ → и; 78 dev words), сѧ/сѩ → себе (53), forms of бꙑти (бѣ, естъ, еси; 22), spelling conventions (ѣко → ꙗко, аште → аще, рѣсти → рещи) and abbreviations (г҃і → господь). Short forms are analysed alone, so Qwen never sees them next to the rest of their paradigm.
- **Takeaway:** a resource only helps if it is more accurate than the model on the words it covers, because the model trusts it.
- **Next (to decide, one change per version):** (a) seeded induction with Lucy's function-word seed (M1-A7, comparison M2-A7b), aimed at the largest error class; (b) hints with the lemma only, or only from accepted entries (no new agent run needed); (c) an agent step that merges entries of one paradigm (его, емоу, имъ → и).

### 7 · 2026-12-15 · Safer hints, estimated without a new run

- **Idea (option b):** give Qwen only the lemma of accepted entries (confidence 0.5 or more; the agent's weak entries all have 0.47 or less), so wrong UPOS and features from the lexicon can no longer hurt.
- **Estimate instead of a 2.5 h run:** Qwen copies a hint's lemma almost always (entry 6), so its answer with a lemma-only hint is the lemma it gave in run 6; everything else is the few-shot answer of run 4. The UPOS and FEATS of run 4 are kept as they are, which is optimistic.
- **Result:** lemma 45.4%, still 1.0 point below few-shot (paired bootstrap 95% CI −2.1 to +0.2). On the 1,349 dev words with an accepted hint, the hint's lemma is right 57.6% of the time and few-shot Qwen 59.8%. Where they disagree (422 words), the hint is right 19.7% of the time and Qwen 26.8%. Even the entries with confidence 1.0 only tie with Qwen (26.7% vs 24.1% where they disagree).
- **Decision:** no run for (b). Filtering the hints cannot help while the lexicon's lemmas are no more accurate than Qwen's own; the lexicon itself has to improve: (a) the seeded version with Lucy's function words, and (c) a paradigm-merge step.

### 8 · 2026-12-15 · Gemini zero-shot on 160 dev sentences

- **Run:** gemini-4-hydrogen through Google's free API, zero-shot, 10 sentences per request (prompt v1-batch), temperature and reasoning left at the model's defaults. Stopped at 160 of 300 sentences (see the decision of 15 Dec).
- **Result on those 160 sentences (1,195 words):** lemma 87.0% (normalized), 80.9% (strict), UPOS 93.6%, FEATS 72.5%. On the same sentences Qwen few-shot gets 47.7 / 45.4 / 74.6 / 30.7: Gemini is ahead by +39.3 lemma points (paired bootstrap 95% CI +36.7 to +42.2), +19.0 UPOS (+16.3 to +21.6) and +41.8 FEATS (+38.5 to +45.1), without any examples.
- **Biblical vs non-biblical:** lemma 83.0% on the 66 biblical sentences, 89.5% on the 94 non-biblical ones (Qwen few-shot: 42.6% and 50.7%).
- **Takeaway:** the large model already knows Old Church Slavonic and the treebank's conventions far better than the 8B model. The gap the agent can close for Qwen is large.

### 9 · 2026-12-15 · Qwen + Lucy's seed as hints

- **Change:** the few-shot prompt (run 4) plus hints from Lucy's grammar sketch v1 (28 frequent function words, made from the UD train file; prompt v1+seed): for each word of the sentence that is in the sketch, its lemma, its usual part of speech ("decide from the sentence") and Lucy's note on its features, plus her 9 example analyses.
- **Result:** lemma 55.7% (+9.3 over few-shot, paired bootstrap 95% CI +7.8 to +10.7), strict 54.5% (+9.8), UPOS 77.7% (+4.5, +3.3 to +5.6), FEATS 40.5% (+9.3, +7.8 to +10.8). The estimate made before the run (entry 7 method) was 56.7%.
- **Where the gain comes from:** only the 872 words in the sketch (a third of the dev words): lemma 67.2% → 94.8%, UPOS 76.9% → 89.1%, FEATS 53.6% → 77.4%. The other 1,721 words do not change (lemma 35.9% → 35.9%).
- **Qwen follows the hints:** it took the hint's lemma for 96.6% of the words in the sketch. It also kept the hint's part of speech every time, even in the 95 cases where the context called for another one (for example и as ADV, ꙗко as ADV, тъ as DET): "decide from the sentence" did not work.
- **Takeaway:** the first condition that clearly beats Qwen alone, and a strong reference for the agent: a 28-line human seed gives +9 points. The agent has to add something on the remaining two thirds of the words (content words, where Qwen gets 36% of lemmas), and the seeded agent has to beat 55.7%.

### 10 · 2026-12-16 · Gemini few-shot check, 25 sentences per request

- **Why:** before spending the free quota on the test baselines, check that 25 sentences per request (instead of 10) and the 5 few-shot examples work. 2 requests, after a first try at 9:37 stopped on "high demand".
- **Result on 50 dev sentences (365 words):** lemma 92.6% (normalized and strict), UPOS 93.7%, FEATS 88.8%; every sentence answered, about 2 minutes per request.
- **Few-shot vs zero-shot:** on the 27 sentences both Gemini runs share (167 words): lemma 92.8% vs 86.8%, strict 92.8% vs 80.8%, FEATS 86.8% vs 67.7%. The examples teach Gemini the treebank's conventions, as they did for Qwen. Too few words to give an interval; the test runs will say.
- **Decision:** start the Gemini test baselines with these settings.

### 11 · 2026-12-16 · Agent v1: seeded with Lucy's sketch

- **Change from v0 (one):** Lucy's sketch (28 words, 76 form keys) is written to the lexicon first, as fixed entries, and shown to Qwen in every prompt with the instruction to use its lemmas and parts of speech, also for forms it does not list (agents/DESIGN.md, "v1").
- **Run** (run-2026-12-16-03): 299 groups; 195 accepted, 20 accepted after revision, 84 kept as weak, none rejected. 279 entries, 3,091 forms; all 500 target forms covered. 5.4 h, 65 s per group (v0: 57 s; the prompts are longer).
- **Lexicon alone:** coverage 64.0% of the dev words, as v0. On those words: lemma 71.1% (v0: 52.1%), UPOS 78.8% (58.1%), FEATS 48.5%. On all words, the others copied: lemma 49.6% (v0: 37.5%), above Qwen few-shot (46.4%).
- **But the gain is the seed's.** Seed forms (872 dev words): lemma 97.8%. The agent's own forms (787 words): lemma 41.4%, against 45.1% for Qwen few-shot on the same words; UPOS 67.5% against 70.4%. Confidence does not separate them (41.4% → 42.4% above 0.5).
- **New error: seed attraction.** 139 agent forms were attached to Lucy's words, many of them wrongly, because the groups are built by shared first letters and the prompt says to use her lemmas for unlisted forms: е҅гоуптъ ("Egypt") → иже, с҃нъ ("son") → съ, къто ("who") → тъ, и҅ли ("or") → и, нꙑ ("us") → вꙑ.
- **Estimate for Qwen + seed + v1 lexicon** (method of entry 7, from run 9): lemma 54.1%, 1.5 points below Qwen + seed alone (95% CI −2.6 to −0.5). The real run follows.
- **Next (v2, to decide):** keep unlisted forms from joining a seed word unless the corpus supports it; give the agent more context per form than Qwen gets in one sentence, or the hints cannot beat Qwen.

### 12 · 2026-12-16 · Qwen + seed + agent v1 lexicon

- **Condition:** the few-shot prompt with Lucy's hints for the words in her sketch and the agent v1 lexicon's entries for the other words (all entries, as in run 6; prompt v1+seed+lexicon).
- **Result:** lemma 54.4%, strict 53.7%, UPOS 76.1%, FEATS 37.1%. Estimated before the run: 54.1%.
- **Against Qwen + seed alone (run 9):** lemma −1.3 (paired bootstrap 95% CI −2.5 to −0.2), UPOS −1.6 (−2.7 to −0.2), FEATS −3.4 (−4.7 to −2.2). The agent's own entries still lower the score: they are less accurate than Qwen on the words they cover (entry 11), and Qwen copies them.
- **Pure vs seeded (M2-A7b):** with the seed, the agent's lexicon as hints scores 54.4% against 43.3% for the pure v0 (+11.1, +9.5 to +12.7), and +7.9 over Qwen few-shot (+6.2 to +9.6). All of that gain comes from the seed's 28 words.
- **Takeaway:** the agent's own analyses must beat Qwen's before they can help as hints. v2 should fix the seed attraction and give the agent more evidence per form than Qwen sees in one sentence.

### 13 · 2026-12-17 · Agent v2: lemma check (lexicon alone)

- **Change from v1 (one):** after the lexicon is built, each entry the agent made alone goes through two checks: its lemma must occur among the training words, and a verb's lemma must end in -ти or -щи. Qwen repairs the entries that fail, seeing the closest corpus words with their counts and an example sentence; a new lemma is kept only if it passes (agents/DESIGN.md, "v2"). The forms and their grouping are v1's. Tools through MCP.
- **Run** (run-2026-12-17-01, over run-2026-12-16-03): 251 agent entries checked, 199 passed. Of the 52 that failed (29 not attested, 21 not an infinitive, 2 both): 27 revised, 16 kept by Qwen (идти, послaти, иди, лицо, …), 8 revisions that failed the checks too (kept), 1 without an answer. 9.4 min of model time.
- **Lexicon alone:** coverage 64.0% of the dev words, as v1. On those words: lemma 73.2% (v1: 71.1%), UPOS and FEATS unchanged (78.8%, 48.5%). All words: lemma 50.9% (v1: 49.6%).
- **Against v1, all dev words:** lemma +1.4 (paired bootstrap 95% CI +0.9 to +2.0): 41 words fixed, 5 broken, 35 changed but still wrong. Fixed: сътвори → сътворити (13 words), дасти → дати (5), оученик → оученикъ (5), остави → оставити (4), прийти → прити (4). Broken: сѫдъ → сѫдити (2), начѧти → начинати (2), противѫ → противити (1).
- **Limits:** the checks see only lemmas that are not words or not infinitives; a wrong lemma that is a real word (another form, another word) passes, and the grouping errors and seed attraction of entry 11 are untouched. Qwen kept 16 lemmas that fail a check.
- **Next:** Qwen + seed + v2 lexicon as hints, against run 12 (54.4%) and Qwen + seed alone (55.7%).

### 14 · 2026-12-17 · Qwen + seed + agent v2 lexicon

- **Condition:** as run 12, with the v2 lexicon (run-2026-12-17-01) instead of v1.
- **Result:** lemma 55.7%, strict 55.0%, UPOS 75.9%, FEATS 37.0%; 30.2 s per sentence.
- **Against run 12 (v1 lexicon):** lemma +1.3 (paired bootstrap 95% CI +0.8 to +2.0), UPOS −0.2 (−0.5 to 0.0), FEATS −0.1 (−0.5 to +0.3). The lemma repairs of v2 carry through to Qwen.
- **Against Qwen + seed alone (run 9):** lemma 0.0 (−1.2 to +1.2), strict +0.5 (−0.6 to +1.7), UPOS −1.8 (−3.0 to −0.6), FEATS −3.5 (−4.8 to −2.4). On the 787 dev words covered by the agent's own entries: lemma 46.3% with the hints, 46.5% without.
- **Against Qwen few-shot (run 4):** lemma +9.3 (+7.7 to +11.1), all of it from the seed.
- **Takeaway:** with the checks, the agent's lexicon no longer lowers lemma accuracy, but it adds nothing over the seed, and its parts of speech and features still pull Qwen down. Next options: give only the agent's lemmas as hints (parts of speech and features from the seed only), or improve the entries with Lucy's audit.

### 15 · 2026-12-18 · Lucy's audit of the agent v1 lexicon (human evaluation)

- **What:** Lucy checked 100 random entries of the v1 lexicon (run-2026-12-16-03, entries with forms the agent analysed itself; sample drawn by `agents/audit_sheet.py`, seed 42) and all 193 ending patterns, against the analyses of each form in UD train (her lookup sheet). File: `audit_lucy_v1_endings_1-193_completed.xlsx`.
- **Entries (100):** grouping right 33, partly 21, wrong 46; lemma right 41, wrong 58; part of speech right 52, partly 17, wrong 31; features right 8, partly 26, wrong 66. Main error: wrong grouping (52), wrong lemma (17), wrong POS (8), wrong features (8), lemma and POS (5), mixed lemmas (5).
- **Agrees with the automatic score:** lemma right for 41% of the audited entries; 41.4% of the dev words covered by the agent's own entries (entry 11).
- **Two failure modes:** entries with one form have a right grouping (20 of 30) but a wrong lemma (24 of 30): the citation-form problem. Entries with 9 or more forms have a right lemma for the main word (27 of 43) but a mixed group (39 of 43 not fully right): forms of other words that share the first letters.
- **The agent's confidence points the wrong way:** accepted entries have a right lemma in 22 of 69, entries kept as weak in 19 of 31. The ending test passes more easily for big groups, which are the mixed ones.
- **Endings (193):** pattern right 48, partly 35, wrong 110; main error mixed lemmas and POS (76). Confidence does not separate them (right: 32 of 116 at 0.8 or more, 16 of 77 below 0.5).
- **And v2:** of the 58 audited entries with a wrong lemma, v2 changed 7 and fixed 3 (дасти → дати, е → бꙑти, противѫ → противити); 44 were not flagged by its checks, because their lemma is a real word, only not this one.
- **Takeaway:** the weak point is the grouping step (shared first letters, plus seed attraction), not the lemma proposals alone. That is why the lexicon does not help Qwen as hints (entries 12 and 14).

### 16 · 2026-12-18 · Qwen + seed + agent lemmas only

- **Change from run 14 (one):** the agent lexicon's entries give only the lemma, without the part of speech and features (`--hint-fields lemma`); Lucy's block is unchanged. Run run-2026-12-18-11 (interrupted once when the laptop shut down, resumed; nothing lost).
- **Result:** lemma 56.1%, strict 55.5%, UPOS 77.3%, FEATS 39.8%; 27.6 s per sentence.
- **Against run 14 (full entries):** lemma +0.4 (95% CI −0.1 to +0.9), UPOS +1.3 (+0.5 to +2.1), FEATS +2.8 (+1.8 to +3.9): leaving out the agent's parts of speech and features removes the harm they did.
- **Against Qwen + seed alone (run 9):** lemma +0.4 (−0.7 to +1.6), strict +1.0 (−0.2 to +2.1), UPOS −0.5 (−1.5 to +0.6), FEATS −0.7 (−1.7 to +0.3). No difference that the dev sample can show.
- **Against Qwen few-shot (run 4):** lemma +9.7 (+8.1 to +11.4), UPOS +4.0, FEATS +8.6.
- **Takeaway:** this is the best way to use the agent's lexicon for annotation: it no longer hurts anything, but it does not beat the seed alone either (entry 15 explains why). Proposed as the final annotation system for the test run, with the seed alone as the comparison.

## Test-set baselines (lemma, UPOS, FEATS; used once)

The fixed test sample (`evaluation/samples/test_500.txt`: 500 sentences, 4,675 words; 310 biblical, 190 non-biblical), scored once for the baselines. Same settings as entries 3 and 4 (prompt v1, thinking off).

| Run | Condition | Lemma (norm.) | Lemma (strict) | UPOS | FEATS all | Lemma biblical / non-biblical | s / sentence |
|---|---|---|---|---|---|---|---|
| run-2026-12-15-08 | Qwen3-8B zero-shot | 36.6 | 32.2 | 63.9 | 17.4 | 35.5 / 37.8 | 24.9 |
| run-2026-12-16-01 | Qwen3-8B, 5 few-shot examples | 48.4 | 46.3 | 75.9 | 31.2 | 47.5 / 49.3 | 42.3 |
| run-2026-12-16-04 | Gemini 4 Hydrogen zero-shot, 25 sentences per request | **87.9** | **84.1** | **93.5** | **76.9** | 85.8 / 90.2 | 6.4 |
| run-2026-12-18-06 | Gemini 4 Hydrogen, 5 few-shot examples, **200 of the 500 sentences** (`--limit 200`, spread over the sample) | 94.7 | 92.9 | 97.2 | 88.6 | 94.6 / 94.7 | 4.6 |
| run-2026-12-23-01 | Gemini 4 Hydrogen, 5 few-shot examples, **all 500 sentences** (same settings and examples as run-2026-12-18-06) | 93.3 | 92.3 | 97.2 | 88.1 | 92.8 / 93.8 | 4.6 |

- The examples add +11.8 lemma points (paired bootstrap 95% CI +10.3 to +13.2), +14.1 strict (+12.5 to +15.5), +12.0 UPOS (+10.5 to +13.4) and +13.8 FEATS (+12.1 to +15.6). The test scores are within 2 points of the dev ones (35.6 and 46.4), so the dev sample is a fair guide.
- No failed sentences in either run. The few-shot run was slower than on dev (42.3 s per sentence against 25.4); it ran overnight.
- **Gemini zero-shot** (all 500): +51.3 lemma over Qwen zero-shot (95% CI +49.7 to +53.1), UPOS +29.6 (+28.0 to +31.2), FEATS +59.6 (+57.8 to +61.4); +39.6 lemma over Qwen few-shot (+38.1 to +41.1). Run over three days: 200 sentences on the free tier (16–17 Dec, stopped by the daily quota and "high demand" errors), the rest on the paid tier (18 Dec).
- **Gemini few-shot**, only 200 sentences (budget): on those 200, +6.4 lemma over Gemini zero-shot (+4.9 to +8.0), +10.9 FEATS (+9.0 to +13.2), and +46.8 lemma over Qwen few-shot (+44.5 to +49.3). Qwen few-shot scores 47.8 on these 200 against 48.4 on all 500, so the part is representative.
- **Gemini few-shot, all 500 sentences** (run-2026-12-23-01, 23 Dec; comparisons with `evaluation/compare_runs.py`, paired bootstrap over sentences): lemma 93.3 (94.7 on the 200-sentence part, a different set and a re-run). Over Gemini zero-shot: lemma +5.3 (95% CI +4.6 to +6.1), strict +8.3 (+7.3 to +9.3), UPOS +3.7 (+3.1 to +4.4), FEATS +11.2 (+10.1 to +12.4). Over the final agent (run-2026-12-19-02): lemma +37.9 (+36.6 to +39.4), UPOS +18.6 (+17.3 to +19.7), FEATS +49.3 (+47.7 to +51.0). Over Qwen few-shot: lemma +44.9 (+43.6 to +46.5), UPOS +21.3 (+20.0 to +22.8), FEATS +57.0 (+55.6 to +58.6). The report's tables use this run.

## Translation (Old Church Slavonic → Russian)

Scores on the same 20 dev verses of Lucy's parallel corpus (`data/parallel_ocs_ru_v3.jsonl`, dev split), computed by `evaluation/run_translation.py` with sacreBLEU 2.6.0 against the Russian Synodal Bible. Copying the Old Church Slavonic text unchanged scores **17.9 chrF** (the floor). "Untranslated" = translations closer to the Old Church Slavonic text than to the Russian reference.

| # | Date | Run | What changed | chrF | BLEU | Untranslated | s / verse |
|---|---|---|---|---|---|---|---|
| T1 | 2026-12-15 | run-2026-12-15-01 | Qwen3-8B zero-shot, thinking off, prompt tr-v1 | 21.5 | 0.7 | 95% | 2.3 |
| T2 | 2026-12-15 | run-2026-12-15-02 | Prompt tr-v2: write modern Russian, do not copy | 25.1 | 1.8 | 80% | 2.0 |
| T3 | 2026-12-15 | run-2026-12-15-03 | tr-v2 + 5 fixed example pairs from train | **29.6** | **4.4** | 55% | 1.9 |
| T4 | 2026-12-15 | run-2026-12-15-04 | tr-v2 zero-shot, thinking on | 31.6 | 5.5 | 50% | 154.0 |

### T1–T4 · 2026-12-15 · Translation dev checks

- **T1:** the pipeline works (every answer usable on the first try), but Qwen copied the Old Church Slavonic text back in 19 of 20 verses, sometimes changing a word or two, so it scored barely above the copy floor (21.5 vs 17.9 chrF).
- **T2 – change:** prompt tr-v2 adds that the answer must use modern Russian words and spelling, and must not copy the text. **Result:** +3.6 chrF, untranslated 95% → 80%.
- **T3 – change:** 5 example pairs from Lucy's train split (JHN.1.4 Zographensis; JHN.19.29, MAT.17.18 Marianus; PSA.140.5, PSA.82.9 Psalterium; 8–20 words, seed 42). **Result:** +4.5 chrF over T2, untranslated 55%, same speed.
- **T4 – change:** thinking on, zero-shot. **Result:** chrF 31.6, close to T3 (on 20 verses a 2-point gap is too small to be sure), but 154 s per verse instead of 2 s: about 28 hours for the 653 test verses. Thinking helped the Gospels (untranslated 31%) but not the Psalms (86%). One verse took 12 minutes.
- **Observations:** the Psalms are much harder than the Gospels in every setting (chrF 15–22 vs 24–36), and are copied more often. Some translations change the meaning (Ѡ҃че мои "my Father" → "мой сын", "my son"). No translation is a near-verbatim copy of the Synodal text, so no sign of a memorized Bible so far.
- **Decision:** test baselines with prompt tr-v2 and thinking off, zero-shot and 5-shot (about 20 minutes each). Thinking is too slow for the test set.

### T5–T6 · 2026-12-15 · Translation baselines on the test set (used once)

All 653 test verses (424 Gospels, 229 Psalms), prompt tr-v2, thinking off. Copying the text unchanged scores 17.7 chrF.

| # | Run | Condition | chrF | BLEU | Gospels chrF | Psalms chrF | Untranslated | s / verse |
|---|---|---|---|---|---|---|---|---|
| T5 | run-2026-12-15-05 | Qwen3-8B zero-shot | 25.3 | 2.1 | 25.4 | 25.0 | 73.7% | 2.9 |
| T6 | run-2026-12-15-06 | Qwen3-8B, 5 example pairs (as T3) | **30.0** | **5.5** | 31.0 | 27.8 | 44.3% | 2.7 |

- **Result:** the examples add +4.6 chrF (paired bootstrap 95% CI +4.0 to +5.3) and +3.4 BLEU (+2.8 to +4.1); the gain is larger for the Gospels (+5.5) than for the Psalms (+2.8). Qwen still leaves 44% of the verses closer to the Old Church Slavonic than to the Russian.
- **Memorization:** no verse is a near-verbatim copy of the Synodal text in either run.
- **Note:** on the 20 dev verses the Psalms looked much harder than the Gospels; on the full test set the gap is small. 20 verses (7 Psalms) were enough to choose settings, not to estimate scores.

### T7–T8 · 2026-12-18 · Gemini translation baselines on the test set (used once)

Same 653 test verses and prompt tr-v2; Gemini 4 Hydrogen, 60 verses per request, paid tier.

| # | Run | Condition | chrF | BLEU | Gospels chrF | Psalms chrF | Untranslated | s / verse |
|---|---|---|---|---|---|---|---|---|
| T7 | run-2026-12-18-02 | Gemini 4 Hydrogen zero-shot | 56.7 | 29.2 | 60.9 | 47.7 | 1.5% | 0.7 |
| T8 | run-2026-12-18-03 | Gemini 4 Hydrogen, 5 example pairs (as T6) | **60.4** | **36.3** | 66.0 | 48.4 | 1.7% | 0.7 |

- **Against Qwen:** zero-shot +31.4 chrF (95% CI +30.2 to +32.6), 5-shot +30.4 (+29.2 to +31.8). Words that are not modern Russian (the repair step's check, pymorphy3): 0.07 per verse for Gemini, 4.69 (zero-shot) and 2.07 (5-shot) for Qwen.
- **Examples help Gemini too:** +3.7 chrF (+3.1 to +4.3), +7.2 BLEU (+6.1 to +8.3).
- **Memorization:** near-verbatim copies of the Synodal text: 1.1% of the verses zero-shot, 3.8% with examples (Gospels 5.7%, Psalms 0.4%). Some Gospel verses are recalled almost word for word; worth one sentence in the report.

### T9–T11 · 2026-12-18 · Qwen translation with the agent's meanings as hints (dev)

All 720 dev verses (438 Gospels, 282 Psalms), Qwen3-8B, prompt tr-v2, 5 example pairs. With hints, each verse's prompt also lists the Russian meanings that a lexicon gives for its words (prompt tr-v2+meanings, `--lexicon`): about 3 words per verse, 671 of 720 verses get at least one. Copying the text scores 17.8 chrF.

| # | Run | Condition | chrF | BLEU | Gospels chrF | Psalms chrF | Untranslated | s / verse |
|---|---|---|---|---|---|---|---|---|
| T9 | run-2026-12-18-01 | No hints (as T6, on dev) | **30.0** | **5.5** | 31.4 | 26.9 | 43.6% | 2.1 |
| T10 | run-2026-12-18-04 | Meanings from the agent (M2, from verses) | 29.7 | 4.7 | 31.1 | 26.6 | 45.4% | 2.4 |
| T11 | run-2026-12-18-05 | Meanings without verses (M1) | 28.7 | 4.4 | 30.0 | 26.0 | 48.6% | 2.5 |

- **Result:** the hints do not help. T10 − T9: chrF −0.3 (95% CI −0.8 to +0.2), BLEU −0.8 (−1.4 to −0.3). T11 − T9: chrF −1.2 (−1.8 to −0.7). The agent's meanings are better than the model's own: T10 − T11 +0.9 chrF (+0.6 to +1.3).
- **Qwen does use them:** when a hinted meaning is in the reference, it appears in 95.0% of the translations with hints against 80.6% without (all hints: 89.7% against 68.3%).
- **Why no gain:** the hints cover about 3 words per verse, and Qwen still copies much of the rest; words that are not modern Russian: 2.07 per verse without hints, 1.86 with. Wrong entries also mislead: г҃ла (made a noun by the agent) → голова gives "по семь голов"; рѣшѧ → "отрекся".
- **Next:** leave out meanings that no held-out verse supported (`--hint-min-agree 0.25`) and add a repair step that finds the words that are not Russian and has them translated (`--repair`): T12–T14.

### T12–T14 · 2026-12-18 · Translation repair step (dev)

Same 720 dev verses and settings as T9. **Repair** (`--repair`): the agent checks each translation, without the reference, for words that are not modern Russian (letters or marks modern Russian does not use, or words the pymorphy3 Russian dictionary does not know; a capitalised word inside the sentence is taken for a name), then asks Qwen to rewrite the translation, naming those words and giving their lexicon meanings when there are hints. A rewrite is kept only if fewer such words remain; 2 rounds at most. **Filter** (`--hint-min-agree 0.25`): meanings that fewer than a quarter of their held-out training verses agreed with are left out (2,393 → 2,183 word forms).

| # | Run | Condition | chrF | BLEU | Untranslated | Not-Russian words per verse | s / verse |
|---|---|---|---|---|---|---|---|
| T12 | run-2026-12-18-07 | Filtered meanings + repair | 30.5 | 5.3 | 36.2% | 1.94 → 1.00 | 4.2 |
| T13 | run-2026-12-18-08 | Repair, no meanings | **31.0** | **5.9** | **33.9%** | 2.07 → 1.06 | 4.2 |
| T14 | run-2026-12-18-09 | Filtered meanings, no repair | 29.8 | 4.9 | 45.6% | 1.94 | 2.2 |

- **Repair works:** T13 − T9 = +1.0 chrF (95% CI +0.8 to +1.2), +0.4 BLEU (+0.3 to +0.6); untranslated 43.6% → 33.9%; the words that are not Russian are halved. 462 of 720 first translations had such words, 284 were rewritten. With meanings, repair still adds +0.7 chrF (T12 − T14, +0.5 to +0.9).
- **Meanings still do not help:** T12 − T13 = −0.5 chrF (−0.9 to 0.0), BLEU −0.6 (−1.2 to −0.1). The filter changes nothing: T14 − T10 = +0.1 chrF (−0.1 to +0.3).
- **Takeaway:** in translation, the agent's gain comes from the reference-free check and repair loop, not from the lexicon. Qwen with repair (31.0) remains far below Gemini (56.7 zero-shot on test).
- **Next:** meanings only on demand, in the repair step for the words Qwen copied (T15).

### T15 · 2026-12-18 · Meanings only in the repair step (dev)

- **Change from T13 (one):** the filtered meanings of the agent lexicon are given only in the repair step, for the words that were not translated, not in the first prompt (`--hints-in repair`, prompt tr-v2+repair+meanings-in-repair). Run run-2026-12-18-10.
- **Result:** chrF 31.0, BLEU 5.9, untranslated 34.4%; 296 of 720 verses rewritten; words that are not Russian 2.07 → 1.06 per verse. T15 − T13: chrF 0.0 (95% CI −0.1 to +0.1), BLEU 0.0 (−0.1 to +0.1).
- **Decision:** the lexicon's meanings do not help Qwen translate, in the prompt or on demand. The final translation setting is T13: 5 example pairs and the repair step, without meanings.

## Meanings (agent step 2, scored on the dev verses of the parallel corpus)

Score: for each content word with a meaning, the share of its dev verses (690 verses whose sentences are all in UD dev) whose Russian translation uses the meaning (a word starting like one of its Russian words), averaged over words. A rough proxy: a free translation can miss a right meaning, and a short stem can match by chance. `agents/score_meanings.py`.

| # | Date | Run | What changed | Words with a meaning | Dev agreement per word | Per verse |
|---|---|---|---|---|---|---|
| M1 | 2026-12-17 | run-2026-12-17-04 | Qwen3-8B gives the meaning from the lemma and its forms alone (no verses, no check) | 184 of 185 | 44.2% | 48.9% |
| M2 | 2026-12-17 | run-2026-12-17-03 | Agent: up to 5 training verses with their Russian translation, checked on up to 8 held-out training verses, revised once | 173 of 185 | **62.1%** | **62.7%** |

### M1–M2 · 2026-12-17 · Meanings from the parallel corpus

- **Setup:** the content words (nouns, verbs, adjectives, adverbs, proper nouns, numerals) of the v2 lexicon, 185 entries. Qwen3-8B, thinking off, tools through MCP. Prompt meaning-v2 (the pilot run-2026-12-17-02, prompt meaning-v1, gave descriptions such as "отрицательная частица" for не; not resumed).
- **M2 run:** 116 meanings agreed with the held-out verses at once, 16 were revised and then agreed better, 33 revisions did not help (the first kept), 8 had no verse left to check, 10 words have no training verse (their forms never occur in the parallel corpus: ꙗкоже, for one, is spelled ѣкоже there), 2 without an answer. 65.1% of the held-out training verses agree. 25 min.
- **Result:** on the 157 words both runs gave a meaning that occur in dev, M2 − M1 = **+17.9 points** per word (95% bootstrap CI over words +12.8 to +23.5). Nouns 73.0%, verbs 46.3%, adverbs 56.5% (M2).
- **Examples (M2):** не → не, бо → ибо, тъгда → тогда, рещи → говорить, сказать, градъ → город, пакъ → опять, снова. Without verses (M1) the model often answers in Old Church Slavonic spelling (не → "не, нѣ, нѣи"; бо → "бо, Їбо") or guesses (а → "всё, полностью").
- **Errors that come from the lexicon, not this step:** г҃ла (a titlo form of глаголати, made a noun by the agent) → голова; нести (нѣстъ "is not", wrongly repaired by v2) → не. A meaning that no held-out verse agrees with is a sign of a bad entry.
- **Data note (found 19 Dec):** 38 of the 173 `meaning_en` values in M2 are in Russian, not English (не → "отрицание", бо → "потому что"): Qwen ignored that part of the instruction. Only `meaning_ru` is scored and used as hints, so no result changes; English glosses quoted in the report must be checked.
- **Caveat:** the dev references are the same Synodal translation as the training verses, so M2 partly learns the translator's word choices; that is what translation hints need, but it is not a dictionary check. Lucy's audit is the check by hand.
- **Next:** the meanings as translation hints (M2-A9a), with and without verses.

## Final test run (19–20 Dec; the second and last use of the test sets)

Settings fixed beforehand (decision of 19 Dec). Each part is compared with its test baseline and with its dev result.

### F1 · 2026-12-19 · Agent v2 lexicon alone on test (no model)

- `agents/score_lexicon.py run-2026-12-17-01 --split test`: coverage 62.3% of the 4,675 test words (dev 64.0%). On the words found: lemma 71.7% (dev 73.2%), UPOS 80.4%, FEATS 49.5% (copying them: lemma 47.0%). All words, the others copied: lemma 49.5% (dev 50.9%), against 34.1% for copying every word.

### F2 · 2026-12-19 · Meanings on test (no model)

- `agents/score_meanings.py run-2026-12-17-03 --split test --compare run-2026-12-17-04`: on the 694 test verses, 155 words with a meaning occur. Agreement with the Russian translation: 63.3% per word, 61.8% per verse (dev 62.1% / 62.7%); nouns 74.1%, verbs 47.7%, adverbs 53.6%.
- Against the meanings given without verses, on the 154 words both have: **+17.3 points** per word (95% CI +12.1 to +22.8; dev +17.9).

### F3 · 2026-12-19 · Final translation agent on test

- Run run-2026-12-19-01: Qwen3-8B, prompt tr-v2, 5 example pairs, repair step (settings of T13), all 653 test verses.
- **Result:** chrF 30.9, BLEU 5.9 (Gospels 32.1, Psalms 28.3), untranslated 34.0%. 420 of 653 first translations had words that are not modern Russian; 271 were rewritten; such words per verse 2.07 → 1.08.
- **Against the Qwen 5-shot test baseline (T6):** chrF +0.9 (95% CI +0.7 to +1.1), BLEU +0.4 (+0.2 to +0.6), untranslated 44.3% → 34.0%. Dev showed +1.0: the gain of the repair step holds on test.
- **Against Gemini 5-shot (T8):** Gemini is 29.5 chrF higher (+28.3 to +30.9).

### F4 · 2026-12-20 · Final annotation agent on test, and the comparison without the agent

| Run | Condition (all: Qwen3-8B, 5 examples, Lucy's sketch as hints) | Lemma (norm.) | Lemma (strict) | UPOS | FEATS all | Lemma biblical / non-biblical | s / sentence |
|---|---|---|---|---|---|---|---|
| run-2026-12-19-02 | **Final agent:** + agent v2 lexicon, lemmas only | 55.3 | 54.1 | 78.7 | 38.8 | 57.0 / 53.6 | 29.5 |
| run-2026-12-19-03 | Comparison: sketch only | **56.1** | **54.6** | **79.5** | **39.7** | 57.7 / 54.4 | 27.7 |

- **Final agent against sketch only:** lemma −0.8 (95% CI −1.8 to +0.3), strict −0.5 (−1.5 to +0.5), UPOS −0.9 (−1.6 to −0.2), FEATS −0.9 (−1.6 to −0.2). On dev the same comparison was +0.4 lemma (−0.7 to +1.6). On the 1,377 test words covered by the agent's own entries: lemma 43.8% with its hints, 46.1% without.
- **Against Qwen few-shot on test (48.4%):** final agent +7.0 lemma (+5.9 to +8.3), sketch only +7.7 (+6.7 to +9.0). The gain over the baseline comes from Lucy's sketch; the agent's lexicon adds nothing and slightly lowers UPOS and FEATS, as the audit predicted (entry 15).
- **Against Gemini zero-shot on test:** Gemini is 32.6 lemma points higher (+31.0 to +34.2).
- Both runs share the settings and examples of run-2026-12-16-01; the test sample is now used twice, as planned, and closed.

### Final results in one place (test)

| Task | Baseline (Qwen, 5 examples) | Final agent | Human seed only | Gemini (5 examples) |
|---|---|---|---|---|
| Lemma | 48.4 | 55.3 | 56.1 | 93.3; 87.9 zero-shot |
| Translation chrF | 30.0 | 30.9 | — | 60.4 |
| Agent lexicon alone, lemma (all words / covered words) | — | 49.5 / 71.7 | — | — |
| Meanings: agreement with the Russian translation, per word | — | 63.3 (+17.3 over meanings given without verses, 95% CI +12.1 to +22.8) | — | — |

## Decisions

| Date | Decision | Who |
|---|---|---|
| 2026-12-11 | Fixed samples: 300 dev and 500 test sentences, stratified by manuscript, seed 42 (`evaluation/samples/`) | Weronika |
| 2026-12-11 | Codex Zographensis Matthew 6 is never scored: near-copy of Codex Marianus Matthew 6 in train | Protocol |
| 2026-12-11 | Qwen3 thinking off (entries 1–2) | Proposed by Weronika to the group |
| 2026-12-12 | Letter mapping for the normalized lemma score: variants of one sound merged (і/ꙇ → и, ы → ꙑ, ꙁ → з, ꙙ → ѧ, ѹ/ꙋ → оу), different sounds kept apart (ⱕ, ѡ, ѕ, ꙃ) | Lucy |
| 2026-12-12 | Translation test set: `parallel_ocs_ru_v3`, 660 eligible records minus 7 length mismatches (`data/translation_test_exclusions.csv`) | Lucy, Weronika |
| 2026-12-13 | Big-model baseline: Gemini 4 Hydrogen (`gemini-4-hydrogen`) through Google's free API, instead of GPT-5 (no free access). The teacher approved a strong commercial model (Gemini or ChatGPT by hand) and advised against gpt-oss-120b | Teacher, Weronika |
| 2026-12-15 | Seeded condition: Lucy's grammar sketch v1 (`data/seed/grammar_sketch_v1.txt`, 28 entries of frequent function words, plus 9 example analyses), made from the UD **train** file only. Used unchanged for the first seed run; v2 will add ꙗко as ADV next to SCONJ | Lucy |
| 2026-12-15 | Gemini plan under the free quota (gemini-4-hydrogen: 5 requests per minute, 20 per day; failed "high demand" tries count too). The Flash models also allow 20 a day; Flash Lite (500 a day) is much weaker; Gemma 4 is an open model; DeepSeek's API has no free credit. So: keep Hydrogen, stop its dev runs (zero-shot at 160 sentences), check few-shot on 50 dev sentences, then the test baselines with 25 sentences (lemma) and 60 verses (translation) per request, about 64 requests. After 2 "high demand" tries the run stops and is resumed later | Weronika |
| 2026-12-15 | Translation baselines: prompt tr-v2 (modern Russian, do not copy), thinking off, zero-shot and 5-shot on the 653 test verses. Thinking on: 154 s per verse, about 28 h for the test set, so not used (entries T1–T4) | Weronika |
| 2026-12-18 | Gemini on the paid tier (prepaid credits, auto-reload off) to finish the test baselines: zero-shot completed (500 sentences), few-shot on a fixed 200-sentence part (`--limit 200`), translation zero-shot and 5-shot. No other Gemini runs are planned. The first €5 paid for 11 annotation and 23 translation requests and went €1.43 over: Gemini's thinking is billed but not counted in the token numbers the API returns (AI Studio: 1.47 M output tokens over 28 days, our logs 0.34 M) | Weronika |
| 2026-12-19 | No agent v3. Lucy's audit (entry 15) shows the grouping step is the weak point; a grouping check would be judged by the same model and could gain at most about 1.5 lemma points (entry 16). Written up as future work, with the audit as evidence | Group |
| 2026-12-19 | Plan B (knowledge graph) abandoned: results freeze on 23 Dec, and the time goes to the final test runs and the report | Group |
| 2026-12-19 | Final test runs, fixed before running (the second and last use of the test sets). Annotation, final agent: Qwen3-8B, 5 examples, Lucy's sketch and the agent v2 lexicon's lemmas as hints (`--hint-fields lemma`, entry 16); comparison: the same without the agent's lexicon (sketch only, entry 9). Translation, final agent: 5 example pairs and the repair step, without meanings (T13, T15). Also scored on test, without a model: the v2 lexicon alone (`agents/score_lexicon.py --split test`) and the meanings (`agents/score_meanings.py --split test`) | Weronika |
| 2026-12-23 | Gemini few-shot annotation run on all 500 test sentences (run-2026-12-23-01) to replace the 200-sentence part in the report's tables; same settings and examples. No system or decision depends on it; run-2026-12-18-06 stays in the log | Weronika |

## Adding an entry

Add a row to the summary table and a short entry below it:

```
### <number> · <date> · <short title>

- **Change:** what is different from the previous run, and why.
- **Result:** scores on the dev sample, and the difference to the run it is compared with.
- **Decision:** what you keep, drop or try next.
```
