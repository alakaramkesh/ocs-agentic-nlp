# Notes on this run

- 14 Dec 2026: Google's API timed out twice (requests 15 and 16 in requests.jsonl, 900 s each) for 10 sentences: 248448, 249655, 249663, 249669, 249686, 249687, 249699, 249702, 249710, 249712. The runner then saved them as failed. Following the protocol (section 5), only unusable answers count as wrong, not answers that never arrived, so these 10 lines were removed from predictions.jsonl and raw.jsonl (copied to removed_after_timeouts.jsonl) and the next --resume asks for them again. The runner now stops instead of saving such sentences.

## Stopped at 160 of 300 sentences (15 Dec 2026)

The free tier of gemini-4-hydrogen allows 20 requests a day, and failed "high demand" tries count too, so this run reached only 160 sentences in three days. It is stopped here on purpose: dev runs only serve to choose settings, and the remaining quota goes to the test baselines. Scores on the 160 sentences are in `scores_160.json` (lemma normalized 87.0%, strict 80.9%, UPOS 93.6%, FEATS 72.5%). Do not resume this run.
