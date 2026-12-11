# UD Old Church Slavonic PROIEL

- Source: https://github.com/UniversalDependencies/UD_Old_Church_Slavonic-PROIEL
- Version: commit 33c0e6d1baf6cf29beb8a38e8946ae3d6c08f86b (10 Nov 2026), downloaded 9 Dec 2026
- Get them with `python data/download_ud.py` (they are not stored in git)
- Files: `cu_proiel-ud-train.conllu`, `cu_proiel-ud-dev.conllu`, `cu_proiel-ud-test.conllu`
- License: CC BY-NC-SA 4.0. Cite the treebank in the paper.

Data roles (protocol section 1):

- The agent may read only the words of the training file, never its lemmas or tags.
- The lemmas, tags and features in all three files are read only by the evaluation code, except a fixed, logged set of training sentences used as few-shot examples in the baseline prompts.
- The test file is scored twice in total: the baselines, and the final run after the 23 Dec results freeze.
