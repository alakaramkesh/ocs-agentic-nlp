from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable, Literal

from tools.normalizer import OCSNormalizer
from tools.run_logger import RunLogger
from tools.ud_loader import AgentSentence, ParallelPair

MatchMode = Literal["exact", "prefix", "suffix", "contains"]
VALID_MATCH_MODES: set[str] = {"exact", "prefix", "suffix", "contains"}


@dataclass(frozen=True)
class CorpusMatch:
    """Single token occurrence matching a corpus search query."""

    sent_id: str
    token_id: str
    form: str
    normalized_form: str
    sentence_text: str
    translation: str | None = None


class CorpusSearch:
    """Search and morphological pattern-mining tools over agent-visible UD sentences."""

    # Initialize corpus search with agent-safe sentences, optional translations, and an optional logger.
    def __init__(
        self,
        sentences: Iterable[AgentSentence],
        translations: dict[str, str] | None = None,
        logger: RunLogger | None = None,
        normalizer: OCSNormalizer | None = None,
    ) -> None:
        self.sentences: list[AgentSentence] = list(sentences)
        self.translations: dict[str, str] = dict(translations or {})
        self.logger = logger
        self.normalizer = normalizer or OCSNormalizer()

    # Search for tokens matching a query by exact, prefix, suffix, or substring mode.
    def search(
        self,
        query: str,
        match_mode: MatchMode = "contains",
        use_normalized: bool = True,
        limit: int = 100,
    ) -> list[CorpusMatch]:
        if match_mode not in VALID_MATCH_MODES:
            raise ValueError(f"Unsupported match_mode: {match_mode}")
        if limit <= 0:
            raise ValueError("limit must be a positive integer")

        inputs = {
            "query": query,
            "match_mode": match_mode,
            "use_normalized": use_normalized,
            "limit": limit,
        }
        if self.logger:
            with self.logger.track_tool("corpus_search", inputs) as ctx:
                matches = self._run_search(query, match_mode, use_normalized, limit)
                ctx["output"] = [asdict(m) for m in matches]
                return matches
        return self._run_search(query, match_mode, use_normalized, limit)

    # Execute the actual token search across all loaded sentences.
    def _run_search(
        self,
        query: str,
        match_mode: str,
        use_normalized: bool,
        limit: int,
    ) -> list[CorpusMatch]:
        matches: list[CorpusMatch] = []
        for sent in self.sentences:
            translation = self.translations.get(sent.sent_id)
            for tok in sent.tokens:
                target = tok.normalized_form if use_normalized else tok.form
                if match_mode == "exact":
                    is_match = target == query
                elif match_mode == "prefix":
                    is_match = target.startswith(query)
                elif match_mode == "suffix":
                    is_match = target.endswith(query)
                else:
                    is_match = query in target

                if is_match:
                    matches.append(
                        CorpusMatch(
                            sent_id=sent.sent_id,
                            token_id=tok.id,
                            form=tok.form,
                            normalized_form=tok.normalized_form,
                            sentence_text=sent.text,
                            translation=translation,
                        )
                    )
                    if len(matches) >= limit:
                        return matches
        return matches

    # Return all distinct word forms ending with a given suffix.
    def words_ending_with(self, suffix: str, use_normalized: bool = True) -> list[str]:
        inputs = {"suffix": suffix, "use_normalized": use_normalized}
        if self.logger:
            with self.logger.track_tool("words_ending_with", inputs) as ctx:
                result = self._run_words_ending_with(suffix, use_normalized)
                ctx["output"] = result
                return result
        return self._run_words_ending_with(suffix, use_normalized)

    # Compute distinct word forms ending with the specified suffix.
    def _run_words_ending_with(self, suffix: str, use_normalized: bool) -> list[str]:
        found: set[str] = set()
        for sent in self.sentences:
            for tok in sent.tokens:
                word = tok.normalized_form if use_normalized else tok.form
                if word.endswith(suffix):
                    found.add(word)
        return sorted(found)

    # Group distinct word forms that share a common prefix of length prefix_len.
    def group_by_prefix(
        self, prefix_len: int = 3, use_normalized: bool = True
    ) -> dict[str, list[str]]:
        if prefix_len <= 0:
            raise ValueError("prefix_len must be a positive integer")

        inputs = {"prefix_len": prefix_len, "use_normalized": use_normalized}
        if self.logger:
            with self.logger.track_tool("group_by_prefix", inputs) as ctx:
                result = self._run_group_by_prefix(prefix_len, use_normalized)
                ctx["output"] = result
                return result
        return self._run_group_by_prefix(prefix_len, use_normalized)

    # Build prefix-to-word-list groups across all tokens.
    def _run_group_by_prefix(self, prefix_len: int, use_normalized: bool) -> dict[str, list[str]]:
        groups: dict[str, set[str]] = defaultdict(set)
        for sent in self.sentences:
            for tok in sent.tokens:
                word = tok.normalized_form if use_normalized else tok.form
                if len(word) >= prefix_len:
                    groups[word[:prefix_len]].add(word)
        return {k: sorted(v) for k, v in sorted(groups.items())}

    # Count frequencies of trailing substrings of length suffix_len across the corpus.
    def count_suffixes(self, suffix_len: int = 2, use_normalized: bool = True) -> dict[str, int]:
        if suffix_len <= 0:
            raise ValueError("suffix_len must be a positive integer")

        inputs = {"suffix_len": suffix_len, "use_normalized": use_normalized}
        if self.logger:
            with self.logger.track_tool("count_suffixes", inputs) as ctx:
                result = self._run_count_suffixes(suffix_len, use_normalized)
                ctx["output"] = result
                return result
        return self._run_count_suffixes(suffix_len, use_normalized)

    # Tally frequencies of trailing character substrings of length suffix_len.
    def _run_count_suffixes(self, suffix_len: int, use_normalized: bool) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for sent in self.sentences:
            for tok in sent.tokens:
                word = tok.normalized_form if use_normalized else tok.form
                if len(word) >= suffix_len:
                    counts[word[-suffix_len:]] += 1
        return dict(counts.most_common())

    # Group distinct corpus forms by their canonical form_key for consistent indexing.
    def group_by_form_key(self, use_normalized: bool = False) -> dict[str, list[str]]:
        inputs = {"use_normalized": use_normalized}
        if self.logger:
            with self.logger.track_tool("group_by_form_key", inputs) as ctx:
                result = self._run_group_by_form_key(use_normalized)
                ctx["output"] = result
                return result
        return self._run_group_by_form_key(use_normalized)

    # Build form_key-to-surface-forms groups across all loaded sentences.
    def _run_group_by_form_key(self, use_normalized: bool) -> dict[str, list[str]]:
        groups: dict[str, set[str]] = defaultdict(set)
        for sent in self.sentences:
            for tok in sent.tokens:
                surface = tok.normalized_form if use_normalized else tok.form
                key = self.normalizer.form_key(surface)
                if key:
                    groups[key].add(surface)
        return {k: sorted(v) for k, v in sorted(groups.items())}
    def attach_parallel_pairs(self, pairs: Iterable[ParallelPair]) -> None:
        """Attach parallel pairs as translations and indexable parallel segments."""
        pair_list = list(pairs)
        self._parallel_pairs: list[ParallelPair] = getattr(self, "_parallel_pairs", [])
        self._parallel_pairs.extend(pair_list)
        for pair in pair_list:
            self.translations[pair.pair_id] = pair.target_text

    def search_parallel(
        self,
        query: str,
        match_mode: MatchMode = "contains",
        use_normalized: bool = True,
        search_target: bool = False,
        limit: int = 50,
    ) -> list[dict[str, str]]:
        """Search parallel pairs on source Church Slavonic text or target English text."""
        if match_mode not in VALID_MATCH_MODES:
            raise ValueError(f"Unsupported match_mode: {match_mode}")
        if limit <= 0:
            raise ValueError("limit must be a positive integer")

        parallel_pairs: list[ParallelPair] = getattr(self, "_parallel_pairs", [])
        results: list[dict[str, str]] = []
        for pair in parallel_pairs:
            target = (
                pair.target_text
                if search_target
                else (pair.source_normalized if use_normalized else pair.source_raw)
            )
            if match_mode == "exact":
                matched = target == query
            elif match_mode == "prefix":
                matched = target.startswith(query)
            elif match_mode == "suffix":
                matched = target.endswith(query)
            else:
                matched = query in target

            if matched:
                results.append(
                    {
                        "pair_id": pair.pair_id,
                        "source_raw": pair.source_raw,
                        "source_normalized": pair.source_normalized,
                        "target_text": pair.target_text,
                        "source_name": pair.source_name,
                        "role": pair.role,
                    }
                )
                if len(results) >= limit:
                    break
        return results
