from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

from tools.normalizer import OCSNormalizer

SplitName = Literal["train", "dev", "test"]


@dataclass(frozen=True)
class AgentToken:
    """Raw token exposed to agents/tools (no gold annotations)."""

    id: str
    form: str
    normalized_form: str


@dataclass(frozen=True)
class AgentSentence:
    """Sentence payload safe for agent/tool consumption."""

    sent_id: str
    text: str
    normalized_text: str
    tokens: list[AgentToken]
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class GoldToken:
    """Gold annotation token restricted to evaluation code."""

    id: str
    form: str
    lemma: str
    upos: str
    feats: str


@dataclass(frozen=True)
class GoldSentence:
    """Gold sentence payload restricted to evaluation code."""

    sent_id: str
    text: str
    tokens: list[GoldToken]
    metadata: dict[str, str] = field(default_factory=dict)


class UDLoader:
    """Loads UD CoNLL-U files while isolating gold annotations from agent views."""

    # Initialize the loader with an OCS normalizer instance.
    def __init__(self, normalizer: OCSNormalizer | None = None) -> None:
        self.normalizer = normalizer or OCSNormalizer()

    # Check if a sentence comes from Codex Zographensis Matthew 6 so it can be excluded from test.
    @staticmethod
    def is_zographensis_matthew_6(sent_id: str, metadata: dict[str, str], text: str) -> bool:
        haystack = " ".join(
            [
                sent_id.lower(),
                text.lower(),
                *(f"{k.lower()}={v.lower()}" for k, v in metadata.items()),
            ]
        )
        has_zog = "zographensis" in haystack or "zog" in haystack
        has_matt_6 = (
            "matt_6" in haystack
            or "matthew 6" in haystack
            or "matt.6" in haystack
            or "m_6" in haystack
        )
        return has_zog and has_matt_6

    # Parse raw CoNLL-U text into GoldSentence objects and filter leaked test verses if needed.
    def parse_conllu(self, content: str, split: SplitName = "train") -> list[GoldSentence]:
        sentences: list[GoldSentence] = []
        sent_id = ""
        text = ""
        metadata: dict[str, str] = {}
        gold_tokens: list[GoldToken] = []

        # Save the current sentence buffer to the list (or skip it if it belongs to Zographensis Matt 6).
        def flush_sentence() -> None:
            nonlocal sent_id, text, metadata, gold_tokens
            if not gold_tokens and not sent_id and not text:
                return
            if split == "test" and self.is_zographensis_matthew_6(sent_id, metadata, text):
                sent_id = ""
                text = ""
                metadata = {}
                gold_tokens = []
                return

            reconstructed_text = text or " ".join(tok.form for tok in gold_tokens)
            resolved_id = sent_id or f"{split}_sent_{len(sentences) + 1}"
            sentences.append(
                GoldSentence(
                    sent_id=resolved_id,
                    text=reconstructed_text,
                    tokens=gold_tokens,
                    metadata=dict(metadata),
                )
            )
            sent_id = ""
            text = ""
            metadata = {}
            gold_tokens = []

        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                flush_sentence()
                continue

            if line.startswith("#"):
                comment = line[1:].strip()
                if "=" in comment:
                    key, val = comment.split("=", 1)
                    key = key.strip()
                    val = val.strip()
                    if key == "sent_id":
                        sent_id = val
                    elif key == "text":
                        text = val
                    else:
                        metadata[key] = val
                continue

            cols = line.split("\t")
            if len(cols) < 6:
                continue

            tok_id, form, lemma, upos, _xpos, feats = (
                cols[0].strip(),
                cols[1].strip(),
                cols[2].strip(),
                cols[3].strip(),
                cols[4].strip(),
                cols[5].strip(),
            )

            # Skip multi-word token ranges (e.g., 1-2) or empty nodes (e.g., 2.1).
            if "-" in tok_id or "." in tok_id:
                continue

            gold_tokens.append(
                GoldToken(
                    id=tok_id,
                    form=form,
                    lemma=lemma,
                    upos=upos,
                    feats=feats,
                )
            )

        flush_sentence()
        return sentences

    # Read a CoNLL-U file from disk using UTF-8 and parse its sentences.
    def load_file(self, path: str | Path, split: SplitName = "train") -> list[GoldSentence]:
        content = Path(path).read_text(encoding="utf-8")
        return self.parse_conllu(content, split=split)

    # Remove gold labels (lemma, upos, feats) so agents only see raw and normalized word forms.
    def to_agent_view(self, gold_sentences: Iterable[GoldSentence]) -> list[AgentSentence]:
        agent_sentences: list[AgentSentence] = []
        for sent in gold_sentences:
            norm_text = self.normalizer.normalize_text(sent.text, source="ud_proiel").normalized
            agent_tokens = [
                AgentToken(
                    id=tok.id,
                    form=tok.form,
                    normalized_form=self.normalizer.normalize_text(
                        tok.form, source="ud_proiel"
                    ).normalized,
                )
                for tok in sent.tokens
            ]
            agent_sentences.append(
                AgentSentence(
                    sent_id=sent.sent_id,
                    text=sent.text,
                    normalized_text=norm_text,
                    tokens=agent_tokens,
                    metadata=dict(sent.metadata),
                )
            )
        return agent_sentences