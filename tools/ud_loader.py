from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

from tools.normalizer import OCSNormalizer

SplitName = Literal["train", "dev", "test"]
ParallelRole = Literal["meaning_induction", "translation_test"]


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


@dataclass(frozen=True)
class ParallelPair:
    """Aligned source/target parallel item with provenance and split metadata."""

    pair_id: str
    source_raw: str
    source_normalized: str
    target_text: str
    source_name: str = "parallel"
    role: ParallelRole = "meaning_induction"
    is_biblical: bool | None = None
    metadata: dict[str, str] = field(default_factory=dict)


class UDLoader:
    """Loads UD CoNLL-U and parallel data while isolating gold annotations."""

    # Initialize the loader with an optional OCS normalizer instance.
    def __init__(self, normalizer: OCSNormalizer | None = None) -> None:
        self.normalizer = normalizer or OCSNormalizer()

    # Check if a sentence comes from Codex Zographensis Matthew 6 for test split exclusion.
    @staticmethod
    def is_zographensis_matthew_6(sent_id: str, metadata: dict[str, str], text: str) -> bool:
        haystack = " ".join(
            [
                sent_id.lower(),
                text.lower(),
                *(f"{k.lower()}={v.lower()}" for k, v in metadata.items()),
            ]
        )
        has_zog = bool(re.search(r"\b(zographensis|zog)\b", haystack))
        has_matt_6 = bool(
            re.search(r"(?:^|[\s_\-.=/])(matt(?:hew)?|mt)[\s_.-]*6(?=$|[\s_\-.=/:])", haystack)
        )
        return has_zog and has_matt_6

    # Parse raw CoNLL-U text into GoldSentence objects and exclude leaked test verses if needed.
    def parse_conllu(self, content: str, split: SplitName = "train") -> list[GoldSentence]:
        sentences: list[GoldSentence] = []
        sent_id = ""
        text = ""
        metadata: dict[str, str] = {}
        gold_tokens: list[GoldToken] = []

        # Save the current sentence buffer unless it belongs to Zographensis Matthew 6 in test.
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

    # Strip gold labels so agents only receive raw and normalized forms.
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

    # Load aligned parallel pairs from TSV, CSV, or JSONL and normalize the source text.
    def load_parallel_pairs(
        self,
        path: str | Path,
        role: ParallelRole = "meaning_induction",
        default_source: str = "parallel",
    ) -> list[ParallelPair]:
        file_path = Path(path)
        rows: list[dict[str, str]] = []

        if file_path.suffix.lower() == ".jsonl":
            for raw_line in file_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rows.append({str(k): "" if v is None else str(v) for k, v in obj.items()})
        else:
            delimiter = "\t" if file_path.suffix.lower() in {".tsv", ".txt"} else ","
            with file_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=delimiter)
                for row in reader:
                    rows.append({k: (v or "") for k, v in row.items()})

        pairs: list[ParallelPair] = []
        for idx, row in enumerate(rows, start=1):
            src_raw = row.get("source") or row.get("ocs") or row.get("src") or ""
            tgt_text = (
                row.get("target")
                or row.get("rus")
                or row.get("ru")
                or row.get("eng")
                or row.get("tgt")
                or ""
            )
            if not src_raw.strip() and not tgt_text.strip():
                continue

            source_name = row.get("source_name") or row.get("origin") or default_source
            pair_id = row.get("pair_id") or row.get("id") or f"{role}_{idx}"
            bib_raw = (row.get("is_biblical") or "").strip().lower()
            is_biblical: bool | None = None
            if bib_raw in {"1", "true", "yes"}:
                is_biblical = True
            elif bib_raw in {"0", "false", "no"}:
                is_biblical = False

            norm_obj = self.normalizer.normalize_text(src_raw, source=source_name)
            pairs.append(
                ParallelPair(
                    pair_id=pair_id,
                    source_raw=norm_obj.raw,
                    source_normalized=norm_obj.normalized,
                    target_text=tgt_text.strip(),
                    source_name=source_name,
                    role=role,
                    is_biblical=is_biblical,
                )
            )
        return pairs