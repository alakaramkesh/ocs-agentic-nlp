from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class NormalizedText:
    raw: str
    normalized: str
    source: str = "ud_proiel"


class OCSNormalizer:
    """Conservative Old Church Slavonic normalizer following the UD PROIEL spec."""

    # Initialize the normalizer with optional per-source character mappings.
    def __init__(self, source_mappings: Mapping[str, Mapping[str, str]] | None = None) -> None:
        self.source_mappings: dict[str, dict[str, str]] = {
            src: dict(mapping) for src, mapping in (source_mappings or {}).items()
        }

    # Validate that input text is valid UTF-8 and return it as a str.
    @staticmethod
    def validate_utf8(text: str | bytes) -> str:
        if isinstance(text, bytes):
            return text.decode("utf-8", errors="strict")
        text.encode("utf-8", errors="strict")
        return text

    # Normalize text conservatively while preserving raw text, titla, diacritics, and jers.
    def normalize_text(self, text: str | bytes, source: str = "ud_proiel") -> NormalizedText:
        raw_text = self.validate_utf8(text)

        # Apply Unicode NFC without stripping combining marks, titla, or jers.
        processed = unicodedata.normalize("NFC", raw_text)

        # Apply optional source-specific mappings only for the requested source.
        if source in self.source_mappings:
            for src_char, dst_char in self.source_mappings[source].items():
                processed = processed.replace(src_char, dst_char)

        # Collapse repeated whitespace only in the normalized output.
        processed = re.sub(r"\s+", " ", processed).strip()

        return NormalizedText(raw=raw_text, normalized=processed, source=source)

    # Return NFC and whitespace-normalized text for evaluation comparisons.
    def normalize_for_eval(self, text: str | bytes) -> str:
        return self.normalize_text(text, source="eval").normalized