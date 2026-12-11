from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from tools.normalizer import OCSNormalizer
from tools.ud_loader import ParallelPair, ParallelRole


class ParallelCorpusLoader:
    """Loads parallel Church Slavonic - English JSONL records into ParallelPair items."""

    def __init__(
        self,
        normalizer: OCSNormalizer | None = None,
        source_name: str = "parallel_liturgy",
        default_role: ParallelRole = "meaning_induction",
        default_is_biblical: bool | None = False,
        normalizer_source: str = "ud_proiel",
    ) -> None:
        self.normalizer = normalizer or OCSNormalizer()
        self.source_name = source_name
        self.default_role = default_role
        self.default_is_biblical = default_is_biblical
        self.normalizer_source = normalizer_source

    def load_jsonl(self, path: str | Path) -> list[ParallelPair]:
        file_path = Path(path)
        pairs: list[ParallelPair] = []

        with file_path.open("r", encoding="utf-8") as handle:
            for doc_idx, raw_line in enumerate(handle):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                doc_meta = {
                    "doc_index": str(doc_idx),
                    "title": str(record.get("title", "")),
                    "original_title": str(record.get("original_title", "")),
                    "source": str(record.get("source", "")),
                    "date": str(record.get("date", "")),
                }
                segments = record.get("text", [])
                for seg_idx, seg in enumerate(segments):
                    if not isinstance(seg, dict):
                        continue
                    cu_raw = str(seg.get("cu", "")).strip()
                    en_text = str(seg.get("en", "")).strip()
                    if not cu_raw or not en_text:
                        continue

                    norm_obj = self.normalizer.normalize_text(
                        cu_raw, source=self.normalizer_source
                    )
                    pair_id = f"{self.source_name}:d{doc_idx}:s{seg_idx}"
                    meta = {**doc_meta, "segment_index": str(seg_idx)}

                    pairs.append(
                        ParallelPair(
                            pair_id=pair_id,
                            source_raw=cu_raw,
                            source_normalized=norm_obj.normalized,
                            target_text=en_text,
                            source_name=self.source_name,
                            role=self.default_role,
                            is_biblical=self.default_is_biblical,
                            metadata=meta,
                        )
                    )

        return pairs

    @staticmethod
    def to_translations_dict(pairs: Iterable[ParallelPair]) -> dict[str, str]:
        return {pair.pair_id: pair.target_text for pair in pairs}