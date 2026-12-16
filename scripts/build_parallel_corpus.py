#!/usr/bin/env python3
"""Build an Old Church Slavonic–Russian Synodal Bible parallel corpus.

Inputs
------
Three UD PROIEL CoNLL-U files (train/dev/test) and the Russian Synodal Bible
JSON archive (``rst-dc-json.zip``).

The Russian Bible archive is downloaded from the OnlyBible page for the
Russian Synodal Translation (Orthodox edition):
https://only.bible/ru/downloads/rst-dc/
Choose the JSON export (one verse per row). The downloaded archive is expected
to contain one JSON file with a top-level ``verses`` array.

Processing
----------
* Uses token-level ``Ref`` annotations from CoNLL-U MISC fields.
* Reconstructs verses across sentence boundaries while preserving manuscript
  boundaries.
* Assigns every manuscript variant of a biblical verse to one split using
  the global priority ``test > dev > train``.
* Applies Member 2's test-selection rule: final test split, all contributing
  UD sentences originally from test, excluding Codex Zographensis Matthew 6.
* Optionally excludes individually identified pairs from the translation
  test using a CSV file. These records remain in the main corpus.

Example
-------
python scripts/build_parallel_corpus.py \
    --train data/raw/cu_proiel-ud-train.conllu \
    --dev data/raw/cu_proiel-ud-dev.conllu \
    --test data/raw/cu_proiel-ud-test.conllu \
    --bible-zip data/raw/rst-dc-json.zip \
    --output-dir data/processed \
    --translation-test-exclusions data/translation_test_exclusions.csv

The optional exclusions CSV must contain ``verse_id`` and
``source_manuscript`` columns. It may also contain a ``reason`` column.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("build_parallel_corpus")

SPLITS = ("train", "dev", "test")
SPLIT_ORDER = {split: index for index, split in enumerate(SPLITS)}
SPLIT_PRIORITY = {"train": 0, "dev": 1, "test": 2}

GOSPEL_CODES = {
    "MATT": "MAT",
    "MARK": "MRK",
    "LUKE": "LUK",
    "JOHN": "JHN",
}

TARGET_SOURCES = (
    "Codex Marianus",
    "Codex Zographensis",
    "Psalterium Sinaiticum",
)

OUTPUT_FILES = {
    "corpus": "parallel_ocs_ru_v3.jsonl",
    "unmatched": "unmatched_ocs_references_v3.csv",
    "multi_refs": "multi_reference_tokens_v3.csv",
    "selection": "test_selection_v3.csv",
    "summary": "alignment_summary_v3.txt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the token-aligned OCS–Russian Synodal Bible corpus."
    )
    parser.add_argument("--train", required=True, type=Path, help="UD train CoNLL-U file")
    parser.add_argument("--dev", required=True, type=Path, help="UD dev CoNLL-U file")
    parser.add_argument("--test", required=True, type=Path, help="UD test CoNLL-U file")
    parser.add_argument(
        "--bible-zip", required=True, type=Path,
        help="OnlyBible Russian Synodal Bible JSON ZIP archive",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed"),
        help="Directory for generated files (default: data/processed)",
    )
    parser.add_argument(
        "--translation-test-exclusions", type=Path,
        help=(
            "Optional CSV identifying pairs to exclude from translation evaluation. "
            "Required columns: source_manuscript, verse_id; optional: reason."
        ),
    )
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> None:
    paths = {
        "train": args.train,
        "dev": args.dev,
        "test": args.test,
        "Bible ZIP": args.bible_zip,
    }
    if args.translation_test_exclusions:
        paths["translation-test exclusions"] = args.translation_test_exclusions

    missing = [f"{label}: {path}" for label, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Input file(s) not found:\n" + "\n".join(missing))


def is_target_source(source: str) -> bool:
    return any(name in source for name in TARGET_SOURCES)


def parse_reference(reference: str, source: str) -> tuple[str, int, int] | None:
    reference = reference.strip()
    gospel_match = re.fullmatch(
        r"(MATT|MARK|LUKE|JOHN)_(\d+)\.(\d+)",
        reference,
        flags=re.IGNORECASE,
    )
    if gospel_match:
        prefix, chapter, verse = gospel_match.groups()
        return GOSPEL_CODES[prefix.upper()], int(chapter), int(verse)

    if "Psalterium Sinaiticum" in source:
        psalm_match = re.fullmatch(r"(\d+)\.(\d+)", reference)
        if psalm_match:
            chapter, verse = psalm_match.groups()
            return "PSA", int(chapter), int(verse)

    return None


def get_misc_value(misc: str, wanted_key: str) -> str | None:
    if not misc or misc == "_":
        return None
    for item in misc.split("|"):
        if "=" in item:
            key, value = item.split("=", 1)
            if key == wanted_key:
                return value
    return None


def get_token_references(misc: str) -> list[str]:
    value = get_misc_value(misc, "Ref")
    if not value:
        return []
    return [ref.strip() for ref in re.split(r"[;,\s]+", value) if ref.strip()]


def load_bible_lookup(zip_path: Path) -> dict[tuple[str, int, int], str]:
    with zipfile.ZipFile(zip_path) as archive:
        json_members = [name for name in archive.namelist() if name.lower().endswith(".json")]
        if len(json_members) != 1:
            raise ValueError(
                f"Expected exactly one JSON file in {zip_path.name}; found: {json_members}"
            )
        with archive.open(json_members[0]) as source_file:
            bible_data = json.load(source_file)

    if "verses" not in bible_data:
        raise ValueError("The Bible JSON does not contain a top-level 'verses' array.")

    lookup: dict[tuple[str, int, int], str] = {}
    for item in bible_data["verses"]:
        key = (item["code"], int(item["chapter"]), int(item["verse"]))
        lookup[key] = item["text"]
    return lookup


def read_conllu_file(path: Path, split: str, stats: Counter[str]) -> list[dict[str, Any]]:
    sentences = []
    with path.open("r", encoding="utf-8-sig") as input_file:
        content = input_file.read()

    for block_order, block in enumerate(re.split(r"\n\s*\n", content.strip())):
        if not block.strip():
            continue

        sent_id = None
        source = ""
        tokens = []

        for line in block.splitlines():
            if line.startswith("# sent_id"):
                sent_id = line.split("=", 1)[-1].strip()
            elif line.startswith("# source"):
                source = line.split("=", 1)[-1].strip()
            elif not line.startswith("#"):
                columns = line.split("\t")
                if len(columns) != 10 or not re.fullmatch(r"\d+", columns[0]):
                    continue
                tokens.append(
                    {
                        "token_id": int(columns[0]),
                        "form": columns[1],
                        "lemma": columns[2],
                        "upos": columns[3],
                        "feats": columns[5],
                        "misc": columns[9],
                    }
                )

        if sent_id is None:
            continue
        if not is_target_source(source):
            stats["excluded_non_target_sentences"] += 1
            continue

        sentences.append(
            {
                "sent_id": sent_id,
                "source": source,
                "split": split,
                "split_order": SPLIT_ORDER[split],
                "block_order": block_order,
                "tokens": tokens,
            }
        )

    return sentences


def collect_verse_tokens(
    sentences: list[dict[str, Any]],
    bible_lookup: dict[tuple[str, int, int], str],
    stats: Counter[str],
) -> tuple[dict[tuple[str, str, int, int], list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    unmatched = []
    multi_reference_tokens = []

    for sentence in sentences:
        for token in sentence["tokens"]:
            references = get_token_references(token["misc"])
            if not references:
                stats["tokens_without_ref"] += 1
                continue

            if len(references) > 1:
                multi_reference_tokens.append(
                    {
                        "source": sentence["source"],
                        "split": sentence["split"],
                        "sent_id": sentence["sent_id"],
                        "token_id": token["token_id"],
                        "form": token["form"],
                        "refs": ";".join(references),
                    }
                )

            for reference in references:
                parsed = parse_reference(reference, sentence["source"])
                if parsed is None:
                    unmatched.append(
                        {
                            "source": sentence["source"],
                            "split": sentence["split"],
                            "sent_id": sentence["sent_id"],
                            "token_id": token["token_id"],
                            "form": token["form"],
                            "ref": reference,
                            "reason": "Unrecognized reference",
                        }
                    )
                    continue

                book_code, chapter, verse = parsed
                bible_key = (book_code, chapter, verse)
                if bible_key not in bible_lookup:
                    unmatched.append(
                        {
                            "source": sentence["source"],
                            "split": sentence["split"],
                            "sent_id": sentence["sent_id"],
                            "token_id": token["token_id"],
                            "form": token["form"],
                            "ref": reference,
                            "reason": "No Russian Bible match",
                        }
                    )
                    continue

                group_key = (sentence["source"], book_code, chapter, verse)
                sentence_id = sentence["sent_id"]
                sentence_order = (
                    int(sentence_id)
                    if str(sentence_id).isdigit()
                    else sentence["block_order"]
                )
                groups[group_key].append(
                    {
                        "form": token["form"],
                        "lemma": token["lemma"],
                        "upos": token["upos"],
                        "feats": token["feats"],
                        "sent_id": sentence_id,
                        "token_id": token["token_id"],
                        "split": sentence["split"],
                        "split_order": sentence["split_order"],
                        "sentence_order": sentence_order,
                    }
                )
                stats["matched_tokens"] += 1

    return groups, unmatched, multi_reference_tokens


def build_records(
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]],
    bible_lookup: dict[tuple[str, int, int], str],
) -> list[dict[str, Any]]:
    records = []
    for (source, book_code, chapter, verse), tokens in groups.items():
        ordered_tokens = sorted(
            tokens,
            key=lambda token: (
                token["sentence_order"], token["split_order"], token["token_id"]
            ),
        )
        contributing_sentences = []
        seen_sentences = set()
        for token in ordered_tokens:
            sentence_key = (token["sent_id"], token["split"])
            if sentence_key not in seen_sentences:
                seen_sentences.add(sentence_key)
                contributing_sentences.append(
                    {"sent_id": token["sent_id"], "split": token["split"]}
                )

        original_splits = sorted(
            {item["split"] for item in contributing_sentences},
            key=lambda split: SPLIT_ORDER[split],
        )
        records.append(
            {
                "verse_id": f"{book_code}.{chapter}.{verse}",
                "split": None,
                "source_manuscript": source,
                "book_code": book_code,
                "chapter": chapter,
                "verse": verse,
                "cu": " ".join(token["form"] for token in ordered_tokens),
                "ru": bible_lookup[(book_code, chapter, verse)],
                "sent_ids": [item["sent_id"] for item in contributing_sentences],
                "sentence_splits": contributing_sentences,
                "original_splits": original_splits,
                "all_sentences_from_test": all(
                    item["split"] == "test" for item in contributing_sentences
                ),
                "n_ocs_sentences": len(contributing_sentences),
                "n_ocs_tokens": len(ordered_tokens),
            }
        )
    return records


def assign_global_splits(records: list[dict[str, Any]]) -> dict[str, str]:
    verse_splits: dict[str, str] = {}
    for record in records:
        candidate = max(
            record["original_splits"], key=lambda split: SPLIT_PRIORITY[split]
        )
        verse_id = record["verse_id"]
        current = verse_splits.get(verse_id)
        if current is None or SPLIT_PRIORITY[candidate] > SPLIT_PRIORITY[current]:
            verse_splits[verse_id] = candidate

    for record in records:
        record["split"] = verse_splits[record["verse_id"]]
    return verse_splits


def is_zographensis_matthew_6(record: dict[str, Any]) -> bool:
    return (
        "Codex Zographensis" in record["source_manuscript"]
        and record["book_code"] == "MAT"
        and record["chapter"] == 6
    )


def load_translation_test_exclusions(path: Path | None) -> dict[tuple[str, str], str]:
    if path is None:
        return {}

    exclusions = {}
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {"verse_id", "source_manuscript"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Exclusions CSV must contain columns: source_manuscript, verse_id"
            )
        for row in reader:
            key = (row["source_manuscript"].strip(), row["verse_id"].strip())
            if not all(key):
                continue
            exclusions[key] = row.get("reason", "Substantial textual divergence").strip()
    return exclusions


def apply_test_selection(
    records: list[dict[str, Any]],
    exclusions: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    eligible_records = []
    matched_exclusions = set()

    for record in records:
        base_eligible = (
            record["split"] == "test"
            and record["all_sentences_from_test"]
            and not is_zographensis_matthew_6(record)
        )
        exclusion_key = (record["source_manuscript"], record["verse_id"])
        exclusion_reason = exclusions.get(exclusion_key)
        if exclusion_reason is not None:
            matched_exclusions.add(exclusion_key)

        record["member2_test_eligible"] = base_eligible
        record["translation_test_eligible"] = base_eligible and exclusion_reason is None
        record["translation_test_exclusion_reason"] = (
            exclusion_reason if base_eligible and exclusion_reason is not None else None
        )

        if record["translation_test_eligible"]:
            eligible_records.append(record)

    unused_exclusions = set(exclusions) - matched_exclusions
    if unused_exclusions:
        LOGGER.warning("%d exclusion entries did not match a corpus record.", len(unused_exclusions))
        for source, verse_id in sorted(unused_exclusions):
            LOGGER.warning("Unmatched exclusion: %s | %s", source, verse_id)

    return eligible_records


def validate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    splits_per_verse: dict[str, set[str]] = defaultdict(set)
    for record in records:
        splits_per_verse[record["verse_id"]].add(record["split"])

    leakage = {
        verse_id: splits for verse_id, splits in splits_per_verse.items() if len(splits) > 1
    }
    empty_records = [record for record in records if not record["cu"].strip()]
    record_keys = [
        (record["source_manuscript"], record["verse_id"]) for record in records
    ]
    duplicates = [key for key, count in Counter(record_keys).items() if count > 1]
    return {
        "leakage": leakage,
        "empty_records": empty_records,
        "duplicate_record_keys": duplicates,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    records: list[dict[str, Any]],
    unmatched: list[dict[str, Any]],
    multi_reference_tokens: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / OUTPUT_FILES["corpus"]).open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_csv(output_dir / OUTPUT_FILES["unmatched"], unmatched)
    write_csv(output_dir / OUTPUT_FILES["multi_refs"], multi_reference_tokens)


def build_test_selection_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if record["split"] != "test":
            continue
        rows.append(
            {
                "verse_id": record["verse_id"],
                "source_manuscript": record["source_manuscript"],
                "sent_ids": ";".join(str(item) for item in record["sent_ids"]),
                "original_splits": ";".join(record["original_splits"]),
                "all_sentences_from_test": record["all_sentences_from_test"],
                "excluded_zographensis_matt6": is_zographensis_matthew_6(record),
                "member2_test_eligible": record["member2_test_eligible"],
                "translation_test_eligible": record["translation_test_eligible"],
                "translation_test_exclusion_reason": record["translation_test_exclusion_reason"] or "",
            }
        )
    return rows


def build_summary(
    records: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
    stats: Counter[str],
    unmatched: list[dict[str, Any]],
    multi_reference_tokens: list[dict[str, Any]],
    validation: dict[str, Any],
    translation_test_records: list[dict[str, Any]],
) -> str:
    split_counts = Counter(record["split"] for record in records)
    source_counts = Counter(record["source_manuscript"] for record in records)
    member2_eligible = sum(record["member2_test_eligible"] for record in records)
    translation_excluded = member2_eligible - len(translation_test_records)

    lines = [
        "OCS–Russian Synodal Bible alignment",
        f"Target-source sentences: {len(sentences)}",
        f"Parallel records: {len(records)}",
        f"Unique biblical verse IDs: {len({record['verse_id'] for record in records})}",
        "",
        "Records by final split:",
    ]
    lines.extend(f"  {split}: {split_counts.get(split, 0)}" for split in SPLITS)
    lines.extend(
        [
            "",
            "Translation test selection:",
            f"  Final test records: {split_counts.get('test', 0)}",
            f"  Member 2 eligible before pair-level exclusions: {member2_eligible}",
            f"  Excluded for substantial textual divergence: {translation_excluded}",
            f"  Final translation test records: {len(translation_test_records)}",
            "",
            "Token statistics:",
        ]
    )
    lines.extend(f"  {key}: {value}" for key, value in sorted(stats.items()))
    lines.extend(
        [
            "",
            f"Unmatched token references: {len(unmatched)}",
            f"Tokens with multiple references: {len(multi_reference_tokens)}",
            "",
            "Validation:",
            f"  Cross-split verse leakage: {len(validation['leakage'])}",
            f"  Empty OCS records: {len(validation['empty_records'])}",
            f"  Duplicate source/verse keys: {len(validation['duplicate_record_keys'])}",
            "",
            "Records by source:",
        ]
    )
    lines.extend(f"  {source}: {count}" for source, count in sorted(source_counts.items()))

    john_136 = [
        record for record in records
        if record["verse_id"] == "JHN.1.36"
        and "Codex Marianus" in record["source_manuscript"]
    ]
    if john_136:
        lines.extend(["", "John 1:36 reconstruction:"])
        for record in john_136:
            lines.extend(
                [
                    f"  Source: {record['source_manuscript']}",
                    f"  Split: {record['split']}",
                    f"  Sentence IDs: {record['sent_ids']}",
                    f"  OCS: {record['cu']}",
                ]
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )
    validate_inputs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter[str] = Counter()
    bible_lookup = load_bible_lookup(args.bible_zip)
    LOGGER.info("Loaded %d Russian Bible verse entries.", len(bible_lookup))

    sentences = []
    for split, path in (("train", args.train), ("dev", args.dev), ("test", args.test)):
        split_sentences = read_conllu_file(path, split, stats)
        sentences.extend(split_sentences)
        LOGGER.info("Loaded %d target-source sentences from %s.", len(split_sentences), split)

    groups, unmatched, multi_reference_tokens = collect_verse_tokens(
        sentences, bible_lookup, stats
    )
    records = build_records(groups, bible_lookup)
    assign_global_splits(records)

    exclusions = load_translation_test_exclusions(args.translation_test_exclusions)
    translation_test_records = apply_test_selection(records, exclusions)
    validation = validate_records(records)

    records.sort(
        key=lambda record: (
            SPLIT_PRIORITY[record["split"]],
            record["source_manuscript"],
            record["chapter"],
            record["verse"],
        )
    )

    write_outputs(records, unmatched, multi_reference_tokens, args.output_dir)
    selection_rows = build_test_selection_rows(records)
    write_csv(args.output_dir / OUTPUT_FILES["selection"], selection_rows)

    summary = build_summary(
        records,
        sentences,
        stats,
        unmatched,
        multi_reference_tokens,
        validation,
        translation_test_records,
    )
    (args.output_dir / OUTPUT_FILES["summary"]).write_text(summary, encoding="utf-8")

    LOGGER.info("Wrote %d parallel records to %s.", len(records), args.output_dir)
    LOGGER.info("Final translation test set: %d records.", len(translation_test_records))
    if validation["leakage"] or validation["empty_records"] or validation["duplicate_record_keys"]:
        LOGGER.warning("One or more validation checks failed; inspect the summary.")
    else:
        LOGGER.info("All corpus validation checks passed.")


if __name__ == "__main__":
    main()
