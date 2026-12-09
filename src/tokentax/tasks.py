"""Benchmark items. Currently Belebele: 4-way multiple choice over FLORES passages."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LETTERS = ("A", "B", "C", "D")
_BELEBELE_FIELDS = (
    "link",
    "question_number",
    "flores_passage",
    "question",
    "mc_answer1",
    "mc_answer2",
    "mc_answer3",
    "mc_answer4",
    "correct_answer_num",
)


@dataclass(frozen=True)
class MCQItem:
    item_id: str
    lang: str
    passage: str
    question: str
    options: tuple[str, ...]
    answer: str


def parse_belebele_record(record: Mapping[str, Any], lang: str) -> MCQItem:
    missing = [name for name in _BELEBELE_FIELDS if name not in record]
    if missing:
        raise ValueError(f"Belebele record is missing fields: {missing}")
    answer_num = int(record["correct_answer_num"])
    if not 1 <= answer_num <= len(LETTERS):
        raise ValueError(f"correct_answer_num out of range: {record['correct_answer_num']!r}")
    return MCQItem(
        item_id=f"{record['link']}#{record['question_number']}",
        lang=lang,
        passage=record["flores_passage"],
        question=record["question"],
        options=tuple(record[f"mc_answer{i}"] for i in range(1, len(LETTERS) + 1)),
        answer=LETTERS[answer_num - 1],
    )


def load_belebele(
    directory: str | Path, lang: str, limit: int | None = None
) -> tuple[MCQItem, ...]:
    """Load ``<directory>/<lang>.jsonl`` (the layout of the facebook/belebele ``data/`` folder).

    Items are sorted by ``item_id`` before ``limit`` is applied. Belebele files contain the
    same questions in a different order per language, so this keeps subsets comparable.
    """
    path = Path(directory) / f"{lang}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"No Belebele file for {lang}: {path}")
    items: list[MCQItem] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: invalid JSON on line {line_no}: {exc}") from exc
            items.append(parse_belebele_record(record, lang))
    ordered = sorted(items, key=lambda item: item.item_id)
    return tuple(ordered if limit is None else ordered[:limit])
