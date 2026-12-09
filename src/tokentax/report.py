"""Render measurements as a Markdown parity table or as CSV."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from statistics import mean

from tokentax.measure import Measurement

CSV_FIELDS = ("tokenizer", "lang", "tokens", "chars", "utf8_bytes", "parity")


def _unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


def to_markdown(measurements: Sequence[Measurement]) -> str:
    """Languages as rows, tokenizers as columns, parity (cost multiplier vs pivot) in cells.

    Rows are sorted by mean parity, most expensive language first.
    """
    tokenizers = _unique([m.tokenizer for m in measurements])
    cells = {(m.lang, m.tokenizer): m.parity for m in measurements}
    by_lang: dict[str, list[float]] = {}
    for m in measurements:
        by_lang.setdefault(m.lang, []).append(m.parity)
    langs = sorted(by_lang, key=lambda lang: (-mean(by_lang[lang]), lang))

    def cell(lang: str, tok: str) -> str:
        value = cells.get((lang, tok))
        return "-" if value is None else f"{value:.2f}x"

    lines = [
        "| Language | " + " | ".join(tokenizers) + " |",
        "|---|" + "---:|" * len(tokenizers),
    ]
    lines += [
        "| " + " | ".join([lang, *(cell(lang, t) for t in tokenizers)]) + " |" for lang in langs
    ]
    return "\n".join(lines) + "\n"


def to_csv(measurements: Sequence[Measurement]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    for m in measurements:
        writer.writerow([m.tokenizer, m.lang, m.tokens, m.chars, m.utf8_bytes, f"{m.parity:.4f}"])
    return buffer.getvalue()
