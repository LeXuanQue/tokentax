"""Count tokens per language and compare against a pivot language (English by default)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from tokentax.corpus import ParallelCorpus
from tokentax.normalize import normalize_text
from tokentax.tokenizers import TokenCounter

DEFAULT_PIVOT = "eng_Latn"


@dataclass(frozen=True)
class Measurement:
    tokenizer: str
    lang: str
    tokens: int
    chars: int
    utf8_bytes: int
    parity: float
    """Tokens for this language divided by tokens for the pivot on the same content.

    This is also the cost multiplier: parity 2.0 means paying twice as much as for English.
    """

    @property
    def bytes_per_token(self) -> float:
        return self.utf8_bytes / self.tokens if self.tokens else 0.0

    @property
    def chars_per_token(self) -> float:
        return self.chars / self.tokens if self.tokens else 0.0


@dataclass(frozen=True)
class _Count:
    tokens: int
    chars: int
    utf8_bytes: int


def _count(lines: Sequence[str], counter: TokenCounter, normalize: bool) -> _Count:
    prepared = [normalize_text(line) if normalize else line for line in lines]
    return _Count(
        tokens=sum(counter.count(line) for line in prepared),
        chars=sum(len(line) for line in prepared),
        utf8_bytes=sum(len(line.encode("utf-8")) for line in prepared),
    )


def _measure_one(
    corpus: ParallelCorpus, counter: TokenCounter, pivot: str, normalize: bool
) -> list[Measurement]:
    counts = {lang: _count(lines, counter, normalize) for lang, lines in corpus.texts.items()}
    pivot_tokens = counts[pivot].tokens
    if pivot_tokens == 0:
        raise ValueError(f"Pivot {pivot!r} has zero tokens with tokenizer {counter.name!r}")
    return [
        Measurement(
            tokenizer=counter.name,
            lang=lang,
            tokens=c.tokens,
            chars=c.chars,
            utf8_bytes=c.utf8_bytes,
            parity=c.tokens / pivot_tokens,
        )
        for lang, c in counts.items()
    ]


def measure(
    corpus: ParallelCorpus,
    counters: Sequence[TokenCounter],
    pivot: str = DEFAULT_PIVOT,
    *,
    normalize: bool = True,
) -> tuple[Measurement, ...]:
    """Measure every language in ``corpus`` with every tokenizer in ``counters``."""
    if not counters:
        raise ValueError("Pass at least one tokenizer")
    if pivot not in corpus.texts:
        raise ValueError(f"pivot language {pivot!r} not in corpus {list(corpus.languages)}")
    return tuple(m for c in counters for m in _measure_one(corpus, c, pivot, normalize))
