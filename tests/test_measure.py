import unicodedata

import pytest

from tokentax.corpus import ParallelCorpus
from tokentax.measure import measure


class WhitespaceCounter:
    name = "ws"

    def count(self, text: str) -> int:
        return len(text.split())


class CharCounter:
    name = "chars"

    def count(self, text: str) -> int:
        return len(text)


class ZeroCounter:
    name = "zero"

    def count(self, text: str) -> int:
        return 0


CORPUS = ParallelCorpus.from_mapping(
    {"eng_Latn": ["one two", "three"], "vie_Latn": ["một hai ba", "bốn năm"]}
)


def test_measure_computes_parity_against_pivot():
    results = measure(CORPUS, [WhitespaceCounter()], pivot="eng_Latn")
    by_lang = {m.lang: m for m in results}

    assert by_lang["eng_Latn"].tokens == 3
    assert by_lang["eng_Latn"].parity == 1.0
    assert by_lang["vie_Latn"].tokens == 5
    assert by_lang["vie_Latn"].parity == pytest.approx(5 / 3)


def test_measure_reports_chars_bytes_and_ratios():
    vie = next(m for m in measure(CORPUS, [WhitespaceCounter()]) if m.lang == "vie_Latn")
    expected_chars = len("một hai ba") + len("bốn năm")
    expected_bytes = len("một hai ba".encode()) + len("bốn năm".encode())

    assert vie.chars == expected_chars
    assert vie.utf8_bytes == expected_bytes
    assert vie.bytes_per_token == pytest.approx(expected_bytes / 5)
    assert vie.chars_per_token == pytest.approx(expected_chars / 5)


def test_measure_normalizes_text_by_default():
    nfd = ParallelCorpus.from_mapping(
        {"eng_Latn": ["x"], "vie_Latn": [unicodedata.normalize("NFD", "Việt")]}
    )

    normalized = {m.lang: m for m in measure(nfd, [CharCounter()])}
    raw = {m.lang: m for m in measure(nfd, [CharCounter()], normalize=False)}

    assert normalized["vie_Latn"].tokens == 4
    assert raw["vie_Latn"].tokens > 4


def test_measure_returns_one_row_per_tokenizer_and_language():
    results = measure(CORPUS, [WhitespaceCounter(), CharCounter()])

    assert len(results) == 4
    assert {m.tokenizer for m in results} == {"ws", "chars"}


def test_measure_rejects_missing_pivot():
    with pytest.raises(ValueError, match="pivot"):
        measure(CORPUS, [WhitespaceCounter()], pivot="fra_Latn")


def test_measure_rejects_pivot_with_zero_tokens():
    with pytest.raises(ValueError, match="zero tokens"):
        measure(CORPUS, [ZeroCounter()])


def test_measure_rejects_empty_tokenizer_list():
    with pytest.raises(ValueError, match="tokenizer"):
        measure(CORPUS, [])
