import pytest

from tokentax.answers import extract_answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Reasoning...\nANSWER: B", "B"),
        ("answer: c", "C"),
        ("ANSWER：D", "D"),
        ("ANSWER: (A)", "A"),
        ("ANSWER: **B**", "B"),
        ("Maybe ANSWER: A ... no wait.\nANSWER: C", "C"),
        ("  D  ", "D"),
    ],
)
def test_extract_answer_finds_letter(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("text", ["", "I don't know", "ANSWER: E", "The best option"])
def test_extract_answer_returns_none_when_absent(text):
    assert extract_answer(text) is None
