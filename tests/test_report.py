from tokentax.measure import Measurement
from tokentax.report import to_csv, to_markdown


def _m(tokenizer, lang, tokens, parity):
    return Measurement(
        tokenizer=tokenizer, lang=lang, tokens=tokens, chars=10, utf8_bytes=12, parity=parity
    )


ROWS = (
    _m("a", "eng_Latn", 10, 1.0),
    _m("a", "vie_Latn", 25, 2.5),
    _m("b", "eng_Latn", 10, 1.0),
    _m("b", "vie_Latn", 15, 1.5),
)


def test_to_markdown_has_one_column_per_tokenizer():
    table = to_markdown(ROWS)
    header = table.splitlines()[0]

    assert header == "| Language | a | b |"


def test_to_markdown_sorts_languages_by_mean_parity_descending():
    lines = to_markdown(ROWS).splitlines()

    assert lines[2] == "| vie_Latn | 2.50x | 1.50x |"
    assert lines[3] == "| eng_Latn | 1.00x | 1.00x |"


def test_to_markdown_marks_missing_cells():
    table = to_markdown(ROWS[:3])

    assert "| vie_Latn | 2.50x | - |" in table


def test_to_csv_has_header_and_all_rows():
    lines = to_csv(ROWS).strip().splitlines()

    assert lines[0] == "tokenizer,lang,tokens,chars,utf8_bytes,parity"
    assert lines[2] == "a,vie_Latn,25,10,12,2.5000"
    assert len(lines) == 5
