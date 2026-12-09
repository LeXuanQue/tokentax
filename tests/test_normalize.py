import unicodedata

import pytest

from tokentax.normalize import inspect_text, normalize_text

VI_NFC = "Tiếng Việt"
VI_NFD = unicodedata.normalize("NFD", VI_NFC)


def test_normalize_text_composes_nfd_to_nfc():
    result = normalize_text(VI_NFD)

    assert result == VI_NFC
    assert unicodedata.is_normalized("NFC", result)


def test_normalize_text_strips_zero_width_space_bom_and_soft_hyphen():
    assert normalize_text("a​b﻿c­d⁠e") == "abcde"


def test_normalize_text_keeps_zwj_and_zwnj_because_they_carry_meaning():
    persian = "می‌خواهم"
    emoji = "\U0001f469‍\U0001f4bb"

    assert normalize_text(persian) == persian
    assert normalize_text(emoji) == emoji


def test_normalize_text_can_skip_invisible_stripping():
    assert normalize_text("a​b", strip_invisible=False) == "a​b"


def test_normalize_text_supports_nfkc():
    assert normalize_text("ＡＢ", form="NFKC") == "AB"


def test_normalize_text_rejects_unknown_form():
    with pytest.raises(ValueError, match="form"):
        normalize_text("x", form="NFX")


def test_inspect_text_reports_nfd_and_invisible_chars():
    report = inspect_text(VI_NFD + "​")

    assert report.is_normalized is False
    assert report.invisible_chars == 1
    assert report.chars_before == len(VI_NFD) + 1
    assert report.chars_after == len(VI_NFC)
    assert report.has_issues is True


def test_inspect_text_clean_input_has_no_issues():
    report = inspect_text("hello")

    assert report.is_normalized is True
    assert report.invisible_chars == 0
    assert report.has_issues is False
