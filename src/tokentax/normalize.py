"""Unicode clean-up that removes avoidable tokens without changing meaning."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Literal, cast

NormalForm = Literal["NFC", "NFKC", "NFD", "NFKD"]

SUPPORTED_FORMS = frozenset({"NFC", "NFKC", "NFD", "NFKD"})

# Invisible characters that never carry meaning in running text but still cost tokens.
# ZWJ (U+200D) and ZWNJ (U+200C) are deliberately absent: they change rendering and
# meaning in Persian, Indic scripts and emoji sequences.
STRIPPABLE_INVISIBLES = frozenset(
    {
        "​",  # zero width space
        "﻿",  # BOM / zero width no-break space
        "­",  # soft hyphen
        "⁠",  # word joiner
        "᠎",  # Mongolian vowel separator (legacy whitespace)
    }
)


@dataclass(frozen=True)
class TextReport:
    form: str
    is_normalized: bool
    invisible_chars: int
    chars_before: int
    chars_after: int

    @property
    def has_issues(self) -> bool:
        return not self.is_normalized or self.invisible_chars > 0


def _check_form(form: str) -> NormalForm:
    if form not in SUPPORTED_FORMS:
        raise ValueError(
            f"Unsupported normalization form {form!r}; use one of {sorted(SUPPORTED_FORMS)}"
        )
    return cast(NormalForm, form)


def _strip_invisibles(text: str) -> str:
    return "".join(ch for ch in text if ch not in STRIPPABLE_INVISIBLES)


def normalize_text(text: str, form: str = "NFC", *, strip_invisible: bool = True) -> str:
    """Return a normalized copy of ``text``.

    NFC (the default) composes base letters and diacritics into single code points, which
    is what tokenizers saw most during training, so it usually yields the fewest tokens.
    """
    checked = _check_form(form)
    cleaned = _strip_invisibles(text) if strip_invisible else text
    return unicodedata.normalize(checked, cleaned)


def inspect_text(text: str, form: str = "NFC") -> TextReport:
    """Describe what :func:`normalize_text` would change, without changing anything."""
    checked = _check_form(form)
    invisible = sum(1 for ch in text if ch in STRIPPABLE_INVISIBLES)
    return TextReport(
        form=form,
        is_normalized=unicodedata.is_normalized(checked, text),
        invisible_chars=invisible,
        chars_before=len(text),
        chars_after=len(normalize_text(text, form)),
    )
