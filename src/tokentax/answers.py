"""Pull the chosen option letter out of a model response."""

from __future__ import annotations

import re

_ANSWER_LINE = re.compile(r"ANSWER\s*[:：]\s*[\(\[*\s]*([A-D])\b", re.IGNORECASE)
_BARE_LETTER = re.compile(r"\s*\(?([A-D])\)?\.?\s*", re.IGNORECASE)


def extract_answer(text: str) -> str | None:
    """Return the last ``ANSWER: X`` letter, or a bare letter reply, or None."""
    matches = _ANSWER_LINE.findall(text)
    if matches:
        return matches[-1].upper()
    bare = _BARE_LETTER.fullmatch(text)
    return bare.group(1).upper() if bare else None
