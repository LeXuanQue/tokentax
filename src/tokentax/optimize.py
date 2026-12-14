"""Lossless input optimization and concise Vietnamese output prompts."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tokentax.normalize import inspect_text, normalize_text
from tokentax.tokenizers import TokenCounter, Utf8ByteCounter

OutputStyle = Literal["concise", "bullets", "json", "direct"]

_PUNCTUATION_MAP = (
    ("\u00a0", " "),
    ("\u2002", " "),
    ("\u2003", " "),
    ("\u2007", " "),
    ("\u2009", " "),
    ("\u202f", " "),
    ("\u3000", " "),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u2013", "-"),
    ("\u2014", "-"),
    ("\u2026", "..."),
)

_HEADING_RE = re.compile(r"^(\s*#+\s+)(.+)$")
_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_INTERNAL_SPACES_RE = re.compile(r"[ \t]{2,}|\t+")

_VIETNAMESE_STYLES: dict[str, str] = {
    "concise": (
        "Trả lời ngắn gọn, đi thẳng vào trọng tâm bằng tiếng Việt. "
        "Không mở bài, không kết bài, không lặp lại câu hỏi."
    ),
    "bullets": (
        "Trả lời bằng tiếng Việt dưới dạng gạch đầu dòng ngắn gọn. "
        "Mỗi ý một dòng, không viết đoạn mở đầu hay tổng kết."
    ),
    "json": (
        "Chỉ trả về JSON hợp lệ không xuống dòng thừa, "
        "dùng giá trị tiếng Việt ngắn gọn, không kèm giải thích ngoài JSON."
    ),
    "direct": (
        "Chỉ trả lời kết quả cuối cùng bằng tiếng Việt, ngắn gọn nhất có thể, không giải thích."
    ),
}


@dataclass(frozen=True)
class OptimizeReport:
    text: str
    tokens_before: int
    tokens_after: int
    chars_before: int
    chars_after: int
    nfd_fixed: bool
    invisibles_removed: int
    punctuation_normalized: int
    whitespace_collapsed: int
    all_caps_lines: int
    caps_normalized: int
    json_compacted: int

    @property
    def tokens_saved(self) -> int:
        return self.tokens_before - self.tokens_after

    @property
    def savings_pct(self) -> float:
        return (self.tokens_saved / self.tokens_before * 100) if self.tokens_before else 0.0


def compact_json_array(raw: str) -> str | None:
    """Convert a flat JSON array of objects into compact TSV when strictly shorter."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or len(data) < 2 or not all(isinstance(r, dict) for r in data):
        return None

    keys = list(dict.fromkeys(key for row in data for key in row))
    if not keys or any(not isinstance(k, str) or "\n" in k or "\r" in k or "\t" in k for k in keys):
        return None

    rows: list[str] = ["\t".join(keys)]
    for item in data:
        cells: list[str] = []
        for key in keys:
            val = item.get(key)
            if val is not None and not isinstance(val, str | int | float | bool):
                return None
            if isinstance(val, str) and ("\n" in val or "\r" in val or "\t" in val):
                return None
            cells.append("" if val is None else str(val))
        rows.append("\t".join(cells))

    tsv = "\n".join(rows)
    return tsv if len(tsv) < len(raw.strip()) else None


def _normalize_punctuation(line: str) -> tuple[str, int]:
    count = 0
    for old, new in _PUNCTUATION_MAP:
        hits = line.count(old)
        if hits:
            count += hits
            line = line.replace(old, new)
    return line, count


def _collapse_line_whitespace(line: str) -> tuple[str, int]:
    count = 0
    stripped_line = line.rstrip(" \t\r")
    if len(stripped_line) != len(line):
        count += 1
    if not stripped_line:
        return "", count

    leading_len = len(stripped_line) - len(stripped_line.lstrip(" \t"))
    prefix = stripped_line[:leading_len]
    body = stripped_line[leading_len:]
    collapsed_body, subs = _INTERNAL_SPACES_RE.subn(" ", body)
    return prefix + collapsed_body, count + subs


def _sentence_case(text: str) -> str:
    chars = list(text.lower())
    for idx, ch in enumerate(chars):
        if ch.isalpha():
            chars[idx] = ch.upper()
            break
    return "".join(chars)


def _process_caps(line: str, *, normalize_caps: bool) -> tuple[str, bool, bool]:
    match = _HEADING_RE.match(line)
    prefix, body = (match.group(1), match.group(2)) if match else ("", line)
    alpha_chars = [ch for ch in body if ch.isalpha()]
    words = _ALPHA_WORD_RE.findall(body)
    is_vi_all_caps = (
        len(words) >= 3
        and bool(alpha_chars)
        and all(ch.isupper() for ch in alpha_chars)
        and any(not ch.isascii() for ch in alpha_chars)
    )
    if not is_vi_all_caps:
        return line, False, False
    if normalize_caps:
        return prefix + _sentence_case(body), True, True
    return line, True, False


def _run_optimize(
    text: str,
    *,
    normalize_punctuation: bool,
    collapse_whitespace: bool,
    normalize_caps: bool,
    compact_json: bool,
) -> tuple[str, bool, int, int, int, int, int, int]:
    if not text:
        return "", False, 0, 0, 0, 0, 0, 0

    had_trailing_nl = text.endswith("\n")
    stripped = text.strip()
    if compact_json and stripped.startswith("[") and stripped.endswith("]"):
        tsv = compact_json_array(stripped)
        if tsv is not None:
            rep = inspect_text(tsv, "NFC")
            cleaned = normalize_text(tsv, "NFC", strip_invisible=True)
            if had_trailing_nl:
                cleaned += "\n"
            return cleaned, not rep.is_normalized, rep.invisible_chars, 0, 0, 0, 0, 1

    raw_lines = text.split("\n")
    if had_trailing_nl:
        raw_lines = raw_lines[:-1]

    out_lines: list[str] = []
    nfd_fixed = False
    invisibles_removed = 0
    punctuation_normalized = 0
    whitespace_collapsed = 0
    all_caps_lines = 0
    caps_normalized = 0
    json_compacted = 0

    in_fence = False
    fence_lang = ""
    fence_open = ""
    fence_body: list[str] = []
    consecutive_blanks = 0

    def _emit_plain(raw_line: str) -> None:
        nonlocal nfd_fixed, invisibles_removed, punctuation_normalized
        nonlocal whitespace_collapsed, all_caps_lines, caps_normalized, consecutive_blanks

        rep = inspect_text(raw_line, "NFC")
        if not rep.is_normalized:
            nfd_fixed = True
        invisibles_removed += rep.invisible_chars
        line = normalize_text(raw_line, "NFC", strip_invisible=True)

        if normalize_punctuation:
            line, p_hits = _normalize_punctuation(line)
            punctuation_normalized += p_hits

        if collapse_whitespace:
            line, w_hits = _collapse_line_whitespace(line)
            whitespace_collapsed += w_hits

        line, is_caps, norm_caps = _process_caps(line, normalize_caps=normalize_caps)
        if is_caps:
            all_caps_lines += 1
        if norm_caps:
            caps_normalized += 1

        if line == "":
            consecutive_blanks += 1
            if collapse_whitespace and consecutive_blanks > 1:
                whitespace_collapsed += 1
                return
        else:
            consecutive_blanks = 0
        out_lines.append(line)

    for raw_line in raw_lines:
        stripped_line = raw_line.strip()
        if not in_fence:
            if stripped_line.startswith("```"):
                in_fence = True
                fence_lang = stripped_line[3:].strip().lower()
                fence_open = raw_line
                fence_body = []
                consecutive_blanks = 0
            else:
                _emit_plain(raw_line)
        else:
            if stripped_line.startswith("```") and stripped_line == "```":
                in_fence = False
                if compact_json and fence_lang in ("", "json"):
                    tsv = compact_json_array("\n".join(fence_body))
                    if tsv is not None:
                        rep = inspect_text(tsv, "NFC")
                        if not rep.is_normalized:
                            nfd_fixed = True
                        invisibles_removed += rep.invisible_chars
                        out_lines.append(normalize_text(tsv, "NFC", strip_invisible=True))
                        json_compacted += 1
                        continue
                out_lines.append(fence_open)
                out_lines.extend(fence_body)
                out_lines.append(raw_line)
            else:
                fence_body.append(raw_line)

    if in_fence:
        out_lines.append(fence_open)
        out_lines.extend(fence_body)

    optimized = "\n".join(out_lines)
    if had_trailing_nl and optimized and not optimized.endswith("\n"):
        optimized += "\n"
    elif had_trailing_nl and not out_lines:
        optimized = "\n"

    return (
        optimized,
        nfd_fixed,
        invisibles_removed,
        punctuation_normalized,
        whitespace_collapsed,
        all_caps_lines,
        caps_normalized,
        json_compacted,
    )


def optimize_text(
    text: str,
    *,
    normalize_punctuation: bool = True,
    collapse_whitespace: bool = True,
    normalize_caps: bool = False,
    compact_json: bool = False,
) -> str:
    """Return a cleaned, lower-token copy of ``text`` while preserving fenced code blocks."""
    result, *_ = _run_optimize(
        text,
        normalize_punctuation=normalize_punctuation,
        collapse_whitespace=collapse_whitespace,
        normalize_caps=normalize_caps,
        compact_json=compact_json,
    )
    return result


def optimize_with_report(
    text: str,
    counter: TokenCounter | None = None,
    *,
    normalize_punctuation: bool = True,
    collapse_whitespace: bool = True,
    normalize_caps: bool = False,
    compact_json: bool = False,
) -> OptimizeReport:
    """Optimize ``text`` and return both the result and measured token savings."""
    active_counter = counter or Utf8ByteCounter()
    (
        optimized,
        nfd_fixed,
        invisibles_removed,
        punctuation_normalized,
        whitespace_collapsed,
        all_caps_lines,
        caps_normalized,
        json_compacted,
    ) = _run_optimize(
        text,
        normalize_punctuation=normalize_punctuation,
        collapse_whitespace=collapse_whitespace,
        normalize_caps=normalize_caps,
        compact_json=compact_json,
    )
    return OptimizeReport(
        text=optimized,
        tokens_before=active_counter.count(text),
        tokens_after=active_counter.count(optimized),
        chars_before=len(text),
        chars_after=len(optimized),
        nfd_fixed=nfd_fixed,
        invisibles_removed=invisibles_removed,
        punctuation_normalized=punctuation_normalized,
        whitespace_collapsed=whitespace_collapsed,
        all_caps_lines=all_caps_lines,
        caps_normalized=caps_normalized,
        json_compacted=json_compacted,
    )


def dedupe_chunks(chunks: Sequence[str], *, min_overlap: int = 20) -> tuple[str, ...]:
    """Drop empty/duplicate RAG chunks and trim consecutive overlapping prefixes."""
    seen: set[str] = set()
    kept: list[str] = []
    for raw_chunk in chunks:
        if not raw_chunk.strip() or raw_chunk in seen:
            continue
        seen.add(raw_chunk)
        chunk = raw_chunk
        if kept:
            prev = kept[-1]
            max_overlap = min(len(prev), len(chunk))
            for size in range(max_overlap, min_overlap - 1, -1):
                if prev.endswith(chunk[:size]):
                    chunk = chunk[size:].lstrip()
                    break
        if chunk:
            kept.append(chunk)
    return tuple(kept)


def concise_vietnamese_prompt(style: OutputStyle = "concise") -> str:
    """Return a concise Vietnamese output-control instruction for production prompts."""
    if style not in _VIETNAMESE_STYLES:
        raise ValueError(f"Unknown style {style!r}; choose from {sorted(_VIETNAMESE_STYLES)}")
    return _VIETNAMESE_STYLES[style]
