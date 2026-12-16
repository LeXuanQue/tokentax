"""Analyze prompt-strategy outputs for reasoning language, tokens, and accuracy."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import mean

from tokentax.evaluate import CallRecord
from tokentax.prompts import ALL_STRATEGIES

_ANSWER_MARKER = re.compile(
    r"\*{0,2}ANSWER\s*[:：]\s*[\(\[*\s]*[A-D]\b[\)\]*]*\.?",
    re.IGNORECASE,
)
_BARE_LETTER = re.compile(r"\s*[\(\[*]*[A-D][\)\]*]*\.?\s*", re.IGNORECASE)

# Unambiguous English function and reasoning words, excluding short cross-language
# collisions (e.g. "do", "on", "or", "as", "an", "a", "i", "option", "question").
_ENGLISH_MARKERS = frozenset(
    {
        "about",
        "above",
        "according",
        "after",
        "all",
        "although",
        "and",
        "another",
        "answer",
        "answers",
        "any",
        "are",
        "aren",
        "based",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "choice",
        "choices",
        "clearly",
        "confirms",
        "contradicts",
        "correct",
        "could",
        "couldn",
        "describes",
        "did",
        "didn",
        "directly",
        "does",
        "doesn",
        "during",
        "each",
        "eliminate",
        "eliminates",
        "explains",
        "false",
        "first",
        "for",
        "from",
        "had",
        "has",
        "have",
        "hence",
        "here",
        "how",
        "however",
        "if",
        "implies",
        "in",
        "incorrect",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "letter",
        "match",
        "matches",
        "mean",
        "means",
        "mention",
        "mentions",
        "might",
        "more",
        "most",
        "must",
        "not",
        "of",
        "only",
        "other",
        "our",
        "over",
        "passage",
        "reason",
        "reasoning",
        "refers",
        "right",
        "same",
        "say",
        "says",
        "should",
        "shouldn",
        "shows",
        "since",
        "some",
        "state",
        "states",
        "step",
        "such",
        "supports",
        "text",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "third",
        "this",
        "those",
        "though",
        "through",
        "thus",
        "to",
        "true",
        "under",
        "was",
        "wasn",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "whereas",
        "whether",
        "which",
        "while",
        "who",
        "will",
        "with",
        "would",
        "wouldn",
        "wrong",
        "you",
        "your",
    }
)

_NON_ENGLISH_LATIN_MARKERS = frozenset(
    {
        # Vietnamese (NFC + unaccented fallbacks)
        "bài",
        "bước",
        "các",
        "câu",
        "cho",
        "chọn",
        "chon",
        "có",
        "của",
        "cua",
        "đáp",
        "dap",
        "để",
        "đó",
        "đoạn",
        "doan",
        "đọc",
        "đúng",
        "dung",
        "được",
        "duoc",
        "hỏi",
        "hơn",
        "hoặc",
        "kết",
        "khi",
        "không",
        "khong",
        "là",
        "lựa",
        "luận",
        "một",
        "này",
        "nên",
        "người",
        "nhất",
        "nhưng",
        "những",
        "phương",
        "phuong",
        "rằng",
        "sai",
        "suy",
        "thể",
        "theo",
        "thúc",
        "trong",
        "từ",
        "và",
        "văn",
        "van",
        "vậy",
        "vay",
        "về",
        "vì",
        "vi",
        "với",
        "voi",
        "án",
        # French
        "avec",
        "dans",
        "des",
        "donc",
        "est",
        "la",
        "le",
        "les",
        "mais",
        "par",
        "pas",
        "pour",
        "que",
        "qui",
        "réponse",
        "selon",
        "sont",
        "sur",
        "texte",
        "une",
        # Indonesian
        "adalah",
        "bacaan",
        "benar",
        "dalam",
        "dan",
        "dari",
        "dengan",
        "ini",
        "itu",
        "jawaban",
        "karena",
        "maka",
        "pada",
        "pilihan",
        "sehingga",
        "tidak",
        "untuk",
        "yang",
    }
)


def extract_reasoning(text: str) -> str:
    """Return the model output with ``ANSWER: <letter>`` markers and bare letters stripped."""
    stripped = _ANSWER_MARKER.sub("", text).strip()
    if not stripped or _BARE_LETTER.fullmatch(stripped):
        return ""
    return stripped


def _is_latin_letter(ch: str) -> bool:
    if ch.isascii():
        return ch.isalpha()
    return unicodedata.category(ch).startswith("L") and "LATIN" in unicodedata.name(ch, "")


def _latin_words(text: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    for ch in text:
        if _is_latin_letter(ch):
            current.append(ch.lower())
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return words


def is_english_reasoning(text: str) -> bool:
    """Heuristically detect whether the reasoning portion of ``text`` is written in English."""
    reasoning = extract_reasoning(text)
    if not reasoning:
        return False

    normalized = unicodedata.normalize("NFC", reasoning)
    ascii_letters = 0
    latin_diacritics = 0
    non_latin_letters = 0
    for ch in normalized:
        if ch.isascii():
            if ch.isalpha():
                ascii_letters += 1
        elif unicodedata.category(ch).startswith("L"):
            if "LATIN" in unicodedata.name(ch, ""):
                latin_diacritics += 1
            else:
                non_latin_letters += 1

    latin_letters = ascii_letters + latin_diacritics
    total_letters = latin_letters + non_latin_letters
    if total_letters == 0 or latin_letters / total_letters < 0.5:
        return False

    words = _latin_words(normalized)
    if not words:
        return False

    english_hits = sum(word in _ENGLISH_MARKERS for word in words)
    non_english_hits = sum(word in _NON_ENGLISH_LATIN_MARKERS for word in words)
    hit_rate = english_hits / len(words)
    diacritic_ratio = latin_diacritics / latin_letters
    min_rate = 0.25 if diacritic_ratio > 0.12 else 0.15
    return english_hits >= 2 and english_hits > non_english_hits and hit_rate >= min_rate


@dataclass(frozen=True)
class StrategyAnalysis:
    lang: str
    strategy: str
    n: int
    accuracy: float
    mean_input: float
    mean_output: float
    parse_failures: int
    english_reasoning_count: int

    @property
    def mean_total(self) -> float:
        return self.mean_input + self.mean_output

    @property
    def english_reasoning_rate(self) -> float:
        return self.english_reasoning_count / self.n if self.n else 0.0

    @property
    def parse_failure_rate(self) -> float:
        return self.parse_failures / self.n if self.n else 0.0


def analyze(records: Iterable[CallRecord]) -> tuple[StrategyAnalysis, ...]:
    """Group ``records`` by (language, strategy) and compute accuracy, tokens, and English rate."""
    groups: dict[tuple[str, str], list[CallRecord]] = {}
    for record in records:
        groups.setdefault((record.lang, record.strategy), []).append(record)
    order = {s: i for i, s in enumerate(ALL_STRATEGIES)}
    return tuple(
        StrategyAnalysis(
            lang=lang,
            strategy=strategy,
            n=len(rs),
            accuracy=mean(r.correct for r in rs),
            mean_input=mean(r.input_tokens for r in rs),
            mean_output=mean(r.output_tokens for r in rs),
            parse_failures=sum(r.predicted is None for r in rs),
            english_reasoning_count=sum(is_english_reasoning(r.output_text) for r in rs),
        )
        for (lang, strategy), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], 99))
        )
    )


def analysis_markdown(rows: Sequence[StrategyAnalysis]) -> str:
    """Render ``rows`` as a Markdown table including parse failures and English reasoning rate."""
    head = [
        "Language",
        "Strategy",
        "n",
        "Accuracy",
        "Input",
        "Output",
        "Parse fail",
        "English reasoning",
    ]
    lines = ["| " + " | ".join(head) + " |", "|---|---|" + "---:|" * (len(head) - 2)]
    for row in rows:
        cells = [
            row.lang,
            row.strategy,
            str(row.n),
            f"{row.accuracy:.1%}",
            f"{row.mean_input:.0f}",
            f"{row.mean_output:.0f}",
            str(row.parse_failures),
            f"{row.english_reasoning_rate:.1%}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ReasoningComparison:
    lang: str
    native_output: float
    english_output: float
    native_english_rate: float
    english_english_rate: float

    @property
    def native_vs_english_pct(self) -> float | None:
        if self.english_output <= 0:
            return None
        return (self.native_output / self.english_output - 1) * 100


def compare_reasoning_length(rows: Sequence[StrategyAnalysis]) -> tuple[ReasoningComparison, ...]:
    """Compare mean output tokens between ``native`` and ``english_reasoning`` per language."""
    by_key = {(row.lang, row.strategy): row for row in rows}
    langs = sorted({row.lang for row in rows})
    comparisons: list[ReasoningComparison] = []
    for lang in langs:
        native = by_key.get((lang, "native"))
        english = by_key.get((lang, "english_reasoning"))
        if native is None or english is None:
            continue
        comparisons.append(
            ReasoningComparison(
                lang=lang,
                native_output=native.mean_output,
                english_output=english.mean_output,
                native_english_rate=native.english_reasoning_rate,
                english_english_rate=english.english_reasoning_rate,
            )
        )
    return tuple(comparisons)


def comparison_markdown(comparisons: Sequence[ReasoningComparison]) -> str:
    """Render native-vs-English output length comparisons as a Markdown table."""
    head = [
        "Language",
        "Native output",
        "English output",
        "Native vs English",
        "Native % EN",
        "English % EN",
    ]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for comp in comparisons:
        pct = comp.native_vs_english_pct
        delta = "-" if pct is None else f"{pct:+.0f}%"
        cells = [
            comp.lang,
            f"{comp.native_output:.0f}",
            f"{comp.english_output:.0f}",
            delta,
            f"{comp.native_english_rate:.1%}",
            f"{comp.english_english_rate:.1%}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class DatasetAudit:
    total: int
    unique_keys: int
    duplicates: int
    counts_by_lang: tuple[tuple[str, int], ...]
    counts_by_strategy: tuple[tuple[str, int], ...]

    @property
    def is_balanced(self) -> bool:
        return (
            self.total > 0
            and self.duplicates == 0
            and len({n for _, n in self.counts_by_lang}) == 1
            and len({n for _, n in self.counts_by_strategy}) == 1
        )


def audit_records(records: Iterable[CallRecord]) -> DatasetAudit:
    """Count total records, duplicate keys, and per-language / per-strategy coverage."""
    total = 0
    seen_keys: set[str] = set()
    by_lang: dict[str, int] = {}
    by_strategy: dict[str, int] = {}
    for record in records:
        total += 1
        seen_keys.add(record.key)
        by_lang[record.lang] = by_lang.get(record.lang, 0) + 1
        by_strategy[record.strategy] = by_strategy.get(record.strategy, 0) + 1
    order = {s: i for i, s in enumerate(ALL_STRATEGIES)}
    return DatasetAudit(
        total=total,
        unique_keys=len(seen_keys),
        duplicates=total - len(seen_keys),
        counts_by_lang=tuple(sorted(by_lang.items())),
        counts_by_strategy=tuple(
            sorted(by_strategy.items(), key=lambda kv: (order.get(kv[0], 99), kv[0]))
        ),
    )


@dataclass(frozen=True)
class CompliantComparison:
    lang: str
    native_n: int
    native_compliant_n: int
    native_compliant_output: float | None
    english_n: int
    english_compliant_n: int
    english_compliant_output: float | None

    @property
    def compliant_vs_english_pct(self) -> float | None:
        if (
            self.native_compliant_output is None
            or self.english_compliant_output is None
            or self.english_compliant_output <= 0
        ):
            return None
        return (self.native_compliant_output / self.english_compliant_output - 1) * 100


def compare_compliant_reasoning(
    records: Iterable[CallRecord],
) -> tuple[CompliantComparison, ...]:
    """Compare output tokens on language-compliant ``native`` vs ``english_reasoning`` calls."""
    groups: dict[tuple[str, str], list[CallRecord]] = {}
    langs: set[str] = set()
    for record in records:
        groups.setdefault((record.lang, record.strategy), []).append(record)
        langs.add(record.lang)

    comparisons: list[CompliantComparison] = []
    for lang in sorted(langs):
        native_rs = groups.get((lang, "native"))
        english_rs = groups.get((lang, "english_reasoning"))
        if not native_rs or not english_rs:
            continue
        native_compliant = [
            r.output_tokens
            for r in native_rs
            if extract_reasoning(r.output_text) and not is_english_reasoning(r.output_text)
        ]
        english_compliant = [
            r.output_tokens for r in english_rs if is_english_reasoning(r.output_text)
        ]
        comparisons.append(
            CompliantComparison(
                lang=lang,
                native_n=len(native_rs),
                native_compliant_n=len(native_compliant),
                native_compliant_output=mean(native_compliant) if native_compliant else None,
                english_n=len(english_rs),
                english_compliant_n=len(english_compliant),
                english_compliant_output=mean(english_compliant) if english_compliant else None,
            )
        )
    return tuple(comparisons)


def compliant_comparison_markdown(comparisons: Sequence[CompliantComparison]) -> str:
    """Render compliant-only native-vs-English output length comparisons as Markdown."""
    head = [
        "Language",
        "Native compliant",
        "Native output",
        "English compliant",
        "English output",
        "Compliant Δ",
    ]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for comp in comparisons:
        pct = comp.compliant_vs_english_pct
        cells = [
            comp.lang,
            f"{comp.native_compliant_n}/{comp.native_n}",
            "-" if comp.native_compliant_output is None else f"{comp.native_compliant_output:.0f}",
            f"{comp.english_compliant_n}/{comp.english_n}",
            "-"
            if comp.english_compliant_output is None
            else f"{comp.english_compliant_output:.0f}",
            "-" if pct is None else f"{pct:+.0f}%",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
