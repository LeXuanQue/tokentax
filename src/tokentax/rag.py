"""Vietnamese-aware RAG context pruning under a strict token budget."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from tokentax.optimize import dedupe_chunks, optimize_text
from tokentax.tokenizers import TokenCounter, Utf8ByteCounter

_ABBREVIATIONS = frozenset(
    {
        "bs",
        "chương",
        "dr",
        "điều",
        "gs",
        "khoản",
        "ks",
        "mr",
        "mrs",
        "mục",
        "pgs",
        "stt",
        "ths",
        "tp",
        "ts",
        "v",
        "vd",
    }
)
_STRUCTURAL_PREFIXES = frozenset({"chương", "điều", "khoản", "mục", "phần"})
_WORD_RE = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?…])\s+")

_STOPWORDS = frozenset(
    {
        "bằng",
        "các",
        "cho",
        "có",
        "của",
        "dưới",
        "để",
        "đó",
        "được",
        "hoặc",
        "khi",
        "không",
        "là",
        "một",
        "này",
        "nên",
        "nếu",
        "như",
        "nhưng",
        "những",
        "tại",
        "theo",
        "thì",
        "trên",
        "trong",
        "từ",
        "và",
        "về",
        "vì",
        "với",
        "a",
        "an",
        "and",
        "are",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


@dataclass(frozen=True)
class RagPackReport:
    text: str
    tokens_before: int
    tokens_after: int
    chunks_in: int
    chunks_after_dedupe: int
    sentences_total: int
    sentences_kept: int

    @property
    def tokens_saved(self) -> int:
        return self.tokens_before - self.tokens_after

    @property
    def savings_pct(self) -> float:
        return (self.tokens_saved / self.tokens_before * 100) if self.tokens_before else 0.0


def _is_non_breaking_dot(segment_before: str) -> bool:
    words = _WORD_RE.findall(segment_before.lower())
    if not words:
        return True
    last = words[-1]
    if last in _ABBREVIATIONS:
        return True
    is_short_marker = len(last) == 1 or last.isdigit()
    if is_short_marker:
        if len(words) == 1:
            return True
        if words[-2] in _STRUCTURAL_PREFIXES:
            return True
    return False


def split_vietnamese_sentences(text: str) -> tuple[str, ...]:
    """Split ``text`` into sentences while preserving Vietnamese abbreviations and numbering."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        start = 0
        for match in _SENTENCE_BOUNDARY_RE.finditer(line):
            punct = match.group(1)
            dot_end = match.start(1)
            if punct == "." and _is_non_breaking_dot(line[start:dot_end]):
                continue
            part = line[start : dot_end + 1].strip()
            if part:
                sentences.append(part)
            start = match.end()
        tail = line[start:].strip()
        if tail:
            sentences.append(tail)
    return tuple(sentences)


def _tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).lower()
    return [tok for tok in _WORD_RE.findall(normalized) if tok not in _STOPWORDS]


def _bigrams(tokens: Sequence[str]) -> list[str]:
    return [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]


def _bm25_scores(query: str, sentences: Sequence[str]) -> list[float]:
    n_docs = len(sentences)
    if n_docs == 0:
        return []

    q_uni = _tokenize(query)
    if not q_uni:
        return [0.0] * n_docs
    q_bi = set(_bigrams(q_uni))
    q_uni_set = set(q_uni)

    doc_uni = [_tokenize(s) for s in sentences]
    doc_bi = [set(_bigrams(toks)) for toks in doc_uni]
    avgdl = sum(len(toks) for toks in doc_uni) / n_docs or 1.0

    df_uni: Counter[str] = Counter()
    df_bi: Counter[str] = Counter()
    for toks, bis in zip(doc_uni, doc_bi, strict=True):
        df_uni.update(set(toks))
        df_bi.update(bis)

    k1 = 1.5
    b = 0.75
    scores: list[float] = []
    for toks, bis in zip(doc_uni, doc_bi, strict=True):
        if not toks:
            scores.append(0.0)
            continue
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in q_uni_set:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = df_uni[term]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avgdl))
        for bg in q_bi:
            if bg in bis:
                df = df_bi[bg]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                score += 2.0 * idf
        scores.append(score)
    return scores


def _render_selected(indexed_sentences: Sequence[tuple[int, int, str]], selected: set[int]) -> str:
    by_chunk: dict[int, list[str]] = {}
    for idx in sorted(selected):
        chunk_idx, _, sentence = indexed_sentences[idx]
        by_chunk.setdefault(chunk_idx, []).append(sentence)
    return "\n\n".join(" ".join(sents) for sents in by_chunk.values())


def pack_rag_context(
    query: str,
    chunks: Sequence[str],
    *,
    max_tokens: int,
    counter: TokenCounter | None = None,
    min_overlap: int = 20,
    normalize_caps: bool = False,
    compact_json: bool = False,
    neighbor_window: int = 0,
) -> RagPackReport:
    """Clean, deduplicate, and prune RAG ``chunks`` for ``query`` within ``max_tokens``."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if neighbor_window < 0:
        raise ValueError(f"neighbor_window must be >= 0, got {neighbor_window}")

    active_counter = counter or Utf8ByteCounter()
    non_empty_in = [c for c in chunks if c.strip()]
    raw_joined = "\n\n".join(non_empty_in)
    tokens_before = active_counter.count(raw_joined)

    cleaned_chunks = [
        optimize_text(
            c,
            normalize_caps=normalize_caps,
            compact_json=compact_json,
        )
        for c in non_empty_in
    ]
    deduped = dedupe_chunks(cleaned_chunks, min_overlap=min_overlap)

    indexed: list[tuple[int, int, str]] = []
    for chunk_idx, chunk_text in enumerate(deduped):
        for sent_idx, sent in enumerate(split_vietnamese_sentences(chunk_text)):
            indexed.append((chunk_idx, sent_idx, sent))

    if not indexed:
        return RagPackReport("", tokens_before, 0, len(chunks), len(deduped), 0, 0)

    scores = _bm25_scores(query, [sent for _, _, sent in indexed])
    has_matches = any(score > 0 for score in scores)
    order = (
        sorted(
            (i for i, score in enumerate(scores) if score > 0),
            key=lambda i: (-scores[i], indexed[i][0], indexed[i][1]),
        )
        if has_matches
        else list(range(len(indexed)))
    )

    selected: set[int] = set()
    for idx in order:
        chunk_idx = indexed[idx][0]
        with_neighbors = {idx}
        if neighbor_window > 0:
            for offset in range(1, neighbor_window + 1):
                for neighbor in (idx - offset, idx + offset):
                    if 0 <= neighbor < len(indexed) and indexed[neighbor][0] == chunk_idx:
                        with_neighbors.add(neighbor)

        candidate_text = _render_selected(indexed, selected | with_neighbors)
        if active_counter.count(candidate_text) <= max_tokens:
            selected |= with_neighbors
            continue

        if neighbor_window > 0:
            solo_text = _render_selected(indexed, selected | {idx})
            if active_counter.count(solo_text) <= max_tokens:
                selected.add(idx)

    final_text = _render_selected(indexed, selected)
    return RagPackReport(
        text=final_text,
        tokens_before=tokens_before,
        tokens_after=active_counter.count(final_text),
        chunks_in=len(chunks),
        chunks_after_dedupe=len(deduped),
        sentences_total=len(indexed),
        sentences_kept=len(selected),
    )
