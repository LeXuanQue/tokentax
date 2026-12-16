"""Production chat middleware: lossless prompt optimization, output styling, and cache auditing."""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from tokentax.llm import ChatClient, ChatMessage, Completion, create_client
from tokentax.optimize import OutputStyle, concise_vietnamese_prompt, optimize_with_report
from tokentax.rag import pack_rag_context
from tokentax.tokenizers import TokenCounter, Utf8ByteCounter

_CACHE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "dynamic_kv",
        re.compile(
            r"\b(?:request_id|trace_id|session_id|timestamp|current_time)\s*[:=]\s*\S+",
            re.IGNORECASE,
        ),
        "Move per-request metadata out of the system prefix or put it at the end of the prompt.",
    ),
    (
        "iso_timestamp",
        re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\b"),
        "Move dynamic dates/timestamps after the static prompt prefix to keep KV cache hits.",
    ),
    (
        "uuid",
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
        "Move request/session UUIDs after the static instructions.",
    ),
    (
        "vi_date",
        re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"),
        "Move dynamic DD/MM/YYYY dates out of the cacheable prefix.",
    ),
    (
        "clock_time",
        re.compile(r"\b\d{2}:\d{2}:\d{2}\b"),
        "Move current time strings after the static system instructions.",
    ),
)


@dataclass(frozen=True)
class CacheIssue:
    kind: str
    match: str
    offset: int
    advice: str


@dataclass(frozen=True)
class CacheAudit:
    cache_friendly: bool
    issues: tuple[CacheIssue, ...]
    prefix_chars_checked: int


def audit_cache_prefix(text: str, *, prefix_chars: int = 400) -> CacheAudit:
    """Detect dynamic timestamps, UUIDs, or request IDs inside the leading static prefix."""
    if prefix_chars < 0:
        raise ValueError(f"prefix_chars must be >= 0, got {prefix_chars}")
    window = text[:prefix_chars]
    issues: list[CacheIssue] = []
    covered: list[tuple[int, int]] = []
    for kind, pattern, advice in _CACHE_PATTERNS:
        for match in pattern.finditer(window):
            start, end = match.span()
            if any(start >= s and end <= e for s, e in covered):
                continue
            covered.append((start, end))
            issues.append(CacheIssue(kind=kind, match=match.group(0), offset=start, advice=advice))
    issues.sort(key=lambda item: (item.offset, item.kind))
    return CacheAudit(
        cache_friendly=not issues,
        issues=tuple(issues),
        prefix_chars_checked=len(window),
    )


@dataclass(frozen=True)
class MessageOptimizeReport:
    tokens_before: int
    tokens_after: int
    nfd_fixed: bool
    output_style_applied: str | None
    cache_audit: CacheAudit

    @property
    def tokens_saved(self) -> int:
        return self.tokens_before - self.tokens_after

    @property
    def savings_pct(self) -> float:
        return (self.tokens_saved / self.tokens_before * 100) if self.tokens_before else 0.0


def optimize_messages(
    messages: Sequence[ChatMessage],
    *,
    output_style: OutputStyle | None = None,
    normalize_punctuation: bool = True,
    collapse_whitespace: bool = True,
    normalize_caps: bool = False,
    compact_json: bool = False,
    counter: TokenCounter | None = None,
) -> tuple[tuple[ChatMessage, ...], MessageOptimizeReport]:
    """Optimize message contents for lower tokens and optionally enforce Vietnamese brevity."""
    style_instruction = (
        concise_vietnamese_prompt(output_style) if output_style is not None else None
    )
    active_counter = counter or Utf8ByteCounter()
    tokens_before = sum(active_counter.count(m.content) for m in messages)

    nfd_fixed = False
    optimized: list[ChatMessage] = []
    for msg in messages:
        rep = optimize_with_report(
            msg.content,
            active_counter,
            normalize_punctuation=normalize_punctuation,
            collapse_whitespace=collapse_whitespace,
            normalize_caps=normalize_caps,
            compact_json=compact_json,
        )
        nfd_fixed = nfd_fixed or rep.nfd_fixed
        optimized.append(ChatMessage(msg.role, rep.text))

    applied_style: str | None = None
    if style_instruction is not None:
        applied_style = output_style
        sys_idx = next((i for i, m in enumerate(optimized) if m.role == "system"), None)
        if sys_idx is None:
            optimized.insert(0, ChatMessage("system", style_instruction))
        else:
            existing = optimized[sys_idx].content
            if style_instruction not in existing:
                joined = f"{existing}\n\n{style_instruction}" if existing else style_instruction
                optimized[sys_idx] = ChatMessage("system", joined)

    tokens_after = sum(active_counter.count(m.content) for m in optimized)
    prefix_source = next(
        (m.content for m in optimized if m.role == "system"),
        optimized[0].content if optimized else "",
    )
    audit = audit_cache_prefix(prefix_source)
    return tuple(optimized), MessageOptimizeReport(
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        nfd_fixed=nfd_fixed,
        output_style_applied=applied_style,
        cache_audit=audit,
    )


@dataclass(frozen=True)
class SessionStats:
    calls: int
    input_tokens_before: int
    input_tokens_after: int
    billed_input_tokens: int
    billed_output_tokens: int
    nfd_calls_fixed: int
    cache_warnings: int

    @property
    def input_tokens_saved(self) -> int:
        return self.input_tokens_before - self.input_tokens_after

    @property
    def input_savings_pct(self) -> float:
        return (
            (self.input_tokens_saved / self.input_tokens_before * 100)
            if self.input_tokens_before
            else 0.0
        )


class OptimizingClient:
    """Thread-safe ``ChatClient`` wrapper that cleans inputs and tracks savings across calls."""

    def __init__(
        self,
        client: ChatClient,
        *,
        output_style: OutputStyle | None = None,
        normalize_caps: bool = False,
        compact_json: bool = False,
        counter: TokenCounter | None = None,
    ) -> None:
        self._client = client
        self._output_style = output_style
        self._normalize_caps = normalize_caps
        self._compact_json = compact_json
        self._counter = counter or Utf8ByteCounter()
        self._lock = threading.Lock()
        self._calls = 0
        self._input_before = 0
        self._input_after = 0
        self._billed_in = 0
        self._billed_out = 0
        self._nfd_fixed = 0
        self._cache_warnings = 0

    @property
    def model(self) -> str:
        return self._client.model

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        optimized, report = optimize_messages(
            messages,
            output_style=self._output_style,
            normalize_caps=self._normalize_caps,
            compact_json=self._compact_json,
            counter=self._counter,
        )
        completion = self._client.complete(optimized, max_tokens)
        with self._lock:
            self._calls += 1
            self._input_before += report.tokens_before
            self._input_after += report.tokens_after
            self._billed_in += completion.input_tokens
            self._billed_out += completion.output_tokens
            if report.nfd_fixed:
                self._nfd_fixed += 1
            if not report.cache_audit.cache_friendly:
                self._cache_warnings += 1
        return completion

    def ask(
        self,
        prompt: str,
        *,
        system: str | None = None,
        context: Sequence[str] | None = None,
        max_context_tokens: int | None = None,
        max_tokens: int = 1024,
    ) -> Completion:
        """Send a single Vietnamese/multilingual prompt, optionally packing RAG ``context``."""
        messages: list[ChatMessage] = []
        if system is not None:
            messages.append(ChatMessage("system", system))
        user_content = prompt
        if context:
            if max_context_tokens is not None:
                packed = pack_rag_context(
                    prompt,
                    context,
                    max_tokens=max_context_tokens,
                    counter=self._counter,
                    normalize_caps=self._normalize_caps,
                    compact_json=self._compact_json,
                ).text
            else:
                packed = "\n\n".join(c for c in context if c.strip())
            if packed:
                user_content = f"Tài liệu tham khảo:\n{packed}\n\nCâu hỏi: {prompt}"
        messages.append(ChatMessage("user", user_content))
        return self.complete(messages, max_tokens)

    @property
    def stats(self) -> SessionStats:
        with self._lock:
            return SessionStats(
                calls=self._calls,
                input_tokens_before=self._input_before,
                input_tokens_after=self._input_after,
                billed_input_tokens=self._billed_in,
                billed_output_tokens=self._billed_out,
                nfd_calls_fixed=self._nfd_fixed,
                cache_warnings=self._cache_warnings,
            )


def connect(
    model: str,
    *,
    provider: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    effort: str | None = None,
    output_style: OutputStyle | None = "concise",
    normalize_caps: bool = False,
    compact_json: bool = False,
    counter: TokenCounter | None = None,
) -> OptimizingClient:
    """Create a ready-to-use ``OptimizingClient`` for OpenAI, Gemini, Claude, or local models."""
    base = create_client(
        model,
        provider=provider,
        base_url=base_url,
        api_key_env=api_key_env,
        effort=effort,
    )
    return OptimizingClient(
        base,
        output_style=output_style,
        normalize_caps=normalize_caps,
        compact_json=compact_json,
        counter=counter,
    )
