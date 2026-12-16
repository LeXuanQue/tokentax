"""Opt-in, one-line automatic token optimization for the OpenAI and Anthropic SDKs.

Call :func:`enable` once at startup. Every chat request the SDKs send afterwards has its
``system`` / ``developer`` / ``user`` text cleaned (NFC, invisible characters, whitespace,
optionally punctuation, ALL-CAPS and JSON->TSV) and can get a concise-output instruction.

Design rules:

* Opt-in only. Nothing is patched at import or install time.
* Fail open. If optimization raises, the original request is sent unchanged.
* Never mutate the caller's arguments; optimized copies are sent instead.
* ``TOKENTAX_DISABLE=1`` turns :func:`enable` into a no-op without a code change.

Covered calls: ``openai`` ``chat.completions.create`` and ``anthropic`` ``messages.create``
(sync and async). Other entry points (Responses API, streaming helpers, beta namespaces) are
not patched.
"""

from __future__ import annotations

import functools
import importlib
import logging
import os
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from tokentax.optimize import OutputStyle, concise_vietnamese_prompt, optimize_with_report
from tokentax.tokenizers import TokenCounter, Utf8ByteCounter

__all__ = ["AutoConfig", "AutoStats", "disable", "enable", "is_enabled", "stats"]

KILL_SWITCH_ENV = "TOKENTAX_DISABLE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_OPTIMIZED_ROLES = frozenset({"system", "developer", "user"})
_SYSTEM_ROLES = frozenset({"system", "developer"})
_ORIGINAL_ATTR = "_tokentax_original"
_ABSENT_SENTINELS = frozenset({"NotGiven", "Omit"})

logger = logging.getLogger("tokentax.auto")


@dataclass(frozen=True)
class AutoConfig:
    output_style: OutputStyle | None = None
    normalize_punctuation: bool = True
    normalize_caps: bool = False
    compact_json: bool = False
    counter: TokenCounter = field(default_factory=Utf8ByteCounter)


@dataclass(frozen=True)
class AutoStats:
    calls: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    nfd_calls_fixed: int = 0

    @property
    def tokens_saved(self) -> int:
        return self.tokens_before - self.tokens_after

    @property
    def savings_pct(self) -> float:
        return (self.tokens_saved / self.tokens_before * 100) if self.tokens_before else 0.0


@dataclass(frozen=True)
class _Tally:
    before: int = 0
    after: int = 0
    nfd_fixed: bool = False

    def __add__(self, other: _Tally) -> _Tally:
        return _Tally(
            self.before + other.before,
            self.after + other.after,
            self.nfd_fixed or other.nfd_fixed,
        )


Kwargs = Mapping[str, Any]
Translated = tuple[dict[str, Any], _Tally]
Translator = Callable[[Kwargs, AutoConfig], Translated | None]


# --------------------------------------------------------------------------- optimization


def _style_text(cfg: AutoConfig) -> str | None:
    return None if cfg.output_style is None else concise_vietnamese_prompt(cfg.output_style)


def _optimize_text(text: str, cfg: AutoConfig) -> tuple[str, _Tally]:
    report = optimize_with_report(
        text,
        cfg.counter,
        normalize_punctuation=cfg.normalize_punctuation,
        normalize_caps=cfg.normalize_caps,
        compact_json=cfg.compact_json,
    )
    return report.text, _Tally(report.tokens_before, report.tokens_after, report.nfd_fixed)


def _is_text_part(part: Any) -> bool:
    return (
        isinstance(part, Mapping)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def _optimize_content(content: Any, cfg: AutoConfig) -> tuple[Any, _Tally]:
    """Optimize a ``str`` or the text parts of a content list; leave anything else alone."""
    if isinstance(content, str):
        return _optimize_text(content, cfg)
    if not isinstance(content, list):
        return content, _Tally()
    parts: list[Any] = []
    total = _Tally()
    for part in content:
        if _is_text_part(part):
            text, tally = _optimize_text(part["text"], cfg)
            parts.append({**part, "text": text})
            total += tally
        else:
            parts.append(part)
    return parts, total


def _optimize_messages(
    messages: list[Any] | tuple[Any, ...], cfg: AutoConfig
) -> tuple[list[Any], _Tally]:
    optimized: list[Any] = []
    total = _Tally()
    for msg in messages:
        if isinstance(msg, Mapping) and msg.get("role") in _OPTIMIZED_ROLES and "content" in msg:
            content, tally = _optimize_content(msg["content"], cfg)
            optimized.append({**msg, "content": content})
            total += tally
        else:
            optimized.append(msg)
    return optimized, total


def _merge_style(content: Any, style: str) -> tuple[Any, bool]:
    """Append ``style`` to ``content``; the flag is False when nothing needed to change."""
    if isinstance(content, str):
        if style in content:
            return content, False
        return (f"{content}\n\n{style}" if content else style), True
    if isinstance(content, list):
        if any(_is_text_part(p) and style in p["text"] for p in content):
            return content, False
        return [*content, {"type": "text", "text": style}], True
    return content, False


def _openai_with_style(messages: list[Any], cfg: AutoConfig) -> tuple[list[Any], _Tally]:
    style = _style_text(cfg)
    if style is None:
        return messages, _Tally()
    extra = _Tally(0, cfg.counter.count(style), False)
    for idx, msg in enumerate(messages):
        if isinstance(msg, Mapping) and msg.get("role") in _SYSTEM_ROLES:
            content, changed = _merge_style(msg.get("content"), style)
            if not changed:
                return messages, _Tally()
            updated = [*messages]
            updated[idx] = {**msg, "content": content}
            return updated, extra
    return [{"role": "system", "content": style}, *messages], extra


def _translate_openai(kwargs: Kwargs, cfg: AutoConfig) -> Translated | None:
    messages = kwargs.get("messages")
    if not isinstance(messages, list | tuple):
        return None
    optimized, tally = _optimize_messages(messages, cfg)
    optimized, extra = _openai_with_style(optimized, cfg)
    return {**kwargs, "messages": optimized}, tally + extra


def _is_absent(value: Any) -> bool:
    """True for a missing ``system``: ``None`` or the SDK's ``NOT_GIVEN`` / ``omit`` sentinels."""
    return value is None or type(value).__name__ in _ABSENT_SENTINELS


def _anthropic_system(system: Any, cfg: AutoConfig) -> tuple[Any, _Tally, bool]:
    """Return ``(system, tally, present)``; ``present`` says whether to send ``system``.

    A ``system`` of a shape we do not recognise is passed through exactly as the caller gave it.
    """
    style = _style_text(cfg)
    if _is_absent(system):
        if style is None:
            return system, _Tally(), False
        return style, _Tally(0, cfg.counter.count(style), False), True
    if isinstance(system, tuple):
        system = list(system)
    if not isinstance(system, str | list):
        return system, _Tally(), True
    system, tally = _optimize_content(system, cfg)
    if style is None:
        return system, tally, True
    merged, changed = _merge_style(system, style)
    if changed:
        tally = tally + _Tally(0, cfg.counter.count(style), False)
    return merged, tally, True


def _translate_anthropic(kwargs: Kwargs, cfg: AutoConfig) -> Translated | None:
    messages = kwargs.get("messages")
    if not isinstance(messages, list | tuple):
        return None
    optimized, tally = _optimize_messages(messages, cfg)
    updated = {**kwargs, "messages": optimized}
    system, sys_tally, present = _anthropic_system(kwargs.get("system"), cfg)
    if present:
        updated["system"] = system
    return updated, tally + sys_tally


# --------------------------------------------------------------------------- patching state


@dataclass(frozen=True)
class _Target:
    module: str
    cls: str
    method: str
    translate: Translator
    is_async: bool

    @property
    def name(self) -> str:
        return f"{self.module}.{self.cls}.{self.method}"


@dataclass(frozen=True)
class _Patch:
    owner: type
    method: str
    original: Callable[..., Any]
    wrapper: Callable[..., Any]
    was_own: bool


_OPENAI_MODULE = "openai.resources.chat.completions"
_ANTHROPIC_MODULE = "anthropic.resources.messages"

_TARGETS: tuple[_Target, ...] = (
    _Target(_OPENAI_MODULE, "Completions", "create", _translate_openai, False),
    _Target(_OPENAI_MODULE, "AsyncCompletions", "create", _translate_openai, True),
    _Target(_ANTHROPIC_MODULE, "Messages", "create", _translate_anthropic, False),
    _Target(_ANTHROPIC_MODULE, "AsyncMessages", "create", _translate_anthropic, True),
)

_lock = threading.Lock()
_patches: dict[str, _Patch] = {}
_active = False
_config = AutoConfig()
_totals = AutoStats()


def _kill_switch_set() -> bool:
    return os.environ.get(KILL_SWITCH_ENV, "").strip().lower() in _TRUTHY


def _record(tally: _Tally) -> None:
    global _totals
    with _lock:
        _totals = AutoStats(
            calls=_totals.calls + 1,
            tokens_before=_totals.tokens_before + tally.before,
            tokens_after=_totals.tokens_after + tally.after,
            nfd_calls_fixed=_totals.nfd_calls_fixed + int(tally.nfd_fixed),
        )


def _apply(translate: Translator, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return the kwargs to send; never raises, so a bug here cannot break a user's call.

    Wrappers can outlive :func:`disable` (stored bound methods, another library stacked on
    top), so every call re-checks that we are active and that the kill switch is not set.
    """
    if not _active or _kill_switch_set():
        return kwargs
    try:
        result = translate(kwargs, _config)
    except Exception as exc:
        logger.warning("tokentax.auto: optimization failed, sending request unchanged: %s", exc)
        return kwargs
    if result is None:
        return kwargs
    optimized, tally = result
    _record(tally)
    return optimized


def _wrap(
    original: Callable[..., Any], translate: Translator, is_async: bool
) -> Callable[..., Any]:
    if is_async:

        @functools.wraps(original)
        async def async_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            pending: Awaitable[Any] = original(self, *args, **_apply(translate, kwargs))
            return await pending

        wrapper: Callable[..., Any] = async_wrapper
    else:

        @functools.wraps(original)
        def sync_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            return original(self, *args, **_apply(translate, kwargs))

        wrapper = sync_wrapper
    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _resolve(target: _Target) -> tuple[type, Callable[..., Any]] | None:
    """Import the SDK class and read its current method. Call without holding ``_lock``."""
    try:
        owner = getattr(importlib.import_module(target.module), target.cls)
        current = getattr(owner, target.method)
    except (ImportError, AttributeError):
        return None
    return owner, current


def _chain_contains(node: Any, wrapper: Callable[..., Any]) -> bool:
    """True if ``wrapper`` is ``node`` or reachable from it through ``__wrapped__``."""
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        if node is wrapper:
            return True
        seen.add(id(node))
        node = getattr(node, "__wrapped__", None)
    return False


def _commit_target(target: _Target, owner: type, current: Callable[..., Any]) -> str | None:
    """Patch one resolved target under ``_lock``; return its name if newly patched."""
    existing = _patches.get(target.name)
    if existing is not None:
        if existing.owner is owner and _chain_contains(current, existing.wrapper):
            return None
        del _patches[target.name]  # SDK was reloaded or our wrapper is gone
    if hasattr(current, _ORIGINAL_ATTR):
        logger.warning(
            "tokentax.auto: %s is wrapped by another tokentax copy; skipped", target.name
        )
        return None
    wrapper = _wrap(current, target.translate, target.is_async)
    was_own = target.method in vars(owner)
    setattr(owner, target.method, wrapper)
    _patches[target.name] = _Patch(owner, target.method, current, wrapper, was_own)
    return target.name


def _restore(patch: _Patch) -> None:
    try:
        if patch.was_own:
            setattr(patch.owner, patch.method, patch.original)
        else:
            delattr(patch.owner, patch.method)
    except Exception as exc:
        logger.warning("tokentax.auto: could not restore %s: %s", patch.method, exc)


# --------------------------------------------------------------------------- public API


def enable(
    *,
    output_style: OutputStyle | None = None,
    normalize_punctuation: bool = True,
    normalize_caps: bool = False,
    compact_json: bool = False,
    counter: TokenCounter | None = None,
) -> tuple[str, ...]:
    """Patch installed OpenAI/Anthropic SDKs and return the targets newly patched.

    Safe to call repeatedly: the configuration is replaced and nothing is wrapped twice.
    Returns ``()`` when no SDK is installed or ``TOKENTAX_DISABLE`` is set.
    """
    global _active, _config, _totals
    config = AutoConfig(
        output_style=output_style,
        normalize_punctuation=normalize_punctuation,
        normalize_caps=normalize_caps,
        compact_json=compact_json,
        counter=counter or Utf8ByteCounter(),
    )
    _style_text(config)  # validate the style before touching any SDK
    if _kill_switch_set():
        logger.info("tokentax.auto: disabled by %s", KILL_SWITCH_ENV)
        return ()
    resolved = [(t, r) for t in _TARGETS if (r := _resolve(t)) is not None]  # imports: no lock
    with _lock:
        if not _active:
            _totals = AutoStats()
        _config = config
        committed = (_commit_target(t, owner, current) for t, (owner, current) in resolved)
        patched = tuple(name for name in committed if name is not None)
        _active = bool(_patches)
        return patched


def disable() -> None:
    """Stop optimizing and restore every SDK method we can safely restore.

    A wrapper that another library stacked on top of ours is left in place (removing it would
    drop that library's instrumentation); it stays inert because ``_active`` is cleared.
    Collected stats stay readable until the next :func:`enable`.
    """
    global _active
    with _lock:
        _active = False
        for name, patch in list(_patches.items()):
            if vars(patch.owner).get(patch.method) is patch.wrapper:
                _restore(patch)
                del _patches[name]
            elif not _chain_contains(getattr(patch.owner, patch.method, None), patch.wrapper):
                del _patches[name]  # already gone; nothing to restore


def is_enabled() -> bool:
    return _active


def stats() -> AutoStats:
    """Input token counts (by the configured counter) before and after optimization.

    ``output_style`` adds an instruction to the input, so with it enabled ``tokens_after`` can
    exceed ``tokens_before``: the saving shows up on the output side, which is not measured here.
    """
    with _lock:
        return _totals
