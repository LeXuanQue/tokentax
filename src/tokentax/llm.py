"""Chat client interface, provider presets, OpenAI-compatible and Anthropic clients."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol

from tokentax.tokenizers import TokenCounter

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


class FatalAPIError(RuntimeError):
    """An error no retry can fix (no credits, bad key). Callers should stop the whole run."""


_FATAL_STATUS = frozenset({401, 403})
_FATAL_CODES = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "invalid_api_key",
        "billing_hard_limit_reached",
        "authentication_error",
    }
)


def _is_fatal(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in _FATAL_STATUS or bool(
        {getattr(exc, "code", None), getattr(exc, "type", None)} & _FATAL_CODES
    )


def _cached_input_tokens(usage: Any) -> int:
    """Prompt tokens served from cache: DeepSeek's flat field, else OpenAI's nested one."""
    hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if hit is None:
        hit = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
    return int(hit or 0)


def _validate_effort(effort: str | None) -> str | None:
    if effort is not None and effort not in EFFORT_LEVELS:
        raise ValueError(f"Unknown effort {effort!r}; choose from {EFFORT_LEVELS}")
    return effort


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0


class ChatClient(Protocol):
    @property
    def model(self) -> str: ...

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion: ...


@dataclass(frozen=True)
class ProviderPreset:
    kind: Literal["openai", "anthropic"]
    base_url: str | None
    api_key_env: str
    default_api_key: str | None = None


PROVIDER_PRESETS: Mapping[str, ProviderPreset] = MappingProxyType(
    {
        "openai": ProviderPreset("openai", None, "OPENAI_API_KEY"),
        "gemini": ProviderPreset(
            "openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "GEMINI_API_KEY",
        ),
        "anthropic": ProviderPreset("anthropic", None, "ANTHROPIC_API_KEY"),
        "deepseek": ProviderPreset("openai", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
        "openrouter": ProviderPreset(
            "openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"
        ),
        "ollama": ProviderPreset(
            "openai",
            "http://localhost:11434/v1",
            "OLLAMA_API_KEY",
            default_api_key="ollama",
        ),
    }
)


@dataclass(frozen=True)
class DryRunClient:
    """Counts prompt tokens locally and never calls a model. Output tokens are reported as 0.

    Chat-template overhead (role markers etc.) is not included, so real API counts are
    slightly higher; the differences between strategies are what matter.
    """

    counter: TokenCounter

    @property
    def model(self) -> str:
        return f"dry-run:{self.counter.name}"

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        return Completion("", sum(self.counter.count(m.content) for m in messages), 0)


class OpenAICompatibleClient:
    """Any server speaking the OpenAI chat API: OpenAI, Gemini, DeepSeek, OpenRouter, Ollama..."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        default_api_key: str | None = None,
        effort: str | None = None,
        sdk_client: Any = None,
    ) -> None:
        self._model = model
        self._effort = _validate_effort(effort)
        self._client = sdk_client or self._make_sdk_client(base_url, api_key_env, default_api_key)

    @staticmethod
    def _make_sdk_client(
        base_url: str | None, api_key_env: str, default_api_key: str | None = None
    ) -> Any:
        api_key = os.environ.get(api_key_env) or default_api_key
        if not api_key:
            raise ValueError(f"Set the {api_key_env} environment variable to your API key")
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("Install the 'llm' extra: pip install tokentax[llm]") from exc
        return OpenAI(api_key=api_key, base_url=base_url, max_retries=3)  # pragma: no cover

    @property
    def model(self) -> str:
        return self._model

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if self._effort is not None:
            kwargs["reasoning_effort"] = self._effort
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            if _is_fatal(exc):
                raise FatalAPIError(str(exc)) from exc
            raise
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cached_input_tokens=_cached_input_tokens(usage),
        )


class AnthropicClient:
    """Direct Anthropic Messages API client for Claude models."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        effort: str | None = None,
        sdk_client: Any = None,
    ) -> None:
        self._model = model
        self._effort = _validate_effort(effort)
        self._client = sdk_client or self._make_sdk_client(base_url, api_key_env)

    @staticmethod
    def _make_sdk_client(base_url: str | None, api_key_env: str) -> Any:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"Set the {api_key_env} environment variable to your API key")
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "Install the 'anthropic' extra: pip install tokentax[anthropic]"
            ) from exc
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "max_retries": 3,
        }  # pragma: no cover
        if base_url:  # pragma: no cover
            kwargs["base_url"] = base_url
        return Anthropic(**kwargs)  # pragma: no cover

    @property
    def model(self) -> str:
        return self._model

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        system_parts = [m.content for m in messages if m.role == "system"]
        chat = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": chat,
            "max_tokens": max_tokens,
        }
        if self._effort is not None:
            kwargs["output_config"] = {"effort": self._effort}
        else:
            kwargs["temperature"] = 0
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)

        try:
            response = self._client.messages.create(**kwargs)
        except Exception as exc:
            if _is_fatal(exc):
                raise FatalAPIError(str(exc)) from exc
            raise

        text_parts = [
            str(block.text)
            for block in response.content
            if getattr(block, "type", "text") == "text" and getattr(block, "text", None)
        ]
        usage = response.usage
        return Completion(
            text="".join(text_parts),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )


def create_client(
    model: str,
    *,
    provider: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    effort: str | None = None,
) -> ChatClient:
    """Build a ``ChatClient`` from an optional provider preset and endpoint overrides."""
    _validate_effort(effort)
    if provider is None:
        return OpenAICompatibleClient(
            model,
            base_url=base_url,
            api_key_env=api_key_env or "OPENAI_API_KEY",
            effort=effort,
        )
    if provider not in PROVIDER_PRESETS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {sorted(PROVIDER_PRESETS)}")
    preset = PROVIDER_PRESETS[provider]
    resolved_url = base_url if base_url is not None else preset.base_url
    resolved_env = api_key_env if api_key_env is not None else preset.api_key_env
    if preset.kind == "anthropic":
        return AnthropicClient(
            model, base_url=resolved_url, api_key_env=resolved_env, effort=effort
        )
    return OpenAICompatibleClient(
        model,
        base_url=resolved_url,
        api_key_env=resolved_env,
        default_api_key=preset.default_api_key,
        effort=effort,
    )
