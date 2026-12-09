"""Minimal chat client interface, an OpenAI-compatible implementation and a dry-run stand-in."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from tokentax.tokenizers import TokenCounter


class FatalAPIError(RuntimeError):
    """An error no retry can fix (no credits, bad key). Callers should stop the whole run."""


_FATAL_STATUS = frozenset({401, 403})
_FATAL_CODES = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "invalid_api_key",
        "billing_hard_limit_reached",
    }
)


def _is_fatal(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in _FATAL_STATUS or bool(
        {getattr(exc, "code", None), getattr(exc, "type", None)} & _FATAL_CODES
    )


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class ChatClient(Protocol):
    @property
    def model(self) -> str: ...

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion: ...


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
    """Any server speaking the OpenAI chat API: OpenAI, DeepSeek, OpenRouter, vLLM, Ollama..."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        sdk_client: Any = None,
    ) -> None:
        self._model = model
        self._client = sdk_client or self._make_sdk_client(base_url, api_key_env)

    @staticmethod
    def _make_sdk_client(base_url: str | None, api_key_env: str) -> Any:
        api_key = os.environ.get(api_key_env)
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
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                max_tokens=max_tokens,
                temperature=0,
            )
        except Exception as exc:
            if _is_fatal(exc):
                raise FatalAPIError(str(exc)) from exc
            raise
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
        )
