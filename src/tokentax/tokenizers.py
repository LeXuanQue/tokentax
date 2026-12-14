"""Adapters that turn any tokenizer or counting API into ``count(text) -> int``."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

PostJson = Callable[[str, Mapping[str, str], Mapping[str, Any]], dict[str, Any]]


def _post_json(
    url: str, headers: Mapping[str, str], payload: Mapping[str, Any]
) -> dict[str, Any]:  # pragma: no cover - network call
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            parsed: dict[str, Any] = json.loads(response.read().decode("utf-8"))
            return parsed
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Token count API HTTP {exc.code}: {detail}") from exc


@runtime_checkable
class TokenCounter(Protocol):
    @property
    def name(self) -> str: ...

    def count(self, text: str) -> int: ...


@dataclass(frozen=True)
class Utf8ByteCounter:
    """Baseline: one token per UTF-8 byte (what a byte-level model with no merges would see)."""

    name: str = "bytes"

    def count(self, text: str) -> int:
        return len(text.encode("utf-8"))


@dataclass(frozen=True)
class TiktokenCounter:
    encoding_name: str
    _encoding: Any = field(repr=False, compare=False)

    @property
    def name(self) -> str:
        return f"tiktoken:{self.encoding_name}"

    @classmethod
    def load(cls, encoding_name: str) -> TiktokenCounter:
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "Install the 'tiktoken' extra: pip install tokentax[tiktoken]"
            ) from exc
        return cls(encoding_name, tiktoken.get_encoding(encoding_name))

    def count(self, text: str) -> int:
        # disallowed_special=() makes text such as "<|endoftext|>" count as ordinary text.
        return len(self._encoding.encode(text, disallowed_special=()))


@dataclass(frozen=True)
class HFCounter:
    model_id: str
    _tokenizer: Any = field(repr=False, compare=False)

    @property
    def name(self) -> str:
        return f"hf:{self.model_id}"

    @classmethod
    def load(cls, model_id: str) -> HFCounter:  # pragma: no cover - needs network/model files
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError("Install the 'hf' extra: pip install tokentax[hf]") from exc
        # Needs a tokenizer.json in the repo (true for nearly all modern models).
        return cls(model_id, Tokenizer.from_pretrained(model_id))

    def count(self, text: str) -> int:  # pragma: no cover - needs network/model files
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


@dataclass(frozen=True)
class GeminiAPICounter:
    """Exact Gemini token counter via the Google ``countTokens`` REST endpoint."""

    model_id: str
    _api_key: str = field(repr=False, compare=False)
    _post: PostJson = field(default=_post_json, repr=False, compare=False)

    @property
    def name(self) -> str:
        return f"gemini:{self.model_id}"

    @classmethod
    def load(cls, model_id: str, *, api_key_env: str = "GEMINI_API_KEY") -> GeminiAPICounter:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"Set the {api_key_env} environment variable to your API key")
        return cls(model_id, api_key)

    def count(self, text: str) -> int:
        if not text:
            return 0
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:countTokens"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        payload = {"contents": [{"parts": [{"text": text}]}]}
        data = self._post(url, headers, payload)
        return int(data["totalTokens"])


@dataclass(frozen=True)
class AnthropicAPICounter:
    """Exact Claude token counter via the Anthropic ``count_tokens`` REST endpoint."""

    model_id: str
    _api_key: str = field(repr=False, compare=False)
    _post: PostJson = field(default=_post_json, repr=False, compare=False)

    @property
    def name(self) -> str:
        return f"anthropic:{self.model_id}"

    @classmethod
    def load(cls, model_id: str, *, api_key_env: str = "ANTHROPIC_API_KEY") -> AnthropicAPICounter:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"Set the {api_key_env} environment variable to your API key")
        return cls(model_id, api_key)

    def count(self, text: str) -> int:
        if not text:
            return 0
        url = "https://api.anthropic.com/v1/messages/count_tokens"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {"model": self.model_id, "messages": [{"role": "user", "content": text}]}
        data = self._post(url, headers, payload)
        return int(data["input_tokens"])


_BACKENDS: dict[str, Callable[[str], TokenCounter]] = {
    "tiktoken": TiktokenCounter.load,
    "hf": HFCounter.load,
    "gemini": GeminiAPICounter.load,
    "anthropic": AnthropicAPICounter.load,
}


def load_counter(spec: str) -> TokenCounter:
    """Build a counter from ``bytes``, ``tiktoken:``, ``hf:``, ``gemini:``, or ``anthropic:``."""
    if spec == "bytes":
        return Utf8ByteCounter()
    backend, sep, name = spec.partition(":")
    if not sep or backend not in _BACKENDS:
        raise ValueError(
            f"Unknown tokenizer backend in {spec!r}; "
            "use 'bytes', 'tiktoken:<encoding>', 'hf:<model id>', "
            "'gemini:<model id>' or 'anthropic:<model id>'"
        )
    if not name:
        raise ValueError(f"Missing tokenizer name in {spec!r}")
    return _BACKENDS[backend](name)
