"""Adapters that turn any tokenizer into a simple ``count(text) -> int`` interface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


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


_BACKENDS: dict[str, Callable[[str], TokenCounter]] = {
    "tiktoken": TiktokenCounter.load,
    "hf": HFCounter.load,
}


def load_counter(spec: str) -> TokenCounter:
    """Build a counter from a spec: ``bytes``, ``tiktoken:<encoding>`` or ``hf:<model id>``."""
    if spec == "bytes":
        return Utf8ByteCounter()
    backend, sep, name = spec.partition(":")
    if not sep or backend not in _BACKENDS:
        raise ValueError(
            f"Unknown tokenizer backend in {spec!r}; "
            "use 'bytes', 'tiktoken:<encoding>' or 'hf:<model id>'"
        )
    if not name:
        raise ValueError(f"Missing tokenizer name in {spec!r}")
    return _BACKENDS[backend](name)
