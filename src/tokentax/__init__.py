"""tokentax: measure and reduce the token tax on non-English text."""

from tokentax.llm import ChatMessage, Completion, create_client
from tokentax.middleware import OptimizingClient, audit_cache_prefix, connect, optimize_messages
from tokentax.normalize import inspect_text, normalize_text
from tokentax.optimize import (
    concise_vietnamese_prompt,
    dedupe_chunks,
    optimize_text,
    optimize_with_report,
)
from tokentax.pricing import estimate_prices, load_parity_table, load_prices, route_cheapest
from tokentax.rag import pack_rag_context
from tokentax.tokenizers import load_counter

__version__ = "0.1.0"

__all__ = [
    "ChatMessage",
    "Completion",
    "OptimizingClient",
    "__version__",
    "audit_cache_prefix",
    "concise_vietnamese_prompt",
    "connect",
    "create_client",
    "dedupe_chunks",
    "estimate_prices",
    "inspect_text",
    "load_counter",
    "load_parity_table",
    "load_prices",
    "normalize_text",
    "optimize_messages",
    "optimize_text",
    "optimize_with_report",
    "pack_rag_context",
    "route_cheapest",
]
