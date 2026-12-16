"""Minimal Vietnamese -> Vietnamese quickstart (runs offline out of the box)."""

from __future__ import annotations

import unicodedata

from tokentax import (
    OptimizingClient,
    audit_cache_prefix,
    load_parity_table,
    load_prices,
    optimize_with_report,
    pack_rag_context,
    route_cheapest,
)
from tokentax.llm import DryRunClient
from tokentax.tokenizers import Utf8ByteCounter

raw = unicodedata.normalize(
    "NFD", "## QUYẾT ĐỊNH\u200b  VỀ  VIỆC  MỚI\n\nÁp   dụng  tại  Việt   Nam…"
)
opt = optimize_with_report(raw, normalize_caps=True)
print(f"1. Optimize: {opt.tokens_before} -> {opt.tokens_after} ({opt.savings_pct:.1f}% saved)")

chunks = [
    "Điều 1. Chính sách vận chuyển áp dụng cho toàn quốc với mức phí tiêu chuẩn.",
    "Điều 2. Bảo hành 24 tháng và hoàn tiền 100% nếu sản phẩm bị lỗi kỹ thuật.",
    "Lịch sử thành lập công ty tại TP.HCM và các hoạt động nội bộ cuối tuần.",
]
rag = pack_rag_context("chính sách bảo hành hoàn tiền", chunks, max_tokens=150)
print(f"2. RAG: {rag.tokens_before} -> {rag.tokens_after} ({rag.savings_pct:.1f}% saved)")

audit = audit_cache_prefix("request_id=99 | Bạn là trợ lý hỗ trợ khách hàng tiếng Việt.")
print(f"3. Cache friendly: {audit.cache_friendly} (issues={len(audit.issues)})")

top3 = route_cheapest("vie_Latn", load_prices(), load_parity_table(), top=3)
print("4. Cheapest for vie_Latn:", ", ".join(f"{r.model} (${r.blended_cost:.2f})" for r in top3))

# Offline preview; swap DryRunClient(...) with:
#   connect("gemini-4-neon", provider="gemini", effort="low")
#   connect("claude-opus-5-5", provider="anthropic", effort="low")
client = OptimizingClient(DryRunClient(Utf8ByteCounter()), output_style="concise")
client.ask(
    "Thời hạn bảo hành là bao lâu?",
    system="Bạn là trợ lý CSKH tiếng Việt.",
    context=chunks,
    max_context_tokens=150,
)
print("5. Client stats:", client.stats)
