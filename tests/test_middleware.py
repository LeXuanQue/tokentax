import unicodedata

import pytest

from tokentax.cli import main
from tokentax.evaluate import run_eval
from tokentax.llm import ChatMessage, Completion
from tokentax.middleware import OptimizingClient, audit_cache_prefix, optimize_messages
from tokentax.tasks import MCQItem


def test_audit_cache_prefix_flags_dynamic_values_only_in_prefix():
    clean = "Bạn là trợ lý hỗ trợ khách hàng tiếng Việt. Hãy trả lời ngắn gọn và chính xác."
    assert audit_cache_prefix(clean).cache_friendly is True

    busted = (
        "request_id=req-99 | Ngày 14/12/2026 | 2026-12-14T10:30:00Z | "
        "id 550e8400-e29b-41d4-a716-446655440000\n" + clean
    )
    audit = audit_cache_prefix(busted, prefix_chars=200)
    assert audit.cache_friendly is False
    kinds = {issue.kind for issue in audit.issues}
    assert {"dynamic_kv", "vi_date", "iso_timestamp", "uuid"} <= kinds
    assert "clock_time" not in kinds

    late_timestamp = ("A" * 450) + " 2026-12-14T10:30:00Z"
    assert audit_cache_prefix(late_timestamp, prefix_chars=400).cache_friendly is True

    with pytest.raises(ValueError, match="prefix_chars"):
        audit_cache_prefix(clean, prefix_chars=-1)


def test_optimize_messages_cleans_nfd_and_injects_vietnamese_style_once():
    msgs = (
        ChatMessage("system", unicodedata.normalize("NFD", "Bạn là trợ lý\u200b  tiếng Việt.")),
        ChatMessage("user", unicodedata.normalize("NFD", "Giải thích   ngắn gọn   về   thuế…")),
    )

    optimized, report = optimize_messages(msgs, output_style="concise")

    assert report.nfd_fixed is True
    assert report.output_style_applied == "concise"
    assert report.cache_audit.cache_friendly is True
    assert optimized[0].role == "system"
    assert "Không mở bài, không kết bài" in optimized[0].content
    assert optimized[1].content == "Giải thích ngắn gọn về thuế..."

    second, _ = optimize_messages(optimized, output_style="concise")
    assert second[0].content.count("Không mở bài, không kết bài") == 1

    user_only, _ = optimize_messages([ChatMessage("user", "Xin   chào")], output_style="direct")
    assert user_only[0].role == "system"
    assert "không giải thích" in user_only[0].content
    assert user_only[1].content == "Xin chào"


class RecordingFakeClient:
    model = "fake-vi"

    def __init__(self):
        self.seen = []

    def complete(self, messages, max_tokens):
        self.seen.append((messages, max_tokens))
        return Completion("ANSWER: B", input_tokens=40, output_tokens=5)


def test_optimizing_client_tracks_session_stats_and_works_with_run_eval():
    inner = RecordingFakeClient()
    wrapped = OptimizingClient(inner, output_style=None, normalize_caps=True)

    item1 = MCQItem(
        "1",
        "vie_Latn",
        unicodedata.normalize("NFD", "QUYẾT ĐỊNH VỀ VIỆC\u200b  MỚI"),
        "Câu hỏi   1?",
        ("A", "B", "C", "D"),
        "B",
    )
    item2 = MCQItem(
        "2",
        "vie_Latn",
        "2026-12-14T08:00:00Z Đoạn văn có timestamp ở đầu.",
        "Câu hỏi 2?",
        ("A", "B", "C", "D"),
        "B",
    )

    records, failures = run_eval([item1, item2], ["native"], wrapped, workers=2)

    assert failures == ()
    assert len(records) == 2
    stats = wrapped.stats
    assert stats.calls == 2
    assert stats.input_tokens_saved > 0
    assert stats.input_savings_pct > 0
    assert stats.billed_input_tokens == 80
    assert stats.billed_output_tokens == 10
    assert stats.nfd_calls_fixed == 1
    assert stats.cache_warnings == 1


def test_cli_cache_check_exit_codes(tmp_path, capsys):
    clean = tmp_path / "clean.txt"
    clean.write_text("Bạn là chuyên gia tư vấn luật lao động Việt Nam.", encoding="utf-8")
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("request_id=abc-123\nBạn là trợ lý.", encoding="utf-8")

    assert main(["cache-check", str(clean)]) == 0
    assert "OK" in capsys.readouterr().out

    assert main(["cache-check", str(dirty)]) == 1
    out = capsys.readouterr().out
    assert "dynamic_kv" in out
    assert "request_id=abc-123" in out


def test_optimizing_client_ask_packs_context_and_supports_connect(monkeypatch):
    from types import SimpleNamespace

    import tokentax
    from tokentax import connect, optimize, optimize_text, pack_rag_context, route_cheapest
    from tokentax.llm import AnthropicClient

    assert hasattr(optimize, "optimize_text")
    assert callable(optimize_text)
    assert callable(pack_rag_context)
    assert callable(route_cheapest)
    assert hasattr(tokentax, "connect")

    inner = RecordingFakeClient()
    client = OptimizingClient(inner, output_style="concise")
    chunks = [
        "Điều 1. Chính sách vận chuyển toàn quốc.",
        "Điều 2. Bảo hành miễn phí 24 tháng và hoàn tiền 100%.",
        "Thông tin lịch sử thành lập công ty tại TP.HCM.",
    ]

    reply = client.ask(
        "thời hạn bảo hành?",
        system="Bạn là trợ lý CSKH.",
        context=chunks,
        max_context_tokens=120,
        max_tokens=200,
    )
    assert reply.text == "ANSWER: B"
    sent_messages, sent_max = inner.seen[0]
    assert sent_max == 200
    assert sent_messages[0].role == "system"
    assert "Không mở bài" in sent_messages[0].content
    assert "Bảo hành miễn phí 24 tháng" in sent_messages[1].content
    assert "lịch sử thành lập" not in sent_messages[1].content

    client.ask("Xin chào")
    assert "Xin chào" in inner.seen[1][0][-1].content

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        AnthropicClient,
        "_make_sdk_client",
        staticmethod(lambda *_: SimpleNamespace(messages=SimpleNamespace())),
    )
    connected = connect("claude-opus-5-5", provider="anthropic", effort="low")
    assert isinstance(connected, OptimizingClient)
    assert connected.model == "claude-opus-5-5"
