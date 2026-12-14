import pytest

from tokentax.tokenizers import Utf8ByteCounter, load_counter


def test_byte_counter_counts_utf8_bytes():
    assert Utf8ByteCounter().count("aé") == 3


def test_load_counter_returns_byte_baseline():
    assert load_counter("bytes").name == "bytes"


def test_load_counter_rejects_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        load_counter("spacy:en")


def test_load_counter_rejects_missing_name():
    with pytest.raises(ValueError, match="name"):
        load_counter("hf:")


def test_tiktoken_counter_counts_tokens():
    pytest.importorskip("tiktoken")

    counter = load_counter("tiktoken:o200k_base")

    assert counter.name == "tiktoken:o200k_base"
    assert counter.count("hello world") == 2


def test_tiktoken_counter_treats_special_token_text_as_plain_text():
    pytest.importorskip("tiktoken")

    assert load_counter("tiktoken:o200k_base").count("<|endoftext|>") > 1


def test_gemini_api_counter_calls_rest_endpoint_and_requires_env(monkeypatch):
    from tokentax.tokenizers import GeminiAPICounter

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        load_counter("gemini:gemini-2.5-flash")

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    loaded = load_counter("gemini:gemini-2.5-flash")
    assert isinstance(loaded, GeminiAPICounter)
    assert loaded.name == "gemini:gemini-2.5-flash"

    seen = {}

    def fake_post(url, headers, payload):
        seen["call"] = (url, headers, payload)
        return {"totalTokens": 12}

    counter = GeminiAPICounter("gemini-2.5-flash", "test-gem-key", _post=fake_post)
    assert counter.count("") == 0
    assert "call" not in seen
    assert counter.count("Xin chào") == 12
    url, headers, payload = seen["call"]
    assert url == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:countTokens"
    )
    assert "test-gem-key" not in url
    assert headers["x-goog-api-key"] == "test-gem-key"
    assert payload == {"contents": [{"parts": [{"text": "Xin chào"}]}]}


def test_anthropic_api_counter_calls_rest_endpoint_and_requires_env(monkeypatch):
    from tokentax.tokenizers import AnthropicAPICounter

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        load_counter("anthropic:claude-haiku-4.5")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-ant-key")
    loaded = load_counter("anthropic:claude-haiku-4.5")
    assert isinstance(loaded, AnthropicAPICounter)
    assert loaded.name == "anthropic:claude-haiku-4.5"

    seen = {}

    def fake_post(url, headers, payload):
        seen["call"] = (url, headers, payload)
        return {"input_tokens": 9}

    counter = AnthropicAPICounter("claude-haiku-4.5", "test-ant-key", _post=fake_post)
    assert counter.count("") == 0
    assert counter.count("Xin chào") == 9
    url, headers, payload = seen["call"]
    assert url == "https://api.anthropic.com/v1/messages/count_tokens"
    assert headers["x-api-key"] == "test-ant-key"
    assert headers["anthropic-version"] == "2023-06-01"
    assert payload == {
        "model": "claude-haiku-4.5",
        "messages": [{"role": "user", "content": "Xin chào"}],
    }
