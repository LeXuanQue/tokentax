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
