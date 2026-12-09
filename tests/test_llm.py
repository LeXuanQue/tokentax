from types import SimpleNamespace

import pytest

from tokentax.llm import ChatMessage, DryRunClient, OpenAICompatibleClient
from tokentax.tokenizers import Utf8ByteCounter

MESSAGES = (ChatMessage("system", "ab"), ChatMessage("user", "é"))


def test_dry_run_client_counts_input_tokens_only():
    completion = DryRunClient(Utf8ByteCounter()).complete(MESSAGES, max_tokens=10)

    assert completion.input_tokens == 4
    assert completion.output_tokens == 0
    assert completion.text == ""


def test_dry_run_client_names_itself_after_counter():
    assert DryRunClient(Utf8ByteCounter()).model == "dry-run:bytes"


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ANSWER: A"))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5),
        )


def test_openai_compatible_client_uses_reported_usage():
    fake = FakeCompletions()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    client = OpenAICompatibleClient("m-1", sdk_client=sdk)

    completion = client.complete(MESSAGES, max_tokens=64)

    assert (completion.text, completion.input_tokens, completion.output_tokens) == (
        "ANSWER: A",
        11,
        5,
    )
    assert fake.calls[0]["model"] == "m-1"
    assert fake.calls[0]["messages"] == [
        {"role": "system", "content": "ab"},
        {"role": "user", "content": "é"},
    ]
    assert fake.calls[0]["temperature"] == 0


def test_openai_compatible_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("TOKENTAX_TEST_KEY", raising=False)

    with pytest.raises(ValueError, match="TOKENTAX_TEST_KEY"):
        OpenAICompatibleClient("m-1", api_key_env="TOKENTAX_TEST_KEY")


class QuotaError(Exception):
    # Shape of the real openai.RateLimitError when the account has no credits.
    status_code = 429
    code = "credit_balance_exhausted"
    type = "insufficient_quota"


class FailingCompletions:
    def __init__(self, exc):
        self.exc = exc

    def create(self, **kwargs):
        raise self.exc


@pytest.mark.parametrize(
    "exc", [QuotaError("quota"), type("AuthError", (Exception,), {"status_code": 401})("bad key")]
)
def test_openai_compatible_client_marks_quota_and_auth_errors_fatal(exc):
    from tokentax.llm import FatalAPIError

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions(exc)))

    with pytest.raises(FatalAPIError):
        OpenAICompatibleClient("m", sdk_client=sdk).complete(MESSAGES, max_tokens=8)


def test_openai_compatible_client_passes_through_transient_errors():
    sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=FailingCompletions(TimeoutError("slow")))
    )

    with pytest.raises(TimeoutError):
        OpenAICompatibleClient("m", sdk_client=sdk).complete(MESSAGES, max_tokens=8)
