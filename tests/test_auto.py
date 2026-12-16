import asyncio
import copy
import logging
import sys
import types
import unicodedata

import pytest

from tokentax import auto
from tokentax.optimize import concise_vietnamese_prompt

NFD_VI = unicodedata.normalize("NFD", "Giải thích về thuế")
NFC_VI = unicodedata.normalize("NFC", NFD_VI)


class _Recorder:
    """Stands in for an SDK resource: records the kwargs it was finally called with."""

    calls: list[dict]

    def create(self, *args, **kwargs):
        type(self).calls.append(kwargs)
        return "sync-result"


def _build_sdk(root: str, path: tuple[str, ...], sync_name: str, async_name: str):
    """Build a fake ``root.<path>`` package exposing a sync and an async resource class."""
    sync_cls = type(sync_name, (_Recorder,), {"calls": []})

    async def _async_create(self, *args, **kwargs):
        type(self).calls.append(kwargs)
        return "async-result"

    async_cls = type(async_name, (), {"calls": [], "create": _async_create})
    modules: dict[str, types.ModuleType] = {}
    dotted = root
    modules[dotted] = types.ModuleType(dotted)
    for part in path:
        dotted = f"{dotted}.{part}"
        modules[dotted] = types.ModuleType(dotted)
    leaf = modules[dotted]
    setattr(leaf, sync_name, sync_cls)
    setattr(leaf, async_name, async_cls)
    return modules, sync_cls, async_cls


@pytest.fixture
def openai_sdk(monkeypatch):
    modules, sync_cls, async_cls = _build_sdk(
        "openai", ("resources", "chat", "completions"), "Completions", "AsyncCompletions"
    )
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "anthropic", None)
    return sync_cls, async_cls


@pytest.fixture
def anthropic_sdk(monkeypatch):
    modules, sync_cls, async_cls = _build_sdk(
        "anthropic", ("resources", "messages"), "Messages", "AsyncMessages"
    )
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "openai", None)
    return sync_cls, async_cls


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.delenv("TOKENTAX_DISABLE", raising=False)
    auto.disable()
    yield
    auto.disable()


def test_enable_without_any_sdk_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setitem(sys.modules, "anthropic", None)

    assert auto.enable() == ()
    assert auto.is_enabled() is False


def test_enable_reports_patched_targets(openai_sdk):
    patched = auto.enable()

    assert patched == (
        "openai.resources.chat.completions.Completions.create",
        "openai.resources.chat.completions.AsyncCompletions.create",
    )
    assert auto.is_enabled() is True


def test_env_kill_switch_prevents_patching(openai_sdk, monkeypatch):
    sync_cls, _ = openai_sdk
    original = sync_cls.create
    monkeypatch.setenv("TOKENTAX_DISABLE", "1")

    assert auto.enable() == ()
    assert sync_cls.create is original


def test_openai_user_message_is_normalized_and_result_passed_through(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()

    result = sync_cls().create(
        model="gpt-4o-mini",
        stream=False,
        messages=[{"role": "user", "content": NFD_VI + "​  "}],
    )

    assert result == "sync-result"
    sent = sync_cls.calls[-1]
    assert sent["messages"][0]["content"] == NFC_VI
    assert sent["model"] == "gpt-4o-mini"
    assert sent["stream"] is False


def test_caller_arguments_are_never_mutated(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    messages = [{"role": "user", "content": NFD_VI}]
    snapshot = copy.deepcopy(messages)

    sync_cls().create(model="m", messages=messages)

    assert messages == snapshot
    assert sync_cls.calls[-1]["messages"] is not messages


def test_only_system_developer_and_user_roles_are_optimized(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    messages = [
        {"role": "system", "content": NFD_VI},
        {"role": "developer", "content": NFD_VI},
        {"role": "assistant", "content": NFD_VI},
        {"role": "tool", "content": NFD_VI, "tool_call_id": "t1"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
        {"role": "user", "content": NFD_VI},
    ]

    sync_cls().create(model="m", messages=messages)

    sent = sync_cls.calls[-1]["messages"]
    assert [m["content"] for m in sent] == [NFC_VI, NFC_VI, NFD_VI, NFD_VI, None, NFC_VI]
    assert sent[4]["tool_calls"] == [{"id": "t1"}]


def test_list_content_optimizes_text_parts_and_keeps_other_parts(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    image = {"type": "image_url", "image_url": {"url": "https://x/y.png"}}
    messages = [{"role": "user", "content": [{"type": "text", "text": NFD_VI}, image]}]

    sync_cls().create(model="m", messages=messages)

    parts = sync_cls.calls[-1]["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": NFC_VI}
    assert parts[1] == image


def test_output_style_is_appended_to_system_message_once(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable(output_style="concise")
    messages = [
        {"role": "system", "content": "Bạn là trợ lý."},
        {"role": "user", "content": "Xin chào"},
    ]

    sync_cls().create(model="m", messages=messages)
    first = sync_cls.calls[-1]["messages"]
    sync_cls().create(model="m", messages=first)
    second = sync_cls.calls[-1]["messages"]

    assert first[0]["content"].startswith("Bạn là trợ lý.")
    assert "ngắn gọn" in first[0]["content"]
    assert second[0]["content"] == first[0]["content"]


def test_output_style_inserts_system_message_when_missing(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable(output_style="direct")

    sync_cls().create(model="m", messages=[{"role": "user", "content": "Hi"}])

    sent = sync_cls.calls[-1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user"]


def test_call_without_messages_passes_through_untouched(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable(output_style="concise")

    sync_cls().create(model="m", input="not a chat call")

    assert sync_cls.calls[-1] == {"model": "m", "input": "not a chat call"}


def test_openai_async_path_is_optimized(openai_sdk):
    _, async_cls = openai_sdk
    auto.enable()

    result = asyncio.run(
        async_cls().create(model="m", messages=[{"role": "user", "content": NFD_VI}])
    )

    assert result == "async-result"
    assert async_cls.calls[-1]["messages"][0]["content"] == NFC_VI


def test_anthropic_system_string_and_messages_are_optimized(anthropic_sdk):
    sync_cls, _ = anthropic_sdk
    auto.enable(output_style="bullets")

    sync_cls().create(
        model="claude",
        max_tokens=10,
        system=NFD_VI,
        messages=[{"role": "user", "content": NFD_VI}],
    )

    sent = sync_cls.calls[-1]
    assert sent["system"].startswith(NFC_VI)
    assert "gạch đầu dòng" in sent["system"]
    assert sent["messages"][0]["content"] == NFC_VI
    assert sent["max_tokens"] == 10


def test_anthropic_without_system_gets_style_as_system(anthropic_sdk):
    sync_cls, _ = anthropic_sdk
    auto.enable(output_style="concise")

    sync_cls().create(model="c", max_tokens=5, messages=[{"role": "user", "content": "Hi"}])

    sent = sync_cls.calls[-1]
    assert "ngắn gọn" in sent["system"]
    assert [m["role"] for m in sent["messages"]] == ["user"]


def test_anthropic_system_blocks_keep_cache_control_and_append_style(anthropic_sdk):
    sync_cls, _ = anthropic_sdk
    auto.enable(output_style="concise")
    block = {"type": "text", "text": NFD_VI, "cache_control": {"type": "ephemeral"}}

    sync_cls().create(
        model="c", max_tokens=5, system=[block], messages=[{"role": "user", "content": "Hi"}]
    )

    system = sync_cls.calls[-1]["system"]
    assert system[0] == {**block, "text": NFC_VI}
    assert system[1]["type"] == "text"
    assert "ngắn gọn" in system[1]["text"]
    assert block["text"] == NFD_VI


def test_anthropic_async_path_is_optimized(anthropic_sdk):
    _, async_cls = anthropic_sdk
    auto.enable()

    asyncio.run(
        async_cls().create(model="c", max_tokens=5, messages=[{"role": "user", "content": NFD_VI}])
    )

    assert async_cls.calls[-1]["messages"][0]["content"] == NFC_VI


def test_enable_twice_does_not_double_wrap_and_updates_config(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    second = auto.enable(output_style="concise")
    before = auto.stats().calls

    sync_cls().create(model="m", messages=[{"role": "user", "content": "Hi"}])

    assert second == ()
    assert auto.stats().calls == before + 1
    assert len(sync_cls.calls) == 1
    assert sync_cls.calls[-1]["messages"][0]["role"] == "system"


def test_disable_restores_original_methods(openai_sdk):
    sync_cls, async_cls = openai_sdk
    original_sync, original_async = sync_cls.create, async_cls.create
    auto.enable()
    assert sync_cls.create is not original_sync

    auto.disable()

    assert sync_cls.create is original_sync
    assert async_cls.create is original_async
    assert auto.is_enabled() is False


def test_optimizer_failure_falls_back_to_original_arguments(openai_sdk, caplog):
    sync_cls, _ = openai_sdk

    class ExplodingCounter:
        name = "boom"

        def count(self, text: str) -> int:
            raise RuntimeError("counter failed")

    auto.enable(counter=ExplodingCounter())
    messages = [{"role": "user", "content": NFD_VI}]

    with caplog.at_level(logging.WARNING, logger="tokentax.auto"):
        result = sync_cls().create(model="m", messages=messages)

    assert result == "sync-result"
    assert sync_cls.calls[-1]["messages"] == messages
    assert "counter failed" in caplog.text


def test_sdk_errors_are_not_swallowed(openai_sdk):
    sync_cls, _ = openai_sdk

    def failing(self, *args, **kwargs):
        raise ConnectionError("network down")

    sync_cls.create = failing
    auto.enable()

    with pytest.raises(ConnectionError, match="network down"):
        sync_cls().create(model="m", messages=[{"role": "user", "content": "Hi"}])


def test_stats_accumulate_across_calls(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()

    for _ in range(2):
        sync_cls().create(model="m", messages=[{"role": "user", "content": NFD_VI}])

    stats = auto.stats()
    assert stats.calls == 2
    assert stats.nfd_calls_fixed == 2
    assert stats.tokens_after < stats.tokens_before
    assert stats.savings_pct > 0


def test_stats_count_the_added_style_instruction_as_input_tokens(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable(output_style="concise")

    sync_cls().create(model="m", messages=[{"role": "user", "content": NFC_VI}])

    style_bytes = len(concise_vietnamese_prompt("concise").encode("utf-8"))
    stats = auto.stats()
    assert stats.tokens_after == stats.tokens_before + style_bytes


def test_enable_rejects_unknown_output_style(openai_sdk):
    with pytest.raises(ValueError, match="Unknown style"):
        auto.enable(output_style="shouting")  # type: ignore[arg-type]

    assert auto.is_enabled() is False


def test_anthropic_tuple_system_is_preserved_not_overwritten(anthropic_sdk):
    sync_cls, _ = anthropic_sdk
    auto.enable(output_style="concise")
    system = ({"type": "text", "text": NFD_VI},)

    sync_cls().create(
        model="c", max_tokens=5, system=system, messages=[{"role": "user", "content": "Hi"}]
    )

    sent = sync_cls.calls[-1]["system"]
    assert isinstance(sent, list)
    assert sent[0] == {"type": "text", "text": NFC_VI}
    assert "ngắn gọn" in sent[1]["text"]


def test_anthropic_unrecognised_system_object_is_left_untouched(anthropic_sdk):
    sync_cls, _ = anthropic_sdk
    auto.enable(output_style="concise")
    opaque = object()

    sync_cls().create(
        model="c", max_tokens=5, system=opaque, messages=[{"role": "user", "content": "Hi"}]
    )

    assert sync_cls.calls[-1]["system"] is opaque


def test_anthropic_not_given_system_counts_as_absent(anthropic_sdk):
    sync_cls, _ = anthropic_sdk
    auto.enable(output_style="concise")

    class NotGiven:
        pass

    sync_cls().create(
        model="c", max_tokens=5, system=NotGiven(), messages=[{"role": "user", "content": "Hi"}]
    )

    assert "ngắn gọn" in sync_cls.calls[-1]["system"]


def test_stored_method_stops_optimizing_after_disable(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    stored = sync_cls().create
    auto.disable()

    stored(model="m", messages=[{"role": "user", "content": NFD_VI}])

    assert sync_cls.calls[-1]["messages"][0]["content"] == NFD_VI


def test_kill_switch_is_honoured_at_call_time(openai_sdk, monkeypatch):
    sync_cls, _ = openai_sdk
    auto.enable()
    monkeypatch.setenv("TOKENTAX_DISABLE", "1")

    sync_cls().create(model="m", messages=[{"role": "user", "content": NFD_VI}])

    assert sync_cls.calls[-1]["messages"][0]["content"] == NFD_VI


def test_disable_keeps_a_wrapper_that_another_library_stacked_on_top(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    inner = sync_cls.create

    def foreign(self, *args, **kwargs):
        return inner(self, *args, **kwargs)

    foreign.__wrapped__ = inner  # type: ignore[attr-defined]
    sync_cls.create = foreign

    auto.disable()
    assert sync_cls.create is foreign
    sync_cls().create(model="m", messages=[{"role": "user", "content": NFD_VI}])
    assert sync_cls.calls[-1]["messages"][0]["content"] == NFD_VI

    auto.enable()
    sync_cls().create(model="m", messages=[{"role": "user", "content": NFD_VI}])
    assert sync_cls.calls[-1]["messages"][0]["content"] == NFC_VI
    assert auto.stats().calls == 1


def test_disable_does_not_raise_when_the_attribute_is_already_gone(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    del sync_cls.create

    auto.disable()

    assert auto.is_enabled() is False


def test_enable_repatches_a_class_replaced_by_an_sdk_reload(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable()
    module = sys.modules["openai.resources.chat.completions"]
    reloaded = type("Completions", (_Recorder,), {"calls": []})
    module.Completions = reloaded

    patched = auto.enable()

    assert patched == ("openai.resources.chat.completions.Completions.create",)
    reloaded().create(model="m", messages=[{"role": "user", "content": NFD_VI}])
    assert reloaded.calls[-1]["messages"][0]["content"] == NFC_VI


def test_enable_does_not_hold_the_lock_while_importing_sdks(openai_sdk, monkeypatch):
    held_during_import: list[bool] = []
    real_import = auto.importlib.import_module

    def spying_import(name, *args, **kwargs):
        held_during_import.append(auto._lock.locked())
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(auto.importlib, "import_module", spying_import)

    auto.enable()

    assert held_during_import
    assert not any(held_during_import)


def test_normalize_punctuation_can_be_turned_off(openai_sdk):
    sync_cls, _ = openai_sdk
    auto.enable(normalize_punctuation=False)
    text = "Ông A — “VIP”…"

    sync_cls().create(model="m", messages=[{"role": "user", "content": text}])

    assert sync_cls.calls[-1]["messages"][0]["content"] == text
