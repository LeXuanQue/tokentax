import pytest

from tokentax.prompts import NATIVE_TEMPLATES, STRATEGIES, build_messages, strategies_for
from tokentax.tasks import MCQItem

ITEM = MCQItem(
    item_id="x#1",
    lang="vie_Latn",
    passage="Hà Nội là thủ đô.",
    question="Thủ đô là gì?",
    options=("Huế", "Hà Nội", "Đà Nẵng", "Cần Thơ"),
    answer="B",
)


def _text(messages):
    return "\n".join(m.content for m in messages)


def test_every_strategy_asks_for_the_same_answer_format():
    for strategy in STRATEGIES:
        assert "ANSWER: <" in _text(build_messages(ITEM, strategy))


def test_every_strategy_includes_passage_question_and_lettered_options():
    for strategy in STRATEGIES:
        text = _text(build_messages(ITEM, strategy))
        assert ITEM.passage in text
        assert ITEM.question in text
        assert "B. Hà Nội" in text


def test_native_uses_target_language_labels_and_instructions():
    text = _text(build_messages(ITEM, "native"))

    assert "Đoạn văn" in text
    assert "tiếng Việt" in text
    assert "Passage" not in text


def test_english_instructions_keeps_reasoning_in_passage_language():
    text = _text(build_messages(ITEM, "english_instructions"))

    assert "Passage" in text
    assert "same language as the passage" in text


def test_english_reasoning_asks_to_think_in_english():
    assert "Think step by step in English" in _text(build_messages(ITEM, "english_reasoning"))


def test_direct_forbids_explanation():
    text = _text(build_messages(ITEM, "direct"))

    assert "Do not explain" in text
    assert "step by step" not in text


def test_single_user_message_with_instructions_last():
    # Small models often ignore system messages, so instructions follow the content.
    for strategy in STRATEGIES:
        (message,) = build_messages(ITEM, strategy)
        assert message.role == "user"
        assert "ANSWER: <" in message.content.splitlines()[-1]
        assert message.content.index(ITEM.passage) < message.content.index("ANSWER: <")


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="strategy"):
        build_messages(ITEM, "telepathy")


def test_native_without_template_is_rejected():
    item = MCQItem("x#1", "zul_Latn", "p", "q", ("a", "b", "c", "d"), "A")

    with pytest.raises(ValueError, match="zul_Latn"):
        build_messages(item, "native")


def test_strategies_for_drops_native_when_no_template():
    assert "native" not in strategies_for("zul_Latn", STRATEGIES)
    assert strategies_for("vie_Latn", STRATEGIES) == STRATEGIES


def test_native_templates_cover_core_languages():
    for lang in ("vie_Latn", "zho_Hans", "jpn_Jpan", "kor_Hang", "tha_Thai", "hin_Deva"):
        assert lang in NATIVE_TEMPLATES


def test_native_concise_and_direct_keep_all_content_in_native_language():
    from tokentax.prompts import ALL_STRATEGIES

    assert "native_concise" in ALL_STRATEGIES
    assert "native_direct" in ALL_STRATEGIES

    concise = _text(build_messages(ITEM, "native_concise"))
    assert "Đoạn văn" in concise
    assert "tối đa 1 câu" in concise
    assert "Passage" not in concise
    assert "ANSWER: <" in concise.splitlines()[-1]

    direct = _text(build_messages(ITEM, "native_direct"))
    assert "Đoạn văn" in direct
    assert "không giải thích" in direct
    assert "Passage" not in direct
    assert "ANSWER: <" in direct.splitlines()[-1]

    for lang in NATIVE_TEMPLATES:
        sample = MCQItem("x#1", lang, "p", "q", ("a", "b", "c", "d"), "A")
        for strategy in ("native_concise", "native_direct"):
            (msg,) = build_messages(sample, strategy)
            assert "ANSWER: <" in msg.content.splitlines()[-1]

    assert "native_concise" not in strategies_for("zul_Latn", ALL_STRATEGIES)
    assert "native_direct" not in strategies_for("zul_Latn", ALL_STRATEGIES)
