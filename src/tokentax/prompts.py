"""Prompt strategies for the same multiple-choice item.

native                instructions and reasoning in the item's language (baseline)
english_instructions  English instructions, reasoning still in the item's language
english_reasoning     English instructions and English reasoning
direct                English instructions, no reasoning: answer letter only

Every strategy asks for the same final line, ``ANSWER: <letter>``, so scoring is identical.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from tokentax.llm import ChatMessage
from tokentax.tasks import LETTERS, MCQItem

STRATEGIES = ("native", "english_instructions", "english_reasoning", "direct")


@dataclass(frozen=True)
class Template:
    passage: str
    question: str
    options: str
    instruction: str


_EN_LABELS = ("Passage", "Question", "Options")
_EN_TASK = "Read the passage and answer the multiple-choice question."
_EN_INSTRUCTIONS = {
    "english_instructions": f"{_EN_TASK} Think step by step in the same language as the "
    "passage, then end with a final line of the form 'ANSWER: <letter>'.",
    "english_reasoning": f"{_EN_TASK} Think step by step in English, then end with a final "
    "line of the form 'ANSWER: <letter>'.",
    "direct": f"{_EN_TASK} Reply with only one line of the form 'ANSWER: <letter>'. "
    "Do not explain.",
}

# Contributions welcome: one entry per language, written by a native speaker.
NATIVE_TEMPLATES: Mapping[str, Template] = MappingProxyType(
    {
        "vie_Latn": Template(
            "Đoạn văn",
            "Câu hỏi",
            "Các lựa chọn",
            "Hãy đọc đoạn văn và trả lời câu hỏi trắc nghiệm. Suy luận từng bước bằng tiếng "
            "Việt, sau đó kết thúc bằng một dòng cuối có dạng 'ANSWER: <chữ cái>'.",
        ),
        "zho_Hans": Template(
            "段落",
            "问题",
            "选项",
            "请阅读段落并回答选择题。请用中文逐步推理，最后单独写一行，格式为“ANSWER: <字母>”。",
        ),
        "jpn_Jpan": Template(
            "本文",
            "質問",
            "選択肢",
            "本文を読んで、多肢選択式の質問に答えてください。日本語で段階的に考え、"
            "最後に「ANSWER: <記号>」という形式の行で終えてください。",
        ),
        "kor_Hang": Template(
            "지문",
            "질문",
            "선택지",
            "지문을 읽고 객관식 질문에 답하세요. 한국어로 단계별로 추론한 다음, "
            "마지막 줄을 'ANSWER: <문자>' 형식으로 끝내세요.",
        ),
        "tha_Thai": Template(
            "บทความ",
            "คำถาม",
            "ตัวเลือก",
            "อ่านบทความแล้วตอบคำถามแบบเลือกตอบ ให้คิดทีละขั้นตอนเป็นภาษาไทย "
            "แล้วปิดท้ายด้วยบรรทัดสุดท้ายในรูปแบบ 'ANSWER: <ตัวอักษร>'",
        ),
        "hin_Deva": Template(
            "अनुच्छेद",
            "प्रश्न",
            "विकल्प",
            "अनुच्छेद पढ़ें और बहुविकल्पीय प्रश्न का उत्तर दें। हिंदी में चरण-दर-चरण सोचें, "
            "फिर अंत में 'ANSWER: <अक्षर>' प्रारूप वाली एक पंक्ति लिखें।",
        ),
        "rus_Cyrl": Template(
            "Текст",
            "Вопрос",
            "Варианты ответа",
            "Прочитайте текст и ответьте на вопрос с выбором ответа. Рассуждайте пошагово "
            "на русском языке, а в конце напишите строку в формате 'ANSWER: <буква>'.",
        ),
        "arb_Arab": Template(
            "النص",
            "السؤال",
            "الخيارات",
            "اقرأ النص وأجب عن سؤال الاختيار من متعدد. فكّر خطوة بخطوة باللغة العربية، "
            "ثم اختم بسطر أخير بالصيغة 'ANSWER: <حرف>'.",
        ),
        "fra_Latn": Template(
            "Texte",
            "Question",
            "Options",
            "Lisez le texte et répondez à la question à choix multiples. Raisonnez étape par "
            "étape en français, puis terminez par une dernière ligne de la forme "
            "'ANSWER: <lettre>'.",
        ),
        "ind_Latn": Template(
            "Bacaan",
            "Pertanyaan",
            "Pilihan",
            "Bacalah bacaan berikut dan jawab pertanyaan pilihan ganda. Bernalarlah langkah "
            "demi langkah dalam bahasa Indonesia, lalu akhiri dengan baris terakhir berformat "
            "'ANSWER: <huruf>'.",
        ),
    }
)


def _template(item: MCQItem, strategy: str) -> Template:
    if strategy == "native":
        if item.lang not in NATIVE_TEMPLATES:
            raise ValueError(f"No native template for {item.lang}; add one to NATIVE_TEMPLATES")
        return NATIVE_TEMPLATES[item.lang]
    if strategy not in _EN_INSTRUCTIONS:
        raise ValueError(f"Unknown strategy {strategy!r}; choose from {STRATEGIES}")
    return Template(*_EN_LABELS, _EN_INSTRUCTIONS[strategy])


def build_messages(item: MCQItem, strategy: str) -> tuple[ChatMessage, ...]:
    t = _template(item, strategy)
    options = "\n".join(
        f"{letter}. {text}"
        for letter, text in zip(LETTERS[: len(item.options)], item.options, strict=True)
    )
    # Instructions go last, in the user turn: small models often ignore system messages.
    content = (
        f"{t.passage}:\n{item.passage}\n\n{t.question}: {item.question}\n\n"
        f"{t.options}:\n{options}\n\n{t.instruction}"
    )
    return (ChatMessage("user", content),)


def strategies_for(lang: str, strategies: Sequence[str]) -> tuple[str, ...]:
    """Drop ``native`` for languages that have no native template."""
    return tuple(s for s in strategies if s != "native" or lang in NATIVE_TEMPLATES)
