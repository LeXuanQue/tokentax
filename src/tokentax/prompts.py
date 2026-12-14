"""Prompt strategies for the same multiple-choice item.

native                instructions and reasoning in the item's language (baseline)
native_concise        instructions and <=1 sentence reasoning in the item's language
native_direct         instructions in the item's language, answer letter only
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
NATIVE_STRATEGIES = frozenset({"native", "native_concise", "native_direct"})
ALL_STRATEGIES = (*STRATEGIES, "native_concise", "native_direct")


@dataclass(frozen=True)
class Template:
    passage: str
    question: str
    options: str
    instruction: str
    concise_instruction: str = ""
    direct_instruction: str = ""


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
            concise_instruction=(
                "Đọc đoạn văn và chọn đáp án đúng. Giải thích ngắn gọn trong tối đa 1 câu "
                "bằng tiếng Việt (không mở bài, không lặp lại câu hỏi), dòng cuối ghi "
                "'ANSWER: <chữ cái>'."
            ),
            direct_instruction=(
                "Đọc đoạn văn và chọn đáp án đúng. Chỉ ghi duy nhất một dòng "
                "'ANSWER: <chữ cái>', không giải thích."
            ),
        ),
        "zho_Hans": Template(
            "段落",
            "问题",
            "选项",
            "请阅读段落并回答选择题。请用中文逐步推理，最后单独写一行，格式为“ANSWER: <字母>”。",
            concise_instruction=(
                "请阅读段落并回答选择题。用中文简短说明理由（不超过一句话，无需开头或总结），"
                "最后一行写“ANSWER: <字母>”。"
            ),
            direct_instruction="请阅读段落并回答选择题。仅回复一行“ANSWER: <字母>”，不要解释。",
        ),
        "jpn_Jpan": Template(
            "本文",
            "質問",
            "選択肢",
            "本文を読んで、多肢選択式の質問に答えてください。日本語で段階的に考え、"
            "最後に「ANSWER: <記号>」という形式の行で終えてください。",
            concise_instruction=(
                "本文を読んで質問に答えてください。日本語で1文以内で簡潔に理由を述べ"
                "（前置き不要）、最後の行を「ANSWER: <記号>」にしてください。"
            ),
            direct_instruction=(
                "本文を読んで質問に答えてください。説明せず、「ANSWER: <記号>」の1行のみで"
                "答えてください。"
            ),
        ),
        "kor_Hang": Template(
            "지문",
            "질문",
            "선택지",
            "지문을 읽고 객관식 질문에 답하세요. 한국어로 단계별로 추론한 다음, "
            "마지막 줄을 'ANSWER: <문자>' 형식으로 끝내세요.",
            concise_instruction=(
                "지문을 읽고 질문에 답하세요. 한국어로 한 문장 이내로 간단히 이유를 설명하고"
                "(서론 없이), 마지막 줄에 'ANSWER: <문자>' 형식으로 답하세요."
            ),
            direct_instruction=(
                "지문을 읽고 질문에 답하세요. 설명 없이 'ANSWER: <문자>' 한 줄만 출력하세요."
            ),
        ),
        "tha_Thai": Template(
            "บทความ",
            "คำถาม",
            "ตัวเลือก",
            "อ่านบทความแล้วตอบคำถามแบบเลือกตอบ ให้คิดทีละขั้นตอนเป็นภาษาไทย "
            "แล้วปิดท้ายด้วยบรรทัดสุดท้ายในรูปแบบ 'ANSWER: <ตัวอักษร>'",
            concise_instruction=(
                "อ่านบทความและตอบคำถาม อธิบายเหตุผลสั้นๆ เป็นภาษาไทยไม่เกิน 1 ประโยค "
                "(ไม่ต้องเกริ่นนำ) และจบด้วยบรรทัด 'ANSWER: <ตัวอักษร>'"
            ),
            direct_instruction=(
                "อ่านบทความและตอบคำถาม ตอบเพียงบรรทัดเดียวในรูปแบบ 'ANSWER: <ตัวอักษร>' โดยไม่ต้องอธิบาย"
            ),
        ),
        "hin_Deva": Template(
            "अनुच्छेद",
            "प्रश्न",
            "विकल्प",
            "अनुच्छेद पढ़ें और बहुविकल्पीय प्रश्न का उत्तर दें। हिंदी में चरण-दर-चरण सोचें, "
            "फिर अंत में 'ANSWER: <अक्षर>' प्रारूप वाली एक पंक्ति लिखें।",
            concise_instruction=(
                "अनुच्छेद पढ़ें और प्रश्न का उत्तर दें। हिंदी में अधिकतम एक वाक्य में संक्षिप्त "
                "कारण लिखें (बिना भूमिका के), और अंतिम पंक्ति में 'ANSWER: <अक्षर>' लिखें।"
            ),
            direct_instruction=(
                "अनुच्छेद पढ़ें और प्रश्न का उत्तर दें। बिना किसी व्याख्या के केवल एक पंक्ति 'ANSWER: <अक्षर>' लिखें।"
            ),
        ),
        "rus_Cyrl": Template(
            "Текст",
            "Вопрос",
            "Варианты ответа",
            "Прочитайте текст и ответьте на вопрос с выбором ответа. Рассуждайте пошагово "
            "на русском языке, а в конце напишите строку в формате 'ANSWER: <буква>'.",
            concise_instruction=(
                "Прочитайте текст и ответьте на вопрос. Кратко объясните ответ на русском "
                "языке (не более одного предложения, без вступления) и завершите строкой "
                "'ANSWER: <буква>'."
            ),
            direct_instruction=(
                "Прочитайте текст и ответьте на вопрос. Напишите только одну строку формата "
                "'ANSWER: <буква>' без объяснений."
            ),
        ),
        "arb_Arab": Template(
            "النص",
            "السؤال",
            "الخيارات",
            "اقرأ النص وأجب عن سؤال الاختيار من متعدد. فكّر خطوة بخطوة باللغة العربية، "
            "ثم اختم بسطر أخير بالصيغة 'ANSWER: <حرف>'.",
            concise_instruction=(
                "اقرأ النص وأجب عن السؤال. اشرح السبب بإيجاز باللغة العربية في جملة واحدة "
                "على الأكثر دون مقدمات، واختم بسطر 'ANSWER: <حرف>'."
            ),
            direct_instruction=(
                "اقرأ النص وأجب عن السؤال. أجب بسطر واحد فقط بالصيغة 'ANSWER: <حرف>' دون أي شرح."
            ),
        ),
        "fra_Latn": Template(
            "Texte",
            "Question",
            "Options",
            "Lisez le texte et répondez à la question à choix multiples. Raisonnez étape par "
            "étape en français, puis terminez par une dernière ligne de la forme "
            "'ANSWER: <lettre>'.",
            concise_instruction=(
                "Lisez le texte et répondez à la question. Expliquez brièvement en français "
                "en une phrase maximum (sans introduction) et terminez par 'ANSWER: <lettre>'."
            ),
            direct_instruction=(
                "Lisez le texte et répondez à la question. Répondez uniquement par une ligne "
                "'ANSWER: <lettre>', sans explication."
            ),
        ),
        "ind_Latn": Template(
            "Bacaan",
            "Pertanyaan",
            "Pilihan",
            "Bacalah bacaan berikut dan jawab pertanyaan pilihan ganda. Bernalarlah langkah "
            "demi langkah dalam bahasa Indonesia, lalu akhiri dengan baris terakhir berformat "
            "'ANSWER: <huruf>'.",
            concise_instruction=(
                "Bacalah bacaan berikut dan jawab pertanyaannya. Jelaskan secara singkat dalam "
                "bahasa Indonesia maksimal satu kalimat (tanpa pengantar), lalu akhiri dengan "
                "'ANSWER: <huruf>'."
            ),
            direct_instruction=(
                "Bacalah bacaan berikut dan jawab pertanyaannya. Balas hanya satu baris "
                "berformat 'ANSWER: <huruf>' tanpa penjelasan."
            ),
        ),
    }
)


def _template(item: MCQItem, strategy: str) -> Template:
    if strategy in NATIVE_STRATEGIES:
        if item.lang not in NATIVE_TEMPLATES:
            raise ValueError(f"No native template for {item.lang}; add one to NATIVE_TEMPLATES")
        tmpl = NATIVE_TEMPLATES[item.lang]
        if strategy == "native_concise":
            return Template(
                tmpl.passage,
                tmpl.question,
                tmpl.options,
                tmpl.concise_instruction or tmpl.instruction,
            )
        if strategy == "native_direct":
            return Template(
                tmpl.passage,
                tmpl.question,
                tmpl.options,
                tmpl.direct_instruction or tmpl.instruction,
            )
        return tmpl
    if strategy not in _EN_INSTRUCTIONS:
        raise ValueError(f"Unknown strategy {strategy!r}; choose from {ALL_STRATEGIES}")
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
    """Drop native-language strategies for languages that have no native template."""
    return tuple(s for s in strategies if s not in NATIVE_STRATEGIES or lang in NATIVE_TEMPLATES)
