import json

import pytest


def belebele_record(n: int, answer_num: int = 2) -> dict:
    return {
        "link": f"https://example.org/article{n}",
        "question_number": 1,
        "flores_passage": f"Passage number {n}.",
        "question": f"Question {n}?",
        "mc_answer1": "first",
        "mc_answer2": "second",
        "mc_answer3": "third",
        "mc_answer4": "fourth",
        "correct_answer_num": str(answer_num),
        "dialect": "x",
        "ds": "2023-05-03",
    }


@pytest.fixture
def belebele_dir(tmp_path):
    for lang in ("eng_Latn", "vie_Latn"):
        lines = [json.dumps(belebele_record(n)) for n in range(3)]
        (tmp_path / f"{lang}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path
