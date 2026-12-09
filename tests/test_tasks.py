import pytest
from conftest import belebele_record

from tokentax.tasks import load_belebele, parse_belebele_record


def test_parse_belebele_record_maps_fields_and_answer_letter():
    item = parse_belebele_record(belebele_record(7, answer_num=3), "vie_Latn")

    assert item.item_id == "https://example.org/article7#1"
    assert item.lang == "vie_Latn"
    assert item.passage == "Passage number 7."
    assert item.question == "Question 7?"
    assert item.options == ("first", "second", "third", "fourth")
    assert item.answer == "C"


def test_parse_belebele_record_rejects_missing_field():
    record = belebele_record(1)
    del record["mc_answer4"]

    with pytest.raises(ValueError, match="mc_answer4"):
        parse_belebele_record(record, "vie_Latn")


def test_parse_belebele_record_rejects_out_of_range_answer():
    with pytest.raises(ValueError, match="correct_answer_num"):
        parse_belebele_record(belebele_record(1, answer_num=5), "vie_Latn")


def test_load_belebele_reads_language_file_with_limit(belebele_dir):
    items = load_belebele(belebele_dir, "vie_Latn", limit=2)

    assert len(items) == 2
    assert all(item.lang == "vie_Latn" for item in items)


def test_load_belebele_reports_missing_language(belebele_dir):
    with pytest.raises(FileNotFoundError, match="tha_Thai"):
        load_belebele(belebele_dir, "tha_Thai")


def test_load_belebele_reports_bad_json_with_line_number(tmp_path):
    (tmp_path / "vie_Latn.jsonl").write_text("{not json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        load_belebele(tmp_path, "vie_Latn")


def test_load_belebele_limit_selects_same_questions_regardless_of_file_order(tmp_path):
    import json

    from conftest import belebele_record

    records = [belebele_record(n) for n in range(5)]
    (tmp_path / "vie_Latn.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    (tmp_path / "tha_Thai.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reversed(records)), encoding="utf-8"
    )

    vie = [i.item_id for i in load_belebele(tmp_path, "vie_Latn", limit=2)]
    tha = [i.item_id for i in load_belebele(tmp_path, "tha_Thai", limit=2)]

    assert vie == tha
