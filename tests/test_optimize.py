import json
import unicodedata

import pytest

from tokentax.cli import main
from tokentax.optimize import (
    compact_json_array,
    concise_vietnamese_prompt,
    dedupe_chunks,
    optimize_text,
    optimize_with_report,
)


def test_optimize_fixes_vietnamese_nfd_invisibles_punctuation_and_whitespace():
    raw = (
        unicodedata.normalize("NFD", "Tiếng\u200b  Việt\u00a0“chuẩn”\t\t—   nhanh…   ")
        + "\n\n\n\n"
        + "  Giữ thụt đầu dòng   và   khoảng   trắng.\n"
    )

    report = optimize_with_report(raw)

    assert report.nfd_fixed is True
    assert report.invisibles_removed == 1
    assert report.punctuation_normalized == 5
    assert report.whitespace_collapsed >= 4
    assert report.tokens_saved > 0
    assert report.savings_pct > 0
    assert report.text == (
        'Tiếng Việt "chuẩn" - nhanh...\n\n  Giữ thụt đầu dòng và khoảng trắng.\n'
    )


def test_optimize_preserves_fenced_code_blocks_verbatim():
    raw = (
        "Đoạn   văn   thường.\n"
        "```python\n"
        "def   keep_spacing():\n"
        "    return “ignored”  #   two spaces\n"
        "\n\n"
        "```\n"
        "Kết   thúc.\n"
    )

    result = optimize_text(raw)

    assert "def   keep_spacing():\n    return “ignored”  #   two spaces\n\n\n" in result
    assert "Đoạn văn thường." in result
    assert "Kết thúc." in result


def test_optimize_detects_and_optionally_normalizes_vietnamese_all_caps():
    raw = (
        "## QUYẾT ĐỊNH VỀ VIỆC BAN HÀNH\n"
        "API JSON HTTP REST\n"
        "TP.HCM\n"
        "ĐIỀU 1: QUY ĐỊNH CHUNG VỀ HỒ SƠ\n"
    )

    report_keep = optimize_with_report(raw, normalize_caps=False)
    assert report_keep.all_caps_lines == 2
    assert report_keep.caps_normalized == 0
    assert "QUYẾT ĐỊNH VỀ VIỆC BAN HÀNH" in report_keep.text
    assert "API JSON HTTP REST" in report_keep.text

    report_fix = optimize_with_report(raw, normalize_caps=True)
    assert report_fix.all_caps_lines == 2
    assert report_fix.caps_normalized == 2
    assert "## Quyết định về việc ban hành" in report_fix.text
    assert "Điều 1: quy định chung về hồ sơ" in report_fix.text
    assert "API JSON HTTP REST" in report_fix.text
    assert "TP.HCM" in report_fix.text


def test_compact_json_array_converts_flat_objects_to_tsv():
    raw = json.dumps(
        [
            {"tinh": "Hà Nội", "dan_so": 8500000},
            {"tinh": "Đà Nẵng", "dan_so": 1200000},
        ],
        ensure_ascii=False,
        indent=2,
    )

    tsv = compact_json_array(raw)

    assert tsv == "tinh\tdan_so\nHà Nội\t8500000\nĐà Nẵng\t1200000"


@pytest.mark.parametrize(
    "raw",
    [
        '[{"a": "line1\\nline2"}, {"a": "ok"}]',
        '[{"nested": {"x": 1}}, {"nested": {"x": 2}}]',
        '[{"only_one": 1}]',
        "not json",
    ],
)
def test_compact_json_array_skips_unsafe_or_non_tabular_inputs(raw):
    assert compact_json_array(raw) is None


def test_optimize_compacts_standalone_and_fenced_json_when_enabled():
    fenced = (
        "Danh sách:\n"
        "```json\n"
        '[\n  {"ma": "HN", "ten": "Hà Nội"},\n  {"ma": "SG", "ten": "TP.HCM"}\n]\n'
        "```\n"
    )

    disabled = optimize_with_report(fenced, compact_json=False)
    assert disabled.json_compacted == 0
    assert "```json" in disabled.text

    enabled = optimize_with_report(fenced, compact_json=True)
    assert enabled.json_compacted == 1
    assert "ma\tten\nHN\tHà Nội\nSG\tTP.HCM" in enabled.text
    assert "```json" not in enabled.text

    standalone = '[{"k": "Việt", "v": 1}, {"k": "Nam", "v": 2}]\n'
    standalone_report = optimize_with_report(standalone, compact_json=True)
    assert standalone_report.json_compacted == 1
    assert standalone_report.text == "k\tv\nViệt\t1\nNam\t2\n"


def test_dedupe_chunks_drops_empty_duplicates_and_trims_overlap():
    overlap = "áp dụng cho mọi tổ chức và cá nhân tại Việt Nam"
    chunks = [
        "   ",
        f"Điều 1. Quy định chung {overlap}.",
        f"{overlap}. Điều 2. Trách nhiệm thi hành.",
        f"Điều 1. Quy định chung {overlap}.",
    ]

    result = dedupe_chunks(chunks, min_overlap=20)

    assert result == (
        f"Điều 1. Quy định chung {overlap}.",
        "Điều 2. Trách nhiệm thi hành.",
    )


def test_concise_vietnamese_prompt_returns_instructions_and_validates_style():
    assert "tiếng Việt" in concise_vietnamese_prompt("concise")
    assert "gạch đầu dòng" in concise_vietnamese_prompt("bullets")
    assert "JSON" in concise_vietnamese_prompt("json")
    assert "không giải thích" in concise_vietnamese_prompt("direct")

    with pytest.raises(ValueError, match="Unknown style"):
        concise_vietnamese_prompt("verbose")  # type: ignore[arg-type]


def test_cli_optimize_writes_file_and_prints_stats(tmp_path, capsys):
    src = tmp_path / "raw.txt"
    out = tmp_path / "clean.txt"
    src.write_text(
        unicodedata.normalize("NFD", "QUYẾT ĐỊNH VỀ VIỆC\u200b  MỚI\n"),
        encoding="utf-8",
    )

    code = main(["optimize", str(src), "--normalize-caps", "-o", str(out)])

    assert code == 0
    assert out.read_text(encoding="utf-8") == "Quyết định về việc mới\n"
    assert "saved" in capsys.readouterr().err

    stats_code = main(["optimize", str(src), "--normalize-caps", "--stats"])
    assert stats_code == 0
    stdout = capsys.readouterr().out
    assert "all_caps_lines=1" in stdout
    assert "caps_normalized=1" in stdout
