import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from tokentax.analysis import (
    CompliantComparison,
    DatasetAudit,
    ReasoningComparison,
    StrategyAnalysis,
    analysis_markdown,
    analyze,
    audit_records,
    compare_compliant_reasoning,
    compare_reasoning_length,
    comparison_markdown,
    compliant_comparison_markdown,
    extract_reasoning,
    is_english_reasoning,
)
from tokentax.evaluate import CallRecord, append_record


def _rec(
    lang: str,
    strategy: str,
    output_text: str,
    *,
    expected: str = "B",
    predicted: str | None = "B",
    inp: int = 100,
    out: int = 50,
    item_id: str = "id1",
) -> CallRecord:
    return CallRecord(
        model="qwen2.5:1.5b",
        strategy=strategy,
        lang=lang,
        item_id=item_id,
        expected=expected,
        predicted=predicted,
        input_tokens=inp,
        output_tokens=out,
        output_text=output_text,
    )


def test_extract_reasoning_strips_answer_markers():
    text = "The passage says the bridge opened in 1998.\nANSWER: B"
    assert extract_reasoning(text) == "The passage says the bridge opened in 1998."


@pytest.mark.parametrize(
    "text",
    [
        "First point. ANSWER: **B**",
        "First point. **ANSWER: (C)**",
        "First point. ANSWER：[A].",
        "First point.\nANSWER: B\nNo wait, ANSWER: D",
    ],
)
def test_extract_reasoning_handles_variant_answer_markers(text):
    extracted = extract_reasoning(text)
    assert extracted.startswith("First point.")
    assert "ANSWER" not in extracted


@pytest.mark.parametrize("text", ["", "   ", "ANSWER: B", "B", " (C). ", "**D**", "ANSWER: (A)"])
def test_extract_reasoning_returns_empty_for_bare_answers(text):
    assert extract_reasoning(text) == ""


def test_extract_reasoning_keeps_truncated_output_without_answer_marker():
    truncated = "The passage mentions that the treaty was signed"
    assert extract_reasoning(truncated) == truncated


@pytest.mark.parametrize(
    "text",
    [
        "It is B.\nANSWER: B",
        (
            "Step 1: The passage explains that the experiment failed because the samples "
            "were contaminated before analysis.\nStep 2: Therefore, option B is correct.\n"
            "ANSWER: B"
        ),
        "The passage mentions 'Hà Nội là thủ đô' and confirms that B is right.\nANSWER: B",
        "The text states '東京は日本の首都です', which supports choice C.\nANSWER: C",
        "The passage says the experiment was not completed before winter",
    ],
)
def test_is_english_reasoning_detects_english(text):
    assert is_english_reasoning(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "ANSWER: B",
        "  C  ",
        "Option B",
        "12345",
    ],
)
def test_is_english_reasoning_returns_false_for_non_reasoning(text):
    assert is_english_reasoning(text) is False


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        (
            "arb_Arab",
            "النص يذكر أن المدينة تأسست في القرن التاسع عشر، لذا الإجابة الصحيحة هي ب.\nANSWER: B",
        ),
        (
            "hin_Deva",
            "अनुच्छेद के अनुसार यह घटना 1995 में हुई थी, इसलिए सही उत्तर विकल्प B है।\nANSWER: B",
        ),
        (
            "jpn_Jpan",
            "本文によると、この計画は翌年に延期されたため、正しい選択肢はBです。\nANSWER: B",
        ),
        (
            "kor_Hang",
            "지문에 따르면 연구진은 두 번째 가설을 기각했으므로 정답은 B입니다.\nANSWER: B",
        ),
        (
            "rus_Cyrl",
            "В тексте прямо указано, что экспедиция началась весной, поэтому подходит вариант B.\n"
            "ANSWER: B",
        ),
        (
            "tha_Thai",
            "จากบทความ การทดลองล้มเหลวเนื่องจากอุณหภูมิสูงเกินไป ดังนั้นคำตอบที่ถูกต้องคือ B\nANSWER: B",
        ),
        (
            "zho_Hans",
            "根据段落内容，作者认为这项政策未能解决根本问题，因此应选 B。\nANSWER: B",
        ),
    ],
)
def test_is_english_reasoning_rejects_non_latin_native_reasoning(lang, text):
    assert is_english_reasoning(text) is False


def test_is_english_reasoning_rejects_non_latin_with_english_proper_nouns():
    text = (
        "根据文章，UNESCO 和 New York Times 在 2020 年发布了联合报告，因此选项 B 正确。\nANSWER: B"
    )
    assert is_english_reasoning(text) is False


def test_is_english_reasoning_rejects_vietnamese_nfc_and_nfd():
    nfc = (
        "Đoạn văn cho biết cây cầu được xây dựng vào năm 1998 để nối liền hai bờ sông, "
        "vì vậy lựa chọn B là chính xác.\nANSWER: B"
    )
    nfd = unicodedata.normalize("NFD", nfc)
    assert is_english_reasoning(nfc) is False
    assert is_english_reasoning(nfd) is False


def test_is_english_reasoning_rejects_french_nfc_and_nfd_with_short_collisions():
    nfc = (
        "Selon le texte, on peut observer une augmentation rapide, donc cette option "
        "ou la question précédente montre que la réponse correcte est B.\nANSWER: B"
    )
    nfd = unicodedata.normalize("NFD", nfc)
    assert is_english_reasoning(nfc) is False
    assert is_english_reasoning(nfd) is False


def test_is_english_reasoning_rejects_indonesian_ascii_reasoning():
    text = (
        "Berdasarkan bacaan tersebut, pernyataan yang benar adalah bahwa penelitian "
        "ini dilakukan selama dua tahun sebelum laporan diterbitkan.\nANSWER: B"
    )
    assert is_english_reasoning(text) is False


def test_is_english_reasoning_rejects_vietnamese_quoting_english_title():
    text = (
        "Đoạn văn đề cập đến bài báo trên tờ The New York Times về cuộc triển lãm nghệ thuật "
        "được tổ chức tại bảo tàng quốc gia.\nANSWER: B"
    )
    assert is_english_reasoning(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "根据文章的第一段，我们可以看出作者",
        "Đoạn văn cho biết tác giả đã quyết định rời khỏi thành phố trước khi mùa đông",
    ],
)
def test_is_english_reasoning_handles_truncated_non_english_output(text):
    assert is_english_reasoning(text) is False


def test_analyze_empty_returns_empty_tuple():
    assert analyze([]) == ()


def test_analyze_groups_sorts_and_computes_metrics():
    records = [
        _rec(
            "vie_Latn",
            "custom_strategy",
            "The passage shows B is right.\nANSWER: B",
            inp=90,
            out=30,
        ),
        _rec("vie_Latn", "direct", "ANSWER: B", inp=80, out=5, item_id="id1"),
        _rec(
            "vie_Latn",
            "direct",
            "ANSWER: A",
            predicted="A",
            inp=80,
            out=5,
            item_id="id2",
        ),
        _rec(
            "vie_Latn",
            "english_instructions",
            "The passage says this option is correct.\nANSWER: B",
            inp=100,
            out=40,
            item_id="id1",
        ),
        _rec(
            "vie_Latn",
            "english_instructions",
            "Đoạn văn nói rõ đây là phương án đúng.\nANSWER: B",
            inp=120,
            out=60,
            item_id="id2",
        ),
        _rec(
            "vie_Latn",
            "native",
            "The text clearly explains why B is true",
            predicted=None,
            inp=110,
            out=1024,
            item_id="id1",
        ),
        _rec(
            "arb_Arab",
            "native",
            "النص يوضح أن الخيار الصحيح هو ب.\nANSWER: B",
            inp=150,
            out=70,
            item_id="id1",
        ),
    ]

    rows = analyze(records)

    assert [(r.lang, r.strategy) for r in rows] == [
        ("arb_Arab", "native"),
        ("vie_Latn", "native"),
        ("vie_Latn", "english_instructions"),
        ("vie_Latn", "direct"),
        ("vie_Latn", "custom_strategy"),
    ]

    arb_native, vie_native, vie_en_inst, vie_direct, vie_custom = rows
    assert arb_native == StrategyAnalysis(
        lang="arb_Arab",
        strategy="native",
        n=1,
        accuracy=1.0,
        mean_input=150.0,
        mean_output=70.0,
        parse_failures=0,
        english_reasoning_count=0,
    )
    assert vie_native.parse_failures == 1
    assert vie_native.parse_failure_rate == pytest.approx(1.0)
    assert vie_native.accuracy == pytest.approx(0.0)
    assert vie_native.english_reasoning_count == 1
    assert vie_native.english_reasoning_rate == pytest.approx(1.0)
    assert vie_native.mean_total == pytest.approx(1134.0)

    assert vie_en_inst.n == 2
    assert vie_en_inst.accuracy == pytest.approx(1.0)
    assert vie_en_inst.mean_input == pytest.approx(110.0)
    assert vie_en_inst.mean_output == pytest.approx(50.0)
    assert vie_en_inst.english_reasoning_count == 1
    assert vie_en_inst.english_reasoning_rate == pytest.approx(0.5)

    assert vie_direct.accuracy == pytest.approx(0.5)
    assert vie_direct.english_reasoning_count == 0
    assert vie_direct.english_reasoning_rate == pytest.approx(0.0)

    assert vie_custom.english_reasoning_count == 1


def test_strategy_analysis_zero_n_rates_return_zero():
    empty = StrategyAnalysis("vie_Latn", "native", 0, 0.0, 0.0, 0.0, 0, 0)
    assert empty.english_reasoning_rate == 0.0
    assert empty.parse_failure_rate == 0.0


def test_analysis_markdown_renders_table_and_handles_empty():
    assert analysis_markdown([]) == (
        "| Language | Strategy | n | Accuracy | Input | Output | Parse fail | English reasoning |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|\n"
    )

    row = StrategyAnalysis(
        lang="vie_Latn",
        strategy="english_instructions",
        n=20,
        accuracy=0.75,
        mean_input=248.4,
        mean_output=112.6,
        parse_failures=2,
        english_reasoning_count=15,
    )
    table = analysis_markdown([row])
    lines = table.splitlines()
    assert len(lines) == 3
    assert lines[0] == (
        "| Language | Strategy | n | Accuracy | Input | Output | Parse fail | English reasoning |"
    )
    assert lines[1] == "|---|---|---:|---:|---:|---:|---:|---:|"
    assert lines[2] == "| vie_Latn | english_instructions | 20 | 75.0% | 248 | 113 | 2 | 75.0% |"


@pytest.mark.parametrize(
    "text",
    [
        "Theo đoạn văn, máy in mới rất to so với mẫu cũ.\nANSWER: B",
        "Theo doan van, so voi phuong an A thi phuong an B dung hon, vi vay chon B.\nANSWER: B",
        (
            "Theo đoạn văn, cụm từ 'in the world' xuất hiện trong bài viết nên "
            "đáp án đúng là B.\nANSWER: B"
        ),
    ],
)
def test_is_english_reasoning_rejects_vietnamese_with_ascii_collisions(text):
    assert is_english_reasoning(text) is False


def test_is_english_reasoning_detects_mixed_vietnamese_start_then_english():
    text = (
        "Đoạn văn nói về năm 1995. Therefore, based on the passage, choice B is correct "
        "because it matches the date.\nANSWER: B"
    )
    assert is_english_reasoning(text) is True


def test_compare_reasoning_length_and_markdown():
    rows = [
        StrategyAnalysis("vie_Latn", "native", 20, 0.7, 250.0, 90.0, 0, 1),
        StrategyAnalysis("vie_Latn", "english_reasoning", 20, 0.8, 240.0, 120.0, 0, 19),
        StrategyAnalysis("zho_Hans", "native", 20, 0.75, 200.0, 150.0, 0, 0),
        StrategyAnalysis("zho_Hans", "english_reasoning", 20, 0.8, 195.0, 100.0, 0, 20),
        StrategyAnalysis("arb_Arab", "native", 20, 0.5, 260.0, 110.0, 1, 0),
        StrategyAnalysis("kor_Hang", "native", 20, 0.6, 240.0, 80.0, 0, 0),
        StrategyAnalysis("kor_Hang", "english_reasoning", 20, 0.6, 230.0, 0.0, 0, 0),
    ]

    comparisons = compare_reasoning_length(rows)

    assert comparisons == (
        ReasoningComparison("kor_Hang", 80.0, 0.0, 0.0, 0.0),
        ReasoningComparison("vie_Latn", 90.0, 120.0, 0.05, 0.95),
        ReasoningComparison("zho_Hans", 150.0, 100.0, 0.0, 1.0),
    )
    assert comparisons[0].native_vs_english_pct is None
    assert comparisons[1].native_vs_english_pct == pytest.approx(-25.0)
    assert comparisons[2].native_vs_english_pct == pytest.approx(50.0)

    md = comparison_markdown(comparisons)
    lines = md.splitlines()
    assert lines[0] == (
        "| Language | Native output | English output | Native vs English | "
        "Native % EN | English % EN |"
    )
    assert "| kor_Hang | 80 | 0 | - | 0.0% | 0.0% |" in lines
    assert "| vie_Latn | 90 | 120 | -25% | 5.0% | 95.0% |" in lines
    assert "| zho_Hans | 150 | 100 | +50% | 0.0% | 100.0% |" in lines


def _script_path() -> Path:
    return Path(__file__).resolve().parent.parent / "scripts" / "analyze_strategies.py"


def test_analyze_strategies_script_prints_tables_and_filters_langs(tmp_path):
    jsonl = tmp_path / "run.jsonl"
    samples = [
        _rec(
            "vie_Latn",
            "native",
            "Đoạn văn nói rõ đây là phương án đúng.\nANSWER: B",
            out=80,
            item_id="1",
        ),
        _rec(
            "vie_Latn",
            "english_reasoning",
            "The passage clearly shows option B is right.\nANSWER: B",
            out=100,
            item_id="1",
        ),
        _rec(
            "zho_Hans",
            "native",
            "根据段落内容，正确选项是B。\nANSWER: B",
            out=60,
            item_id="1",
        ),
    ]
    for record in samples:
        append_record(jsonl, record)

    full = subprocess.run(
        [sys.executable, str(_script_path()), str(jsonl)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert full.returncode == 0
    assert "| vie_Latn | native | 1 | 100.0% | 100 | 80 | 0 | 0.0% |" in full.stdout
    assert "| vie_Latn | english_reasoning | 1 | 100.0% | 100 | 100 | 0 | 100.0% |" in full.stdout
    assert "| zho_Hans | native | 1 | 100.0% | 100 | 60 | 0 | 0.0% |" in full.stdout
    assert "| Language | Native output | English output |" in full.stdout
    assert "| vie_Latn | 80 | 100 | -20% | 0.0% | 100.0% |" in full.stdout

    filtered = subprocess.run(
        [sys.executable, str(_script_path()), str(jsonl), "--langs", "vie_Latn"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert filtered.returncode == 0
    assert "vie_Latn" in filtered.stdout
    assert "zho_Hans" not in filtered.stdout


def test_analyze_strategies_script_errors_on_missing_file(tmp_path):
    missing = tmp_path / "does_not_exist.jsonl"
    result = subprocess.run(
        [sys.executable, str(_script_path()), str(missing)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "file not found" in result.stderr


def test_audit_records_handles_empty_balanced_duplicates_and_unbalanced():
    empty = audit_records([])
    assert empty == DatasetAudit(0, 0, 0, (), ())
    assert empty.is_balanced is False

    balanced = audit_records(
        [
            _rec("vie_Latn", "native", "Đoạn văn nói rõ đây là B.\nANSWER: B", item_id="1"),
            _rec("vie_Latn", "direct", "ANSWER: B", item_id="1"),
            _rec("zho_Hans", "native", "根据段落，答案是B。\nANSWER: B", item_id="1"),
            _rec("zho_Hans", "direct", "ANSWER: B", item_id="1"),
        ]
    )
    assert balanced.total == 4
    assert balanced.unique_keys == 4
    assert balanced.duplicates == 0
    assert balanced.counts_by_lang == (("vie_Latn", 2), ("zho_Hans", 2))
    assert balanced.counts_by_strategy == (("native", 2), ("direct", 2))
    assert balanced.is_balanced is True

    duplicated = audit_records(
        [
            _rec("vie_Latn", "native", "Đoạn văn nói rõ đây là B.\nANSWER: B", item_id="1"),
            _rec("vie_Latn", "native", "Đoạn văn nói rõ đây là B.\nANSWER: B", item_id="1"),
        ]
    )
    assert duplicated.duplicates == 1
    assert duplicated.is_balanced is False

    unbalanced = audit_records(
        [
            _rec("vie_Latn", "native", "Đoạn văn nói rõ đây là B.\nANSWER: B", item_id="1"),
            _rec("vie_Latn", "native", "Đoạn văn nói rõ đây là B.\nANSWER: B", item_id="2"),
            _rec("zho_Hans", "native", "根据段落，答案是B。\nANSWER: B", item_id="1"),
        ]
    )
    assert unbalanced.duplicates == 0
    assert unbalanced.is_balanced is False


def test_compare_compliant_reasoning_and_markdown():
    records = [
        _rec(
            "vie_Latn",
            "native",
            "Đoạn văn nói rõ đây là phương án đúng.\nANSWER: B",
            out=80,
            item_id="1",
        ),
        _rec(
            "vie_Latn",
            "native",
            "The passage clearly shows option B is right.\nANSWER: B",
            out=120,
            item_id="2",
        ),
        _rec(
            "vie_Latn",
            "english_reasoning",
            "The passage states option B is correct because it matches.\nANSWER: B",
            out=100,
            item_id="1",
        ),
        _rec(
            "vie_Latn",
            "english_reasoning",
            "The text explains that option B is true.\nANSWER: B",
            out=100,
            item_id="2",
        ),
        _rec(
            "zho_Hans",
            "native",
            "The passage explains why B is right.\nANSWER: B",
            out=90,
            item_id="1",
        ),
        _rec(
            "zho_Hans",
            "english_reasoning",
            "根据段落内容，选项B是正确的。\nANSWER: B",
            out=70,
            item_id="1",
        ),
    ]

    comparisons = compare_compliant_reasoning(records)

    assert comparisons == (
        CompliantComparison("vie_Latn", 2, 1, 80.0, 2, 2, 100.0),
        CompliantComparison("zho_Hans", 1, 0, None, 1, 0, None),
    )
    assert comparisons[0].compliant_vs_english_pct == pytest.approx(-20.0)
    assert comparisons[1].compliant_vs_english_pct is None

    md = compliant_comparison_markdown(comparisons)
    lines = md.splitlines()
    assert lines[0] == (
        "| Language | Native compliant | Native output | "
        "English compliant | English output | Compliant Δ |"
    )
    assert "| vie_Latn | 1/2 | 80 | 2/2 | 100 | -20% |" in lines
    assert "| zho_Hans | 0/1 | - | 0/1 | - | - |" in lines


def test_analyze_strategies_script_writes_utf8_out_audit_and_stderr_note(tmp_path):
    jsonl = tmp_path / "run.jsonl"
    out_md = tmp_path / "reports" / "summary.md"
    records = [
        _rec(
            "vie_Latn",
            "native",
            "Đoạn văn nói rõ đây là phương án đúng.\nANSWER: B",
            out=80,
            item_id="1",
        ),
        _rec(
            "vie_Latn",
            "native",
            "The passage clearly says option B is right",
            predicted=None,
            out=200,
            item_id="2",
        ),
        _rec(
            "vie_Latn",
            "english_reasoning",
            "The text shows choice B is correct.\nANSWER: B",
            out=100,
            item_id="1",
        ),
        _rec(
            "vie_Latn",
            "english_reasoning",
            "Đoạn văn nói rõ đây là đáp án đúng.\nANSWER: B",
            out=75,
            item_id="2",
        ),
        _rec(
            "vie_Latn",
            "english_reasoning",
            "Đoạn văn nói rõ đây là đáp án đúng.\nANSWER: B",
            out=75,
            item_id="2",
        ),
    ]
    for record in records:
        append_record(jsonl, record)

    result = subprocess.run(
        [
            sys.executable,
            str(_script_path()),
            str(jsonl),
            "--audit-lang",
            "vie_Latn",
            "-o",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout == ""
    assert "duplicates=1" in result.stderr
    written = out_md.read_text(encoding="utf-8")
    assert "| Language | Strategy | n | Accuracy |" in written
    assert "| Language | Native output | English output |" in written
    assert "| Language | Native compliant | Native output |" in written
    assert "### Audit: vie_Latn" in written
    assert "[native 2] (parse_fail, english_reasoning):" in written
    assert "[english_reasoning 2] (non_english_reasoning):" in written
    assert "Đoạn văn nói rõ đây là đáp án đúng." in written
