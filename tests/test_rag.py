import pytest

from tokentax.cli import main
from tokentax.rag import pack_rag_context, split_vietnamese_sentences
from tokentax.tokenizers import Utf8ByteCounter


def test_split_vietnamese_sentences_preserves_abbreviations_and_numbering():
    text = (
        "ThS. Nguyễn Văn A công tác tại TP.HCM và TP. Hà Nội. "
        "Tỷ lệ tăng trưởng đạt 3.5 lần.\n"
        "Điều 1. Phạm vi áp dụng cho khách hàng cá nhân. "
        "Điều 2. Thời hạn bảo hành là 12 tháng."
    )

    sentences = split_vietnamese_sentences(text)

    assert sentences == (
        "ThS. Nguyễn Văn A công tác tại TP.HCM và TP. Hà Nội.",
        "Tỷ lệ tăng trưởng đạt 3.5 lần.",
        "Điều 1. Phạm vi áp dụng cho khách hàng cá nhân.",
        "Điều 2. Thời hạn bảo hành là 12 tháng.",
    )


def test_pack_rag_context_selects_relevant_vietnamese_sentences_within_budget():
    overlap = "áp dụng cho tất cả đơn hàng mua trực tuyến trên toàn quốc"
    chunks = [
        (
            f"Điều 1. Chính sách vận chuyển {overlap}. "
            "Phí giao hàng tiêu chuẩn là 30.000 đồng cho đơn hàng nội thành Hà Nội. "
            "Thời gian giao hàng dự kiến từ 2 đến 4 ngày làm việc tùy khu vực."
        ),
        (
            f"{overlap}. "
            "Điều 2. Chính sách bảo hành và hoàn tiền áp dụng trong 30 ngày kể từ ngày nhận hàng. "
            "Khách hàng được hoàn tiền 100% nếu sản phẩm bị lỗi kỹ thuật do nhà sản xuất."
        ),
        (
            "Thông tin lịch sử thành lập công ty từ năm 2010 tại TP.HCM. "
            "Trụ sở chính hiện có ba tầng văn phòng và khu vực căng tin cho nhân viên."
        ),
    ]

    report = pack_rag_context(
        "chính sách bảo hành hoàn tiền thế nào?",
        chunks,
        max_tokens=280,
    )

    assert report.tokens_after <= 280
    assert report.chunks_in == 3
    assert report.chunks_after_dedupe == 3
    assert report.savings_pct > 30.0
    assert "bảo hành và hoàn tiền" in report.text
    assert "hoàn tiền 100%" in report.text
    assert "căng tin cho nhân viên" not in report.text


def test_pack_rag_context_supports_neighbor_window_and_fallback_order():
    chunks = [
        "Câu một giới thiệu sản phẩm mới.\nCâu hai nêu mức hoàn tiền 100%.\nCâu ba ghi địa chỉ."
    ]
    report = pack_rag_context(
        "hoàn tiền",
        chunks,
        max_tokens=400,
        neighbor_window=1,
    )
    assert "Câu một giới thiệu" in report.text
    assert "Câu hai nêu mức hoàn tiền" in report.text
    assert "Câu ba ghi địa chỉ" in report.text

    fallback = pack_rag_context(
        "không liên quan hoàn toàn",
        ["Câu đầu tiên rất ngắn.", "Câu thứ hai dài hơn nhiều để kiểm tra ngân sách."],
        max_tokens=45,
        counter=Utf8ByteCounter(),
    )
    assert fallback.text == "Câu đầu tiên rất ngắn."
    assert fallback.sentences_kept == 1


def test_pack_rag_context_validates_bounds():
    with pytest.raises(ValueError, match="max_tokens"):
        pack_rag_context("q", ["a"], max_tokens=0)
    with pytest.raises(ValueError, match="neighbor_window"):
        pack_rag_context("q", ["a"], max_tokens=10, neighbor_window=-1)


def test_cli_rag_prunes_file_and_prints_stats(tmp_path, capsys):
    doc = tmp_path / "policy.txt"
    out = tmp_path / "packed.txt"
    doc.write_text(
        "Giới thiệu chung về công ty và đội ngũ nhân sự tại văn phòng.\n\n"
        "Quy định bảo hành: sản phẩm điện tử được bảo hành miễn phí 24 tháng.\n\n"
        "Thực đơn bữa trưa và lịch sinh hoạt câu lạc bộ cuối tuần của nhân viên.\n",
        encoding="utf-8",
    )

    code = main(
        [
            "rag",
            str(doc),
            "--query",
            "thời gian bảo hành sản phẩm điện tử",
            "--max-tokens",
            "150",
            "-o",
            str(out),
        ]
    )
    assert code == 0
    assert "bảo hành miễn phí 24 tháng" in out.read_text(encoding="utf-8")
    assert "saved" in capsys.readouterr().err

    stats_code = main(
        [
            "rag",
            str(doc),
            "--query",
            "bảo hành",
            "--max-tokens",
            "150",
            "--stats",
        ]
    )
    assert stats_code == 0
    assert "sentences 1/3" in capsys.readouterr().out
