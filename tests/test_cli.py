import unicodedata

from tokentax.cli import main


def test_cli_measure_sample_with_byte_baseline(capsys):
    code = main(["measure", "--corpus", "sample", "-t", "bytes"])

    out = capsys.readouterr().out
    assert code == 0
    assert "| Language | bytes |" in out
    assert "vie_Latn" in out


def test_cli_measure_csv_output(capsys):
    code = main(["measure", "--corpus", "sample", "-t", "bytes", "--format", "csv"])

    assert code == 0
    assert capsys.readouterr().out.startswith("tokenizer,lang,")


def test_cli_measure_unknown_pivot_returns_error(capsys):
    code = main(["measure", "--corpus", "sample", "-t", "bytes", "--pivot", "xxx_Xxxx"])

    assert code == 2
    assert "pivot" in capsys.readouterr().err


def test_cli_inspect_flags_nfd_file(tmp_path, capsys):
    path = tmp_path / "doc.txt"
    path.write_text(unicodedata.normalize("NFD", "Tiếng Việt"), encoding="utf-8")

    code = main(["inspect", str(path)])

    assert code == 1
    assert "not NFC" in capsys.readouterr().out


def test_cli_inspect_clean_file_passes(tmp_path, capsys):
    path = tmp_path / "doc.txt"
    path.write_text("Tiếng Việt", encoding="utf-8")

    assert main(["inspect", str(path)]) == 0
    assert "OK" in capsys.readouterr().out


def test_cli_normalize_writes_nfc_output(tmp_path):
    source = tmp_path / "in.txt"
    target = tmp_path / "out.txt"
    source.write_text(unicodedata.normalize("NFD", "Việt​"), encoding="utf-8")

    code = main(["normalize", str(source), "-o", str(target)])

    assert code == 0
    assert target.read_text(encoding="utf-8") == "Việt"


def test_cli_demo_inline_text_and_ask_dry_run(tmp_path, capsys):
    assert main(["demo"]) == 0
    demo_out = capsys.readouterr().out
    assert "1. Input optimization" in demo_out
    assert "2. Vietnamese RAG pruning" in demo_out
    assert "3. Prompt cache check" in demo_out
    assert "4. Effective Vietnamese pricing" in demo_out

    assert (
        main(
            [
                "optimize",
                "--text",
                "QUYẾT ĐỊNH VỀ VIỆC   MỚI…",
                "--normalize-caps",
                "--stats",
            ]
        )
        == 0
    )
    assert "caps_normalized=1" in capsys.readouterr().out

    assert main(["cache-check", "--text", "Bạn là trợ lý tiếng Việt."]) == 0
    assert "OK" in capsys.readouterr().out
    assert main(["cache-check", "--text", "request_id=123\nBạn là trợ lý."]) == 1
    assert "dynamic_kv" in capsys.readouterr().out

    ctx = tmp_path / "policy.txt"
    ctx.write_text(
        "Lịch sử công ty tại TP.HCM.\n\nĐiều 2. Bảo hành 24 tháng và hoàn tiền 100%.\n",
        encoding="utf-8",
    )
    code = main(
        [
            "ask",
            "thời hạn bảo hành?",
            "--context",
            str(ctx),
            "--max-context-tokens",
            "120",
            "--dry-run",
        ]
    )
    ask_out = capsys.readouterr().out
    assert code == 0
    assert "[system]" in ask_out
    assert "Bảo hành 24 tháng" in ask_out
    assert "dry-run" in ask_out


def test_vietnamese_quickstart_example_runs():
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "examples" / "vietnamese_quickstart.py"
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == 0
    assert "1. Optimize:" in result.stdout
    assert "2. RAG:" in result.stdout
    assert "5. Client stats:" in result.stdout
