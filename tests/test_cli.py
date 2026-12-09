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
