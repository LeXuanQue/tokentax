from tokentax.cli import main


def test_strategies_dry_run_prints_input_token_table(belebele_dir, capsys):
    code = main(
        [
            "strategies",
            "--data",
            str(belebele_dir),
            "--langs",
            "vie_Latn",
            "--dry-run",
            "-t",
            "bytes",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "english_instructions" in out
    assert "Accuracy" not in out


def test_strategies_writes_and_resumes_from_jsonl(belebele_dir, tmp_path, capsys):
    out_file = tmp_path / "run.jsonl"
    args = [
        "strategies",
        "--data",
        str(belebele_dir),
        "--langs",
        "vie_Latn",
        "--dry-run",
        "-t",
        "bytes",
        "--strategies",
        "direct",
        "--out",
        str(out_file),
    ]

    assert main(args) == 0
    first = out_file.read_text(encoding="utf-8").count("\n")
    assert main(args) == 0
    second = out_file.read_text(encoding="utf-8").count("\n")

    assert first == 3
    assert second == 3
    assert "3 already done" in capsys.readouterr().err


def test_strategies_requires_model_or_dry_run(belebele_dir, capsys):
    code = main(["strategies", "--data", str(belebele_dir), "--langs", "vie_Latn"])

    assert code == 2
    assert "--model" in capsys.readouterr().err


def test_strategies_rejects_unknown_strategy(belebele_dir, capsys):
    code = main(
        [
            "strategies",
            "--data",
            str(belebele_dir),
            "--langs",
            "vie_Latn",
            "--dry-run",
            "--strategies",
            "telepathy",
        ]
    )

    assert code == 2
