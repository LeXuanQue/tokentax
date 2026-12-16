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


def test_strategies_supports_native_concise_and_native_direct_dry_run(belebele_dir, capsys):
    code = main(
        [
            "strategies",
            "--data",
            str(belebele_dir),
            "--langs",
            "vie_Latn",
            "--strategies",
            "native",
            "native_concise",
            "native_direct",
            "--dry-run",
            "-t",
            "bytes",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "native_concise" in out
    assert "native_direct" in out


def test_strategies_provider_preset_uses_provider_env_var(belebele_dir, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    code = main(
        [
            "strategies",
            "--data",
            str(belebele_dir),
            "--langs",
            "vie_Latn",
            "--provider",
            "gemini",
            "--model",
            "gemini-2.5-flash",
        ]
    )

    assert code == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err
