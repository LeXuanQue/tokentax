import pytest

from tokentax.corpus import ParallelCorpus, load_parallel_dir, load_sample


def _write(directory, name, lines):
    (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_parallel_dir_reads_aligned_files(tmp_path):
    _write(tmp_path, "eng_Latn.txt", ["a", "b"])
    _write(tmp_path, "vie_Latn.txt", ["x", "y"])

    corpus = load_parallel_dir(tmp_path)

    assert corpus.languages == ("eng_Latn", "vie_Latn")
    assert corpus.texts["vie_Latn"] == ("x", "y")


def test_load_parallel_dir_uses_text_before_first_dot_as_language(tmp_path):
    _write(tmp_path, "eng_Latn.devtest", ["a"])
    _write(tmp_path, "tha_Thai.devtest", ["b"])

    assert load_parallel_dir(tmp_path).languages == ("eng_Latn", "tha_Thai")


def test_load_parallel_dir_rejects_misaligned_files(tmp_path):
    _write(tmp_path, "eng_Latn.txt", ["a", "b"])
    _write(tmp_path, "vie_Latn.txt", ["x"])

    with pytest.raises(ValueError, match="line"):
        load_parallel_dir(tmp_path)


def test_load_parallel_dir_filters_languages(tmp_path):
    _write(tmp_path, "eng_Latn.txt", ["a"])
    _write(tmp_path, "vie_Latn.txt", ["x"])
    _write(tmp_path, "zho_Hans.txt", ["z"])

    corpus = load_parallel_dir(tmp_path, languages=["eng_Latn", "vie_Latn"])

    assert corpus.languages == ("eng_Latn", "vie_Latn")


def test_load_parallel_dir_rejects_unknown_requested_language(tmp_path):
    _write(tmp_path, "eng_Latn.txt", ["a"])

    with pytest.raises(ValueError, match="kor_Hang"):
        load_parallel_dir(tmp_path, languages=["kor_Hang"])


def test_load_parallel_dir_does_not_split_on_unicode_line_separator(tmp_path):
    _write(tmp_path, "eng_Latn.txt", ["a b"])

    assert load_parallel_dir(tmp_path).texts["eng_Latn"] == ("a b",)


def test_load_parallel_dir_strips_bom_and_crlf(tmp_path):
    (tmp_path / "eng_Latn.txt").write_bytes("﻿a\r\nb\r\n".encode())

    assert load_parallel_dir(tmp_path).texts["eng_Latn"] == ("a", "b")


def test_load_parallel_dir_rejects_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="no corpus files"):
        load_parallel_dir(tmp_path)


def test_load_parallel_dir_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_parallel_dir(tmp_path / "missing")


def test_corpus_texts_are_read_only():
    corpus = ParallelCorpus.from_mapping({"eng_Latn": ["a"]})

    with pytest.raises(TypeError):
        corpus.texts["vie_Latn"] = ("x",)  # type: ignore[index]


def test_load_sample_is_aligned_and_has_english_pivot():
    corpus = load_sample()

    assert "eng_Latn" in corpus.languages
    assert "vie_Latn" in corpus.languages
    lengths = {len(lines) for lines in corpus.texts.values()}
    assert len(lengths) == 1
    assert lengths.pop() >= 5
