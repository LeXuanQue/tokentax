"""Line-aligned parallel corpora: one file per language, line i is the same sentence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class ParallelCorpus:
    texts: Mapping[str, tuple[str, ...]]

    @classmethod
    def from_mapping(cls, texts: Mapping[str, Iterable[str]]) -> ParallelCorpus:
        frozen = {lang: tuple(lines) for lang, lines in sorted(texts.items())}
        _check_aligned(frozen)
        return cls(MappingProxyType(frozen))

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(self.texts)


def _check_aligned(texts: Mapping[str, tuple[str, ...]]) -> None:
    counts = {lang: len(lines) for lang, lines in texts.items()}
    if len(set(counts.values())) > 1:
        raise ValueError(f"Corpus files are not line-aligned (line counts: {counts})")


def _read_lines(path: Path) -> tuple[str, ...]:
    # utf-8-sig drops a leading BOM. split("\n") rather than splitlines(), which would
    # also break on U+2028, U+0085 etc. and silently misalign the corpus.
    text = path.read_text(encoding="utf-8-sig")
    if text.endswith("\n"):
        text = text[:-1]
    return tuple(line.rstrip("\r") for line in text.split("\n"))


def _language_of(path: Path) -> str:
    return path.name.split(".", 1)[0]


def load_parallel_dir(path: str | Path, languages: Iterable[str] | None = None) -> ParallelCorpus:
    """Load every ``<lang>.<anything>`` file in ``path`` (works with FLORES-200 dev/devtest)."""
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")

    files = {
        _language_of(p): p
        for p in sorted(directory.iterdir())
        if p.is_file() and not p.name.startswith(".")
    }
    if not files:
        raise ValueError(f"Found no corpus files in {directory}")

    if languages is not None:
        wanted = list(languages)
        missing = [lang for lang in wanted if lang not in files]
        if missing:
            raise ValueError(f"Languages not found in {directory}: {missing}")
        files = {lang: files[lang] for lang in wanted}

    return ParallelCorpus.from_mapping({lang: _read_lines(p) for lang, p in files.items()})


def load_sample(languages: Iterable[str] | None = None) -> ParallelCorpus:
    """A small hand-translated sample bundled with the package, for smoke tests and demos."""
    sample_dir = resources.files("tokentax") / "data" / "sample"
    with resources.as_file(sample_dir) as directory:
        return load_parallel_dir(directory, languages)
