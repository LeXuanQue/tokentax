"""Command line interface: ``tokentax measure | inspect | normalize``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tokentax import strategy_cli
from tokentax.corpus import ParallelCorpus, load_parallel_dir, load_sample
from tokentax.measure import DEFAULT_PIVOT, measure
from tokentax.normalize import inspect_text, normalize_text
from tokentax.report import to_csv, to_markdown
from tokentax.tokenizers import load_counter

EXIT_OK = 0
EXIT_ISSUES = 1
EXIT_USAGE = 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tokentax", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("measure", help="Token cost of each language relative to the pivot")
    m.add_argument("--corpus", default="sample", help="'sample' or a directory of <lang>.* files")
    m.add_argument(
        "-t",
        "--tokenizer",
        action="append",
        dest="tokenizers",
        help="bytes | tiktoken:<encoding> | hf:<model id> (repeatable)",
    )
    m.add_argument("--pivot", default=DEFAULT_PIVOT)
    m.add_argument("--langs", nargs="+", help="Only these languages (pivot is added automatically)")
    m.add_argument("--format", choices=("md", "csv"), default="md")
    m.add_argument("--no-normalize", action="store_true", help="Measure text exactly as stored")

    i = sub.add_parser("inspect", help="Report Unicode issues that waste tokens")
    i.add_argument("files", nargs="+", type=Path)
    i.add_argument("--form", default="NFC")

    n = sub.add_parser("normalize", help="Write a normalized copy of a text file")
    n.add_argument("input", type=Path)
    n.add_argument("-o", "--output", type=Path, help="Defaults to stdout")
    n.add_argument("--form", default="NFC")
    n.add_argument("--keep-invisible", action="store_true")

    strategy_cli.add_parser(sub)
    return parser


def _load_corpus(source: str, langs: Sequence[str] | None, pivot: str) -> ParallelCorpus:
    wanted = None if langs is None else list(dict.fromkeys([pivot, *langs]))
    return load_sample(wanted) if source == "sample" else load_parallel_dir(source, wanted)


def _run_measure(args: argparse.Namespace) -> int:
    corpus = _load_corpus(args.corpus, args.langs, args.pivot)
    counters = [load_counter(spec) for spec in (args.tokenizers or ["bytes"])]
    results = measure(corpus, counters, args.pivot, normalize=not args.no_normalize)
    sys.stdout.write(to_csv(results) if args.format == "csv" else to_markdown(results))
    return EXIT_OK


def _run_inspect(args: argparse.Namespace) -> int:
    status = EXIT_OK
    for path in args.files:
        report = inspect_text(path.read_text(encoding="utf-8"), args.form)
        if not report.has_issues:
            print(f"{path}: OK")
            continue
        status = EXIT_ISSUES
        problems = []
        if not report.is_normalized:
            problems.append(f"not {report.form}")
        if report.invisible_chars:
            problems.append(f"{report.invisible_chars} invisible chars")
        saved = report.chars_before - report.chars_after
        print(f"{path}: {', '.join(problems)} ({saved} chars removable)")
    return status


def _run_normalize(args: argparse.Namespace) -> int:
    text = args.input.read_text(encoding="utf-8")
    result = normalize_text(text, args.form, strip_invisible=not args.keep_invisible)
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)
    return EXIT_OK


_COMMANDS = {
    "measure": _run_measure,
    "inspect": _run_inspect,
    "normalize": _run_normalize,
    "strategies": strategy_cli.run,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"tokentax: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
