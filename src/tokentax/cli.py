"""Command line interface for ``tokentax``."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from tokentax import strategy_cli
from tokentax.corpus import ParallelCorpus, load_parallel_dir, load_sample
from tokentax.measure import DEFAULT_PIVOT, measure
from tokentax.middleware import audit_cache_prefix
from tokentax.normalize import inspect_text, normalize_text
from tokentax.optimize import optimize_with_report
from tokentax.pricing import (
    estimate_prices,
    load_parity_table,
    load_prices,
    prices_csv,
    prices_markdown,
    route_cheapest,
)
from tokentax.rag import pack_rag_context
from tokentax.report import to_csv, to_markdown
from tokentax.tokenizers import load_counter

EXIT_OK = 0
EXIT_ISSUES = 1
EXIT_USAGE = 2

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")


def _add_pricing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lang", default="vie_Latn", help="Target language code (default: vie_Latn)"
    )
    parser.add_argument("--measurements", type=Path, help="Optional CSV from `tokentax measure`")
    parser.add_argument("--prices", type=Path, help="Optional JSON file of model prices")
    parser.add_argument("--providers", nargs="+", help="Filter by provider names")
    parser.add_argument("--cache-hit", type=float, default=0.0, help="Prompt cache hit rate 0..1")
    parser.add_argument("--input-ratio", type=float, default=1.0, help="Input weight in blend")
    parser.add_argument("--output-ratio", type=float, default=1.0, help="Output weight in blend")
    parser.add_argument("--currency", default="USD", help="Display currency (e.g. USD, VND)")
    parser.add_argument(
        "--fx-rate", type=float, default=1.0, help="Multiplier from USD to currency"
    )
    parser.add_argument("--format", choices=("md", "csv"), default="md")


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
        help="bytes | tiktoken:<enc> | hf:<id> | gemini:<id> | anthropic:<id> (repeatable)",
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

    o = sub.add_parser("optimize", help="Losslessly optimize Vietnamese/text input to save tokens")
    o.add_argument("input", type=Path)
    o.add_argument("-o", "--output", type=Path, help="Defaults to stdout")
    o.add_argument("-t", "--tokenizer", default="bytes", help="Tokenizer spec for stats")
    o.add_argument(
        "--normalize-caps",
        action="store_true",
        help="Convert non-ASCII ALL-CAPS lines (e.g. Vietnamese headings) to sentence case",
    )
    o.add_argument(
        "--compact-json",
        action="store_true",
        help="Compact flat JSON object arrays into TSV when strictly shorter",
    )
    o.add_argument("--stats", action="store_true", help="Print token savings report only")

    rag = sub.add_parser("rag", help="Prune Vietnamese/multilingual RAG chunks to a token budget")
    rag.add_argument("files", nargs="+", type=Path, help="Text files containing RAG chunks")
    rag.add_argument("--query", required=True, help="User query used to score relevant sentences")
    rag.add_argument("--max-tokens", type=int, required=True, help="Maximum output token budget")
    rag.add_argument("-t", "--tokenizer", default="bytes", help="Tokenizer spec for budgeting")
    rag.add_argument("--normalize-caps", action="store_true")
    rag.add_argument("--compact-json", action="store_true")
    rag.add_argument("--neighbor-window", type=int, default=0)
    rag.add_argument("-o", "--output", type=Path, help="Defaults to stdout")
    rag.add_argument("--stats", action="store_true", help="Print pruning savings report only")

    cc = sub.add_parser("cache-check", help="Detect dynamic values that bust prompt KV caching")
    cc.add_argument("files", nargs="+", type=Path)
    cc.add_argument("--prefix-chars", type=int, default=400)

    p = sub.add_parser("price", help="Estimate effective cost per 1M English-equivalent words")
    _add_pricing_args(p)

    r = sub.add_parser("route", help="Pick the cheapest models for a language by effective cost")
    _add_pricing_args(r)
    r.add_argument("--top", type=int, default=3, help="Number of cheapest models to return")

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


def _format_optimize_stats(path: Path, tokenizer_name: str, report: object) -> str:
    from tokentax.optimize import OptimizeReport

    assert isinstance(report, OptimizeReport)
    return (
        f"{path} ({tokenizer_name}): {report.tokens_before} -> {report.tokens_after} tokens "
        f"({report.savings_pct:.1f}% saved); chars {report.chars_before} -> {report.chars_after}; "
        f"nfd_fixed={report.nfd_fixed}, invisibles={report.invisibles_removed}, "
        f"punctuation={report.punctuation_normalized}, whitespace={report.whitespace_collapsed}, "
        f"all_caps_lines={report.all_caps_lines}, caps_normalized={report.caps_normalized}, "
        f"json_compacted={report.json_compacted}"
    )


def _run_optimize(args: argparse.Namespace) -> int:
    text = args.input.read_text(encoding="utf-8")
    counter = load_counter(args.tokenizer)
    report = optimize_with_report(
        text,
        counter,
        normalize_caps=args.normalize_caps,
        compact_json=args.compact_json,
    )
    stats = _format_optimize_stats(args.input, counter.name, report)
    if args.stats:
        print(stats)
        return EXIT_OK
    if args.output:
        args.output.write_text(report.text, encoding="utf-8")
        print(stats, file=sys.stderr)
    else:
        sys.stdout.write(report.text)
    return EXIT_OK


def _run_rag(args: argparse.Namespace) -> int:
    chunks = [
        block
        for path in args.files
        for block in _PARAGRAPH_SPLIT_RE.split(path.read_text(encoding="utf-8"))
        if block.strip()
    ]
    counter = load_counter(args.tokenizer)
    report = pack_rag_context(
        args.query,
        chunks,
        max_tokens=args.max_tokens,
        counter=counter,
        normalize_caps=args.normalize_caps,
        compact_json=args.compact_json,
        neighbor_window=args.neighbor_window,
    )
    stats = (
        f"rag ({counter.name}): {report.tokens_before} -> {report.tokens_after} tokens "
        f"({report.savings_pct:.1f}% saved); chunks {report.chunks_in} -> "
        f"{report.chunks_after_dedupe}; sentences {report.sentences_kept}/{report.sentences_total}"
    )
    if args.stats:
        print(stats)
        return EXIT_OK
    rendered = report.text + ("\n" if report.text else "")
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
        print(stats, file=sys.stderr)
    else:
        sys.stdout.write(rendered)
    return EXIT_OK


def _run_cache_check(args: argparse.Namespace) -> int:
    status = EXIT_OK
    for path in args.files:
        audit = audit_cache_prefix(
            path.read_text(encoding="utf-8"),
            prefix_chars=args.prefix_chars,
        )
        if audit.cache_friendly:
            print(f"{path}: OK")
            continue
        status = EXIT_ISSUES
        print(
            f"{path}: {len(audit.issues)} cache-busting issue(s) "
            f"in first {audit.prefix_chars_checked} chars"
        )
        for issue in audit.issues:
            print(f"  - {issue.kind} at offset {issue.offset}: {issue.match!r} ({issue.advice})")
    return status


def _run_price(args: argparse.Namespace) -> int:
    prices = load_prices(args.prices)
    parity_table = load_parity_table(args.measurements)
    rows = estimate_prices(
        args.lang,
        prices,
        parity_table,
        cache_hit_rate=args.cache_hit,
        input_ratio=args.input_ratio,
        output_ratio=args.output_ratio,
        providers=args.providers,
        currency=args.currency,
        fx_rate=args.fx_rate,
    )
    sys.stdout.write(prices_csv(rows) if args.format == "csv" else prices_markdown(rows))
    return EXIT_OK


def _run_route(args: argparse.Namespace) -> int:
    prices = load_prices(args.prices)
    parity_table = load_parity_table(args.measurements)
    rows = route_cheapest(
        args.lang,
        prices,
        parity_table,
        top=args.top,
        cache_hit_rate=args.cache_hit,
        input_ratio=args.input_ratio,
        output_ratio=args.output_ratio,
        providers=args.providers,
        currency=args.currency,
        fx_rate=args.fx_rate,
    )
    sys.stdout.write(prices_csv(rows) if args.format == "csv" else prices_markdown(rows))
    return EXIT_OK


_COMMANDS = {
    "measure": _run_measure,
    "inspect": _run_inspect,
    "normalize": _run_normalize,
    "optimize": _run_optimize,
    "rag": _run_rag,
    "cache-check": _run_cache_check,
    "price": _run_price,
    "route": _run_route,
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
