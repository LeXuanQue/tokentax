"""Summarize strategy benchmark results per language and strategy.

Usage: python scripts/analyze_strategies.py [results/strategies_qwen2.5-1.5b.jsonl] [--langs ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tokentax.analysis import (
    analysis_markdown,
    analyze,
    compare_reasoning_length,
    comparison_markdown,
)
from tokentax.evaluate import load_records

DEFAULT_RESULTS = Path("results/strategies_qwen2.5-1.5b.jsonl")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"JSONL file written by `tokentax strategies --out` (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--langs",
        nargs="+",
        help="Optional language codes to include (e.g. vie_Latn)",
    )
    return parser


def main(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    if not args.path.is_file():
        print(f"analyze_strategies: file not found: {args.path}", file=sys.stderr)
        return 1
    records = load_records(args.path)
    if not records:
        print(f"analyze_strategies: no records in {args.path}", file=sys.stderr)
        return 1
    if args.langs:
        wanted = set(args.langs)
        records = tuple(r for r in records if r.lang in wanted)
        if not records:
            print(
                f"analyze_strategies: no records matching --langs {sorted(wanted)} in {args.path}",
                file=sys.stderr,
            )
            return 1

    rows = analyze(records)
    sys.stdout.write(analysis_markdown(rows))
    comparisons = compare_reasoning_length(rows)
    if comparisons:
        sys.stdout.write("\n" + comparison_markdown(comparisons))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
