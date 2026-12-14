"""Summarize strategy benchmark results per language and strategy.

Usage:
    python scripts/analyze_strategies.py [results/strategies_qwen2.5-1.5b.jsonl]
        [--langs ...] [--audit-lang vie_Latn] [-o results/strategies_qwen2.5-1.5b.md]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tokentax.analysis import (
    analysis_markdown,
    analyze,
    audit_records,
    compare_compliant_reasoning,
    compare_reasoning_length,
    comparison_markdown,
    compliant_comparison_markdown,
    extract_reasoning,
    is_english_reasoning,
)
from tokentax.evaluate import CallRecord, load_records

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
    parser.add_argument(
        "--audit-lang",
        help="Append a Markdown audit section of parse failures and language mismatches for a lang",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        help="Write UTF-8 Markdown report to this file instead of stdout",
    )
    return parser


def _collapse_snippet(text: str, limit: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _audit_section(records: Sequence[CallRecord], lang: str) -> str:
    lines = [f"### Audit: {lang}", ""]
    flagged: list[str] = []
    for r in records:
        if r.lang != lang:
            continue
        flags: list[str] = []
        if r.predicted is None:
            flags.append("parse_fail")
        if r.strategy in (
            "native",
            "native_concise",
            "english_instructions",
        ) and is_english_reasoning(r.output_text):
            flags.append("english_reasoning")
        elif (
            r.strategy == "english_reasoning"
            and extract_reasoning(r.output_text)
            and not is_english_reasoning(r.output_text)
        ):
            flags.append("non_english_reasoning")
        if flags:
            snippet = _collapse_snippet(r.output_text)
            flagged.append(f"- [{r.strategy} {r.item_id}] ({', '.join(flags)}): {snippet}")
    if flagged:
        lines.extend(flagged)
    else:
        lines.append("- No parse failures or language mismatches found.")
    return "\n".join(lines) + "\n"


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

    audit = audit_records(records)
    if audit.duplicates or not audit.is_balanced:
        lang_counts = ", ".join(f"{lang}={n}" for lang, n in audit.counts_by_lang)
        print(
            f"note: audit total={audit.total} unique={audit.unique_keys} "
            f"duplicates={audit.duplicates} ({lang_counts})",
            file=sys.stderr,
        )

    rows = analyze(records)
    sections = [analysis_markdown(rows).rstrip("\n")]
    comparisons = compare_reasoning_length(rows)
    if comparisons:
        sections.append(comparison_markdown(comparisons).rstrip("\n"))
    compliant = compare_compliant_reasoning(records)
    if compliant:
        sections.append(compliant_comparison_markdown(compliant).rstrip("\n"))
    if args.audit_lang:
        sections.append(_audit_section(records, args.audit_lang).rstrip("\n"))
    report = "\n\n".join(sections) + "\n"

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
